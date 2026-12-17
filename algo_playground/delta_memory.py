"""Bộ nhớ liên kết kích thước cố định: cộng dồn, decay, delta rule, kernel sắc.

Mô phỏng cơ chế của Delta-Softmax Attention (arXiv:2612.20844v2, nộp
2026-12-13, v2 2026-12-15, https://arxiv.org/abs/2612.20844v2): attention
kernel cosine có ngưỡng giữ fact bền vững, xóa chọn lọc theo khóa/trang trạng
thái bị ghi đè, bộ nhớ không đổi theo độ dài dòng. Tác giả báo cáo thích ứng
Qwen3.5-9B bằng 0,38% tham số, LongBench v2 54,87 vs 53,28% bộ nhớ đầy trong
pool 2.048 MB, trạng thái 262K token giảm 12,0x (số liệu tác giả công bố,
chưa tái lập ở đây).

Ở đây cơ chế được rút về bài toán bộ nhớ liên kết (associative memory) đo
được chính xác: dòng ghi (khóa -> giá trị +/-1), khóa là vector đơn vị trong
R^d, một số khóa là "anh em" gần nhau (cosine cao) mang giá trị trái dấu, và
khóa cũ bị ghi đè giá trị mới. Bốn họ bộ nhớ cùng kích thước trạng thái
không đổi theo độ dài dòng:

- ``additive``: S += k * v (linear attention thuần). Ghi đè không xóa bản
  cũ: hai bản trái dấu triệt tiêu nhau, và mọi khóa khác rò vào đáp án theo
  cosine của chúng (giao thoa).
- ``decay``: S = gamma * S + k * v. Quên đều mọi thứ: bản cũ mờ dần nhưng
  fact bền vững viết một lần cũng mờ theo cùng nhịp.
- ``delta``: S += beta * k * (v - k.S) (delta rule kiểu DeltaNet). Trước khi
  ghi, đọc dự đoán hiện tại cho chính khóa đó và chỉ ghi phần *sai lệch*:
  ghi đè xóa chọn lọc đúng đóng góp cũ của khóa, không đụng fact khác.
- ``delta_sharp``: delta rule trên khóa đã làm sắc phi(k) = sign(k)|k|^p
  chuẩn hóa (p > 1). Tọa độ nhỏ bị nén, khóa khác nhau trở nên gần trực giao
  hơn (kernel cosine có ngưỡng mềm: cosine nhỏ bị đẩy về 0 nhanh hơn cosine
  lớn), đổi lại khóa anh em rất giống nhau cũng tách ra kém đi một phần.

Kèm ``SlotMemory``: bộ nhớ slot tường minh (mỗi slot giữ một khóa + giá trị,
ghi đè khi cosine vượt ngưỡng tau, đầy thì đẩy slot ít dùng nhất) làm đối
chứng "xóa chọn lọc theo khóa" dạng rời rạc, và oracle toàn văn (dict) làm
trần. Truy vấn chia loại: ``persistent`` (viết một lần từ sớm, không ghi đè),
``overwritten`` (đã bị ghi đè, đáp án đúng là bản mới), ``twin`` (có khóa anh
em cosine cao mang giá trị trái dấu), ``recent`` (viết gần cuối dòng).
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass


def _normalize(vec: list[float]) -> list[float]:
    norm = math.sqrt(sum(x * x for x in vec)) or 1.0
    return [x / norm for x in vec]


def sharpen(key: list[float], power: float) -> list[float]:
    """phi(k) = sign(k) * |k|^power, chuẩn hóa lại về vector đơn vị.

    power = 1 là đồng nhất. power > 1 nén tọa độ nhỏ: với hai khóa ngẫu
    nhiên độc lập, |cos(phi(a), phi(b))| nhỏ hơn |cos(a, b)| điển hình, tức
    kernel hiệu dụng có ngưỡng mềm quanh 0.
    """
    if power <= 0:
        raise ValueError("power phải dương")
    return _normalize(
        [math.copysign(abs(x) ** power, x) for x in key]
    )


def cosine(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


class MatrixMemory:
    """Bộ nhớ ma trận S trong R^d (giá trị vô hướng), trạng thái d số thực.

    rule: "additive" | "decay" | "delta" | "delta_sharp".
    """

    RULES = ("additive", "decay", "delta", "delta_sharp")

    def __init__(
        self,
        dim: int,
        rule: str = "delta",
        beta: float = 1.0,
        gamma: float = 0.99,
        power: float = 3.0,
    ) -> None:
        if rule not in self.RULES:
            raise ValueError(f"rule không rõ: {rule}")
        if dim <= 0:
            raise ValueError("dim phải dương")
        self.dim = dim
        self.rule = rule
        self.beta = beta
        self.gamma = gamma
        self.power = power
        self.state = [0.0] * dim
        self.writes = 0

    @property
    def state_floats(self) -> int:
        return self.dim

    def _feature(self, key: list[float]) -> list[float]:
        if self.rule == "delta_sharp":
            return sharpen(key, self.power)
        return key

    def write(self, key: list[float], value: float) -> None:
        phi = self._feature(key)
        if self.rule == "decay":
            g = self.gamma
            self.state = [g * s for s in self.state]
            step = value
        elif self.rule in ("delta", "delta_sharp"):
            predicted = cosine(phi, self.state)
            step = self.beta * (value - predicted)
        else:  # additive
            step = value
        for i in range(self.dim):
            self.state[i] += step * phi[i]
        self.writes += 1

    def query(self, key: list[float]) -> float:
        """Đáp án thực: dấu là giá trị đoán, độ lớn là độ tự tin thô."""
        return cosine(self._feature(key), self.state)


class SlotMemory:
    """Bộ nhớ slot tường minh: xóa chọn lọc theo ngưỡng cosine tau.

    Ghi: nếu có slot với cos(khóa, slot) >= tau thì ghi đè slot đó (bản cũ
    biến mất hẳn); chưa đầy thì thêm slot; đầy thì đẩy slot ít được chạm
    nhất (LRU theo lần ghi/truy vấn). Truy vấn: slot gần nhất nếu cos >= tau
    thì trả giá trị của nó, không thì 0.0 (miss tường minh).
    """

    def __init__(self, slots: int, tau: float = 0.9) -> None:
        if slots <= 0:
            raise ValueError("slots phải dương")
        if not 0.0 < tau <= 1.0:
            raise ValueError("tau phải trong (0, 1]")
        self.capacity = slots
        self.tau = tau
        self._keys: list[list[float]] = []
        self._values: list[float] = []
        self._last_touch: list[int] = []
        self._clock = 0
        self.evictions = 0
        self.overwrites = 0

    @property
    def state_floats(self) -> int:
        dim = len(self._keys[0]) if self._keys else 0
        return self.capacity * (dim + 1)

    def _nearest(self, key: list[float]) -> tuple[int, float]:
        best_i, best_c = -1, -2.0
        for i, k in enumerate(self._keys):
            c = cosine(key, k)
            if c > best_c:
                best_i, best_c = i, c
        return best_i, best_c

    def write(self, key: list[float], value: float) -> None:
        self._clock += 1
        i, c = self._nearest(key)
        if i >= 0 and c >= self.tau:
            self._keys[i] = list(key)
            self._values[i] = value
            self._last_touch[i] = self._clock
            self.overwrites += 1
            return
        if len(self._keys) < self.capacity:
            self._keys.append(list(key))
            self._values.append(value)
            self._last_touch.append(self._clock)
            return
        victim = min(range(len(self._keys)), key=lambda j: self._last_touch[j])
        self._keys[victim] = list(key)
        self._values[victim] = value
        self._last_touch[victim] = self._clock
        self.evictions += 1

    def query(self, key: list[float]) -> float:
        self._clock += 1
        i, c = self._nearest(key)
        if i < 0 or c < self.tau:
            return 0.0
        self._last_touch[i] = self._clock
        return self._values[i]


@dataclass
class FactStream:
    """Dòng ghi + đáp án đúng mới nhất + nhãn loại truy vấn cho mỗi khóa."""

    keys: dict[int, list[float]]
    writes: list[tuple[int, float]]  # (key_id, value) theo thứ tự thời gian
    truth: dict[int, float]  # giá trị mới nhất
    category: dict[int, str]  # persistent | overwritten | twin | recent
    twin_of: dict[int, int]


def generate_stream(
    n_keys: int = 200,
    dim: int = 32,
    twin_fraction: float = 0.25,
    twin_noise: float = 0.35,
    overwrite_fraction: float = 0.35,
    recent_fraction: float = 0.15,
    filler_writes: int = 0,
    seed: int = 1,
) -> FactStream:
    """Sinh dòng fact tất định theo seed.

    Thứ tự: mọi khóa (trừ nhóm recent) viết lần đầu theo thứ tự xáo trộn;
    nhóm overwritten bị ghi đè giá trị trái dấu ở giữa dòng; nhóm recent
    viết ở cuối. Khóa twin là bản nhiễu nhỏ của một khóa gốc và mang giá trị
    trái dấu với gốc (giao thoa có chủ đích). ``filler_writes`` thêm các lần
    ghi khóa dùng-một-lần không bao giờ được hỏi, để kéo dài dòng mà không
    đổi tập truy vấn (đo bất biến theo độ dài).
    """
    rng = random.Random(seed)
    keys: dict[int, list[float]] = {}
    twin_of: dict[int, int] = {}
    n_twin = int(n_keys * twin_fraction)
    n_base = n_keys - n_twin
    for kid in range(n_base):
        keys[kid] = _normalize([rng.gauss(0, 1) for _ in range(dim)])
    for j in range(n_twin):
        kid = n_base + j
        parent = rng.randrange(n_base)
        twin_of[kid] = parent
        # Nhiễu có chuẩn kỳ vọng twin_noise (chia sqrt(dim) từng tọa độ) nên
        # cos(twin, gốc) xấp xỉ 1/sqrt(1 + twin_noise^2): 0,35 -> ~0,94.
        scale = twin_noise / math.sqrt(dim)
        keys[kid] = _normalize(
            [x + scale * rng.gauss(0, 1) for x in keys[parent]]
        )

    values = {kid: rng.choice((-1.0, 1.0)) for kid in keys}
    for kid, parent in twin_of.items():
        values[kid] = -values[parent]

    ids = list(keys)
    rng.shuffle(ids)
    n_recent = int(n_keys * recent_fraction)
    recent = set(ids[:n_recent])
    early = [kid for kid in ids if kid not in recent]
    n_over = int(len(early) * overwrite_fraction)
    overwritten = set(rng.sample(early, n_over)) if n_over else set()

    writes: list[tuple[int, float]] = []
    truth: dict[int, float] = {}
    for kid in early:
        writes.append((kid, values[kid]))
        truth[kid] = values[kid]
    # Ghi đè ở giữa dòng, sau khi mọi bản đầu đã vào bộ nhớ.
    over_list = list(overwritten)
    rng.shuffle(over_list)
    for kid in over_list:
        truth[kid] = -values[kid]
        writes.append((kid, truth[kid]))
    for kid in ids[:n_recent]:
        writes.append((kid, values[kid]))
        truth[kid] = values[kid]

    if filler_writes:
        # Khóa đệm dùng một lần, id âm, không nằm trong tập truy vấn.
        filler: list[tuple[int, float]] = []
        for j in range(filler_writes):
            kid = -1 - j
            keys[kid] = _normalize([rng.gauss(0, 1) for _ in range(dim)])
            filler.append((kid, rng.choice((-1.0, 1.0))))
        # Rải đều filler vào dòng (giữ nguyên thứ tự tương đối của fact thật).
        merged: list[tuple[int, float]] = []
        step = max(1, len(writes) // max(1, filler_writes))
        fi = 0
        for i, w in enumerate(writes):
            merged.append(w)
            if i % step == step - 1 and fi < len(filler):
                merged.append(filler[fi])
                fi += 1
        merged.extend(filler[fi:])
        writes = merged

    category: dict[int, str] = {}
    for kid in truth:
        if kid in recent:
            category[kid] = "recent"
        elif kid in twin_of or kid in set(twin_of.values()):
            category[kid] = "twin"
        elif kid in overwritten:
            category[kid] = "overwritten"
        else:
            category[kid] = "persistent"
    return FactStream(keys, writes, truth, category, twin_of)


@dataclass
class RecallReport:
    """Độ chính xác theo loại truy vấn + độ lớn đáp án trung bình."""

    accuracy: dict[str, float]
    mean_abs: dict[str, float]
    counts: dict[str, int]
    overall: float


def evaluate(memory, stream: FactStream) -> RecallReport:
    """Nạp toàn bộ dòng vào bộ nhớ rồi hỏi mọi khóa trong tập truy vấn."""
    for kid, value in stream.writes:
        memory.write(stream.keys[kid], value)
    correct: dict[str, int] = {}
    total: dict[str, int] = {}
    abs_sum: dict[str, float] = {}
    for kid, want in stream.truth.items():
        got = memory.query(stream.keys[kid])
        cat = stream.category[kid]
        total[cat] = total.get(cat, 0) + 1
        abs_sum[cat] = abs_sum.get(cat, 0.0) + abs(got)
        if got != 0.0 and (got > 0) == (want > 0):
            correct[cat] = correct.get(cat, 0) + 1
    accuracy = {c: correct.get(c, 0) / total[c] for c in total}
    mean_abs = {c: abs_sum[c] / total[c] for c in total}
    overall = sum(correct.values()) / max(1, sum(total.values()))
    return RecallReport(accuracy, mean_abs, total, overall)
