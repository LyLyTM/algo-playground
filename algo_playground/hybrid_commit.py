"""Compute-Commit-Retrieve: đáp án sống ở đâu trong mô hình hybrid?

Bối cảnh: mô hình hybrid ghép khối recurrent/linear-attention (trạng thái
kích thước cố định) với lớp attention có KV cache. Câu hỏi cơ chế: khi mô
hình trả lời một fact đã đọc trong prefill, thông tin đó thật sự nằm ở
trạng thái recurrent cuối, hay đã được "commit" vào KV cache? Paper
Compute, Commit, Retrieve (arXiv:2612.23920v1, 2026-12-15) báo cáo: khối
recurrent *tính* binding trong prefill, lớp attention *commit* kết quả vào
KV (chủ yếu ở token bằng chứng, value vector của vài head sâu), query
*retrieve* từ KV. Hoán đổi trạng thái recurrent cuối không lật đáp án nào;
thay đóng góp recurrent lúc prefill thì lật tất cả; giữ riêng KV phản thực
bảo toàn 70-93% độ dịch margin đáp án; ghi đè KV của tên đã sửa + token kế
tiếp khôi phục 84-93% đáp án khi chỉ tính lại 4 token thay vì ~100 (số
liệu tác giả công bố, chưa tự tái lập ở đây).

Mô hình đồ chơi ở đây tách ba nơi chứa thông tin để can thiệp được từng
nơi một cách độc lập:

- **Trạng thái recurrent**: ma trận liên kết kích thước cố định
  ``M`` (dim x n_values), mỗi binding cộng ``outer(key_ten, onehot(gia_tri))``
  (tùy chọn decay). Đọc bằng ``key^T M`` — bộ nhớ liên kết chồng chất cổ
  điển: dung lượng cố định, nhiễu giao thoa tăng theo số binding.
- **KV cache**: danh sách entry (key, value). *Commit* là ghi kết quả đã
  tính dưới key truy xuất được (key của tên) tại token bằng chứng. Không
  commit thì KV chỉ có token thô: token tên mang value 0, token giá trị
  nằm dưới key của chính nó — query theo tên không tìm thấy binding.
- **Retrieve**: attention softmax(beta * q.k) trên KV, đọc tổng có trọng
  số của value. Tùy chọn cộng thêm ``recurrent_weight`` lần điểm recurrent
  để đo khi nào đáp án "rò" sang trạng thái cuối.

Bốn trục đo:

- **Dung lượng**: recurrent cố định float nhưng accuracy sụp theo số
  binding; KV giữ accuracy nhưng bộ nhớ tăng tuyến tính. Commit là cách
  mua dung lượng bằng bộ nhớ tăng trưởng.
- **Can thiệp hoán đổi**: lấy trạng thái recurrent của episode phản thực
  ghép với KV của episode gốc (và ngược lại) — đáp án đi theo thành phần
  nào thì thông tin sống ở đó. ``recurrent_weight`` lớn làm hoán đổi trạng
  thái bắt đầu lật đáp án: ranh giới đo được.
- **Sửa fact (repair)**: binding sai trong prefill, ghi đè KV tại token
  bằng chứng (2 token tính lại: tên + token kế) thay vì chạy lại toàn bộ
  tiền tố. Nhưng *echo* — token tóm tắt/nhắc lại đã sao chép giá trị cũ
  dưới cùng key — làm sửa cục bộ thất bại khi số bản sao đủ lớn: attention
  chia đều cho mọi bản sao, một bản đúng không thắng hai bản cũ.
- **Binding dây chuyền**: giá trị sau suy ra từ giá trị trước. Sửa commit
  của mắt xích đầu không sửa các commit hạ nguồn đã tính từ giá trị sai —
  repair cục bộ chỉ đúng khi fact độc lập; fact dây chuyền phải tính lại
  hậu tố.

Kèm trục phụ: commit chọn lọc (chỉ token bằng chứng) vs commit mọi token
(distractor + lần nhắc tên không giá trị pha loãng margin, KV phình), và
``commit_strength`` (value commit yếu — ít head sâu — margin co tuyến tính
trước nhiễu distractor cố định).
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field


def _unit_vector(dim: int, rng: random.Random) -> list[float]:
    v = [rng.gauss(0.0, 1.0) for _ in range(dim)]
    norm = math.sqrt(sum(x * x for x in v)) or 1.0
    return [x / norm for x in v]


def _dot(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def make_keys(n_names: int, dim: int, rng: random.Random) -> list[list[float]]:
    """Key ngẫu nhiên đơn vị cho từng tên (gần trực giao khi dim lớn)."""
    return [_unit_vector(dim, rng) for _ in range(n_names)]


@dataclass
class KVEntry:
    key: list[float]
    value: list[float]  # vector trong không gian giá trị (n_values chiều)
    kind: str  # "commit" | "echo" | "name" | "value_token" | "distractor" | "mention"
    name: int | None = None


@dataclass
class HybridState:
    """Trạng thái sau prefill: recurrent cố định + KV cache tăng trưởng."""

    keys: list[list[float]]
    n_values: int
    recurrent: list[list[float]]  # dim x n_values
    kv: list[KVEntry] = field(default_factory=list)
    n_tokens: int = 0  # độ dài tiền tố đã prefill (để so chi phí repair)

    @property
    def recurrent_floats(self) -> int:
        return sum(len(row) for row in self.recurrent)

    @property
    def kv_floats(self) -> int:
        return sum(len(e.key) + len(e.value) for e in self.kv)

    def copy(self) -> "HybridState":
        return HybridState(
            keys=self.keys,
            n_values=self.n_values,
            recurrent=[row[:] for row in self.recurrent],
            kv=[KVEntry(e.key[:], e.value[:], e.kind, e.name) for e in self.kv],
            n_tokens=self.n_tokens,
        )


def prefill(
    bindings: list[tuple[int, int]],
    keys: list[list[float]],
    n_values: int,
    *,
    commit: str = "selective",
    distractors: int = 0,
    mentions: int = 0,
    echoes: int = 0,
    key_noise: float = 0.0,
    recurrent_decay: float = 1.0,
    commit_strength: float = 1.0,
    rng: random.Random | None = None,
) -> HybridState:
    """Chạy prefill một episode binding (tên, giá trị).

    Mỗi binding tốn 2 token (tên, giá trị); distractor/mention/echo mỗi
    cái 1 token. ``commit``:

    - ``"selective"``: chỉ token bằng chứng ghi KV (key tên -> giá trị).
    - ``"all"``: thêm entry token tên (value 0), distractor (key/value
      ngẫu nhiên), mention (key tên được nhắc, value 0).
    - ``"none"``: KV thô không commit — token giá trị nằm dưới key riêng
      của token giá trị, query theo tên không truy xuất được binding.

    ``echoes``: mỗi binding có thêm chừng ấy bản sao commit (token tóm tắt
    sao chép giá trị dưới cùng key) — chỉ áp dụng khi có commit.
    """
    if commit not in ("selective", "all", "none"):
        raise ValueError(f"commit không hợp lệ: {commit!r}")
    rng = rng or random.Random(0)
    dim = len(keys[0]) if keys else 0
    recurrent = [[0.0] * n_values for _ in range(dim)]
    kv: list[KVEntry] = []
    n_tokens = 0

    def noisy(key: list[float]) -> list[float]:
        if key_noise <= 0:
            return key[:]
        v = [x + key_noise * rng.gauss(0.0, 1.0) for x in key]
        norm = math.sqrt(sum(x * x for x in v)) or 1.0
        return [x / norm for x in v]

    def onehot(value: int, scale: float = 1.0) -> list[float]:
        v = [0.0] * n_values
        v[value] = scale
        return v

    for name, value in bindings:
        n_tokens += 2
        # Recurrent tính binding: chồng chất outer(key, onehot) vào M.
        if recurrent_decay != 1.0:
            recurrent = [[x * recurrent_decay for x in row] for row in recurrent]
        key = keys[name]
        for i in range(dim):
            recurrent[i][value] += key[i]
        if commit == "none":
            kv.append(KVEntry(key[:], [0.0] * n_values, "name", name))
            kv.append(
                KVEntry(_unit_vector(dim, rng), onehot(value), "value_token", name)
            )
        else:
            if commit == "all":
                kv.append(KVEntry(key[:], [0.0] * n_values, "name", name))
            kv.append(
                KVEntry(
                    noisy(key),
                    onehot(value, commit_strength),
                    "commit",
                    name,
                )
            )
            for _ in range(echoes):
                n_tokens += 1
                kv.append(
                    KVEntry(
                        noisy(key),
                        onehot(value, commit_strength),
                        "echo",
                        name,
                    )
                )

    for _ in range(distractors):
        n_tokens += 1
        if commit == "all":
            kv.append(
                KVEntry(
                    _unit_vector(dim, rng),
                    _unit_vector(n_values, rng),
                    "distractor",
                    None,
                )
            )
    for _ in range(mentions):
        n_tokens += 1
        if commit == "all" and keys:
            name = rng.randrange(len(keys))
            kv.append(KVEntry(keys[name][:], [0.0] * n_values, "mention", name))

    return HybridState(
        keys=keys,
        n_values=n_values,
        recurrent=recurrent,
        kv=kv,
        n_tokens=n_tokens,
    )


def recurrent_scores(state: HybridState, name: int) -> list[float]:
    """Đọc binding từ trạng thái recurrent: key^T M."""
    key = state.keys[name]
    scores = [0.0] * state.n_values
    for i, k in enumerate(key):
        row = state.recurrent[i]
        for v in range(state.n_values):
            scores[v] += k * row[v]
    return scores


def kv_scores(state: HybridState, name: int, beta: float = 8.0) -> list[float]:
    """Retrieve từ KV: attention softmax(beta * q.k) rồi tổng value."""
    if not state.kv:
        return [0.0] * state.n_values
    query = state.keys[name]
    logits = [beta * _dot(query, e.key) for e in state.kv]
    top = max(logits)
    weights = [math.exp(x - top) for x in logits]
    total = sum(weights)
    scores = [0.0] * state.n_values
    for w, entry in zip(weights, state.kv):
        alpha = w / total
        for v in range(state.n_values):
            scores[v] += alpha * entry.value[v]
    return scores


def answer_scores(
    state: HybridState,
    name: int,
    mode: str = "hybrid",
    *,
    beta: float = 8.0,
    recurrent_weight: float = 0.0,
) -> list[float]:
    """Điểm đáp án theo chế độ đọc.

    ``hybrid``: KV retrieve + ``recurrent_weight`` x điểm recurrent (0 =
    Compute-Commit-Retrieve thuần, đáp án chỉ từ KV). ``recurrent``: chỉ
    trạng thái cuối. ``kv``: chỉ KV (tương đương hybrid trọng số 0).
    """
    if mode == "recurrent":
        return recurrent_scores(state, name)
    if mode == "kv":
        return kv_scores(state, name, beta)
    if mode == "hybrid":
        scores = kv_scores(state, name, beta)
        if recurrent_weight:
            rec = recurrent_scores(state, name)
            scores = [s + recurrent_weight * r for s, r in zip(scores, rec)]
        return scores
    raise ValueError(f"mode không hợp lệ: {mode!r}")


def predict(scores: list[float]) -> int:
    return max(range(len(scores)), key=lambda i: scores[i])


def margin(scores: list[float], true_value: int) -> float:
    """Điểm giá trị đúng trừ điểm đối thủ mạnh nhất."""
    best_other = max(
        (s for i, s in enumerate(scores) if i != true_value), default=0.0
    )
    return scores[true_value] - best_other


def accuracy(
    state: HybridState,
    bindings: list[tuple[int, int]],
    mode: str = "hybrid",
    *,
    beta: float = 8.0,
    recurrent_weight: float = 0.0,
) -> float:
    if not bindings:
        return 0.0
    correct = sum(
        predict(
            answer_scores(
                state, name, mode, beta=beta, recurrent_weight=recurrent_weight
            )
        )
        == value
        for name, value in bindings
    )
    return correct / len(bindings)


def swap_components(
    base: HybridState,
    donor: HybridState,
    *,
    recurrent: bool = False,
    kv: bool = False,
) -> HybridState:
    """Ghép trạng thái: lấy recurrent và/hoặc KV của donor, còn lại của base."""
    out = base.copy()
    if recurrent:
        out.recurrent = [row[:] for row in donor.recurrent]
    if kv:
        out.kv = [
            KVEntry(e.key[:], e.value[:], e.kind, e.name) for e in donor.kv
        ]
    return out


def repair(
    state: HybridState,
    name: int,
    correct_value: int,
    scope: str = "commit",
) -> tuple[HybridState, int]:
    """Sửa một binding sai bằng ghi đè KV; trả (trạng thái mới, token tính lại).

    - ``"commit"``: ghi đè entry commit gốc của tên; tính lại 2 token
      (tên + token kế tiếp, đúng cách paper sửa fact). Echo sao chép giá
      trị cũ vẫn còn nguyên.
    - ``"all_copies"``: ghi đè cả commit lẫn mọi echo của tên; token tính
      lại = 2 + số echo.
    - ``"name_token"``: chỉ sửa token tên (nơi không commit) — KV không
      đổi, 1 token tính lại mà không cứu được gì.
    """
    if scope not in ("commit", "all_copies", "name_token"):
        raise ValueError(f"scope không hợp lệ: {scope!r}")
    out = state.copy()
    if scope == "name_token":
        return out, 1
    kinds = ("commit",) if scope == "commit" else ("commit", "echo")
    touched_echoes = 0
    for entry in out.kv:
        if entry.name == name and entry.kind in kinds:
            strength = max(entry.value) if entry.value else 1.0
            entry.value = [0.0] * out.n_values
            entry.value[correct_value] = strength if strength > 0 else 1.0
            if entry.kind == "echo":
                touched_echoes += 1
    return out, 2 + touched_echoes


def make_chain(
    n_links: int, n_values: int, rng: random.Random
) -> tuple[list[int], list[int]]:
    """Binding dây chuyền: giá trị sau = (giá trị trước + delta) mod n_values.

    Trả (giá trị đúng từng mắt xích, delta từng mắt xích). Sửa một mắt
    xích đầu mà không tính lại hạ nguồn thì mọi giá trị sau vẫn lệch đúng
    bằng độ lệch của mắt xích bị sửa.
    """
    deltas = [rng.randrange(n_values) for _ in range(n_links)]
    values = []
    current = 0
    for delta in deltas:
        current = (current + delta) % n_values
        values.append(current)
    return values, deltas


def corrupt_chain(
    values: list[int], deltas: list[int], at: int, shift: int, n_values: int
) -> list[int]:
    """Giá trị như prefill đã tính khi mắt xích ``at`` lệch ``shift``:
    mắt xích đó và mọi mắt xích sau đều lệch cùng một lượng."""
    out = values[:]
    for i in range(at, len(out)):
        out[i] = (out[i] + shift) % n_values
    return out
