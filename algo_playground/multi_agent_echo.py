"""Echo bằng chứng trong hệ đa agent: lặp lại không phải bằng chứng mới.

Mô phỏng thu nhỏ của hiện tượng "More Agents, More Echo" (arXiv:2612.24280,
2026-12-15): khi nhiều agent cùng đọc một bằng chứng chung rồi báo cáo lại,
bộ tổng hợp cộng dồn ngây thơ tính bằng chứng đó nhiều lần — thêm agent
làm hệ *tệ đi* nếu bằng chứng chung gây hiểu lầm, và quá tự tin nếu nó đúng.
Thuốc trong paper là "back-channel fingerprint" 8 byte để khử trùng fact
trước khi cộng. Module này cài mô hình đó ở dạng tối giản, kiểm chứng được:

- Mỗi ``Fact`` có hướng (+1 ủng hộ đáp án A, -1 ủng hộ B), trọng số
  (độ lớn log-odds) và id. Agent báo cáo danh sách fact mình thấy.
- ``aggregate`` với các chiến lược: ``naive`` (cộng mọi lần nhắc),
  ``dedup`` (mỗi fingerprint tính một lần), ``origin`` (khử trùng theo
  nguồn gốc — bắt được cả bản paraphrase đổi id), ``sqrt``/``cap``
  (giảm chấn số lần lặp thay vì loại hẳn).
- ``fingerprint`` băm id fact thành số nguyên ``bits`` bit (mặc định 64 =
  8 byte như paper); giảm ``bits`` để đo giá của va chạm: hai fact khác
  nhau trùng fingerprint bị gộp thành một.
- ``simulate_hidden_profile``: một fact chung mạnh (có thể sai) + mỗi agent
  vài fact riêng yếu; quét số agent để thấy naive sụp dần còn dedup cải thiện.

Đây là mô phỏng cơ chế, không phải tái lập kết quả LLM của paper.
"""

from __future__ import annotations

import hashlib
import math
import random
from dataclasses import dataclass


@dataclass(frozen=True)
class Fact:
    """Một mẩu bằng chứng: hướng +1/-1, trọng số log-odds dương."""

    id: str
    direction: int
    weight: float
    origin: str | None = None  # nguồn gốc thật; paraphrase đổi id nhưng giữ origin

    def __post_init__(self) -> None:
        if self.direction not in (1, -1):
            raise ValueError("direction phải là +1 hoặc -1")
        if self.weight <= 0:
            raise ValueError("weight phải dương")

    @property
    def signed(self) -> float:
        return self.direction * self.weight


@dataclass(frozen=True)
class Decision:
    score: float  # tổng log-odds; >0 chọn A, <0 chọn B, =0 hòa
    label: int  # +1 / -1 / 0
    probability_a: float  # sigmoid(score)
    mentions: int  # tổng số lần fact được nhắc
    counted: int  # số fact thật sự được tính (sau khử trùng/giảm chấn vẫn đếm fact)
    duplicates_removed: int


def fingerprint(fact_id: str, bits: int = 64) -> int:
    """Fingerprint ``bits`` bit của một fact id (mặc định 64 bit = 8 byte)."""
    if not 1 <= bits <= 64:
        raise ValueError("bits phải trong [1, 64]")
    digest = hashlib.blake2b(fact_id.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "big") >> (64 - bits)


def _sigmoid(x: float) -> float:
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    e = math.exp(x)
    return e / (1.0 + e)


def aggregate(
    reports: list[list[Fact]],
    method: str = "dedup",
    *,
    fingerprint_bits: int = 64,
    cap: int = 2,
) -> Decision:
    """Tổng hợp báo cáo của các agent thành một quyết định.

    - ``naive``: cộng mọi lần nhắc (echo tính nhiều lần).
    - ``dedup``: mỗi fingerprint tính một lần (lần nhắc đầu tiên thắng khi
      va chạm fingerprint giữa hai fact khác nhau).
    - ``origin``: khử trùng theo ``origin`` (fallback id) — bắt paraphrase.
    - ``sqrt``: fact nhắc k lần đóng góp ``signed * sqrt(k)``.
    - ``cap``: fact nhắc k lần đóng góp ``signed * min(k, cap)``.
    """
    mentions = sum(len(r) for r in reports)
    if method == "naive":
        score = sum(f.signed for r in reports for f in r)
        counted = mentions
    elif method in ("dedup", "origin", "sqrt", "cap"):
        seen: dict[object, Fact] = {}
        counts: dict[object, int] = {}
        for r in reports:
            for f in r:
                if method == "origin":
                    key: object = f.origin if f.origin is not None else f.id
                else:
                    key = fingerprint(f.id, fingerprint_bits)
                if key not in seen:
                    seen[key] = f
                    counts[key] = 0
                counts[key] += 1
        if method in ("dedup", "origin"):
            score = sum(f.signed for f in seen.values())
        elif method == "sqrt":
            score = sum(seen[k].signed * math.sqrt(c) for k, c in counts.items())
        else:
            if cap < 1:
                raise ValueError("cap phải >= 1")
            score = sum(seen[k].signed * min(c, cap) for k, c in counts.items())
        counted = len(seen)
    else:
        raise ValueError(f"method không rõ: {method!r}")
    label = 1 if score > 0 else (-1 if score < 0 else 0)
    return Decision(
        score=score,
        label=label,
        probability_a=_sigmoid(score),
        mentions=mentions,
        counted=counted,
        duplicates_removed=mentions - counted,
    )


def simulate_hidden_profile(
    n_agents: int,
    trials: int = 4000,
    *,
    seed: int = 0,
    shared_weight: float = 0.9,
    shared_correct_prob: float = 0.0,
    private_per_agent: int = 3,
    private_weight: float = 0.5,
    private_correct_prob: float = 0.7,
    methods: tuple[str, ...] = ("naive", "dedup", "sqrt", "cap"),
) -> dict[str, dict[str, float]]:
    """Hidden-profile: 1 fact chung mạnh + fact riêng yếu của từng agent.

    Đáp án đúng là +1. Fact chung đúng hướng với xác suất
    ``shared_correct_prob`` (mặc định 0: bằng chứng chung luôn gây hiểu lầm,
    ca echo tệ nhất). Mỗi fact riêng đúng hướng với xác suất
    ``private_correct_prob``. Trả về accuracy và Brier score theo method.
    """
    rng = random.Random(seed)
    correct = dict.fromkeys(methods, 0)
    brier = dict.fromkeys(methods, 0.0)
    for t in range(trials):
        shared_dir = 1 if rng.random() < shared_correct_prob else -1
        shared = Fact(f"shared-{t}", shared_dir, shared_weight)
        reports: list[list[Fact]] = []
        for a in range(n_agents):
            report = [shared]
            for j in range(private_per_agent):
                d = 1 if rng.random() < private_correct_prob else -1
                report.append(Fact(f"t{t}-a{a}-p{j}", d, private_weight))
            reports.append(report)
        for m in methods:
            dec = aggregate(reports, m)
            if dec.label == 1:
                correct[m] += 1
            brier[m] += (dec.probability_a - 1.0) ** 2
    return {
        m: {"accuracy": correct[m] / trials, "brier": brier[m] / trials}
        for m in methods
    }


def collision_rate(n_facts: int, bits: int, trials: int = 200) -> float:
    """Tỉ lệ fact bị mất do va chạm fingerprint khi có ``n_facts`` fact phân biệt.

    Đo thực nghiệm trên id ngẫu nhiên xác định theo seed; kỳ vọng lý thuyết
    xấp xỉ ``1 - exp(-n / 2^bits)`` cho tỉ lệ va chạm của một fact thêm vào.
    """
    lost = 0
    for t in range(trials):
        seen: set[int] = set()
        for i in range(n_facts):
            fp = fingerprint(f"trial{t}-fact{i}", bits)
            if fp in seen:
                lost += 1
            seen.add(fp)
    return lost / (trials * n_facts)
