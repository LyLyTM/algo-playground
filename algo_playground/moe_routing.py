"""Định tuyến Mixture-of-Experts: token-choice vs expert-choice vs cân bằng bias.

Mô phỏng thu nhỏ bài toán định tuyến MoE (Switch Transformer / GShard
token-choice, Expert Choice Routing Zhou et al. 2022, cân bằng tải không
aux-loss bằng bias cộng thêm kiểu DeepSeek): mỗi token thuộc một chủ đề
ẩn, mỗi expert có độ phù hợp thật (quality) khác nhau theo chủ đề, router
chỉ thấy điểm nhiễu = quality + thiên vị phổ biến của expert + nhiễu.
Bốn cách gán token -> expert ở *cùng ngân sách phép tính* (tổng số lượt
gán = n*k):

- ``route_token_choice``: mỗi token chọn top-k expert theo điểm router;
  mỗi expert có sức chứa ``capacity_factor * n*k/E``; các lượt gán được
  xét theo điểm giảm dần toàn cục, lượt nào vượt sức chứa thì token bị
  *rớt* (dropped, chỉ còn residual, quality 0 trừ khi có shared expert).
- ``route_expert_choice``: mỗi expert tự chọn ``n*k/E`` token điểm cao
  nhất của mình. Tải cân bằng *chính xác* theo cấu tạo, nhưng một token
  có thể được 0 expert (bỏ đói) hoặc nhiều expert (lãng phí trùng lặp).
- ``route_bias_balanced``: token-choice không sức chứa cứng, nhưng cộng
  một bias riêng từng expert vào điểm chọn (không vào quality); sau mỗi
  batch, bias của expert quá tải giảm, expert đói tăng (cập nhật kiểu
  DeepSeek aux-loss-free). Cân bằng đạt được bằng giá, không bằng rớt.
- ``route_oracle``: top-k theo quality thật, không sức chứa — trần trên.

Chất lượng một token = quality cao nhất trong các expert được gán
(shared expert nếu có cho sàn cố định). Chỉ số đo: quality trung bình,
tỉ lệ token rớt/bỏ đói, mất cân bằng tải max/mean và hệ số biến thiên,
số expert không ai dùng, phân phối số expert mỗi token.

Điểm mấu chốt benchmark đo: cân bằng tải và chất lượng là hai trục khác
nhau. Expert-choice cân bằng tuyệt đối nhưng bỏ đói token "không ai
thèm"; token-choice không ai bỏ đói theo thiết kế nhưng rớt token khi
router sụp về vài expert phổ biến; bias cân bằng được tải mà không rớt
token nào, nhưng trả giá bằng việc đẩy token sang expert kém phù hợp
hơn — và khi phân phối chủ đề dịch chuyển, bias học được trở thành
thiên vị cũ nếu tốc độ cập nhật không theo kịp.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass


@dataclass(frozen=True)
class TokenBatch:
    """Một batch token: điểm router và quality thật, [n][E]."""

    scores: tuple[tuple[float, ...], ...]
    qualities: tuple[tuple[float, ...], ...]
    topics: tuple[int, ...]

    @property
    def n(self) -> int:
        return len(self.scores)

    @property
    def experts(self) -> int:
        return len(self.scores[0]) if self.scores else 0


@dataclass(frozen=True)
class RouteResult:
    """Kết quả một lần định tuyến."""

    quality: float  # quality trung bình mỗi token (max expert được gán)
    dropped: float  # tỉ lệ token không được expert routed nào
    loads: tuple[int, ...]  # số token mỗi expert nhận
    imbalance: float  # max(load) / mean(load); 1.0 là cân bằng hoàn hảo
    load_cv: float  # hệ số biến thiên của tải
    unused_experts: int
    assignments: int  # tổng lượt gán routed đã thực hiện
    per_token: tuple[int, ...]  # số expert routed mỗi token
    mean_best_quality: float  # trần: quality expert tốt nhất của từng token


def _affinity(topic: int, expert: int, experts: int) -> float:
    """Quality thật: expert chính của chủ đề 1.0, expert kề giảm dần.

    Chủ đề t có expert chính t % E và expert phụ (t+1) % E; các expert
    còn lại là chuyên gia xa chủ đề. Khoảng cách vòng tròn trên vòng
    expert quyết định quality, nên mọi chủ đề có cùng hồ sơ quality —
    khác biệt giữa các token chỉ đến từ phân phối chủ đề và nhiễu router.
    """
    primary = topic % experts
    dist = min((expert - primary) % experts, (primary - expert) % experts)
    return max(0.05, 1.0 - 0.22 * dist)


def make_batch(
    n: int = 4096,
    experts: int = 16,
    topics: int = 16,
    seed: int = 0,
    zipf: float = 0.0,
    noise: float = 0.15,
    popularity: float = 0.0,
    topic_shift: int = 0,
) -> TokenBatch:
    """Sinh batch token tất định theo seed.

    ``zipf`` > 0: chủ đề i có trọng số 1/(i+1)^zipf (một vài chủ đề
    chiếm đa số). ``popularity``: thiên vị router cộng thêm cho expert
    0 (expert "nổi tiếng" mà router thích bất kể phù hợp — cơ chế sụp
    định tuyến cổ điển). ``topic_shift`` xoay vòng chỉ số chủ đề, dùng
    để mô phỏng phân phối dịch chuyển giữa các batch.
    """
    if n <= 0 or experts <= 0 or topics <= 0:
        raise ValueError("n, experts, topics phải dương")
    rng = random.Random(seed)
    weights = [1.0 / (i + 1) ** zipf for i in range(topics)]
    total = sum(weights)
    cdf = []
    acc = 0.0
    for w in weights:
        acc += w / total
        cdf.append(acc)
    scores, qualities, topic_of = [], [], []
    for _ in range(n):
        u = rng.random()
        topic = next(i for i, c in enumerate(cdf) if u <= c)
        topic = (topic + topic_shift) % topics
        topic_of.append(topic)
        q = tuple(_affinity(topic, e, experts) for e in range(experts))
        s = tuple(
            q[e] + (popularity if e == 0 else 0.0) + rng.gauss(0.0, noise)
            for e in range(experts)
        )
        qualities.append(q)
        scores.append(s)
    return TokenBatch(tuple(scores), tuple(qualities), tuple(topic_of))


def _result(
    batch: TokenBatch,
    assigned: list[list[int]],
    shared_quality: float | None,
) -> RouteResult:
    n, experts = batch.n, batch.experts
    loads = [0] * experts
    per_token = []
    quality_sum = 0.0
    best_sum = 0.0
    dropped = 0
    for i in range(n):
        es = assigned[i]
        per_token.append(len(es))
        for e in es:
            loads[e] += 1
        best_sum += max(batch.qualities[i])
        got = max((batch.qualities[i][e] for e in es), default=0.0)
        if shared_quality is not None:
            got = max(got, shared_quality)
        if not es:
            dropped += 1
        quality_sum += got
    mean_load = sum(loads) / experts if experts else 0.0
    if mean_load > 0:
        var = sum((x - mean_load) ** 2 for x in loads) / experts
        imbalance = max(loads) / mean_load
        cv = math.sqrt(var) / mean_load
    else:
        imbalance = 1.0
        cv = 0.0
    return RouteResult(
        quality=quality_sum / n,
        dropped=dropped / n,
        loads=tuple(loads),
        imbalance=imbalance,
        load_cv=cv,
        unused_experts=sum(1 for x in loads if x == 0),
        assignments=sum(loads),
        per_token=tuple(per_token),
        mean_best_quality=best_sum / n,
    )


def _topk(row: tuple[float, ...], k: int) -> list[int]:
    return sorted(range(len(row)), key=lambda e: (-row[e], e))[:k]


def route_oracle(batch: TokenBatch, k: int = 2) -> RouteResult:
    """Trần trên: top-k theo quality thật, không sức chứa."""
    assigned = [_topk(batch.qualities[i], k) for i in range(batch.n)]
    return _result(batch, assigned, None)


def route_token_choice(
    batch: TokenBatch,
    k: int = 2,
    capacity_factor: float = 1.25,
    shared_quality: float | None = None,
    bias: tuple[float, ...] | None = None,
) -> RouteResult:
    """Mỗi token chọn top-k; expert đầy sức chứa thì lượt gán bị rớt.

    Lượt gán xét theo điểm router giảm dần toàn cục (token tự tin nhất
    được chỗ trước) — tăng capacity_factor thì tập lượt gán chỉ mở rộng,
    quality không bao giờ giảm. ``capacity_factor = inf``: không rớt.
    ``bias`` cộng vào điểm chọn nhưng không vào quality (cân bằng giá).
    """
    n, experts = batch.n, batch.experts
    if not 1 <= k <= experts:
        raise ValueError("k phải trong [1, experts]")
    if capacity_factor <= 0:
        raise ValueError("capacity_factor phải dương")
    capacity = (
        n  # không giới hạn thực tế
        if math.isinf(capacity_factor)
        else math.ceil(capacity_factor * n * k / experts)
    )
    edges = []  # (điểm, token, expert)
    for i in range(n):
        row = batch.scores[i]
        if bias is not None:
            row = tuple(row[e] + bias[e] for e in range(experts))
        for e in _topk(row, k):
            edges.append((row[e], i, e))
    edges.sort(key=lambda t: (-t[0], t[1], t[2]))
    loads = [0] * experts
    assigned: list[list[int]] = [[] for _ in range(n)]
    for _, i, e in edges:
        if loads[e] < capacity:
            loads[e] += 1
            assigned[i].append(e)
    return _result(batch, assigned, shared_quality)


def route_expert_choice(
    batch: TokenBatch,
    k: int = 2,
    shared_quality: float | None = None,
) -> RouteResult:
    """Mỗi expert chọn n*k/E token điểm cao nhất của mình.

    Tổng lượt gán đúng bằng token-choice (ngân sách tính bằng nhau) và
    tải cân bằng chính xác; đổi lại token có thể được 0..E expert.
    """
    n, experts = batch.n, batch.experts
    if not 1 <= k <= experts:
        raise ValueError("k phải trong [1, experts]")
    per_expert = max(1, round(n * k / experts))
    assigned: list[list[int]] = [[] for _ in range(n)]
    for e in range(experts):
        order = sorted(range(n), key=lambda i: (-batch.scores[i][e], i))
        for i in order[:per_expert]:
            assigned[i].append(e)
    return _result(batch, assigned, shared_quality)


@dataclass(frozen=True)
class BiasRun:
    """Chuỗi batch định tuyến bằng bias cân bằng tự cập nhật."""

    results: tuple[RouteResult, ...]
    final_bias: tuple[float, ...]

    @property
    def mean_quality(self) -> float:
        return sum(r.quality for r in self.results) / len(self.results)

    @property
    def mean_imbalance(self) -> float:
        return sum(r.imbalance for r in self.results) / len(self.results)


def route_bias_balanced(
    batches: list[TokenBatch],
    k: int = 2,
    lr: float = 0.05,
    capacity_factor: float = math.inf,
    shared_quality: float | None = None,
    initial_bias: tuple[float, ...] | None = None,
) -> BiasRun:
    """Token-choice + bias cân bằng cập nhật sau mỗi batch (kiểu DeepSeek).

    bias_e += lr * (tải_mục_tiêu - tải_e) / tải_mục_tiêu: expert quá tải
    bị giảm giá trị chọn, expert đói được tăng. ``lr = 0`` đóng băng bias
    (đối chứng: bias học ở phân phối cũ, phân phối mới dịch chuyển).
    """
    if not batches:
        raise ValueError("cần ít nhất một batch")
    experts = batches[0].experts
    bias = list(initial_bias) if initial_bias else [0.0] * experts
    results = []
    for batch in batches:
        r = route_token_choice(
            batch, k=k, capacity_factor=capacity_factor,
            shared_quality=shared_quality, bias=tuple(bias),
        )
        results.append(r)
        target = batch.n * k / experts
        for e in range(experts):
            bias[e] += lr * (target - r.loads[e]) / target
    return BiasRun(tuple(results), tuple(bias))
