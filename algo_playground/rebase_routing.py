"""Rebase, đừng re-anchor: tái dùng route chính xác khi query trôi (mô phỏng arXiv:2612.23896).

Bài toán định tuyến long-context: có N chunk, mỗi chunk i có key k_i, điểm
s_i(q) = k_i . q. Mỗi bước decode query q_t trôi một chút; muốn top-k chunk
chính xác mà không chấm lại toàn bộ N chunk.

Ý tưởng của paper: chấm mọi chunk một lần tại anchor a, sau đó với query q
mới, điểm thật bị chặn trên bởi Cauchy-Schwarz

    s_i(q) = s_i(a) + k_i . (q - a) <= s_i(a) + ||k_i|| * ||q - a||.

Sắp xếp theo bound giảm dần, chấm thật từ trên xuống, dừng khi bound của
chunk kế tiếp không vượt được điểm thứ k đã chấm thật (branch-and-bound):
top-k thu được *chính xác tuyệt đối*, chỉ tốn số lần chấm thật bằng số chunk
mà bound chưa loại được.

Khi query trôi xa, có hai cách làm mới reference:

- **Re-anchor**: chấm lại toàn bộ N chunk tại reference mới r. Bound chặt
  nhất có thể, nhưng trả N lần chấm ngay lập tức.
- **Rebase**: không chấm lại chunk nào; bound qua r bằng bất đẳng thức tam
  giác ||q - a|| <= ||a - r|| + ||q - r||, tức

      s_i(q) <= s_i(a) + ||k_i|| * (||a - r|| + ||q - r||).

  Miễn phí ngay lập tức nhưng bound lỏng hơn bound trực tiếp đúng
  ||k_i|| * slack_tam_giac, slack = ||a-r|| + ||q-r|| - ||q-a|| >= 0,
  bằng 0 chỉ khi r nằm trên đoạn thẳng a->q. Rebase nhiều lần liên tiếp cộng
  dồn độ dài đường đi: bound dùng tổng quãng đường anchor đã đi thay vì
  khoảng cách thẳng, nên một anchor "đi vòng" làm bound phình dù điểm cuối
  gần điểm đầu.

Module này đo: bound hợp lệ và top-k chính xác tới đâu (oracle brute-force),
số lần chấm thật tăng theo độ trôi / chiều / độ phân tán điểm ra sao, điểm
hòa vốn rebase vs re-anchor theo horizon, slack tích lũy khi rebase chuỗi,
chunk chuẩn lớn chiếm candidate set thế nào, giữ nhiều anchor cũ (bound =
min qua các anchor) cứu được bao nhiêu, và bound cho chunk nhiều token
(max-pool) lỏng hơn bound một key ở đâu.

Đây là mô phỏng cơ chế trên dữ liệu tổng hợp, không tái lập số liệu
Llama-3.1-8B 128K của paper.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

Vector = tuple[float, ...]


def dot(u: Vector, v: Vector) -> float:
    return sum(x * y for x, y in zip(u, v))


def norm(u: Vector) -> float:
    return math.sqrt(dot(u, u))


def sub(u: Vector, v: Vector) -> Vector:
    return tuple(x - y for x, y in zip(u, v))


def add(u: Vector, v: Vector) -> Vector:
    return tuple(x + y for x, y in zip(u, v))


def scale(u: Vector, c: float) -> Vector:
    return tuple(c * x for x in u)


def dist(u: Vector, v: Vector) -> float:
    return norm(sub(u, v))


def random_keys(
    n: int,
    dim: int,
    rng: random.Random,
    *,
    norm_spread: float = 0.0,
    cluster: float = 0.0,
) -> list[Vector]:
    """Key Gaussian; norm_spread>0 nhân chuẩn lognormal, cluster>0 kéo về một hướng chung."""
    center = tuple(rng.gauss(0.0, 1.0) for _ in range(dim))
    cn = norm(center) or 1.0
    center = scale(center, cluster / cn)
    keys = []
    for _ in range(n):
        k = tuple(rng.gauss(0.0, 1.0) + c for c in center)
        if norm_spread:
            k = scale(k, math.exp(rng.gauss(0.0, norm_spread)))
        keys.append(k)
    return keys


def scores(keys: list[Vector], q: Vector) -> list[float]:
    return [dot(k, q) for k in keys]


def brute_topk(keys: list[Vector], q: Vector, k: int) -> list[int]:
    """Oracle: chấm mọi chunk, top-k theo (-điểm, chỉ số)."""
    s = scores(keys, q)
    return sorted(range(len(keys)), key=lambda i: (-s[i], i))[:k]


@dataclass(frozen=True)
class RouteResult:
    topk: list[int]
    evaluated: int  # số chunk phải chấm thật
    bounds: list[float]


def branch_and_bound(keys: list[Vector], q: Vector, k: int, bounds: list[float]) -> RouteResult:
    """Top-k chính xác từ bound trên hợp lệ bất kỳ.

    Chấm thật theo thứ tự bound giảm dần; dừng khi bound kế tiếp < điểm thứ k
    đã chấm (trừ epsilon). Chunk có bound bằng ngưỡng vẫn được chấm để hòa
    điểm không làm sai tập top-k.
    """
    order = sorted(range(len(keys)), key=lambda i: (-bounds[i], i))
    exact: dict[int, float] = {}
    for i in order:
        if len(exact) >= k:
            kth = sorted(exact.values(), reverse=True)[k - 1]
            if bounds[i] < kth - 1e-12:
                break
        exact[i] = dot(keys[i], q)
    topk = sorted(exact, key=lambda i: (-exact[i], i))[:k]
    return RouteResult(topk=topk, evaluated=len(exact), bounds=bounds)


def direct_bounds(keys: list[Vector], anchor_scores: list[float], anchor: Vector, q: Vector) -> list[float]:
    """Bound Cauchy trực tiếp từ một anchor đã chấm thật."""
    d = dist(q, anchor)
    return [s + norm(k) * d for k, s in zip(keys, anchor_scores)]


def rebase_bounds(
    keys: list[Vector],
    anchor_scores: list[float],
    anchor: Vector,
    reference: Vector,
    q: Vector,
) -> list[float]:
    """Bound rebase qua reference r: ||q-a|| thay bằng ||a-r|| + ||q-r||."""
    d = dist(anchor, reference) + dist(q, reference)
    return [s + norm(k) * d for k, s in zip(keys, anchor_scores)]


def path_bounds(
    keys: list[Vector],
    anchor_scores: list[float],
    path: list[Vector],
    q: Vector,
) -> list[float]:
    """Bound sau chuỗi rebase a0 -> a1 -> ... -> am: dùng độ dài đường đi + ||q-am||."""
    travelled = sum(dist(path[j], path[j + 1]) for j in range(len(path) - 1))
    d = travelled + dist(q, path[-1])
    return [s + norm(k) * d for k, s in zip(keys, anchor_scores)]


def multi_anchor_bounds(
    keys: list[Vector],
    anchors: list[tuple[Vector, list[float]]],
    q: Vector,
) -> list[float]:
    """Bound = min qua mọi anchor đã chấm thật (giữ anchor cũ thay vì vứt)."""
    out = [math.inf] * len(keys)
    for anchor, anchor_scores in anchors:
        b = direct_bounds(keys, anchor_scores, anchor, q)
        out = [min(x, y) for x, y in zip(out, b)]
    return out


def triangle_slack(anchor: Vector, reference: Vector, q: Vector) -> float:
    """||a-r|| + ||q-r|| - ||q-a|| >= 0; bằng 0 iff r nằm trên đoạn a->q."""
    return dist(anchor, reference) + dist(q, reference) - dist(q, anchor)


def bound_slack(keys: list[Vector], q: Vector, bounds: list[float]) -> list[float]:
    """Bound trừ điểm thật từng chunk (>= 0 nếu bound hợp lệ)."""
    return [b - dot(k, q) for k, b in zip(keys, bounds)]


# --- Chunk nhiều token: điểm chunk = max_j k_ij . q -------------------------

def chunk_scores(chunks: list[list[Vector]], q: Vector) -> list[float]:
    return [max(dot(t, q) for t in chunk) for chunk in chunks]


def chunk_maxnorm_bounds(
    chunks: list[list[Vector]],
    anchor_chunk_scores: list[float],
    anchor: Vector,
    q: Vector,
) -> list[float]:
    """Bound ngây thơ cho chunk: điểm max tại anchor + (chuẩn token lớn nhất) * độ trôi.

    Hợp lệ vì token đạt max tại q cũng thỏa k.q <= k.a + ||k|| ||q-a||
    <= s_chunk(a) + max_j ||k_ij|| ||q-a||. Lỏng ở chỗ token chuẩn lớn nhất
    thường không phải token đạt max.
    """
    d = dist(q, anchor)
    return [
        s + max(norm(t) for t in chunk) * d
        for chunk, s in zip(chunks, anchor_chunk_scores)
    ]


def chunk_center_bounds(chunks: list[list[Vector]], q: Vector) -> list[float]:
    """Bound tâm + bán kính: max_j k_ij.q <= c_i.q + R_i ||q||, không cần anchor.

    c_i là tâm chunk, R_i = max_j ||k_ij - c_i||. Không phụ thuộc độ trôi,
    nhưng trả giá bán kính nhân ||q|| ngay cả khi q = anchor.
    """
    qn = norm(q)
    out = []
    for chunk in chunks:
        dim = len(chunk[0])
        center = tuple(sum(t[d] for t in chunk) / len(chunk) for d in range(dim))
        radius = max(norm(sub(t, center)) for t in chunk)
        out.append(dot(center, q) + radius * qn)
    return out


def chunk_branch_and_bound(
    chunks: list[list[Vector]], q: Vector, k: int, bounds: list[float]
) -> RouteResult:
    order = sorted(range(len(chunks)), key=lambda i: (-bounds[i], i))
    exact: dict[int, float] = {}
    for i in order:
        if len(exact) >= k:
            kth = sorted(exact.values(), reverse=True)[k - 1]
            if bounds[i] < kth - 1e-12:
                break
        exact[i] = max(dot(t, q) for t in chunks[i])
    topk = sorted(exact, key=lambda i: (-exact[i], i))[:k]
    return RouteResult(topk=topk, evaluated=len(exact), bounds=bounds)


# --- Mô phỏng dòng query trôi ----------------------------------------------

@dataclass(frozen=True)
class StreamResult:
    total_evaluated: int
    rescore_events: int
    exact_steps: int
    steps: int


def simulate_stream(
    keys: list[Vector],
    queries: list[Vector],
    k: int,
    *,
    strategy: str,
    drift_budget: float = 1.0,
) -> StreamResult:
    """Chạy một dòng query với một chiến lược quản lý reference.

    - "reanchor": khi ||q - a|| > drift_budget, chấm lại toàn bộ N tại q
      (trả N), anchor mới = q.
    - "rebase": khi ||q - a|| > drift_budget, rebase reference về q mà không
      chấm lại; bound tích lũy độ dài đường đi của reference.
    - "direct": không bao giờ làm mới; bound trực tiếp từ anchor đầu tiên.
    - "multi": như rebase nhưng giữ mọi reference cũ kèm điểm thật của các
      chunk đã chấm? Không — multi giữ điểm thật toàn bộ tại mỗi reference
      cũ chỉ khi reference đó từng là anchor chấm toàn bộ; ở đây multi =
      reanchor nhưng không vứt anchor cũ (bound min). Trả N mỗi lần làm mới
      như reanchor, đổi lại bound chặt hơn giữa các lần làm mới.

    Mọi chiến lược đều cho top-k chính xác; khác nhau chỉ ở chi phí.
    Chi phí tính bằng số lần chấm thật một chunk (kể cả chấm lại toàn bộ).
    """
    n = len(keys)
    anchor = queries[0]
    anchor_scores = scores(keys, anchor)
    total = n  # lần chấm toàn bộ đầu tiên
    rescore_events = 1
    path = [anchor]  # đường đi reference cho rebase
    anchors = [(anchor, anchor_scores)]  # cho multi
    exact_steps = 0
    for q in queries:
        if strategy == "reanchor" and dist(q, anchor) > drift_budget:
            anchor = q
            anchor_scores = scores(keys, anchor)
            total += n
            rescore_events += 1
        elif strategy == "rebase" and dist(q, path[-1]) > drift_budget:
            path.append(q)
        elif strategy == "multi" and dist(q, anchors[-1][0]) > drift_budget:
            anchors.append((q, scores(keys, q)))
            total += n
            rescore_events += 1
        if strategy == "reanchor" or strategy == "direct":
            bounds = direct_bounds(keys, anchor_scores, anchor, q)
        elif strategy == "rebase":
            bounds = path_bounds(keys, anchor_scores, path, q)
        elif strategy == "multi":
            bounds = multi_anchor_bounds(keys, anchors, q)
        else:
            raise ValueError(strategy)
        result = branch_and_bound(keys, q, k, bounds)
        total += result.evaluated
        if result.topk == brute_topk(keys, q, k):
            exact_steps += 1
    return StreamResult(total, rescore_events, exact_steps, len(queries))


def random_walk(dim: int, steps: int, step: float, rng: random.Random) -> list[Vector]:
    q = tuple(rng.gauss(0.0, 1.0) for _ in range(dim))
    out = [q]
    for _ in range(steps - 1):
        delta = tuple(rng.gauss(0.0, 1.0) for _ in range(dim))
        dn = norm(delta) or 1.0
        q = add(q, scale(delta, step / dn))
        out.append(q)
    return out


def break_even_horizon(
    keys: list[Vector],
    anchor: Vector,
    reference: Vector,
    future_queries: list[Vector],
    k: int,
) -> int | None:
    """Số query tương lai đầu tiên mà re-anchor (trả N ngay) rẻ hơn rebase tích lũy.

    Trả None nếu trong horizon cho trước rebase vẫn không đắt hơn.
    """
    anchor_scores = scores(keys, anchor)
    reference_scores = scores(keys, reference)
    cost_rebase = 0
    cost_reanchor = len(keys)
    for t, q in enumerate(future_queries, start=1):
        cost_rebase += branch_and_bound(
            keys, q, k, rebase_bounds(keys, anchor_scores, anchor, reference, q)
        ).evaluated
        cost_reanchor += branch_and_bound(
            keys, q, k, direct_bounds(keys, reference_scores, reference, q)
        ).evaluated
        if cost_reanchor < cost_rebase:
            return t
    return None


@dataclass(frozen=True)
class PoolResult:
    total_evaluated: int
    max_step_evaluated: int
    exact_steps: int
    steps: int
    references_kept: int


def simulate_rebase_pool(
    keys: list[Vector],
    queries: list[Vector],
    k: int,
    *,
    max_refs: int | None = 4,
    lookahead: float = 0.0,
) -> PoolResult:
    """Cơ chế đúng của paper: bound từng chunk gắn với một reference.

    Chunk được chấm thật tại q thì bound của nó neo lại tại q (chặt trở lại);
    chunk xa ngưỡng không bị chấm lại. Chỉ giữ tối đa ``max_refs`` reference:
    reference cũ nhất bị retire bằng cách rebase bound của các chunk gắn với
    nó sang reference mới nhất (extra += khoảng cách hai reference, bất đẳng
    thức tam giác) mà không chấm lại chunk nào. ``max_refs=None`` là giới hạn
    lý tưởng giữ mọi anchor riêng từng chunk (bound trực tiếp, không slack
    rebase) — đổi lại bộ nhớ anchor không bị chặn.

    ``lookahead`` > 0: chấm trước cả chunk mà bound có thể chạm ngưỡng trong
    độ trôi lookahead tới (bound + ||k_i||*lookahead >= ngưỡng), san việc ra
    thay vì để dồn cục khi query trôi tới.
    """
    n = len(keys)
    norms = [norm(key) for key in keys]
    refs: dict[int, Vector] = {0: queries[0]}
    order = [0]
    next_id = 1
    chunk_ref = [0] * n
    chunk_score = scores(keys, queries[0])
    chunk_extra = [0.0] * n
    total = n
    max_step = 0
    exact_steps = 0
    for q in queries:
        bounds = [
            chunk_score[i] + norms[i] * (chunk_extra[i] + dist(q, refs[chunk_ref[i]]))
            for i in range(n)
        ]
        result = branch_and_bound(keys, q, k, bounds)
        if result.topk == brute_topk(keys, q, k):
            exact_steps += 1
        # Các chunk đã chấm thật neo lại tại q.
        evaluated = set()
        order_by_bound = sorted(range(n), key=lambda i: (-bounds[i], i))
        # branch_and_bound chấm đúng result.evaluated chunk đầu theo bound,
        # trừ khi dừng sớm — tái tạo tập đó:
        evaluated = set(order_by_bound[: result.evaluated])
        threshold = sorted((dot(keys[i], q) for i in evaluated), reverse=True)[k - 1]
        if lookahead > 0:
            for i in range(n):
                if i not in evaluated and bounds[i] + norms[i] * lookahead >= threshold:
                    evaluated.add(i)
        step_cost = len(evaluated)
        total += step_cost
        max_step = max(max_step, step_cost)
        if evaluated:
            rid = next_id
            next_id += 1
            refs[rid] = q
            order.append(rid)
            for i in evaluated:
                chunk_ref[i] = rid
                chunk_score[i] = dot(keys[i], q)
                chunk_extra[i] = 0.0
        if max_refs is not None:
            while len(order) > max_refs:
                old = order.pop(0)
                newest = order[-1]
                gap = dist(refs[old], refs[newest])
                for i in range(n):
                    if chunk_ref[i] == old:
                        chunk_extra[i] += gap
                        chunk_ref[i] = newest
                del refs[old]
    return PoolResult(total, max_step, exact_steps, len(queries), len(order))


def centered_keys(keys: list[Vector]) -> list[Vector]:
    """Trừ key trung bình khỏi mọi key: điểm mọi chunk dịch cùng một hằng số
    c.q nên top-k không đổi, nhưng chuẩn key (hệ số của bound) nhỏ lại nếu
    key có thành phần chung lớn."""
    dim = len(keys[0])
    center = tuple(sum(k[d] for k in keys) / len(keys) for d in range(dim))
    return [sub(k, center) for k in keys]
