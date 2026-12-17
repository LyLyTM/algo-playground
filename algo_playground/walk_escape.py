"""Thoát khỏi nhóm phân cực bằng chèn cạnh: mục tiêu một bước vs hitting time.

Nguồn cảm hứng: Optimizing Expected Random-Walk Escape via Link Insertions
(arXiv:2612.26490v1, nộp 2026-12-16). Hai nhóm nút R/B tách biệt; chèn thêm
cạnh để giảm phân cực vốn là họ bài toán NP-hard khi mục tiêu là hitting
time. Tác giả đổi mục tiêu sang xác suất kỳ vọng một bước của random walk
chạm nhóm đối diện và chứng minh bài toán trở nên giải được tối ưu bằng
greedy, áp dụng cho đồ thị có hướng/vô hướng và personalized PageRank; chất
lượng ngang/vượt phương pháp state-of-the-art dù tối ưu mục tiêu khác, nhanh
hơn tới 4 bậc độ lớn (số liệu tác giả công bố, chưa tự tái lập ở đây).

Module này cô lập cơ chế toán học đó bằng oracle vét cạn trên đồ thị nhỏ:

- **Có hướng, mục tiêu một bước**: mục tiêu tách hoàn toàn theo nút nguồn.
  Nút ``u`` có ``d`` cạnh ra, ``c`` cạnh sang nhóm đối diện; chèn ``k`` cạnh
  sang đối diện cho xác suất thoát ``f_u(k) = (c+k)/(d+k)`` — chỉ phụ thuộc
  số cạnh chèn *từ u*, không phụ thuộc đích cụ thể. Lợi ích biên
  ``(d-c)/((d+k)(d+k+1))`` giảm dần theo ``k`` (f lõm), nên bài toán là phân
  bổ ngân sách cho các dãy lợi ích biên giảm dần: greedy chọn lợi ích biên
  lớn nhất từng bước là **tối ưu chính xác**, không phải xấp xỉ.
- **Vô hướng**: một cạnh chèn chạm cả hai đầu mút, ghép cặp lựa chọn của hai
  phía — tính tách được mất đi và greedy không còn bảo đảm tối ưu (module
  kèm phản ví dụ cụ thể, dù khoảng cách thực nghiệm rất nhỏ).
- **Hitting time**: mục tiêu gốc NP-hard. Lợi ích của một cạnh phụ thuộc
  toàn bộ cấu trúc thượng nguồn (một cầu nối cứu cả một thành phần không tới
  được nhóm đối diện), thứ mục tiêu một bước hoàn toàn không nhìn thấy.
  Greedy theo hitting time đối đầu oracle vét cạn trên đồ thị nhỏ.
- **Personalized PageRank**: khối lượng dừng ở nhóm đối diện khi restart về
  nhóm nguồn; hiệu ứng lan truyền nhiều bước nên greedy chỉ còn là heuristic
  — đo khoảng cách tới oracle theo hệ số restart alpha.

Đồ thị biểu diễn bằng danh sách kề ``list[set[int]]`` (cạnh ra), nhóm bằng
``list[int]`` với giá trị 0/1. Xác suất thoát kỳ vọng là trung bình trên mọi
nút của xác suất một bước sang nhóm đối diện (nút không có cạnh ra đóng góp
0). Cạnh chèn ứng viên là cạnh chéo nhóm chưa tồn tại.
"""

from __future__ import annotations

import heapq
import itertools
import math
import random
from dataclasses import dataclass

Adj = list[set[int]]
Edge = tuple[int, int]

_MAX_BRUTE_COMBINATIONS = 300_000


@dataclass(frozen=True)
class InsertionResult:
    """Kết quả một chiến lược chèn cạnh."""

    edges: tuple[Edge, ...]
    objective: float  # giá trị mục tiêu sau khi chèn (escape hoặc PPR mass)
    baseline: float  # giá trị mục tiêu trước khi chèn


def _validate(adj: Adj, groups: list[int]) -> None:
    if len(adj) != len(groups):
        raise ValueError("adj và groups phải cùng độ dài")
    if any(g not in (0, 1) for g in groups):
        raise ValueError("groups chỉ chứa 0/1")
    n = len(adj)
    for u, nbrs in enumerate(adj):
        for v in nbrs:
            if not 0 <= v < n:
                raise ValueError(f"cạnh ({u}, {v}) ngoài phạm vi")
            if v == u:
                raise ValueError("không hỗ trợ khuyên (self-loop)")


def make_sbm(
    n_per_group: int,
    p_in: float,
    p_out: float,
    seed: int,
    directed: bool = True,
) -> tuple[Adj, list[int]]:
    """Đồ thị hai cộng đồng SBM: cạnh trong nhóm xác suất p_in, chéo p_out."""
    if n_per_group < 1:
        raise ValueError("n_per_group phải >= 1")
    if not (0.0 <= p_in <= 1.0 and 0.0 <= p_out <= 1.0):
        raise ValueError("xác suất phải trong [0, 1]")
    rng = random.Random(seed)
    n = 2 * n_per_group
    groups = [0] * n_per_group + [1] * n_per_group
    adj: Adj = [set() for _ in range(n)]
    # Không vật chất hóa danh sách cặp: n=10.000 sẽ là 10^8 tuple.
    if directed:
        for u in range(n):
            for v in range(n):
                if u == v:
                    continue
                p = p_in if groups[u] == groups[v] else p_out
                if rng.random() < p:
                    adj[u].add(v)
    else:
        for u in range(n):
            for v in range(u + 1, n):
                p = p_in if groups[u] == groups[v] else p_out
                if rng.random() < p:
                    adj[u].add(v)
                    adj[v].add(u)
    return adj, groups


def node_escape(adj: Adj, groups: list[int], u: int) -> float:
    """Xác suất một bước từ u sang nhóm đối diện (0 nếu không có cạnh ra)."""
    d = len(adj[u])
    if d == 0:
        return 0.0
    return sum(1 for v in adj[u] if groups[v] != groups[u]) / d


def escape_probability(adj: Adj, groups: list[int]) -> float:
    """Xác suất thoát một bước kỳ vọng, trung bình trên mọi nút."""
    _validate(adj, groups)
    if not adj:
        return 0.0
    return sum(node_escape(adj, groups, u) for u in range(len(adj))) / len(adj)


def source_marginal(adj: Adj, groups: list[int], u: int, already: int = 0) -> float:
    """Lợi ích biên (trên mục tiêu trung bình) của cạnh chéo thứ already+1 từ u.

    f_u(k) = (c+k)/(d+k) nên biên thứ k (0-indexed) là
    (d-c)/((d+k)(d+k+1))/n, riêng nút cô lập d=c=0 biên đầu tiên là 1/n.
    """
    n = len(adj)
    d = len(adj[u])
    c = sum(1 for v in adj[u] if groups[v] != groups[u])
    if d + already == 0:
        return 1.0 / n
    return (d - c) / ((d + already) * (d + already + 1)) / n


def candidate_edges(adj: Adj, groups: list[int], undirected: bool = False) -> list[Edge]:
    """Mọi cạnh chéo nhóm chưa tồn tại (vô hướng: chỉ cặp u < v)."""
    _validate(adj, groups)
    n = len(adj)
    out: list[Edge] = []
    for u in range(n):
        for v in range(n):
            if groups[u] == groups[v] or v in adj[u]:
                continue
            if undirected and u > v:
                continue
            out.append((u, v))
    return out


def apply_insertions(adj: Adj, edges, undirected: bool = False) -> Adj:
    """Bản sao đồ thị sau khi chèn các cạnh (không sửa bản gốc)."""
    new: Adj = [set(nbrs) for nbrs in adj]
    for u, v in edges:
        new[u].add(v)
        if undirected:
            new[v].add(u)
    return new


def greedy_escape(
    adj: Adj, groups: list[int], budget: int, undirected: bool = False
) -> InsertionResult:
    """Greedy tối đa hóa xác suất thoát một bước.

    Có hướng: tối ưu chính xác (mục tiêu tách theo nguồn, lợi ích biên giảm
    dần — xem docstring module). Vô hướng: heuristic, mỗi bước chọn cạnh có
    tổng lợi ích biên hai đầu mút lớn nhất.
    """
    _validate(adj, groups)
    if budget < 0:
        raise ValueError("budget phải >= 0")
    baseline = escape_probability(adj, groups)
    n = len(adj)
    if undirected:
        cur = [set(nbrs) for nbrs in adj]
        chosen: list[Edge] = []
        for _ in range(budget):
            best: Edge | None = None
            best_gain = -1.0
            for u, v in candidate_edges(cur, groups, undirected=True):
                gain = source_marginal(cur, groups, u) + source_marginal(cur, groups, v)
                if gain > best_gain + 1e-15:
                    best_gain = gain
                    best = (u, v)
            if best is None:
                break
            chosen.append(best)
            cur = apply_insertions(cur, [best], undirected=True)
        return InsertionResult(tuple(chosen), escape_probability(cur, groups), baseline)

    # Có hướng: phân bổ ngân sách theo lợi ích biên từng nguồn.
    inserted = [0] * n
    out_degree = [len(adj[u]) for u in range(n)]
    target_pointer = [0] * n  # con trỏ quét đích đối diện, mỗi nguồn quét một lượt
    group_size = [groups.count(0), groups.count(1)]
    opposite_count = [group_size[1 - groups[u]] for u in range(n)]
    cross_existing = [
        sum(1 for v in adj[u] if groups[v] != groups[u]) for u in range(n)
    ]
    # Lợi ích biên từng nguồn giảm dần nên heap lười cho đúng thứ tự greedy
    # trong O((n + budget) log n) thay vì quét lại mọi nguồn mỗi bước.
    def marginal(u: int) -> float:
        d, c, k = out_degree[u], cross_existing[u], inserted[u]
        return (1.0 / n) if d + k == 0 else (d - c) / ((d + k) * (d + k + 1)) / n

    heap = [
        (-marginal(u), u)
        for u in range(n)
        if opposite_count[u] > cross_existing[u]
    ]
    heapq.heapify(heap)
    chosen = []
    while heap and len(chosen) < budget:
        _, best_u = heapq.heappop(heap)
        v = target_pointer[best_u]
        while groups[v] == groups[best_u] or v in adj[best_u]:
            v += 1
        target = v
        target_pointer[best_u] = v + 1
        chosen.append((best_u, target))
        inserted[best_u] += 1
        if inserted[best_u] < opposite_count[best_u] - cross_existing[best_u]:
            heapq.heappush(heap, (-marginal(best_u), best_u))
    final = apply_insertions(adj, chosen)
    return InsertionResult(tuple(chosen), escape_probability(final, groups), baseline)


def _brute_force(adj, groups, budget, undirected, score):
    cand = candidate_edges(adj, groups, undirected=undirected)
    if budget > len(cand):
        budget = len(cand)
    combos = math.comb(len(cand), budget) if cand else 1
    if combos > _MAX_BRUTE_COMBINATIONS:
        raise ValueError(
            f"vét cạn {combos} tổ hợp vượt giới hạn {_MAX_BRUTE_COMBINATIONS}"
        )
    best_edges: tuple[Edge, ...] = ()
    best_score = None
    for combo in itertools.combinations(cand, budget):
        value = score(apply_insertions(adj, combo, undirected=undirected))
        if best_score is None or value > best_score:
            best_score = value
            best_edges = combo
    return best_edges, best_score


def brute_force_escape(
    adj: Adj, groups: list[int], budget: int, undirected: bool = False
) -> InsertionResult:
    """Oracle vét cạn cho mục tiêu một bước (chỉ đồ thị nhỏ)."""
    _validate(adj, groups)
    baseline = escape_probability(adj, groups)
    edges, value = _brute_force(
        adj, groups, budget, undirected, lambda a: escape_probability(a, groups)
    )
    return InsertionResult(edges, value, baseline)


def random_insertions(
    adj: Adj, groups: list[int], budget: int, seed: int
) -> InsertionResult:
    """Đối chứng: chèn cạnh chéo ngẫu nhiên đều (có hướng)."""
    _validate(adj, groups)
    rng = random.Random(seed)
    cand = candidate_edges(adj, groups)
    rng.shuffle(cand)
    chosen = tuple(cand[:budget])
    return InsertionResult(
        chosen,
        escape_probability(apply_insertions(adj, chosen), groups),
        escape_probability(adj, groups),
    )


def degree_insertions(
    adj: Adj, groups: list[int], budget: int, prefer: str = "high"
) -> InsertionResult:
    """Đối chứng heuristic bậc: luôn chèn từ nút bậc ra cao nhất (hoặc thấp nhất).

    Xếp hạng tĩnh theo bậc ban đầu; mỗi nút nhận tối đa một cạnh mỗi lượt
    quét qua danh sách đã xếp (round-robin) để không dồn hết vào một nút.
    """
    if prefer not in ("high", "low"):
        raise ValueError("prefer phải là 'high' hoặc 'low'")
    _validate(adj, groups)
    order = sorted(range(len(adj)), key=lambda u: len(adj[u]), reverse=(prefer == "high"))
    cur = [set(nbrs) for nbrs in adj]
    chosen: list[Edge] = []
    while len(chosen) < budget:
        progressed = False
        for u in order:
            if len(chosen) >= budget:
                break
            targets = [
                v for v in range(len(adj)) if groups[v] != groups[u] and v not in cur[u]
            ]
            if not targets:
                continue
            edge = (u, targets[0])
            chosen.append(edge)
            cur = apply_insertions(cur, [edge])
            progressed = True
        if not progressed:
            break
    return InsertionResult(
        tuple(chosen), escape_probability(cur, groups), escape_probability(adj, groups)
    )


def conductance(adj: Adj, groups: list[int]) -> float:
    """Conductance lát cắt hai nhóm trên đồ thị vô hướng nền.

    Cặp {u, v} tính là một cạnh nếu có ít nhất một chiều; conductance =
    cạnh chéo / min(volume hai phía) với volume là tổng bậc vô hướng, nên
    luôn trong [0, 1] kể cả khi đồ thị gốc có hướng.
    """
    _validate(adj, groups)
    n = len(adj)
    undirected: Adj = [set() for _ in range(n)]
    for u, nbrs in enumerate(adj):
        for v in nbrs:
            undirected[u].add(v)
            undirected[v].add(u)
    cut = sum(
        1
        for u in range(n)
        for v in undirected[u]
        if v > u and groups[v] != groups[u]
    )
    volume = [0, 0]
    for u in range(n):
        volume[groups[u]] += len(undirected[u])
    denom = min(volume)
    return cut / denom if denom else 0.0


# ---------------------------------------------------------------- hitting time


def _solve_linear(matrix: list[list[float]], rhs: list[float]) -> list[float]:
    """Khử Gauss với chọn pivot từng phần; hệ suy biến -> ValueError."""
    n = len(rhs)
    aug = [row[:] + [rhs[i]] for i, row in enumerate(matrix)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(aug[r][col]))
        if abs(aug[pivot][col]) < 1e-12:
            raise ValueError("hệ tuyến tính suy biến")
        aug[col], aug[pivot] = aug[pivot], aug[col]
        piv = aug[col][col]
        for r in range(n):
            if r != col and aug[r][col] != 0.0:
                factor = aug[r][col] / piv
                for c in range(col, n + 1):
                    aug[r][c] -= factor * aug[col][c]
    return [aug[i][n] / aug[i][i] for i in range(n)]


def hitting_times(adj: Adj, groups: list[int], target_group: int = 1) -> list[float]:
    """Thời gian chạm kỳ vọng tới nhóm đích từ mọi nút (inf nếu không tới được).

    Nút thuộc nhóm đích có thời gian 0. Nút không có đường tới đích (kể cả
    nút cô lập ngoài nhóm đích) là inf. Phần còn lại giải hệ tuyến tính
    h_u = 1 + trung bình h_v trên cạnh ra.
    """
    _validate(adj, groups)
    n = len(adj)
    # Nút tới được đích: BFS ngược từ nhóm đích.
    reverse: Adj = [set() for _ in range(n)]
    for u, nbrs in enumerate(adj):
        for v in nbrs:
            reverse[v].add(u)
    reachable = [groups[u] == target_group for u in range(n)]
    stack = [u for u in range(n) if reachable[u]]
    while stack:
        x = stack.pop()
        for u in reverse[x]:
            if not reachable[u]:
                reachable[u] = True
                stack.append(u)
    result = [0.0 if groups[u] == target_group else math.inf for u in range(n)]
    unknowns = [u for u in range(n) if reachable[u] and groups[u] != target_group]
    # Nút có cạnh dẫn tới vùng không tới được đích: xác suất chạm < 1 nên
    # hitting time kỳ vọng là inf; tính chất này lan ngược lên thượng nguồn.
    dead = {u for u in unknowns if any(not reachable[v] for v in adj[u])}
    changed = True
    while changed:
        changed = False
        for u in unknowns:
            if u not in dead and any(v in dead for v in adj[u]):
                dead.add(u)
                changed = True
    finite = [u for u in unknowns if u not in dead]
    if finite:
        fidx = {u: i for i, u in enumerate(finite)}
        fm = [[0.0] * len(finite) for _ in finite]
        frhs = [1.0] * len(finite)
        for u in finite:
            i = fidx[u]
            fm[i][i] = 1.0
            d = len(adj[u])
            for v in adj[u]:
                if v in fidx:
                    fm[i][fidx[v]] -= 1.0 / d
        solved = _solve_linear(fm, frhs)
        for u in finite:
            result[u] = solved[fidx[u]]
    return result


def hitting_score(adj: Adj, groups: list[int], source_group: int = 0) -> tuple[int, float]:
    """Điểm hitting để so sánh (nhỏ hơn tốt hơn): (số nút inf, trung bình hữu hạn)."""
    times = hitting_times(adj, groups, target_group=1 - source_group)
    source = [times[u] for u in range(len(adj)) if groups[u] == source_group]
    unreachable = sum(1 for t in source if math.isinf(t))
    finite = [t for t in source if not math.isinf(t)]
    mean_finite = sum(finite) / len(finite) if finite else math.inf
    return unreachable, mean_finite


def greedy_hitting(adj: Adj, groups: list[int], budget: int) -> tuple[Edge, ...]:
    """Greedy theo hitting time thật: mỗi bước thử mọi cạnh ứng viên.

    Đắt (mỗi ứng viên một lần giải hệ tuyến tính) — chỉ cho đồ thị nhỏ, đúng
    tinh thần "mục tiêu gốc khó" của bài toán.
    """
    _validate(adj, groups)
    cur = [set(nbrs) for nbrs in adj]
    chosen: list[Edge] = []
    for _ in range(budget):
        best: Edge | None = None
        best_score: tuple[int, float] | None = None
        for edge in candidate_edges(cur, groups):
            score = hitting_score(apply_insertions(cur, [edge]), groups)
            if best_score is None or score < best_score:
                best_score = score
                best = edge
        if best is None:
            break
        chosen.append(best)
        cur = apply_insertions(cur, [best])
    return tuple(chosen)


def brute_force_hitting(adj: Adj, groups: list[int], budget: int) -> tuple[Edge, ...]:
    """Oracle vét cạn hitting time (đồ thị nhỏ)."""
    _validate(adj, groups)
    cand = candidate_edges(adj, groups)
    if budget > len(cand):
        budget = len(cand)
    combos = math.comb(len(cand), budget) if cand else 1
    if combos > _MAX_BRUTE_COMBINATIONS:
        raise ValueError(
            f"vét cạn {combos} tổ hợp vượt giới hạn {_MAX_BRUTE_COMBINATIONS}"
        )
    best: tuple[Edge, ...] = ()
    best_score: tuple[int, float] | None = None
    for combo in itertools.combinations(cand, budget):
        score = hitting_score(apply_insertions(adj, combo), groups)
        if best_score is None or score < best_score:
            best_score = score
            best = combo
    return best


# ------------------------------------------------------------------ PPR escape


def ppr_escape_mass(
    adj: Adj, groups: list[int], alpha: float = 0.15, source_group: int = 0
) -> float:
    """Khối lượng personalized PageRank ở nhóm đối diện.

    Restart với xác suất alpha về phân phối đều trên nhóm nguồn; nút không có
    cạnh ra cũng teleport về phân phối restart (quy ước chuẩn). alpha=1 cho
    khối lượng đối diện 0; alpha nhỏ cho walk lang thang dài, hiệu ứng cạnh
    chèn lan truyền nhiều bước.
    """
    _validate(adj, groups)
    if not 0.0 < alpha <= 1.0:
        raise ValueError("alpha phải trong (0, 1]")
    n = len(adj)
    source = [u for u in range(n) if groups[u] == source_group]
    if not source:
        raise ValueError("nhóm nguồn rỗng")
    s = [1.0 / len(source) if groups[u] == source_group else 0.0 for u in range(n)]
    if alpha == 1.0:
        return 0.0
    # pi = alpha*s + (1-alpha) * pi P  ->  (I - (1-alpha) P^T) pi = alpha s
    matrix = [[0.0] * n for _ in range(n)]
    for i in range(n):
        matrix[i][i] = 1.0
    for u in range(n):
        if adj[u]:
            for v in adj[u]:
                matrix[v][u] -= (1.0 - alpha) / len(adj[u])
        else:
            for v in range(n):
                matrix[v][u] -= (1.0 - alpha) * s[v]
    pi = _solve_linear(matrix, [alpha * x for x in s])
    return sum(pi[u] for u in range(n) if groups[u] != source_group)


def greedy_ppr(
    adj: Adj, groups: list[int], budget: int, alpha: float = 0.15
) -> InsertionResult:
    """Greedy theo khối lượng PPR đối diện (heuristic, thử mọi ứng viên)."""
    _validate(adj, groups)
    baseline = ppr_escape_mass(adj, groups, alpha)
    cur = [set(nbrs) for nbrs in adj]
    chosen: list[Edge] = []
    for _ in range(budget):
        best: Edge | None = None
        best_value = -1.0
        for edge in candidate_edges(cur, groups):
            value = ppr_escape_mass(apply_insertions(cur, [edge]), groups, alpha)
            if value > best_value + 1e-15:
                best_value = value
                best = edge
        if best is None:
            break
        chosen.append(best)
        cur = apply_insertions(cur, [best])
    return InsertionResult(
        tuple(chosen), ppr_escape_mass(cur, groups, alpha), baseline
    )


def brute_force_ppr(
    adj: Adj, groups: list[int], budget: int, alpha: float = 0.15
) -> InsertionResult:
    """Oracle vét cạn khối lượng PPR (đồ thị nhỏ)."""
    _validate(adj, groups)
    baseline = ppr_escape_mass(adj, groups, alpha)
    edges, value = _brute_force(
        adj, groups, budget, False, lambda a: ppr_escape_mass(a, groups, alpha)
    )
    return InsertionResult(edges, value, baseline)
