"""Steiner tree và rào ln 4: heuristic cổ điển kẹt ở đâu (mô phỏng arXiv:2612.21415).

Paper "From Steiner Forest to Steiner Tree: Breaking the ln 4 Barrier"
(Hajiaghayi & Hajiaghayi, nộp 2026-12-14): thuật toán xác định đa thức
đạt tỉ lệ xấp xỉ ``ln 4 - eps0`` cho Steiner tree vô hướng, phá mốc
ln 4 của Byrka–Grandoni–Rothvoß–Sanità (STOC 2010). Kỹ thuật: witness
tree thích ứng, chiết khấu tiềm năng harmonic, local search thành phần
bị chặn (bounded-component local search).

Abstract không nêu construction hay hằng số eps0, nên bản mô phỏng này
không tái hiện thuật toán của paper. Thay vào đó nó đo cơ chế mà paper
phải vượt qua, bằng oracle chính xác trên instance nhỏ:

- Oracle Dreyfus–Wagner (DP trên tập con terminal, có khôi phục cạnh)
  đối chiếu brute-force liệt kê tập con cạnh.
- Bốn heuristic cổ điển: MST trên metric closure của terminal (tỉ lệ
  bảo đảm 2 - 2/k, chặt ở họ sao), shortest-path heuristic
  Takahashi–Matsuyama (SPH), primal-dual moat-growing
  Goemans–Williamson (GW đối xứng + có gốc, kèm cận dưới dual khả thi), và 1-Steiner
  (chèn lặp nút Steiner tốt nhất vào metric closure).
- Bounded-component local search đúng tinh thần paper: liệt kê mọi tập
  con terminal cỡ <= K, tính thành phần tối ưu của tập con bằng oracle,
  hợp vào cây hiện tại rồi tỉa MST + lá; đếm số candidate phải xét để
  thấy giá của việc tăng K.
- Họ instance: sao chặt cho MST, đường/vòng/lưới, cây nhị phân terminal
  ở lá, hai tâm (cần hai nút Steiner cùng lúc), đồ thị ngẫu nhiên,
  điểm hình học, cây trồng + cạnh tắt, và săn bẫy đối kháng bằng
  hill-climbing trên trọng số cạnh (oracle giữ nguyên tập terminal).

Câu hỏi đo: tỉ lệ thực tế của từng heuristic so với mốc ln 4 ~ 1,386
trên instance ngẫu nhiên và instance đối kháng, thành phần cỡ K mua
được bao nhiêu và tốn bao nhiêu candidate, và cận dưới dual chứng nhận
được tới đâu so với tỉ lệ thật.
"""

from __future__ import annotations

import heapq
import itertools
import math
import random
from dataclasses import dataclass, field

__all__ = [
    "LN4",
    "Instance",
    "Result",
    "binary_tree_terminals",
    "brute_force_cost",
    "component_local_search",
    "cycle_terminals",
    "dual_lower_bound",
    "euclidean_instance",
    "grid_instance",
    "gw_primal_dual",
    "hill_climb_trap",
    "mst_heuristic",
    "mst_lower_bound",
    "one_steiner",
    "oracle",
    "path_terminals",
    "planted_tree",
    "prune_tree",
    "random_graph",
    "ratio",
    "shortest_paths",
    "sph",
    "star_tight",
    "tree_cost",
    "two_center",
    "valid_steiner_tree",
]

LN4 = math.log(4.0)
_EPS = 1e-9


@dataclass(frozen=True)
class Instance:
    """Đồ thị vô hướng trọng số dương + tập terminal."""

    n: int
    edges: tuple[tuple[int, int, float], ...]
    terminals: tuple[int, ...]

    def adjacency(self) -> list[list[tuple[int, float, int]]]:
        adj: list[list[tuple[int, float, int]]] = [[] for _ in range(self.n)]
        for idx, (u, v, w) in enumerate(self.edges):
            adj[u].append((v, w, idx))
            adj[v].append((u, w, idx))
        return adj


@dataclass
class Result:
    cost: float
    edges: tuple[int, ...] = ()
    evaluations: int = 0
    extra: dict = field(default_factory=dict)


def make_instance(n, edges, terminals) -> Instance:
    clean = []
    seen = {}
    for u, v, w in edges:
        if u == v:
            continue
        if w <= 0:
            raise ValueError("trọng số phải dương")
        key = (min(u, v), max(u, v))
        if key in seen:
            i = seen[key]
            if w < clean[i][2]:
                clean[i] = (key[0], key[1], float(w))
        else:
            seen[key] = len(clean)
            clean.append((key[0], key[1], float(w)))
    terms = tuple(sorted(set(terminals)))
    if len(terms) < 2:
        raise ValueError("cần ít nhất 2 terminal")
    return Instance(n, tuple(clean), terms)


def tree_cost(inst: Instance, edge_idx) -> float:
    return sum(inst.edges[i][2] for i in set(edge_idx))


def valid_steiner_tree(inst: Instance, edge_idx) -> bool:
    """Cạnh tạo cây (không chu trình, lá đều terminal) nối mọi terminal."""
    idx = list(dict.fromkeys(edge_idx))
    parent = list(range(inst.n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    degree = [0] * inst.n
    for i in idx:
        u, v, _ = inst.edges[i]
        ru, rv = find(u), find(v)
        if ru == rv:
            return False
        parent[ru] = rv
        degree[u] += 1
        degree[v] += 1
    root = find(inst.terminals[0])
    if any(find(t) != root for t in inst.terminals):
        return False
    term = set(inst.terminals)
    return all(degree[v] != 1 or v in term for v in range(inst.n))


def prune_tree(inst: Instance, edge_idx) -> tuple[int, ...]:
    """MST trên tập cạnh cho trước rồi tỉa lá không phải terminal."""
    idx = sorted(set(edge_idx), key=lambda i: inst.edges[i][2])
    parent = list(range(inst.n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    kept = []
    for i in idx:
        u, v, _ = inst.edges[i]
        ru, rv = find(u), find(v)
        if ru != rv:
            parent[ru] = rv
            kept.append(i)
    term = set(inst.terminals)
    changed = True
    while changed:
        changed = False
        degree = [0] * inst.n
        for i in kept:
            u, v, _ = inst.edges[i]
            degree[u] += 1
            degree[v] += 1
        new = []
        for i in kept:
            u, v, _ = inst.edges[i]
            if (degree[u] == 1 and u not in term) or (
                degree[v] == 1 and v not in term
            ):
                changed = True
                continue
            new.append(i)
        kept = new
    return tuple(sorted(kept))


def shortest_paths(inst: Instance, sources):
    """Dijkstra đa nguồn: dist, prev_node, prev_edge (nguồn gần nhất)."""
    adj = inst.adjacency()
    dist = [math.inf] * inst.n
    prev_node = [-1] * inst.n
    prev_edge = [-1] * inst.n
    heap = []
    for s in sources:
        if dist[s] > 0:
            dist[s] = 0.0
            heapq.heappush(heap, (0.0, s))
    while heap:
        d, u = heapq.heappop(heap)
        if d > dist[u] + _EPS:
            continue
        for v, w, ei in adj[u]:
            nd = d + w
            if nd < dist[v] - _EPS:
                dist[v] = nd
                prev_node[v] = u
                prev_edge[v] = ei
                heapq.heappush(heap, (nd, v))
    return dist, prev_node, prev_edge


def _path_edges(prev_node, prev_edge, target):
    out = []
    cur = target
    while prev_edge[cur] != -1:
        out.append(prev_edge[cur])
        cur = prev_node[cur]
    return out


def _all_pairs(inst: Instance):
    """Khoảng cách + cạnh đường ngắn nhất giữa mọi cặp đỉnh."""
    dists = []
    paths = []
    for s in range(inst.n):
        dist, pn, pe = shortest_paths(inst, [s])
        dists.append(dist)
        paths.append([tuple(_path_edges(pn, pe, t)) for t in range(inst.n)])
    return dists, paths


def _metric_mst(nodes, dists):
    """MST Prim trên metric closure của `nodes`; trả (cost, cặp cạnh)."""
    nodes = list(nodes)
    if len(nodes) < 2:
        return 0.0, []
    in_tree = {nodes[0]}
    best = {v: (dists[nodes[0]][v], nodes[0]) for v in nodes[1:]}
    total = 0.0
    pairs = []
    while len(in_tree) < len(nodes):
        v = min(best, key=lambda x: best[x][0])
        d, u = best.pop(v)
        total += d
        pairs.append((u, v))
        in_tree.add(v)
        for x in list(best):
            if dists[v][x] < best[x][0]:
                best[x] = (dists[v][x], v)
    return total, pairs


def _expand(inst, pairs, paths):
    edges = []
    for u, v in pairs:
        edges.extend(paths[u][v])
    return prune_tree(inst, edges)


# ---------------------------------------------------------------- oracle


def oracle(inst: Instance, terminals=None) -> Result:
    """Dreyfus–Wagner chính xác: DP[mask][v] + khôi phục cạnh.

    `terminals` cho phép tính thành phần tối ưu của một tập con
    terminal (dùng trong bounded-component local search).
    """
    terms = list(inst.terminals if terminals is None else terminals)
    k = len(terms)
    adj = inst.adjacency()
    size = 1 << k
    dp = [[math.inf] * inst.n for _ in range(size)]
    # action[mask][v]: ('base',) | ('split', sub) | ('move', u, edge_idx)
    action: list[list[tuple | None]] = [[None] * inst.n for _ in range(size)]
    masks_by_pop = sorted(range(1, size), key=lambda m: bin(m).count("1"))
    for mask in masks_by_pop:
        if mask & (mask - 1) == 0:
            t = terms[mask.bit_length() - 1]
            dp[mask][t] = 0.0
            action[mask][t] = ("base",)
        else:
            low = mask & (-mask)
            sub = (mask - 1) & mask
            while sub:
                if sub & low and sub != mask:
                    other = mask ^ sub
                    for v in range(inst.n):
                        cand = dp[sub][v] + dp[other][v]
                        if cand < dp[mask][v] - _EPS:
                            dp[mask][v] = cand
                            action[mask][v] = ("split", sub)
                sub = (sub - 1) & mask
        # Lan truyền Dijkstra: cây tối ưu cho mask có thể kết thúc ở
        # đỉnh v bất kỳ qua một cạnh cuối.
        heap = [(dp[mask][v], v) for v in range(inst.n) if dp[mask][v] < math.inf]
        heapq.heapify(heap)
        while heap:
            d, u = heapq.heappop(heap)
            if d > dp[mask][u] + _EPS:
                continue
            for v, w, ei in adj[u]:
                nd = d + w
                if nd < dp[mask][v] - _EPS:
                    dp[mask][v] = nd
                    action[mask][v] = ("move", u, ei)
                    heapq.heappush(heap, (nd, v))
    full = size - 1
    root = terms[0]
    cost = dp[full][root]
    if cost == math.inf:
        raise ValueError("terminal không liên thông")

    edges: set[int] = set()

    def build(mask, v):
        act = action[mask][v]
        if act is None or act[0] == "base":
            return
        if act[0] == "move":
            edges.add(act[2])
            build(mask, act[1])
        else:
            build(act[1], v)
            build(mask ^ act[1], v)

    build(full, root)
    pruned = prune_tree(inst, edges)
    return Result(tree_cost(inst, pruned), pruned, extra={"dp_cost": cost})


def brute_force_cost(inst: Instance) -> float:
    """Branch-and-bound trên tập con cạnh (m nhỏ) — oracle độc lập DW."""
    order = sorted(range(len(inst.edges)), key=lambda i: inst.edges[i][2])
    edges = [inst.edges[i] for i in order]
    # Cận trên khả thi từ MST heuristic giúp cắt nhánh; B&B vẫn chứng
    # minh không tập cạnh nào rẻ hơn.
    best = [mst_heuristic(inst).cost]
    parent = list(range(inst.n))
    rank = [0] * inst.n

    def find(x):
        while parent[x] != x:
            x = parent[x]
        return x

    def connected():
        return len({find(t) for t in inst.terminals}) == 1

    def completion_lower_bound(pos):
        """Mỗi thành phần terminal cần một cạnh hoàn thiện incident;
        mỗi cạnh hoàn thiện phục vụ tối đa hai thành phần, nên
        (tổng cạnh incident rẻ nhất của từng thành phần)/2 là cận dưới.
        """
        roots = {find(t) for t in inst.terminals}
        cheapest = {r: math.inf for r in roots}
        for u, v, w in edges[pos:]:
            ru, rv = find(u), find(v)
            if ru in cheapest and ru != rv:
                cheapest[ru] = min(cheapest[ru], w)
            if rv in cheapest and ru != rv:
                cheapest[rv] = min(cheapest[rv], w)
        if any(c == math.inf for c in cheapest.values()):
            return math.inf
        return sum(cheapest.values()) / 2.0

    def dfs(pos, cost):
        if cost >= best[0]:
            return
        if connected():
            best[0] = cost
            return
        if pos == len(edges):
            return
        if cost + completion_lower_bound(pos) >= best[0]:
            return
        u, v, w = edges[pos]
        ru, rv = find(u), find(v)
        if ru != rv:
            # Hợp nhất có rollback (union by rank, không nén đường).
            if rank[ru] < rank[rv]:
                ru, rv = rv, ru
            parent[rv] = ru
            bumped = rank[ru] == rank[rv]
            if bumped:
                rank[ru] += 1
            dfs(pos + 1, cost + w)
            parent[rv] = rv
            if bumped:
                rank[ru] -= 1
        dfs(pos + 1, cost)

    dfs(0, 0.0)
    return best[0]


# ---------------------------------------------------------------- heuristic


def mst_heuristic(inst: Instance) -> Result:
    dists, paths = _all_pairs(inst)
    metric_cost, pairs = _metric_mst(inst.terminals, dists)
    edges = _expand(inst, pairs, paths)
    return Result(
        tree_cost(inst, edges),
        edges,
        extra={"metric_cost": metric_cost},
    )


def mst_lower_bound(inst: Instance) -> float:
    """OPT >= MST_metric / (2 - 2/k) (đẳng thức ở họ sao)."""
    dists, _ = _all_pairs(inst)
    metric_cost, _ = _metric_mst(inst.terminals, dists)
    k = len(inst.terminals)
    return metric_cost / (2.0 - 2.0 / k)


def sph(inst: Instance, start=None) -> Result:
    """Shortest-path heuristic: lặp thêm terminal gần cây nhất."""
    terms = list(inst.terminals)
    start = terms[0] if start is None else start
    in_tree = {start}
    covered = {start}
    edges: list[int] = []
    evaluations = 0
    while len(covered) < len(terms):
        dist, pn, pe = shortest_paths(inst, sorted(in_tree))
        evaluations += 1
        target = min(
            (t for t in terms if t not in covered), key=lambda t: dist[t]
        )
        path = _path_edges(pn, pe, target)
        edges.extend(path)
        cur = target
        while pe[cur] != -1:
            in_tree.add(cur)
            cur = pn[cur]
        in_tree.add(cur)
        covered.add(target)
        # Terminal nằm giữa đường đi cũng được phủ miễn phí.
        covered |= in_tree & set(terms)
    pruned = prune_tree(inst, edges)
    return Result(tree_cost(inst, pruned), pruned, evaluations)


def one_steiner(inst: Instance) -> Result:
    """Chèn lặp nút Steiner làm giảm MST metric closure nhiều nhất."""
    dists, paths = _all_pairs(inst)
    chosen = list(inst.terminals)
    term_set = set(inst.terminals)
    current, _ = _metric_mst(chosen, dists)
    evaluations = 0
    added = []
    while True:
        best_gain = _EPS
        best_node = None
        best_cost = current
        for s in range(inst.n):
            if s in term_set or s in added:
                continue
            evaluations += 1
            cand, _ = _metric_mst(chosen + [s], dists)
            if current - cand > best_gain:
                best_gain = current - cand
                best_node = s
                best_cost = cand
        if best_node is None:
            break
        added.append(best_node)
        chosen.append(best_node)
        current = best_cost
    _, pairs = _metric_mst(chosen, dists)
    edges = _expand(inst, pairs, paths)
    return Result(
        tree_cost(inst, edges), edges, evaluations, {"added": tuple(added)}
    )


def gw_primal_dual(inst: Instance, root=None) -> Result:
    """Moat-growing Goemans–Williamson + reverse-delete pruning.

    Bản cổ điển có gốc: thành phần active khi chứa terminal nhưng
    không chứa root. ``root=None`` là bản đối xứng (active khi chứa
    một phần terminal) — bản này trùng MST heuristic ở vị trí tổng
    quát và chỉ thắng khi nhiều cạnh chặt đồng thời (họ sao hòa đúng).
    Trả cây primal và cận dưới dual (tổng y_C của các moat), khả thi
    cho LP Steiner tree nên <= OPT ở cả hai bản.
    """
    n = inst.n
    term_set = set(inst.terminals)
    comp_of = list(range(n))
    members = {i: {i} for i in range(n)}
    # slack cạnh: phần trọng số chưa được dual của hai phía trả.
    slack = [w for _, _, w in inst.edges]
    chosen: list[int] = []
    dual_total = 0.0
    evaluations = 0

    def active(cid):
        terms_in = len(members[cid] & term_set)
        if root is None:
            return 0 < terms_in < len(term_set)
        return terms_in > 0 and root not in members[cid]

    while True:
        # Thời gian tới khi cạnh xuyên thành phần đầu tiên chặt.
        best_t = math.inf
        best_edge = None
        for ei, (u, v, _) in enumerate(inst.edges):
            cu, cv = comp_of[u], comp_of[v]
            if cu == cv:
                continue
            rate = (1 if active(cu) else 0) + (1 if active(cv) else 0)
            if rate == 0:
                continue
            evaluations += 1
            t = slack[ei] / rate
            if t < best_t - _EPS:
                best_t = t
                best_edge = ei
        if best_edge is None:
            break
        # Mọi moat active lớn thêm best_t; cạnh xuyên bị trừ theo rate.
        for ei, (u, v, _) in enumerate(inst.edges):
            cu, cv = comp_of[u], comp_of[v]
            if cu == cv:
                continue
            rate = (1 if active(cu) else 0) + (1 if active(cv) else 0)
            slack[ei] -= rate * best_t
        dual_total += best_t * sum(1 for cid in members if active(cid))
        u, v, _ = inst.edges[best_edge]
        cu, cv = comp_of[u], comp_of[v]
        chosen.append(best_edge)
        # Hợp nhất cv vào cu.
        for x in members.pop(cv):
            comp_of[x] = cu
            members[cu].add(x)
        if len(members) == 1:
            break
        # Dừng khi một thành phần chứa mọi terminal và phần còn lại
        # không active: không còn cạnh nào được xét ở vòng sau.
        if not any(active(cid) for cid in members):
            break
    # Reverse delete: bỏ cạnh đắt nhất còn giữ terminal liên thông.
    kept = list(chosen)
    for ei in sorted(chosen, key=lambda i: -inst.edges[i][2]):
        trial = [x for x in kept if x != ei]
        parent = list(range(n))

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        for i in trial:
            a, b, _ = inst.edges[i]
            parent[find(a)] = find(b)
        if len({find(t) for t in inst.terminals}) == 1:
            kept = trial
    pruned = prune_tree(inst, kept)
    return Result(
        tree_cost(inst, pruned),
        pruned,
        evaluations,
        {"dual_lower_bound": dual_total},
    )


def dual_lower_bound(inst: Instance) -> float:
    return gw_primal_dual(inst).extra["dual_lower_bound"]


def component_local_search(
    inst: Instance, start_edges, max_component=3, max_rounds=20
) -> Result:
    """Bounded-component local search (tinh thần paper).

    Mỗi vòng: liệt kê mọi tập con terminal cỡ 2..K, tính thành phần
    tối ưu của tập con bằng oracle DW, hợp vào cây hiện tại, tỉa
    MST+lá; nhận cải thiện tốt nhất. Đếm candidate đã xét.
    """
    current = prune_tree(inst, start_edges)
    current_cost = tree_cost(inst, current)
    evaluations = 0
    rounds = 0
    cache: dict[tuple[int, ...], tuple[int, ...]] = {}
    for _ in range(max_rounds):
        rounds += 1
        best = None
        best_cost = current_cost
        for size in range(2, max_component + 1):
            for subset in itertools.combinations(inst.terminals, size):
                evaluations += 1
                if subset not in cache:
                    cache[subset] = oracle(inst, subset).edges
                cand = prune_tree(inst, list(current) + list(cache[subset]))
                c = tree_cost(inst, cand)
                if c < best_cost - _EPS:
                    best_cost = c
                    best = cand
        if best is None:
            break
        current, current_cost = best, best_cost
    return Result(
        current_cost,
        current,
        evaluations,
        {"rounds": rounds, "components_cached": len(cache)},
    )


def ratio(cost: float, opt: float) -> float:
    return cost / opt


# ---------------------------------------------------------------- họ instance


def star_tight(k: int) -> Instance:
    """k terminal lá nối tâm Steiner trọng số 1; cạnh terminal-terminal
    trọng số 2-1/k (rẻ hơn đường qua tâm đúng một chút nên MST metric
    chọn cạnh trực tiếp kể cả sau expand+prune). OPT = k qua tâm,
    MST = (2-1/k)(k-1): tỉ lệ tiến tới 2 khi k lớn."""
    center = k
    edges = [(i, center, 1.0) for i in range(k)]
    edges += [(i, j, 2.0 - 1.0 / k) for i in range(k) for j in range(i + 1, k)]
    return make_instance(k + 1, edges, range(k))


def path_terminals(n: int, terminals) -> Instance:
    return make_instance(
        n, [(i, i + 1, 1.0) for i in range(n - 1)], terminals
    )


def cycle_terminals(n: int, terminals) -> Instance:
    return make_instance(
        n, [(i, (i + 1) % n, 1.0) for i in range(n)], terminals
    )


def binary_tree_terminals(depth: int) -> Instance:
    n = 2 ** (depth + 1) - 1
    edges = []
    for i in range(n):
        for c in (2 * i + 1, 2 * i + 2):
            if c < n:
                edges.append((i, c, 1.0))
    leaves = range(2**depth - 1, n)
    return make_instance(n, edges, leaves)


def grid_instance(rows, cols, terminals, rng=None, jitter=0.0) -> Instance:
    edges = []
    for r in range(rows):
        for c in range(cols):
            v = r * cols + c
            if c + 1 < cols:
                w = 1.0 + (rng.uniform(0, jitter) if rng and jitter else 0.0)
                edges.append((v, v + 1, w))
            if r + 1 < rows:
                w = 1.0 + (rng.uniform(0, jitter) if rng and jitter else 0.0)
                edges.append((v, v + cols, w))
    return make_instance(rows * cols, edges, terminals)


def two_center(k: int, direct=1.9, hub=1.0, bridge=1.0) -> Instance:
    """Hai nhóm k terminal, mỗi nhóm một tâm Steiner, hai tâm nối nhau.

    Cạnh trực tiếp terminal-terminal trọng số `direct`: MST metric trả
    ~direct mỗi terminal, cây tối ưu dùng hai tâm + cầu. Chèn một tâm
    đơn độc (1-Steiner) chỉ cứu một phía.
    """
    a, b = 2 * k, 2 * k + 1
    edges = [(i, a, hub) for i in range(k)]
    edges += [(k + i, b, hub) for i in range(k)]
    edges.append((a, b, bridge))
    edges += [
        (i, j, direct) for i in range(2 * k) for j in range(i + 1, 2 * k)
    ]
    return make_instance(2 * k + 2, edges, range(2 * k))


def random_graph(n, p, k, rng, weight="uniform") -> Instance:
    edges = []
    # Cây khung ngẫu nhiên trước để bảo đảm liên thông.
    for v in range(1, n):
        u = rng.randrange(v)
        edges.append((u, v, _weight(rng, weight)))
    have = {(min(u, v), max(u, v)) for u, v, _ in edges}
    for u in range(n):
        for v in range(u + 1, n):
            if (u, v) not in have and rng.random() < p:
                edges.append((u, v, _weight(rng, weight)))
    terminals = rng.sample(range(n), k)
    return make_instance(n, edges, terminals)


def _weight(rng, kind):
    if kind == "uniform":
        return rng.uniform(0.05, 1.0)
    if kind == "loguniform":
        return math.exp(rng.uniform(math.log(0.01), math.log(2.0)))
    if kind == "bimodal":
        return rng.uniform(0.01, 0.1) if rng.random() < 0.5 else rng.uniform(0.9, 1.0)
    raise ValueError(kind)


def euclidean_instance(n, k, rng) -> Instance:
    pts = [(rng.random(), rng.random()) for _ in range(n)]
    edges = []
    for i in range(n):
        for j in range(i + 1, n):
            d = math.dist(pts[i], pts[j])
            edges.append((i, j, d))
    terminals = rng.sample(range(n), k)
    return make_instance(n, edges, terminals)


def planted_tree(n, k, rng, shortcuts=0, shortcut_factor=1.0) -> Instance:
    """Cây ngẫu nhiên trồng sẵn + cạnh tắt không rẻ hơn khoảng cách cây
    nhân `shortcut_factor` (>=1 giữ nguyên metric, OPT không đổi)."""
    edges = []
    for v in range(1, n):
        u = rng.randrange(v)
        edges.append((u, v, rng.uniform(0.2, 1.0)))
    inst0 = make_instance(n, edges, range(min(k, n)))
    dists, _ = _all_pairs(inst0)
    have = {(min(u, v), max(u, v)) for u, v, _ in edges}
    added = 0
    tries = 0
    while added < shortcuts and tries < shortcuts * 20 + 10:
        tries += 1
        u, v = rng.sample(range(n), 2)
        key = (min(u, v), max(u, v))
        if key in have:
            continue
        have.add(key)
        edges.append((u, v, dists[u][v] * shortcut_factor * rng.uniform(1.0, 1.3)))
        added += 1
    terminals = rng.sample(range(n), k)
    return make_instance(n, edges, terminals)


def hill_climb_trap(inst: Instance, heuristic, rng, steps=300) -> Result:
    """Săn instance đối kháng: nhiễu trọng số cạnh (nhân exp(N(0,0.35)))
    giữ nguyên cấu trúc/tập terminal, nhận nếu tỉ lệ heuristic/OPT tăng.
    Trả Result với cost = tỉ lệ tốt nhất tìm được, extra chứa instance.
    """
    def score(candidate: Instance):
        opt = oracle(candidate).cost
        return heuristic(candidate).cost / opt

    current = inst
    best = score(current)
    evaluations = 1
    for _ in range(steps):
        edges = list(current.edges)
        i = rng.randrange(len(edges))
        u, v, w = edges[i]
        edges[i] = (u, v, w * math.exp(rng.gauss(0, 0.35)))
        cand = make_instance(current.n, edges, current.terminals)
        s = score(cand)
        evaluations += 1
        if s > best + _EPS:
            best = s
            current = cand
    return Result(best, (), evaluations, {"instance": current})
