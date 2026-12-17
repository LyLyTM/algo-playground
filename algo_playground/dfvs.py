"""Directed Feedback Vertex Set: rào giai thừa và giá của đệ quy tách nhánh
(mô phỏng arXiv:2612.23251).

Paper "When Recursion is Better than Permutation: Breaking the Factorial
Barrier for Directed Feedback Vertex Set" (Lokshtanov, Ramanujan &
Saurabh, nộp 2026-12-14): DFVS hỏi tập đỉnh nhỏ nhất xóa đi để digraph
thành DAG. Từ 2008 bài toán FPT với thuật toán ``4^k k! n^O(1)``, trong
đó giai thừa đến từ việc đoán thứ tự topo của tối đa ``k+1`` đỉnh đặc
biệt (terminal) sau khi xóa; hệ số ``k!`` sống sót gần hai thập kỷ.
Paper phá rào: ``2^{O(k(1+log* k))} (n+m)`` thời gian, bộ nhớ đa thức,
chỉ bằng kỹ thuật separator sơ cấp.

Abstract không nêu thuật toán separator, nên bản mô phỏng này không tái
hiện nó. Thay vào đó nó đo cơ chế quanh rào giai thừa bằng oracle chính
xác và đếm nút đệ quy:

- Oracle brute-force liệt kê tập con và DP tập con ``2^n`` (tập con
  acyclic lớn nhất) đối chiếu nhau.
- Bounded search tree (BST) cổ điển: tìm một chu trình có hướng, rẽ
  nhánh xóa từng đỉnh trên chu trình. Hệ số nhánh đúng bằng độ dài chu
  trình được chọn, nên "chu trình DFS đầu tiên" và "chu trình ngắn nhất
  (girth)" cho cây đệ quy khác nhau hàng bậc độ lớn; thêm cận dưới
  đóng gói chu trình rời nhau và tách SCC để tỉa.
- Họ instance dạng đóng: vòng rời nhau (nút ``(L^c-1)/(L-1)`` khi ngân
  sách thiếu một), lưới hai chiều = vertex cover (``2^k-1``), tournament
  ngẫu nhiên girth 3 (``(3^k-1)/2``), DAG trồng ``k`` hub phản hồi.
- Heuristic: greedy bậc in*out, thứ tự Eades + vertex cover của cung
  ngược, và săn bẫy hill-climbing cho greedy.
- Bảng số mũ: ``log2(4^k k!)`` so ``k(1+log* k)`` — hằng số ẩn trong
  ``O`` quyết định điểm giao nhau ở ``k`` thực tế.

Câu hỏi đo: đệ quy tách nhánh ngây thơ đã ở đâu so với rào giai thừa,
lựa chọn chu trình và cận dưới mua được bao nhiêu, và khi nào DP ``2^n``
thắng cả hai.
"""

from __future__ import annotations

import itertools
import math
import random
from collections import Counter, deque

__all__ = [
    "bidir_grid",
    "brute_force_dfvs",
    "bst_dfvs",
    "core_vertices",
    "cycle_packing_lb",
    "disjoint_cycles",
    "dp_dfvs",
    "eades_dfvs",
    "exact_min_dfvs",
    "exponent_new",
    "exponent_old",
    "find_cycle_dfs",
    "greedy_dfvs",
    "hill_climb_greedy_trap",
    "is_dfvs",
    "log_star",
    "planted_hubs",
    "random_digraph",
    "shortest_cycle",
    "topo_order",
    "tournament",
]


# ---------------------------------------------------------------- đồ thị cơ bản

def _adjacency(n, arcs, removed):
    alive = set(range(n)) - set(removed)
    adj = {v: set() for v in alive}
    radj = {v: set() for v in alive}
    for u, v in arcs:
        if u in alive and v in alive:
            adj[u].add(v)
            radj[v].add(u)
    return alive, adj, radj


def _peel(alive, adj, radj):
    """Xóa lặp nguồn/giếng: đỉnh còn lại là lõi (core) chứa mọi chu trình."""
    alive = set(alive)
    queue = deque(v for v in alive if not adj[v] or not radj[v])
    while queue:
        v = queue.popleft()
        if v not in alive:
            continue
        alive.discard(v)
        for w in adj[v]:
            radj[w].discard(v)
            if w in alive and (not adj[w] or not radj[w]):
                queue.append(w)
        for w in radj[v]:
            adj[w].discard(v)
            if w in alive and (not adj[w] or not radj[w]):
                queue.append(w)
    return alive


def core_vertices(n, arcs, removed=frozenset()):
    """Lõi sau khi bóc nguồn/giếng; rỗng khi và chỉ khi phần còn lại là DAG."""
    alive, adj, radj = _adjacency(n, arcs, removed)
    return _peel(alive, adj, radj)


def topo_order(n, arcs, removed=frozenset()):
    """Thứ tự topo của phần còn lại, hoặc None nếu còn chu trình."""
    alive, adj, radj = _adjacency(n, arcs, removed)
    indeg = {v: len(radj[v]) for v in alive}
    queue = deque(sorted(v for v in alive if indeg[v] == 0))
    order = []
    while queue:
        v = queue.popleft()
        order.append(v)
        for w in sorted(adj[v]):
            indeg[w] -= 1
            if indeg[w] == 0:
                queue.append(w)
    return order if len(order) == len(alive) else None


def is_dfvs(n, arcs, removed):
    return topo_order(n, arcs, frozenset(removed)) is not None


def find_cycle_dfs(n, arcs, removed=frozenset()):
    """Chu trình đầu tiên DFS gặp trên lõi (có thể dài tùy tiện)."""
    alive, adj, radj = _adjacency(n, arcs, removed)
    core = _peel(alive, adj, radj)
    if not core:
        return None
    color = {}
    stack = []

    def dfs(v):
        color[v] = 1
        stack.append(v)
        for w in sorted(adj[v]):
            if w not in core:
                continue
            if color.get(w) == 1:
                return stack[stack.index(w):]
            if color.get(w, 0) == 0:
                found = dfs(w)
                if found:
                    return found
        stack.pop()
        color[v] = 2
        return None

    for v in sorted(core):
        if color.get(v, 0) == 0:
            found = dfs(v)
            if found:
                return found
    return None


def shortest_cycle(n, arcs, removed=frozenset()):
    """Chu trình có hướng ngắn nhất (girth) trên lõi, hoặc None nếu DAG."""
    alive, adj, radj = _adjacency(n, arcs, removed)
    core = _peel(alive, adj, radj)
    if not core:
        return None
    for v in sorted(core):
        if v in adj[v]:
            return [v]
    for v in sorted(core):
        for w in adj[v]:
            if w in core and v in adj[w]:
                return [v, w] if v < w else [w, v]
    best = None
    for s in sorted(core):
        if best is not None and len(best) <= 3:
            break
        dist = {s: 0}
        parent = {s: None}
        queue = deque([s])
        while queue:
            v = queue.popleft()
            if best is not None and dist[v] + 1 >= len(best):
                continue
            for w in adj[v]:
                if w not in core:
                    continue
                if w == s:
                    path = [v]
                    while parent[path[-1]] is not None:
                        path.append(parent[path[-1]])
                    cycle = list(reversed(path))
                    if best is None or len(cycle) < len(best):
                        best = cycle
                elif w not in dist:
                    dist[w] = dist[v] + 1
                    parent[w] = v
                    queue.append(w)
    return best


# ---------------------------------------------------------------- oracle

def brute_force_dfvs(n, arcs):
    """(k, tập) tối ưu bằng liệt kê tập con tăng dần; oracle cho n nhỏ."""
    for k in range(n + 1):
        for subset in itertools.combinations(range(n), k):
            if is_dfvs(n, arcs, subset):
                return k, set(subset)
    return n, set(range(n))  # không tới được


def dp_dfvs(n, arcs):
    """(k, tập) tối ưu bằng DP tập con 2^n: tập con acyclic lớn nhất.

    ``acyclic[mask]`` đúng khi tồn tại đỉnh nguồn trong mask mà phần còn
    lại acyclic. Chi phí không phụ thuộc k — thắng khi k gần n.
    """
    inmask = [0] * n
    for u, v in arcs:
        inmask[v] |= 1 << u
    acyclic = bytearray(1 << n)
    acyclic[0] = 1
    parent = [-1] * (1 << n)
    best_mask, best_size = 0, 0
    for mask in range(1, 1 << n):
        m = mask
        while m:
            lsb = m & -m
            v = lsb.bit_length() - 1
            m ^= lsb
            if inmask[v] & mask == 0 and acyclic[mask ^ lsb]:
                acyclic[mask] = 1
                parent[mask] = v
                break
        if acyclic[mask]:
            size = bin(mask).count("1")
            if size > best_size:
                best_mask, best_size = mask, size
    keep = set()
    mask = best_mask
    while mask:
        v = parent[mask]
        keep.add(v)
        mask ^= 1 << v
    return n - best_size, set(range(n)) - keep


# ---------------------------------------------------------------- cận dưới / tách

def cycle_packing_lb(n, arcs, removed=frozenset(), shortest=True):
    """Số chu trình rời nhau tham lam: cận dưới của DFVS còn cần xóa."""
    removed = set(removed)
    count = 0
    while True:
        cycle = (shortest_cycle if shortest else find_cycle_dfs)(
            n, arcs, frozenset(removed))
        if cycle is None:
            return count
        count += 1
        removed.update(cycle)


def _sccs(core, adj, radj):
    """Thành phần liên thông mạnh (Kosaraju) trên lõi."""
    visited = set()
    order = []

    def dfs(v):
        stack = [(v, iter(sorted(adj[v] & core)))]
        visited.add(v)
        while stack:
            node, it = stack[-1]
            advanced = False
            for w in it:
                if w not in visited:
                    visited.add(w)
                    stack.append((w, iter(sorted(adj[w] & core))))
                    advanced = True
                    break
            if not advanced:
                order.append(node)
                stack.pop()

    for v in sorted(core):
        if v not in visited:
            dfs(v)
    comps = []
    assigned = set()
    for v in reversed(order):
        if v in assigned:
            continue
        comp = []
        stack = [v]
        assigned.add(v)
        while stack:
            node = stack.pop()
            comp.append(node)
            for w in radj[node]:
                if w in core and w not in assigned:
                    assigned.add(w)
                    stack.append(w)
        comps.append(comp)
    return comps


# ---------------------------------------------------------------- bounded search tree

class _NodeCap(Exception):
    pass


def bst_dfvs(n, arcs, k, mode="short", use_lb=False, use_components=False,
             node_cap=None):
    """Quyết định DFVS <= k bằng đệ quy tách nhánh trên một chu trình.

    Trả ``(tập hoặc None, số nút đệ quy)``. ``mode`` chọn chu trình rẽ
    nhánh: ``"short"`` (girth) hay ``"dfs"`` (chu trình DFS đầu tiên).
    ``use_lb`` tỉa bằng đóng gói chu trình rời nhau; ``use_components``
    tách theo SCC trước khi rẽ nhánh. ``node_cap`` cắt sớm: trả
    ``(None, node_cap + 1)`` khi vượt — chỉ dùng để đo, không kết luận.
    """
    arcs = tuple(arcs)
    counter = [0]

    def rec(removed, budget):
        counter[0] += 1
        if node_cap is not None and counter[0] > node_cap:
            raise _NodeCap
        alive, adj, radj = _adjacency(n, arcs, removed)
        core = _peel(alive, adj, radj)
        if not core:
            return set()
        if budget <= 0:
            return None
        if use_components:
            comps = [c for c in _sccs(core, adj, radj)
                     if len(c) > 1 or c[0] in adj[c[0]]]
            if len(comps) > 1:
                solution = set()
                remaining = budget
                for comp in comps:
                    comp_set = set(comp)
                    sub_arcs = tuple((u, v) for u, v in arcs
                                     if u in comp_set and v in comp_set)
                    # ánh xạ về 0..|comp|-1 để đệ quy độc lập
                    index = {v: i for i, v in enumerate(sorted(comp))}
                    local = tuple((index[u], index[v]) for u, v in sub_arcs)
                    found = None
                    for cand in range(remaining + 1):
                        sub, nodes = bst_dfvs(len(comp), local, cand,
                                              mode=mode, use_lb=use_lb,
                                              use_components=False)
                        counter[0] += nodes
                        if sub is not None:
                            found = {sorted(comp)[i] for i in sub}
                            remaining -= cand
                            break
                    if found is None:
                        return None
                    solution |= found
                return solution
        if use_lb and cycle_packing_lb(n, arcs, removed) > budget:
            return None
        cycle = (shortest_cycle if mode == "short" else find_cycle_dfs)(
            n, arcs, removed)
        if cycle is None:
            return set()
        # rẽ nhánh đỉnh bậc cao trước: tìm nghiệm khả thi sớm hơn
        cycle = sorted(cycle,
                       key=lambda v: -(len(adj[v]) + len(radj[v])))
        for v in cycle:
            found = rec(removed | {v}, budget - 1)
            if found is not None:
                return found | {v}
        return None

    try:
        return rec(frozenset(), k), counter[0]
    except _NodeCap:
        return None, counter[0]


def exact_min_dfvs(n, arcs, mode="short", use_lb=True, use_components=True):
    """k tối ưu bằng BST tăng dần từ cận dưới đóng gói; trả (k, tập, nút)."""
    total_nodes = 0
    start = cycle_packing_lb(n, arcs)
    for k in range(start, n + 1):
        solution, nodes = bst_dfvs(n, arcs, k, mode=mode, use_lb=use_lb,
                                   use_components=use_components)
        total_nodes += nodes
        if solution is not None:
            return k, solution, total_nodes
    return n, set(range(n)), total_nodes  # không tới được


# ---------------------------------------------------------------- heuristic

def greedy_dfvs(n, arcs, score="prod"):
    """Lặp xóa đỉnh điểm cao nhất trên lõi: in*out (prod) hoặc in+out (sum)."""
    removed = set()
    while True:
        alive, adj, radj = _adjacency(n, arcs, removed)
        core = _peel(alive, adj, radj)
        if not core:
            return removed
        if score == "prod":
            key = lambda v: (len(adj[v] & core) * len(radj[v] & core),
                             len(adj[v] & core) + len(radj[v] & core), -v)
        else:
            key = lambda v: (len(adj[v] & core) + len(radj[v] & core), -v)
        removed.add(max(core, key=key))


def eades_dfvs(n, arcs):
    """Thứ tự Eades (nguồn/giếng/max out-in) + vertex cover tham lam của
    các cung ngược. Trả (tập xóa, số cung ngược)."""
    alive = set(range(n))
    adj = {v: set() for v in range(n)}
    radj = {v: set() for v in range(n)}
    for u, v in arcs:
        adj[u].add(v)
        radj[v].add(u)
    left, right = [], []
    while alive:
        progressed = True
        while progressed:
            progressed = False
            for v in sorted(alive):
                if v in alive and not (radj[v] & alive):
                    left.append(v)
                    alive.discard(v)
                    progressed = True
                elif v in alive and not (adj[v] & alive):
                    right.append(v)
                    alive.discard(v)
                    progressed = True
        if alive:
            v = max(alive,
                    key=lambda x: (len(adj[x] & alive) - len(radj[x] & alive), -x))
            left.append(v)
            alive.discard(v)
    order = left + list(reversed(right))
    pos = {v: i for i, v in enumerate(order)}
    backward = [(u, v) for u, v in arcs if pos[u] > pos[v]]
    removed = set()
    remaining = list(backward)
    while remaining:
        counts = Counter()
        for u, v in remaining:
            counts[u] += 1
            counts[v] += 1
        v = max(counts, key=lambda x: (counts[x], -x))
        removed.add(v)
        remaining = [(u, w) for u, w in remaining if u != v and w != v]
    return removed, len(backward)


def hill_climb_greedy_trap(n=12, iters=1500, seed=3, p=0.25):
    """Săn đối kháng: lật cung ngẫu nhiên, giữ instance tỉ lệ greedy/OPT cao.

    Trả (tỉ lệ, OPT, |greedy|, arcs). Hạt giống cố định nên tái lập được.
    """
    rng = random.Random(seed)
    arcs = [(i, j) for i in range(n) for j in range(n)
            if i != j and rng.random() < p]

    def score(candidate):
        k, _ = brute_force_dfvs(n, candidate)
        if k == 0:
            return (0.0, 0, 0)
        g = len(greedy_dfvs(n, candidate))
        return (g / k, k, g)

    current = score(arcs)
    best = (current[0], current[1], current[2], list(arcs))
    for _ in range(iters):
        u, v = rng.randrange(n), rng.randrange(n)
        if u == v:
            continue
        candidate = list(arcs)
        if (u, v) in candidate:
            candidate.remove((u, v))
        else:
            candidate.append((u, v))
        s = score(candidate)
        if s[0] >= current[0]:
            arcs, current = candidate, s
        if current[0] > best[0]:
            best = (current[0], current[1], current[2], list(arcs))
    return best


# ---------------------------------------------------------------- họ instance

def disjoint_cycles(length, count):
    """``count`` vòng có hướng rời nhau độ dài ``length``; OPT = count."""
    arcs = []
    for i in range(count):
        base = i * length
        arcs += [(base + j, base + (j + 1) % length) for j in range(length)]
    return length * count, arcs


def bidir_grid(rows, cols):
    """Lưới mỗi cạnh vô hướng thành hai cung: DFVS = vertex cover của lưới."""
    def idx(i, j):
        return i * cols + j
    arcs = []
    for i in range(rows):
        for j in range(cols):
            if j + 1 < cols:
                arcs += [(idx(i, j), idx(i, j + 1)), (idx(i, j + 1), idx(i, j))]
            if i + 1 < rows:
                arcs += [(idx(i, j), idx(i + 1, j)), (idx(i + 1, j), idx(i, j))]
    return rows * cols, arcs


def random_digraph(n, p, rng):
    return n, [(i, j) for i in range(n) for j in range(n)
               if i != j and rng.random() < p]


def tournament(n, rng):
    """Tournament ngẫu nhiên: mọi cặp đúng một cung, girth 3 nếu không transitive."""
    arcs = []
    for i in range(n):
        for j in range(i + 1, n):
            arcs.append((i, j) if rng.random() < 0.5 else (j, i))
    return n, arcs


def planted_hubs(n_dag, k, p, rng, hub_p=0.5):
    """DAG ngẫu nhiên + k hub nối hai chiều ngẫu nhiên; OPT <= k (xóa hub)."""
    arcs = [(i, j) for i in range(n_dag) for j in range(i + 1, n_dag)
            if rng.random() < p]
    for h in range(n_dag, n_dag + k):
        for i in range(n_dag):
            if rng.random() < hub_p:
                arcs.append((h, i))
            if rng.random() < hub_p:
                arcs.append((i, h))
    return n_dag + k, arcs


# ---------------------------------------------------------------- số mũ lý thuyết

def log_star(k):
    """log* cơ số 2: số lần lặp log2 tới khi <= 1."""
    count = 0
    x = float(k)
    while x > 1:
        x = math.log2(x)
        count += 1
    return count


def exponent_old(k):
    """log2(4^k k!): số mũ của thuật toán 2008."""
    return 2 * k + math.lgamma(k + 1) / math.log(2)


def exponent_new(k):
    """k(1+log* k): số mũ của paper với hằng số ẩn đặt bằng 1."""
    return k * (1 + log_star(k))
