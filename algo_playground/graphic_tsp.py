"""Graphic TSP trên đồ thị subcubic và mốc 17/13 (mô phỏng arXiv:2612.25813).

Paper "A 17/13-Approximation for the Subcubic Graphic TSP" (Wigal & Yoo,
nộp 2026-12-16): trên đồ thị liên thông bậc tối đa 3, tồn tại thuật toán
đa thức tìm closed walk thăm mọi đỉnh có độ dài tối đa 17/13 ~ 1,308 lần
tối ưu — dưới integrality gap 4/3 của relaxation subtour elimination.
Abstract không nêu construction, nên bản mô phỏng này không tái hiện thuật
toán của paper. Thay vào đó nó đo, bằng oracle chính xác trên instance nhỏ,
các heuristic cổ điển đứng ở đâu so với hai mốc 17/13 và 4/3:

- Oracle DP trên trạng thái (vị trí, mask đã thăm) đối chiếu Held–Karp trên
  metric closure (khoảng cách đường ngắn nhất): hai cách tính OPT của
  graphic TSP phải trùng nhau.
- Cận dưới cầu (bridge): co mỗi thành phần 2-edge-connected thành một
  đỉnh thì closed walk qua mỗi cầu đúng hai lần và tốn ít nhất n_i - 1
  cạnh trong thành phần i, nên OPT >= n + số cầu - 1 (khi có cầu);
  cận này chặt trên cây nhưng lỏng khi thành phần tự nó không
  Hamiltonian (Petersen nối cầu, cactus tam giác).
- Heuristic: walk gấp đôi cây DFS (2(n-1)), cây khung + T-join tối ưu
  (T = đỉnh bậc lẻ của cây, T-join qua matching trên metric closure),
  Christofides trên metric closure, nearest-neighbor + 2-opt trên metric
  closure, và best-of-k cây khung ngẫu nhiên (Prim ngẫu nhiên / Wilson
  uniform) + T-join.
- Họ instance: đồ thị cubic ngẫu nhiên (gần như luôn Hamiltonian nên
  OPT = n), Petersen và generalized Petersen, cube/Möbius ladder/ladder,
  cây nhị phân và cactus tam giác (nhiều cầu, OPT tiến tới 2n), cubic có
  cầu nối hai khối, cubic subdivided (chuỗi đỉnh bậc 2), và săn đồ thị
  cubic bridgeless có OPT/n lớn nhất bằng hill-climbing hoán đổi cạnh
  giữ nguyên bậc — đo khoảng cách thực tế tới integrality gap 4/3.

Câu hỏi đo: heuristic cổ điển nào đã chạm mốc 17/13 trên instance thật,
cái giá của việc chọn cây khung (DFS/BFS/ngẫu nhiên) là bao nhiêu, và
OPT/n của đồ thị cubic bridgeless nhỏ thực tế cao tới đâu so với 4/3.
"""

from __future__ import annotations

import heapq
import itertools
import random
from collections import deque

__all__ = [
    "RATIO_PAPER",
    "RATIO_GAP",
    "binary_tree",
    "bridges",
    "christofides_metric",
    "cube",
    "cubic_cactus",
    "cubic_with_bridge",
    "cycle_graph",
    "dfs_tree_walk",
    "distances",
    "edges_of",
    "generalized_petersen",
    "hill_climb_worst",
    "is_connected",
    "ladder",
    "lower_bound_bridges",
    "make_graph",
    "max_degree",
    "min_matching",
    "mobius_ladder",
    "nn_2opt",
    "oracle_dp",
    "oracle_metric",
    "petersen",
    "random_cubic",
    "random_subcubic",
    "random_tree_tjoin",
    "spanning_tree",
    "subdivided",
    "tour_length",
    "tree_tjoin",
    "utility_k33",
    "valid_closed_walk",
    "walk_length",
    "wilson_tree",
]

RATIO_PAPER = 17 / 13
RATIO_GAP = 4 / 3

# Đồ thị: dict đỉnh -> tuple đỉnh kề đã sắp xếp. Đỉnh là 0..n-1.


def make_graph(n, edges):
    adj = {v: set() for v in range(n)}
    for u, v in edges:
        if u == v:
            continue
        adj[u].add(v)
        adj[v].add(u)
    return {v: tuple(sorted(adj[v])) for v in range(n)}


def edges_of(g):
    return [(u, v) for u in g for v in g[u] if u < v]


def max_degree(g):
    return max((len(g[v]) for v in g), default=0)


def is_connected(g):
    if not g:
        return True
    seen = {0}
    stack = [0]
    while stack:
        u = stack.pop()
        for w in g[u]:
            if w not in seen:
                seen.add(w)
                stack.append(w)
    return len(seen) == len(g)


def distances(g):
    """Khoảng cách đường ngắn nhất mọi cặp (BFS từ từng đỉnh)."""
    n = len(g)
    dist = [[0] * n for _ in range(n)]
    for s in range(n):
        d = [-1] * n
        d[s] = 0
        q = deque([s])
        while q:
            u = q.popleft()
            for w in g[u]:
                if d[w] < 0:
                    d[w] = d[u] + 1
                    q.append(w)
        dist[s] = d
    return dist


def shortest_path(g, s, t):
    if s == t:
        return [s]
    parent = {s: None}
    q = deque([s])
    while q:
        u = q.popleft()
        if u == t:
            break
        for w in g[u]:
            if w not in parent:
                parent[w] = u
                q.append(w)
    path = []
    u = t
    while u is not None:
        path.append(u)
        u = parent[u]
    return path[::-1]


# ---------------------------------------------------------------- oracle


def oracle_dp(g):
    """OPT graphic TSP bằng BFS trên (vị trí, mask đã thăm).

    Trả (độ dài, walk). Walk là danh sách đỉnh bắt đầu và kết thúc ở 0.
    Chỉ dùng cho n <= ~16 (n * 2^n trạng thái).
    """
    n = len(g)
    if n == 1:
        return 0, [0, 0]
    full = (1 << n) - 1
    start = (0, 1)
    parent = {start: None}
    q = deque([start])
    goal = None
    while q:
        v, mask = q.popleft()
        if mask == full and v == 0:
            goal = (v, mask)
            break
        for w in g[v]:
            state = (w, mask | (1 << w))
            if state not in parent:
                parent[state] = (v, mask)
                q.append(state)
    walk = []
    state = goal
    while state is not None:
        walk.append(state[0])
        state = parent[state]
    walk.reverse()
    return len(walk) - 1, walk


def oracle_metric(g):
    """OPT bằng Held–Karp trên metric closure; phải trùng oracle_dp."""
    n = len(g)
    if n == 1:
        return 0
    dist = distances(g)
    INF = float("inf")
    # dp[mask][v]: tour bắt đầu 0, đã thăm mask, đang ở v
    dp = [[INF] * n for _ in range(1 << n)]
    dp[1][0] = 0
    for mask in range(1 << n):
        if not mask & 1:
            continue
        row = dp[mask]
        for v in range(n):
            cur = row[v]
            if cur == INF or not (mask >> v) & 1:
                continue
            dv = dist[v]
            for w in range(n):
                if not (mask >> w) & 1:
                    nm = mask | (1 << w)
                    val = cur + dv[w]
                    if val < dp[nm][w]:
                        dp[nm][w] = val
    full = (1 << n) - 1
    return min(dp[full][v] + dist[v][0] for v in range(1, n))


def bridges(g):
    """Danh sách cầu bằng DFS lowlink."""
    n = len(g)
    disc = [-1] * n
    low = [0] * n
    out = []
    timer = [0]

    def dfs(u, parent):
        disc[u] = low[u] = timer[0]
        timer[0] += 1
        for w in g[u]:
            if w == parent:
                continue
            if disc[w] >= 0:
                low[u] = min(low[u], disc[w])
            else:
                dfs(w, u)
                low[u] = min(low[u], low[w])
                if low[w] > disc[u]:
                    out.append((min(u, w), max(u, w)))

    for v in range(n):
        if disc[v] < 0:
            dfs(v, -1)
    return sorted(out)


def lower_bound_bridges(g):
    b = len(bridges(g))
    return len(g) + max(0, b - 1)


def valid_closed_walk(g, walk):
    if len(walk) < 2 or walk[0] != walk[-1]:
        return False
    if set(walk) != set(g):
        return False
    return all(walk[i + 1] in g[walk[i]] for i in range(len(walk) - 1))


def walk_length(walk):
    return len(walk) - 1


def tour_length(dist, tour):
    n = len(tour)
    return sum(dist[tour[i]][tour[(i + 1) % n]] for i in range(n))


# ------------------------------------------------------------- cây khung


def spanning_tree(g, kind="dfs", rng=None, root=0):
    """Cây khung dạng danh sách cạnh. kind: dfs / bfs / prim_random."""
    n = len(g)
    if kind in ("dfs", "bfs"):
        parent = {root: None}
        order = [root]
        tree = []
        if kind == "dfs":
            stack = [root]
            while stack:
                u = stack.pop()
                nbrs = list(g[u])
                if rng is not None:
                    rng.shuffle(nbrs)
                for w in nbrs:
                    if w not in parent:
                        parent[w] = u
                        tree.append((u, w))
                        stack.append(w)
        else:
            q = deque([root])
            while q:
                u = q.popleft()
                nbrs = list(g[u])
                if rng is not None:
                    rng.shuffle(nbrs)
                for w in nbrs:
                    if w not in parent:
                        parent[w] = u
                        tree.append((u, w))
                        q.append(w)
        return tree
    if kind == "prim_random":
        rng = rng or random.Random(0)
        in_tree = {root}
        tree = []
        # Prim với trọng số ngẫu nhiên trên cạnh
        heap = []
        for w in g[root]:
            heapq.heappush(heap, (rng.random(), root, w))
        while heap and len(tree) < n - 1:
            _, u, v = heapq.heappop(heap)
            if v in in_tree:
                continue
            in_tree.add(v)
            tree.append((u, v))
            for w in g[v]:
                if w not in in_tree:
                    heapq.heappush(heap, (rng.random(), v, w))
        return tree
    raise ValueError(kind)


def wilson_tree(g, rng):
    """Cây khung uniform bằng thuật toán Wilson (loop-erased random walk)."""
    n = len(g)
    in_tree = {0}
    tree = []
    for start in range(1, n):
        if start in in_tree:
            continue
        path = [start]
        pos = {start: 0}
        u = start
        while u not in in_tree:
            u = rng.choice(g[u])
            if u in pos:
                cut = pos[u]
                for x in path[cut + 1:]:
                    del pos[x]
                path = path[:cut + 1]
            elif u not in in_tree:
                pos[u] = len(path)
                path.append(u)
        path.append(u)
        for a, b in zip(path, path[1:]):
            tree.append((a, b))
            in_tree.add(a)
    return tree


def dfs_tree_walk(g, rng=None, root=0):
    """Walk gấp đôi cây DFS: độ dài đúng 2(n-1)."""
    tree = spanning_tree(g, "dfs", rng=rng, root=root)
    children = {v: [] for v in g}
    for u, v in tree:
        children[u].append(v)
    walk = [root]

    def dfs(u):
        for w in children[u]:
            walk.append(w)
            dfs(w)
            walk.append(u)

    dfs(root)
    return walk


# --------------------------------------------------------------- matching


def min_matching(dist, verts):
    """Matching hoàn hảo rẻ nhất trên metric closure của verts.

    DP tập con chính xác khi |verts| <= 20; lớn hơn thì greedy cặp gần
    nhất + cải thiện hoán đổi cặp. Trả (chi phí, danh sách cặp).
    """
    k = len(verts)
    if k == 0:
        return 0, []
    assert k % 2 == 0
    if k <= 20:
        INF = float("inf")
        dp = [INF] * (1 << k)
        choice = [None] * (1 << k)
        dp[0] = 0
        for mask in range(1 << k):
            if dp[mask] == INF:
                continue
            # đỉnh đầu tiên chưa ghép
            i = next((i for i in range(k) if not (mask >> i) & 1), None)
            if i is None:
                continue
            for j in range(i + 1, k):
                if (mask >> j) & 1:
                    continue
                nm = mask | (1 << i) | (1 << j)
                val = dp[mask] + dist[verts[i]][verts[j]]
                if val < dp[nm]:
                    dp[nm] = val
                    choice[nm] = (mask, i, j)
        pairs = []
        mask = (1 << k) - 1
        while mask:
            prev, i, j = choice[mask]
            pairs.append((verts[i], verts[j]))
            mask = prev
        return dp[(1 << k) - 1], pairs
    # greedy + swap improvement
    remaining = list(verts)
    pairs = []
    while remaining:
        u = remaining.pop(0)
        v = min(remaining, key=lambda x: dist[u][x])
        remaining.remove(v)
        pairs.append([u, v])
    improved = True
    while improved:
        improved = False
        for a in range(len(pairs)):
            for b in range(a + 1, len(pairs)):
                u1, v1 = pairs[a]
                u2, v2 = pairs[b]
                cur = dist[u1][v1] + dist[u2][v2]
                alt1 = dist[u1][u2] + dist[v1][v2]
                alt2 = dist[u1][v2] + dist[v1][u2]
                if alt1 < cur and alt1 <= alt2:
                    pairs[a], pairs[b] = [u1, u2], [v1, v2]
                    improved = True
                elif alt2 < cur:
                    pairs[a], pairs[b] = [u1, v2], [v1, u2]
                    improved = True
    cost = sum(dist[u][v] for u, v in pairs)
    return cost, [(u, v) for u, v in pairs]


def _eulerian_walk(n, multi_edges):
    """Chu trình Euler trên multigraph liên thông (mọi bậc chẵn)."""
    adj = {v: [] for v in range(n)}
    for idx, (u, v) in enumerate(multi_edges):
        adj[u].append((v, idx))
        adj[v].append((u, idx))
    used = [False] * len(multi_edges)
    stack = [0]
    circuit = []
    while stack:
        u = stack[-1]
        while adj[u] and used[adj[u][-1][1]]:
            adj[u].pop()
        if adj[u]:
            w, idx = adj[u].pop()
            if used[idx]:
                continue
            used[idx] = True
            stack.append(w)
        else:
            circuit.append(stack.pop())
    circuit.reverse()
    return circuit


def tree_tjoin(g, tree, dist=None):
    """Cây khung + T-join tối ưu (T = đỉnh bậc lẻ của cây).

    Trả (độ dài, walk). Độ dài = (n-1) + chi phí matching trên metric
    closure của T; walk là chu trình Euler của cây cộng các đường ngắn
    nhất của từng cặp matching (cạnh có thể lặp).
    """
    n = len(g)
    dist = dist if dist is not None else distances(g)
    deg = [0] * n
    for u, v in tree:
        deg[u] += 1
        deg[v] += 1
    odd = [v for v in range(n) if deg[v] % 2 == 1]
    cost, pairs = min_matching(dist, odd)
    multi = list(tree)
    for u, v in pairs:
        path = shortest_path(g, u, v)
        multi.extend(zip(path, path[1:]))
    walk = _eulerian_walk(n, multi)
    return (n - 1) + cost, walk


def christofides_metric(g, dist=None):
    """Christofides trên metric closure: MST + matching đỉnh lẻ + shortcut.

    Trả (độ dài tour metric, tour). Bảo đảm 1,5 cho graphic TSP nói chung.
    """
    n = len(g)
    dist = dist if dist is not None else distances(g)
    # Prim trên metric closure
    in_tree = [False] * n
    in_tree[0] = True
    best = [(dist[0][v], 0, v) for v in range(1, n)]
    heapq.heapify(best)
    tree = []
    while best and len(tree) < n - 1:
        d, u, v = heapq.heappop(best)
        if in_tree[v]:
            continue
        in_tree[v] = True
        tree.append((u, v))
        for w in range(n):
            if not in_tree[w]:
                heapq.heappush(best, (dist[v][w], v, w))
    deg = [0] * n
    for u, v in tree:
        deg[u] += 1
        deg[v] += 1
    odd = [v for v in range(n) if deg[v] % 2 == 1]
    _, pairs = min_matching(dist, odd)
    multi = tree + pairs
    circuit = _eulerian_walk(n, multi)
    seen = set()
    tour = []
    for v in circuit:
        if v not in seen:
            seen.add(v)
            tour.append(v)
    return tour_length(dist, tour), tour


def nn_2opt(g, dist=None, starts=None):
    """Nearest-neighbor từ nhiều điểm bắt đầu + 2-opt trên metric closure."""
    n = len(g)
    dist = dist if dist is not None else distances(g)
    starts = starts if starts is not None else range(n)
    best_tour, best_len = None, None
    for s in starts:
        unvisited = set(range(n)) - {s}
        tour = [s]
        while unvisited:
            u = tour[-1]
            v = min(unvisited, key=lambda x: (dist[u][x], x))
            tour.append(v)
            unvisited.remove(v)
        # 2-opt first improvement
        improved = True
        while improved:
            improved = False
            for i in range(n - 1):
                a, b = tour[i], tour[(i + 1) % n]
                for j in range(i + 2, n):
                    if i == 0 and j == n - 1:
                        continue
                    c, d = tour[j], tour[(j + 1) % n]
                    if dist[a][c] + dist[b][d] < dist[a][b] + dist[c][d]:
                        tour[i + 1:j + 1] = reversed(tour[i + 1:j + 1])
                        improved = True
                        break
                if improved:
                    break
        length = tour_length(dist, tour)
        if best_len is None or length < best_len:
            best_len, best_tour = length, tour
    return best_len, best_tour


def random_tree_tjoin(g, trials, rng, dist=None, method="prim"):
    """Best-of-k cây khung ngẫu nhiên + T-join. Trả (best, mean, lengths)."""
    dist = dist if dist is not None else distances(g)
    lengths = []
    for _ in range(trials):
        if method == "wilson":
            tree = wilson_tree(g, rng)
        elif method == "dfs":
            tree = spanning_tree(g, "dfs", rng=rng)
        else:
            tree = spanning_tree(g, "prim_random", rng=rng)
        length, _ = tree_tjoin(g, tree, dist=dist)
        lengths.append(length)
    return min(lengths), sum(lengths) / len(lengths), lengths


# ------------------------------------------------------------ họ instance


def cycle_graph(n):
    return make_graph(n, [(i, (i + 1) % n) for i in range(n)])


def ladder(m):
    """Thang 2 x m (n = 2m), Hamiltonian."""
    edges = []
    for i in range(m - 1):
        edges.append((i, i + 1))
        edges.append((m + i, m + i + 1))
    for i in range(m):
        edges.append((i, m + i))
    return make_graph(2 * m, edges)


def cube():
    edges = []
    for v in range(8):
        for bit in range(3):
            w = v ^ (1 << bit)
            if v < w:
                edges.append((v, w))
    return make_graph(8, edges)


def utility_k33():
    return make_graph(6, [(i, 3 + j) for i in range(3) for j in range(3)])


def generalized_petersen(n, k):
    edges = []
    for i in range(n):
        edges.append((i, (i + 1) % n))          # vòng ngoài
        edges.append((i, n + i))                # nan hoa
        edges.append((n + i, n + (i + k) % n))  # sao trong
    return make_graph(2 * n, edges)


def petersen():
    return generalized_petersen(5, 2)


def mobius_ladder(m):
    """Circulant C(2m; 1, m): vòng 2m + cạnh đối diện."""
    n = 2 * m
    edges = [(i, (i + 1) % n) for i in range(n)]
    edges += [(i, i + m) for i in range(m)]
    return make_graph(n, edges)


def cubic_cactus(triangles):
    """Chuỗi tam giác nối bằng cầu: n = 3t, cầu = t-1, OPT = n + t - 1."""
    edges = []
    for t in range(triangles):
        a, b, c = 3 * t, 3 * t + 1, 3 * t + 2
        edges += [(a, b), (b, c), (c, a)]
        if t:
            edges.append((3 * (t - 1), a))
    return make_graph(3 * triangles, edges)


def cubic_with_bridge(base_edges, base_n):
    """Hai bản sao của đồ thị cubic nối bằng một cầu duy nhất.

    Subdivide một cạnh ở mỗi bản sao rồi nối hai đỉnh subdivision:
    bậc tối đa vẫn 3, cầu duy nhất là cạnh nối.
    """
    def subdivided_copy(offset):
        edges = []
        u0, v0 = base_edges[0]
        mid = offset + base_n
        for u, v in base_edges:
            if (u, v) == (u0, v0):
                edges += [(offset + u, mid), (mid, offset + v)]
            else:
                edges.append((offset + u, offset + v))
        return edges, mid

    e1, mid1 = subdivided_copy(0)
    e2, mid2 = subdivided_copy(base_n + 1)
    n = 2 * (base_n + 1)
    return make_graph(n, e1 + e2 + [(mid1, mid2)])


def subdivided(g, s):
    """Subdivide mỗi cạnh s lần (thêm s đỉnh bậc 2 trên mỗi cạnh)."""
    edges = []
    nxt = len(g)
    for u, v in edges_of(g):
        prev = u
        for _ in range(s):
            edges.append((prev, nxt))
            prev = nxt
            nxt += 1
        edges.append((prev, v))
    return make_graph(nxt, edges)


def random_cubic(n, rng, bridgeless=False):
    """Đồ thị 3-regular ngẫu nhiên (configuration model, loại đa cạnh/vòng)."""
    assert n % 2 == 0 and n >= 4
    while True:
        stubs = [v for v in range(n) for _ in range(3)]
        rng.shuffle(stubs)
        edges = set()
        ok = True
        for i in range(0, len(stubs), 2):
            u, v = stubs[i], stubs[i + 1]
            if u == v or (min(u, v), max(u, v)) in edges:
                ok = False
                break
            edges.add((min(u, v), max(u, v)))
        if not ok:
            continue
        g = make_graph(n, sorted(edges))
        if not is_connected(g):
            continue
        if bridgeless and bridges(g):
            continue
        return g


def random_subcubic(n, rng, extra_prob=0.5):
    """Cây ngẫu nhiên bậc <= 3 cộng thêm cạnh ngẫu nhiên giữa đỉnh bậc < 3."""
    parent = [0]
    deg = [0] * n
    edges = []
    for v in range(1, n):
        candidates = [u for u in range(v) if deg[u] < 3]
        u = rng.choice(candidates)
        edges.append((u, v))
        deg[u] += 1
        deg[v] += 1
    existing = {tuple(sorted(e)) for e in edges}
    pairs = [(u, v) for u in range(n) for v in range(u + 1, n)
             if (u, v) not in existing]
    rng.shuffle(pairs)
    for u, v in pairs:
        if deg[u] < 3 and deg[v] < 3 and rng.random() < extra_prob:
            edges.append((u, v))
            deg[u] += 1
            deg[v] += 1
    return make_graph(n, edges)


def binary_tree(depth):
    n = 2 ** (depth + 1) - 1
    edges = []
    for v in range(n):
        for w in (2 * v + 1, 2 * v + 2):
            if w < n:
                edges.append((v, w))
    return make_graph(n, edges)


# --------------------------------------------------------- săn worst-case


def _objective(g, objective):
    if objective == "opt":
        return oracle_dp(g)[0]
    dist = distances(g)
    if objective == "nn":
        return nn_2opt(g, dist)[0]
    if objective == "christofides":
        return christofides_metric(g, dist)[0]
    if objective == "tree_dfs":
        return tree_tjoin(g, spanning_tree(g, "dfs"), dist)[0]
    raise ValueError(objective)


def hill_climb_worst(n, rng, iters=300, bridgeless=True, objective="opt"):
    """Săn đồ thị cubic cực trị bằng hoán đổi cạnh giữ bậc.

    Mỗi bước: chọn hai cạnh rời nhau (a,b), (c,d) và thử nối chéo
    (a,c)+(b,d) hoặc (a,d)+(b,c); giữ lại nếu đồ thị đơn, liên thông
    (và bridgeless nếu yêu cầu) và objective không giảm. Objective:
    "opt" (OPT lớn nhất), "nn" / "christofides" / "tree_dfs" (độ dài
    heuristic lớn nhất — bẫy cho heuristic đó). Trả (g, giá trị objective,
    lịch sử objective tốt nhất theo bước).
    """
    g = random_cubic(n, rng, bridgeless=bridgeless)
    opt = _objective(g, objective)
    history = [opt]
    edge_set = set(edges_of(g))
    for _ in range(iters):
        edges = sorted(edge_set)
        (a, b), (c, d) = rng.sample(edges, 2)
        if len({a, b, c, d}) < 4:
            history.append(opt)
            continue
        for new in (((a, c), (b, d)), ((a, d), (b, c))):
            new_edges = {tuple(sorted(e)) for e in new}
            if new_edges & edge_set or len(new_edges) < 2:
                continue
            cand = (edge_set - {(a, b) if a < b else (b, a),
                                 (c, d) if c < d else (d, c)}) | new_edges
            g2 = make_graph(n, sorted(cand))
            if not is_connected(g2):
                continue
            if bridgeless and bridges(g2):
                continue
            opt2 = _objective(g2, objective)
            if opt2 >= opt:
                g, opt, edge_set = g2, opt2, cand
                break
        history.append(opt)
    return g, opt, history
