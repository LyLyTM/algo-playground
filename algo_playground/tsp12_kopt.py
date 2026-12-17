"""(1,2)-TSP và k-Opt: tỉ lệ 11/10 sống ở đâu (mô phỏng arXiv:2612.22863).

Paper "Improved Approximation Ratio for the (1,2)-TSP via an
Asymptotically Tight Analysis of k-Opt" (Zhong, nộp 2026-12-14):
mọi cạnh tốn 1 hoặc 2; tỉ lệ xấp xỉ tốt nhất trước đó là 8/7; paper
chứng minh k-Opt đạt tối đa ``11/10 + O(1/log k)``, khớp cận dưới
11/10 cho mọi k cố định — với k hằng đủ lớn, k-Opt là thuật toán
đa thức đạt ``11/10 + epsilon``.

Abstract không nêu construction của cận dưới, nên bản mô phỏng này
đo cơ chế bằng oracle chính xác (Held-Karp) trên instance nhỏ:

- Chi phí tour ``= n + t`` với ``t`` = số cạnh chi phí 2. Tỉ lệ
  ``= (n+t)/(n+t*)``: toàn bộ bài toán là *đếm cạnh 2 thừa* so với
  tối ưu. Đạt 11/10 nghĩa là ``t - t* ~ (n+t*)/10``.
- k-Opt ở đây là lân cận đầy đủ: cắt tối đa k cạnh của tour, nối lại
  các đoạn theo mọi hoán vị + lật đoạn (mọi tour dùng chung ít nhất
  ``n-k`` cạnh với tour hiện tại). Delta chỉ phụ thuộc cạnh biên bị
  cắt/thêm, nên đếm được số reconnection thật sự phải xét; cắt toàn
  cạnh 1 thì không thể cải thiện (cạnh thêm rẻ nhất cũng là 1) nên
  bị prune — phần prune này là đặc sản của chi phí {1,2}.
- Instance: G(n,p) ngẫu nhiên, chu trình Hamilton trồng sẵn + cạnh
  thừa (OPT = n đúng), họ cấu trúc (chu trình, band, lưới, hai phía
  đầy đủ, clique rời), và săn bẫy đối kháng bằng hill-climbing trên
  đồ thị + tour khởi đầu với OPT = n được giữ cố định, để xem cực
  tiểu cục bộ của k-Opt tệ tới đâu so với mốc 11/10.
- Đối chứng: nearest neighbor, cheapest insertion, greedy cạnh,
  Or-opt (dời đoạn), restart ngẫu nhiên, iterated local search với
  double-bridge kick — cùng ngân sách evaluation.
- Cận dưới cho t*: số thành phần liên thông của đồ thị cạnh-1, bậc
  đỉnh, và mất cân bằng hai phía (bipartite imbalance) tối ưu qua
  lật thành phần.

Câu hỏi đo: trên instance nào k-Opt thật sự kẹt xa tối ưu, tăng k
mua được bao nhiêu và tốn bao nhiêu reconnection, và bẫy 11/10 có
xuất hiện ở n nhỏ hay chỉ là hiện tượng tiệm cận?
"""

from __future__ import annotations

import itertools
import math
import random
from dataclasses import dataclass

__all__ = [
    "KOptResult",
    "band_graph",
    "best_improving_move",
    "bipartite_imbalance_bound",
    "brute_force_opt",
    "candidate_count",
    "cheapest_insertion",
    "components_bound",
    "cycle_graph",
    "degree_bound",
    "disjoint_cliques",
    "double_bridge",
    "edge_cost",
    "escalate",
    "graph_from_edges",
    "greedy_edges",
    "grid_graph",
    "held_karp",
    "hill_climb_trap",
    "improving_moves",
    "is_local_optimum",
    "iterated_local_search",
    "k_opt",
    "complete_bipartite",
    "lower_bounds",
    "nearest_neighbor",
    "or_opt",
    "random_graph",
    "random_tour",
    "tour_cost",
    "two_edges",
]

Adj = tuple  # tuple[frozenset[int], ...]: adj[v] = đỉnh kề bằng cạnh 1


# ---------------------------------------------------------------- đồ thị

def graph_from_edges(n: int, edges) -> Adj:
    adj = [set() for _ in range(n)]
    for a, b in edges:
        if a == b:
            raise ValueError("cạnh tự nối")
        adj[a].add(b)
        adj[b].add(a)
    return tuple(frozenset(s) for s in adj)


def random_graph(n: int, p: float, rng: random.Random,
                 planted_cycle: bool = False) -> Adj:
    """G(n,p) cho cạnh 1; planted_cycle trồng một chu trình Hamilton
    (OPT = n đúng) rồi thêm cạnh thừa với xác suất p."""
    edges = set()
    if planted_cycle:
        perm = list(range(n))
        rng.shuffle(perm)
        for i in range(n):
            a, b = perm[i], perm[(i + 1) % n]
            edges.add((min(a, b), max(a, b)))
    for i in range(n):
        for j in range(i + 1, n):
            if rng.random() < p:
                edges.add((i, j))
    return graph_from_edges(n, edges)


def cycle_graph(n: int) -> Adj:
    return graph_from_edges(n, [(i, (i + 1) % n) for i in range(n)])


def band_graph(n: int, w: int) -> Adj:
    """Cạnh 1 nếu khoảng cách vòng tròn <= w."""
    edges = []
    for i in range(n):
        for d in range(1, w + 1):
            j = (i + d) % n
            if i < j:
                edges.append((i, j))
    return graph_from_edges(n, edges)


def complete_bipartite(a: int, b: int) -> Adj:
    return graph_from_edges(a + b, [(i, a + j) for i in range(a)
                                     for j in range(b)])


def disjoint_cliques(sizes) -> Adj:
    edges, base = [], 0
    for s in sizes:
        edges += [(base + i, base + j) for i in range(s)
                  for j in range(i + 1, s)]
        base += s
    return graph_from_edges(base, edges)


def grid_graph(rows: int, cols: int) -> Adj:
    edges = []
    for r in range(rows):
        for c in range(cols):
            v = r * cols + c
            if c + 1 < cols:
                edges.append((v, v + 1))
            if r + 1 < rows:
                edges.append((v, v + cols))
    return graph_from_edges(rows * cols, edges)


# ---------------------------------------------------------------- tour

def edge_cost(adj: Adj, a: int, b: int) -> int:
    return 1 if b in adj[a] else 2


def _check_tour(adj: Adj, tour) -> None:
    if sorted(tour) != list(range(len(adj))):
        raise ValueError("tour không phải hoán vị của các đỉnh")


def two_edges(adj: Adj, tour) -> int:
    n = len(tour)
    return sum(1 for i in range(n)
               if tour[(i + 1) % n] not in adj[tour[i]])


def tour_cost(adj: Adj, tour) -> int:
    return len(tour) + two_edges(adj, tour)


def random_tour(n: int, rng: random.Random) -> list:
    t = list(range(n))
    rng.shuffle(t)
    return t


# ---------------------------------------------------------------- oracle

def brute_force_opt(adj: Adj):
    n = len(adj)
    best, best_tour = None, None
    for perm in itertools.permutations(range(1, n)):
        tour = (0,) + perm
        c = tour_cost(adj, tour)
        if best is None or c < best:
            best, best_tour = c, list(tour)
    return best, best_tour


def held_karp(adj: Adj):
    """OPT chính xác O(n^2 2^n); trả (cost, tour)."""
    n = len(adj)
    if n > 18:
        raise ValueError("Held-Karp chỉ cho n <= 18")
    cost = [[edge_cost(adj, i, j) for j in range(n)] for i in range(n)]
    INF = 10 ** 9
    dp = {}
    parent = {}
    for j in range(1, n):
        dp[(1 | (1 << j), j)] = cost[0][j]
        parent[(1 | (1 << j), j)] = 0
    for size in range(3, n + 1):
        for mask in range(1 << n):
            if bin(mask).count("1") != size or not mask & 1:
                continue
            for j in range(1, n):
                if not mask >> j & 1:
                    continue
                prev = mask ^ (1 << j)
                best, arg = INF, None
                for i in range(1, n):
                    if prev >> i & 1 and (prev, i) in dp:
                        v = dp[(prev, i)] + cost[i][j]
                        if v < best:
                            best, arg = v, i
                if arg is not None:
                    dp[(mask, j)] = best
                    parent[(mask, j)] = arg
    full = (1 << n) - 1
    last = min(range(1, n), key=lambda j: dp[(full, j)] + cost[j][0])
    total = dp[(full, last)] + cost[last][0]
    tour, mask, j = [], full, last
    while j != 0:
        tour.append(j)
        pj = parent[(mask, j)]
        mask ^= 1 << j
        j = pj
    tour.append(0)
    tour.reverse()
    return total, tour


# ---------------------------------------------------------------- k-Opt

@dataclass
class KOptResult:
    tour: list
    cost: int
    moves: int          # số bước cải thiện đã áp dụng
    evaluations: int    # reconnection thật sự xét (sau prune)
    passes: int         # số lượt quét lân cận


def candidate_count(n: int, k: int) -> int:
    """Số reconnection lý thuyết một lượt quét k-Opt (kể cả đồng nhất):
    sum_{i=2..k} C(n,i) (i-1)! 2^{i-1}."""
    return sum(math.comb(n, i) * math.factorial(i - 1) * 2 ** (i - 1)
               for i in range(2, k + 1))


_RECONSTRUCTIONS = {}


def _reconstructions(kk: int):
    if kk not in _RECONSTRUCTIONS:
        out = []
        for perm in itertools.permutations(range(1, kk)):
            for flips in itertools.product((0, 1), repeat=kk - 1):
                if perm == tuple(range(1, kk)) and not any(flips):
                    continue  # reconnection đồng nhất
                out.append(((0,) + perm, (0,) + flips))
        _RECONSTRUCTIONS[kk] = out
    return _RECONSTRUCTIONS[kk]


def _scan(adj: Adj, tour, k: int, first: bool):
    """Quét lân cận k-Opt. Trả (delta, cand_tour, evaluations) của
    bước cải thiện tốt nhất (hoặc đầu tiên), delta=None nếu cực tiểu
    cục bộ. Prune: cắt toàn cạnh 1 thì không xét reconnection nào;
    tổng cạnh thêm từng phần + cận dưới phần còn lại đã không thắng
    được bước tốt nhất hiện tại thì bỏ dở reconnection đó."""
    n = len(tour)
    cost = [[1 if j in adj[i] else 2 for j in range(n)] for i in range(n)]
    doubled = list(tour) + list(tour)
    best_delta, best_cand, evaluations = None, None, 0
    for kk in range(2, k + 1):
        reconstructions = _reconstructions(kk)
        for cuts in itertools.combinations(range(n), kk):
            removed = 0
            for c in cuts:
                removed += cost[tour[c]][tour[(c + 1) % n]]
            if removed == kk:
                continue  # cạnh thêm rẻ nhất cũng kk, không cải thiện
            # đoạn s: từ cuts[s]+1 tới cuts[s+1] (vòng tròn)
            heads, tails, starts, lens = [], [], [], []
            for s in range(kk):
                start = cuts[s] + 1
                end = cuts[(s + 1) % kk]
                length = (end - start) % n + 1
                heads.append(doubled[start])
                tails.append(doubled[start + length - 1])
                starts.append(start)
                lens.append(length)
            limit = 0 if best_delta is None else best_delta
            for order, fl in reconstructions:
                evaluations += 1
                added = 0
                for s in range(kk):
                    a = heads[order[s]] if fl[s] else tails[order[s]]
                    nxt = s + 1 if s + 1 < kk else 0
                    b = tails[order[nxt]] if fl[nxt] else heads[order[nxt]]
                    added += cost[a][b]
                    if added + (kk - s - 1) - removed >= limit:
                        break
                else:
                    delta = added - removed
                    if delta < limit:
                        cand = []
                        for s in range(kk):
                            seg = doubled[starts[order[s]]:
                                          starts[order[s]] + lens[order[s]]]
                            cand += seg[::-1] if fl[s] else seg
                        best_delta, best_cand = delta, cand
                        limit = delta
                        if first:
                            return best_delta, best_cand, evaluations
    return best_delta, best_cand, evaluations


def best_improving_move(adj: Adj, tour, k: int):
    """Một lượt quét: (delta, tour_mới, evaluations); delta None nếu
    tour đã là cực tiểu cục bộ k-Opt."""
    _check_tour(adj, tour)
    return _scan(adj, list(tour), k, first=False)


def improving_moves(adj: Adj, tour, k: int):
    """Mọi tour kề cải thiện được (để chứng nhận cực tiểu cục bộ độc
    lập với đường đi của k_opt). Chậm, chỉ cho n nhỏ."""
    n = len(tour)
    cur = tour_cost(adj, tour)
    seen = set()
    for kk in range(2, k + 1):
        for cuts in itertools.combinations(range(n), kk):
            segs = []
            for s in range(kk):
                start = (cuts[s] + 1) % n
                end = cuts[(s + 1) % kk]
                seg, x = [], start
                while True:
                    seg.append(tour[x])
                    if x == end:
                        break
                    x = (x + 1) % n
                segs.append(seg)
            for perm in itertools.permutations(range(1, kk)):
                for flips in itertools.product((0, 1), repeat=kk - 1):
                    cand = list(segs[0])
                    for pi, f in zip(perm, flips):
                        cand += segs[pi][::-1] if f else segs[pi]
                    key = tuple(cand)
                    if key in seen or cand == list(tour):
                        continue
                    seen.add(key)
                    if tour_cost(adj, cand) < cur:
                        yield cand


def is_local_optimum(adj: Adj, tour, k: int) -> bool:
    return next(improving_moves(adj, tour, k), None) is None


def k_opt(adj: Adj, tour, k: int, first_improvement: bool = False,
          max_moves: int | None = None) -> KOptResult:
    _check_tour(adj, tour)
    tour = list(tour)
    cur = tour_cost(adj, tour)
    moves = evaluations = passes = 0
    while max_moves is None or moves < max_moves:
        delta, cand, ev = _scan(adj, tour, k, first=first_improvement)
        evaluations += ev
        passes += 1
        if delta is None:
            break
        tour, cur = cand, cur + delta
        moves += 1
    return KOptResult(tour, cur, moves, evaluations, passes)


def escalate(adj: Adj, tour, ks=(2, 3, 4)) -> KOptResult:
    """Chạy k-Opt tăng dần k: chi phí đơn điệu không tăng theo từng
    giai đoạn (khác với nhảy thẳng lên k lớn, đường đi có thể đáp
    xuống cực tiểu cục bộ tệ hơn)."""
    total = KOptResult(list(tour), tour_cost(adj, tour), 0, 0, 0)
    for k in ks:
        r = k_opt(adj, total.tour, k)
        total = KOptResult(r.tour, r.cost, total.moves + r.moves,
                           total.evaluations + r.evaluations,
                           total.passes + r.passes)
    return total


def or_opt(adj: Adj, tour, max_seg: int = 3) -> KOptResult:
    """Dời đoạn liên tục dài 1..max_seg sang vị trí khác (không lật):
    tập con của 3-Opt nhưng lân cận nhỏ hơn nhiều."""
    _check_tour(adj, tour)
    tour = list(tour)
    n = len(tour)
    cur = tour_cost(adj, tour)
    moves = evaluations = passes = 0
    improved = True
    while improved:
        improved = False
        passes += 1
        best = None
        for length in range(1, max_seg + 1):
            for i in range(n):
                seg = [tour[(i + s) % n] for s in range(length)]
                rest = [tour[(i + length + s) % n]
                        for s in range(n - length)]
                for pos in range(n - length + 1):
                    cand = rest[:pos] + seg + rest[pos:]
                    if cand == tour:
                        continue
                    evaluations += 1
                    c = tour_cost(adj, cand)
                    if c < cur and (best is None or c < best[0]):
                        best = (c, cand)
        if best is not None:
            cur, tour = best
            moves += 1
            improved = True
    return KOptResult(tour, cur, moves, evaluations, passes)


# ---------------------------------------------------------------- dựng tour

def nearest_neighbor(adj: Adj, start: int, rng: random.Random) -> list:
    n = len(adj)
    unvisited = set(range(n)) - {start}
    tour = [start]
    while unvisited:
        cur = tour[-1]
        ones = [v for v in unvisited if v in adj[cur]]
        pool = ones if ones else list(unvisited)
        nxt = rng.choice(pool)
        tour.append(nxt)
        unvisited.remove(nxt)
    return tour


def cheapest_insertion(adj: Adj, rng: random.Random) -> list:
    n = len(adj)
    tour = [0, rng.choice([v for v in range(1, n)])]
    rest = [v for v in range(n) if v not in tour]
    rng.shuffle(rest)
    for v in rest:
        best_pos, best_delta = 0, None
        m = len(tour)
        for pos in range(m):
            a, b = tour[pos], tour[(pos + 1) % m]
            delta = (edge_cost(adj, a, v) + edge_cost(adj, v, b)
                     - edge_cost(adj, a, b))
            if best_delta is None or delta < best_delta:
                best_pos, best_delta = pos, delta
        tour.insert(best_pos + 1, v)
    return tour


def greedy_edges(adj: Adj, rng: random.Random) -> list:
    """Xét cạnh theo chi phí tăng dần (cạnh 1 trước, hòa ngẫu nhiên),
    nhận cạnh nếu bậc < 2 và không tạo chu trình con."""
    n = len(adj)
    edges = [(1 if j in adj[i] else 2, rng.random(), i, j)
             for i in range(n) for j in range(i + 1, n)]
    edges.sort()
    degree = [0] * n
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    chosen = [[] for _ in range(n)]
    taken = 0
    for _, _, i, j in edges:
        if degree[i] >= 2 or degree[j] >= 2:
            continue
        if find(i) == find(j) and taken < n - 1:
            continue
        chosen[i].append(j)
        chosen[j].append(i)
        degree[i] += 1
        degree[j] += 1
        parent[find(i)] = find(j)
        taken += 1
        if taken == n:
            break
    tour, prev, cur = [0], None, 0
    while len(tour) < n:
        nxt = chosen[cur][0] if chosen[cur][0] != prev else chosen[cur][1]
        tour.append(nxt)
        prev, cur = cur, nxt
    return tour


# ---------------------------------------------------------------- cận dưới t*

def _components(adj: Adj):
    n = len(adj)
    seen = [False] * n
    comps = []
    for s in range(n):
        if seen[s]:
            continue
        stack, comp = [s], []
        seen[s] = True
        while stack:
            v = stack.pop()
            comp.append(v)
            for w in adj[v]:
                if not seen[w]:
                    seen[w] = True
                    stack.append(w)
        comps.append(comp)
    return comps


def components_bound(adj: Adj) -> int:
    """c thành phần cạnh-1: tour phải rời mỗi thành phần bằng cạnh 2,
    t* >= c (c >= 2)."""
    c = len(_components(adj))
    return c if c >= 2 else 0


def degree_bound(adj: Adj) -> int:
    """Đỉnh bậc d trong đồ thị cạnh-1 đóng góp ít nhất max(0, 2-d)
    đầu cạnh-2 vào tour; mỗi cạnh 2 có 2 đầu."""
    s = sum(max(0, 2 - len(adj[v])) for v in range(len(adj)))
    return (s + 1) // 2


def bipartite_imbalance_bound(adj: Adj):
    """Nếu đồ thị cạnh-1 hai phía: tour có tối đa 2*min(|A|,|B|) cạnh
    cắt (A,B), phần còn lại nằm trong một phía nên là cạnh 2:
    t* >= ||A|-|B||. Lật từng thành phần để tối đa mất cân bằng
    (subset-sum). Trả None nếu có thành phần không hai phía."""
    diffs = []
    for comp in _components(adj):
        color = {comp[0]: 0}
        stack = [comp[0]]
        counts = [0, 0]
        while stack:
            v = stack.pop()
            counts[color[v]] += 1
            for w in adj[v]:
                if w not in color:
                    color[w] = 1 - color[v]
                    stack.append(w)
                elif color[w] == color[v]:
                    return None
        diffs.append(abs(counts[0] - counts[1]))
    reachable = {0}
    for d in diffs:
        reachable = {x + d for x in reachable} | {x - d for x in reachable}
    return max(abs(x) for x in reachable)


def lower_bounds(adj: Adj) -> dict:
    return {
        "components": components_bound(adj),
        "degree": degree_bound(adj),
        "bipartite": bipartite_imbalance_bound(adj),
    }


# ---------------------------------------------------------------- ILS + bẫy

def double_bridge(tour, rng: random.Random) -> list:
    """Kick 4-Opt kinh điển: cắt 4 đoạn A B C D, nối A D C B."""
    n = len(tour)
    a, b, c = sorted(rng.sample(range(1, n), 3))
    return tour[:a] + tour[c:] + tour[b:c] + tour[a:b]


def iterated_local_search(adj: Adj, tour, rng: random.Random,
                          rounds: int, k: int = 2) -> KOptResult:
    best = k_opt(adj, tour, k)
    evaluations, moves = best.evaluations, best.moves
    cur = best
    for _ in range(rounds):
        r = k_opt(adj, double_bridge(cur.tour, rng), k)
        evaluations += r.evaluations
        moves += r.moves
        if r.cost <= cur.cost:
            cur = r
        if r.cost < best.cost:
            best = r
    return KOptResult(best.tour, best.cost, moves, evaluations, rounds + 1)


def hill_climb_trap(n: int, k: int, rng: random.Random,
                    iterations: int = 300):
    """Săn cực tiểu cục bộ tệ của k-Opt với OPT = n cố định: chu
    trình trồng (0-1-...-n-1-0) luôn là cạnh 1; biến là cạnh 1 thừa
    và tour khởi đầu. Mục tiêu: chi phí sau k-Opt từ tour khởi đầu.
    Trả (adj, start_tour, result)."""
    planted = {(i, (i + 1) % n) for i in range(n)}
    planted |= {(b, a) for a, b in list(planted)}
    extra = set()
    for i in range(n):
        for j in range(i + 1, n):
            if (i, j) not in planted and rng.random() < 0.15:
                extra.add((i, j))
    start = random_tour(n, rng)

    def evaluate(extra_set, start_tour):
        adj = graph_from_edges(
            n, [(i, (i + 1) % n) for i in range(n)] + list(extra_set))
        return adj, k_opt(adj, start_tour, k)

    adj, best = evaluate(extra, start)
    best_extra, best_start = set(extra), list(start)
    for _ in range(iterations):
        new_extra, new_start = set(best_extra), list(best_start)
        if rng.random() < 0.7:
            i, j = rng.sample(range(n), 2)
            if i > j:
                i, j = j, i
            if (i, j) in planted:
                continue
            if (i, j) in new_extra:
                new_extra.remove((i, j))
            else:
                new_extra.add((i, j))
        else:
            i, j = rng.sample(range(n), 2)
            new_start[i], new_start[j] = new_start[j], new_start[i]
        adj2, res = evaluate(new_extra, new_start)
        if res.cost >= best.cost:  # chấp nhận cả bước ngang
            adj, best = adj2, res
            best_extra, best_start = new_extra, new_start
    return adj, best_start, best
