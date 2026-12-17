"""Maximum d-clique trên unit disk graph: ball đơn giản thua OPT bao nhiêu
(mô phỏng arXiv:2612.23285).

Paper "Maximum d-Clique in Unit Disk Graphs: A Constant-Factor
Approximation Algorithm for Arbitrary d" (Das & Paul, nộp 2026-12-14):
``d``-clique là tập đỉnh mọi cặp cách nhau tối đa ``d`` trong đồ thị.
Trên đồ thị tổng quát chỉ có xấp xỉ ``O(sqrt(n))`` và khó hơn
``n^{1/2-eps}`` là NP-hard với mọi ``d >= 2`` cố định. Trên unit disk
graph (điểm trên mặt phẳng, cạnh khi khoảng cách Euclid <= 1), thuật
toán đơn giản nhất — trả về ball bán kính ``floor(d/2)`` lớn nhất —
đạt hệ số 13,2 khi ``d`` chẵn và 250,8 khi ``d`` lẻ >= 3; paper còn
cho thuật toán đa thức 13,2 cho mọi ``d >= 2``, chỉ dùng danh sách kề.

Abstract không nêu thuật toán 13,2 cho ``d`` lẻ, nên bản mô phỏng này
không tái hiện nó. Thay vào đó nó đo cơ chế bằng oracle chính xác:

- Oracle branch-and-bound (tô màu tham lam kiểu Tomita) cho clique lớn
  nhất trên lũy thừa đồ thị ``G^d`` — ``d``-clique chính là clique
  trong ``G^d`` — đối chiếu brute-force liệt kê tập con.
- Ball ``floor(d/2)`` của paper, và ba cách sửa tự nhiên: hợp hai ball
  quanh hai tâm kề nhau (chỉ có nghĩa khi ``d`` lẻ), ball
  ``ceil(d/2)`` rồi tỉa xung đột, và mở rộng tham lam (greedy
  expansion) từ ball / từ từng đỉnh trên ``G^d``.
- Họ instance: hai cụm nối chuỗi (bẫy chẵn/lẻ dạng đóng), điểm đều
  ngẫu nhiên nhiều mật độ, vòng tròn, lưới, cụm Gaussian, đường thẳng,
  ``d``-clique trồng + nhiễu, và săn đối kháng bằng hill-climbing trên
  tọa độ điểm.
- Đối chứng đồ thị tổng quát: đồ thị liên thuộc mặt phẳng xạ ảnh hữu
  hạn, nơi tỉ lệ ball tăng như ``sqrt(n)`` — hình học unit disk giết
  chính cấu hình này.
- Chứng nhận cận trên bằng tô màu tham lam của ``G^d``: tỉ lệ chứng
  nhận được so với tỉ lệ thật.

Câu hỏi đo: tỉ lệ thật OPT/|ball| trên instance ngẫu nhiên và đối
kháng xa mốc 13,2/250,8 của paper tới đâu, tính chẵn lẻ của ``d`` đổi
bức tranh thế nào, và cách sửa rẻ nào gỡ được bẫy mà ball thua.
"""

from __future__ import annotations

import itertools
import math
import random
from collections import deque

__all__ = [
    "PAPER_EVEN",
    "PAPER_ODD",
    "adjacency_from_edges",
    "adjacency_from_points",
    "all_pairs_dist",
    "ball",
    "best_ball",
    "brute_force_max_d_clique",
    "ceil_ball_prune",
    "coloring_upper_bound",
    "exact_max_d_clique",
    "expand_greedy",
    "greedy_from_each",
    "hill_climb_ratio",
    "is_d_clique",
    "planted_d_clique",
    "points_clusters",
    "points_grid",
    "points_line",
    "points_ring",
    "points_uniform",
    "power_adjacency",
    "projective_plane_graph",
    "ratio",
    "two_ball",
    "two_cluster_bridge",
]

PAPER_EVEN = 13.2
PAPER_ODD = 250.8

INF = float("inf")


# ---------------------------------------------------------------- đồ thị


def adjacency_from_points(points, radius=1.0):
    """Unit disk graph: cạnh khi khoảng cách Euclid <= radius."""
    n = len(points)
    adj = [set() for _ in range(n)]
    r2 = radius * radius
    for i in range(n):
        xi, yi = points[i]
        for j in range(i + 1, n):
            dx = xi - points[j][0]
            dy = yi - points[j][1]
            if dx * dx + dy * dy <= r2 + 1e-12:
                adj[i].add(j)
                adj[j].add(i)
    return adj


def adjacency_from_edges(n, edges):
    adj = [set() for _ in range(n)]
    for u, v in edges:
        if u == v:
            continue
        adj[u].add(v)
        adj[v].add(u)
    return adj


def all_pairs_dist(adj):
    """BFS từ từng đỉnh; dist[i][j] = INF nếu không liên thông."""
    n = len(adj)
    dist = []
    for s in range(n):
        d = [INF] * n
        d[s] = 0
        q = deque([s])
        while q:
            u = q.popleft()
            for v in adj[u]:
                if d[v] == INF:
                    d[v] = d[u] + 1
                    q.append(v)
        dist.append(d)
    return dist


def is_d_clique(dist, subset, d):
    s = list(subset)
    for i in range(len(s)):
        row = dist[s[i]]
        for j in range(i + 1, len(s)):
            if row[s[j]] > d:
                return False
    return True


def ratio(opt_size, alg_size):
    if alg_size <= 0:
        return INF
    return opt_size / alg_size


# ------------------------------------------------------------------- ball


def ball(dist, center, radius):
    return {v for v, dv in enumerate(dist[center]) if dv <= radius}


def best_ball(dist, d, radius=None):
    """Ball bán kính floor(d/2) lớn nhất (thuật toán đơn giản của paper).

    Mọi cặp trong ball cách nhau <= 2*floor(d/2) <= d nên ball là
    d-clique. Trả (tập đỉnh, tâm).
    """
    if radius is None:
        radius = d // 2
    best, best_center = set(), -1
    for c in range(len(dist)):
        b = ball(dist, c, radius)
        if len(b) > len(best):
            best, best_center = b, c
    return best, best_center


def two_ball(dist, d):
    """Hợp hai ball bán kính floor(d/2) quanh hai tâm đủ gần.

    x trong ball(u), y trong ball(v) thì dist(x, y) <= 2r + dist(u, v),
    nên hợp là d-clique khi dist(u, v) <= d - 2r: bằng 0 khi d chẵn
    (trùng best_ball), bằng 1 khi d lẻ (hai tâm kề nhau). Đây là cách
    sửa rẻ nhất cho phía lẻ; không phải thuật toán của paper.
    """
    r = d // 2
    slack = d - 2 * r
    n = len(dist)
    balls = [ball(dist, c, r) for c in range(n)]
    best = set()
    pairs = 0
    for u in range(n):
        if len(balls[u]) > len(best):
            best = balls[u]
        for v in range(u + 1, n):
            if dist[u][v] <= slack:
                pairs += 1
                union = balls[u] | balls[v]
                if len(union) > len(best):
                    best = union
    return best, pairs


# ------------------------------------------------------------------ oracle


def power_adjacency(dist, d):
    """Bitmask kề của G^d (không gồm chính đỉnh): cạnh khi 0 < dist <= d."""
    n = len(dist)
    masks = []
    for i in range(n):
        mask = 0
        row = dist[i]
        for j in range(n):
            if j != i and row[j] <= d:
                mask |= 1 << j
        masks.append(mask)
    return masks


def exact_max_d_clique(dist, d):
    """Clique lớn nhất trong G^d bằng branch-and-bound tô màu (Tomita).

    Trả (tập đỉnh tối ưu, số nút đệ quy đã thăm).
    """
    n = len(dist)
    if n == 0:
        return set(), 0
    adj = power_adjacency(dist, d)
    best = []
    nodes = 0

    def color_sort(candidates):
        """Tô màu tham lam; trả (đỉnh, màu) tăng dần theo màu."""
        order = []
        uncolored = list(candidates)
        color = 0
        while uncolored:
            color += 1
            rest = []
            class_mask = 0
            for v in uncolored:
                if not (adj[v] & class_mask):
                    order.append((v, color))
                    class_mask |= 1 << v
                else:
                    rest.append(v)
            uncolored = rest
        return order

    def expand(current, candidates):
        nonlocal best, nodes
        nodes += 1
        for v, color in reversed(color_sort(candidates)):
            if len(current) + color <= len(best):
                return
            new_candidates = [u for u in candidates if (adj[v] >> u) & 1]
            current.append(v)
            if new_candidates:
                expand(current, new_candidates)
            elif len(current) > len(best):
                best = list(current)
            current.pop()
            candidates.remove(v)

    expand([], list(range(n)))
    return set(best), nodes


def brute_force_max_d_clique(dist, d):
    """Liệt kê tập con giảm dần cỡ; chỉ dùng đối chiếu n nhỏ."""
    n = len(dist)
    for size in range(n, 0, -1):
        for subset in itertools.combinations(range(n), size):
            if is_d_clique(dist, subset, d):
                return set(subset)
    return set()


def coloring_upper_bound(dist, d):
    """Số màu tô tham lam của G^d (thứ tự bậc giảm dần): cận trên của OPT."""
    n = len(dist)
    adj = power_adjacency(dist, d)
    order = sorted(range(n), key=lambda v: -bin(adj[v]).count("1"))
    color_of = [-1] * n
    for v in order:
        used = {color_of[u] for u in range(n)
                if color_of[u] >= 0 and (adj[v] >> u) & 1}
        c = 0
        while c in used:
            c += 1
        color_of[v] = c
    return (max(color_of) + 1) if n else 0


# ---------------------------------------------------------------- heuristic


def expand_greedy(dist, d, seed=()):
    """Mở rộng tham lam một d-clique hạt giống trên G^d.

    Ứng viên là đỉnh cách mọi đỉnh đã chọn <= d; mỗi bước chọn ứng viên
    có nhiều kề nhất trong tập ứng viên (phá hòa theo chỉ số nhỏ).
    """
    n = len(dist)
    chosen = list(seed)
    chosen_set = set(chosen)
    candidates = {v for v in range(n)
                  if v not in chosen_set
                  and all(dist[v][u] <= d for u in chosen)}
    while candidates:
        def score(v):
            return sum(1 for u in candidates if u != v and dist[v][u] <= d)
        v = max(sorted(candidates), key=score)
        chosen.append(v)
        chosen_set.add(v)
        candidates = {u for u in candidates
                      if u != v and dist[u][v] <= d}
    return set(chosen)


def greedy_from_each(dist, d):
    """expand_greedy từ từng đỉnh đơn lẻ; trả (tập tốt nhất, tổng bước)."""
    best = set()
    for s in range(len(dist)):
        got = expand_greedy(dist, d, seed=(s,))
        if len(got) > len(best):
            best = got
    return best


def ceil_ball_prune(dist, d):
    """Ball bán kính ceil(d/2) lớn nhất, tỉa xung đột, rồi mở rộng.

    Khi d lẻ, ball ceil không còn là d-clique: hai đỉnh ở hai phía đối
    diện cách nhau d+1. Tỉa lặp đỉnh có nhiều xung đột nhất (cặp cách
    nhau > d) cho tới khi khả thi, thử mọi tâm, giữ bản tốt nhất sau
    mở rộng tham lam.
    """
    r = (d + 1) // 2
    best = set()
    for c in range(len(dist)):
        current = ball(dist, c, r)
        while True:
            conflict = {}
            members = sorted(current)
            for i, u in enumerate(members):
                deg = sum(1 for v in members[i + 1:] if dist[u][v] > d)
                deg += sum(1 for v in members[:i] if dist[u][v] > d)
                if deg:
                    conflict[u] = deg
            if not conflict:
                break
            worst = max(sorted(conflict), key=lambda u: conflict[u])
            current.discard(worst)
        got = expand_greedy(dist, d, seed=tuple(sorted(current)))
        if len(got) > len(best):
            best = got
    return best


# ------------------------------------------------------------- họ instance


def points_uniform(rng, n, side):
    return [(rng.uniform(0, side), rng.uniform(0, side)) for _ in range(n)]


def points_clusters(rng, n, centers, spread):
    pts = []
    for i in range(n):
        cx, cy = centers[i % len(centers)]
        pts.append((rng.gauss(cx, spread), rng.gauss(cy, spread)))
    return pts


def points_ring(rng, n, radius, jitter=0.0):
    pts = []
    for i in range(n):
        ang = 2 * math.pi * i / n
        r = radius + (rng.uniform(-jitter, jitter) if jitter else 0.0)
        pts.append((r * math.cos(ang), r * math.sin(ang)))
    return pts


def points_grid(rng, side, spacing=0.9, jitter=0.0):
    pts = []
    for i in range(side):
        for j in range(side):
            x = i * spacing + (rng.uniform(-jitter, jitter) if jitter else 0.0)
            y = j * spacing + (rng.uniform(-jitter, jitter) if jitter else 0.0)
            pts.append((x, y))
    return pts


def points_line(n, spacing=0.95):
    return [(i * spacing, 0.0) for i in range(n)]


def two_cluster_bridge(rng, k, d, spacing=0.95, jitter=0.02):
    """Hai cụm k điểm ở hai đầu chuỗi dài d bước: bẫy chẵn/lẻ dạng đóng.

    Cụm A quanh x=0, cụm B quanh x=d*spacing, điểm chuỗi đơn lẻ ở
    spacing, 2*spacing, ..., (d-1)*spacing. Mọi cặp A-B cách đúng d
    bước nên toàn bộ 2k + (d-1) điểm là d-clique. Ball floor(d/2):
    d chẵn tâm giữa chuỗi phủ cả hai cụm (tỉ lệ 1); d lẻ mọi ball phủ
    tối đa một cụm (tỉ lệ tiến tới 2 khi k lớn).
    """
    pts = []
    for _ in range(k):
        pts.append((rng.uniform(-jitter, jitter),
                    rng.uniform(-jitter, jitter)))
    for i in range(1, d):
        pts.append((i * spacing, 0.0))
    for _ in range(k):
        pts.append((d * spacing + rng.uniform(-jitter, jitter),
                    rng.uniform(-jitter, jitter)))
    return pts


def planted_d_clique(rng, k, noise, side):
    """k điểm trong đĩa bán kính 0,4 (clique thật) + nhiễu đều trên hộp."""
    pts = []
    for _ in range(k):
        ang = rng.uniform(0, 2 * math.pi)
        r = 0.4 * math.sqrt(rng.random())
        pts.append((side / 2 + r * math.cos(ang),
                    side / 2 + r * math.sin(ang)))
    pts.extend(points_uniform(rng, noise, side))
    return pts


def projective_plane_graph(q):
    """Đồ thị liên thuộc mặt phẳng xạ ảnh bậc q (q nguyên tố).

    Đỉnh: điểm và đường thẳng của PG(2, q), cạnh khi liên thuộc.
    Mọi cặp điểm có đúng một đường qua cả hai nên tập điểm là
    2-clique cỡ q^2+q+1, trong khi ball bán kính 1 lớn nhất chỉ có
    q+2 đỉnh: tỉ lệ ~ q ~ sqrt(n). Đây là cấu hình đồ thị tổng quát
    mà hình học unit disk không cho phép.
    """
    def normalized(v):
        for x in v:
            if x % q:
                inv = pow(x, -1, q)
                return tuple((c * inv) % q for c in v)
        return None

    reps = []
    seen = set()
    for a in range(q):
        for b in range(q):
            for c in range(q):
                if a == b == c == 0:
                    continue
                rep = normalized((a, b, c))
                if rep not in seen:
                    seen.add(rep)
                    reps.append(rep)
    m = len(reps)  # q^2 + q + 1 điểm, cũng là số đường
    edges = []
    for i, p in enumerate(reps):
        for j, line in enumerate(reps):
            if sum(p[t] * line[t] for t in range(3)) % q == 0:
                edges.append((i, m + j))
    return adjacency_from_edges(2 * m, edges), m


# ------------------------------------------------------------ săn đối kháng


def hill_climb_ratio(rng, n, d, side, steps, step_size=0.25):
    """Leo đồi trên tọa độ điểm để tối đa OPT/|ball| (oracle mỗi bước).

    Di chuyển một điểm ngẫu nhiên theo Gaussian, giữ nếu tỉ lệ không
    giảm. Trả (tỉ lệ tốt nhất, điểm tốt nhất, số lần đánh giá oracle).
    """
    points = points_uniform(rng, n, side)

    def evaluate(pts):
        dist = all_pairs_dist(adjacency_from_points(pts))
        opt, _ = exact_max_d_clique(dist, d)
        got, _ = best_ball(dist, d)
        return ratio(len(opt), len(got))

    current = evaluate(points)
    evals = 1
    best_points = list(points)
    for _ in range(steps):
        i = rng.randrange(n)
        trial = list(points)
        trial[i] = (min(max(points[i][0] + rng.gauss(0, step_size), 0.0), side),
                    min(max(points[i][1] + rng.gauss(0, step_size), 0.0), side))
        value = evaluate(trial)
        evals += 1
        if value >= current:
            points, current = trial, value
            if value > ratio(1, 1) and value >= current:
                best_points = list(points)
    return current, best_points, evals
