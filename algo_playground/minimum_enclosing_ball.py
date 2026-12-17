"""Minimum enclosing ball: ngưỡng streaming 2/sqrt(e) và các bản tóm tắt rẻ.

Mô phỏng cơ chế của arXiv:2612.12054 ("Minimum Enclosing Balls in High
Dimensions: Optimal Approximation Across Models", Giliberti, Hajiaghayi &
Monemizadeh, nộp 2026-12-07, sửa 2026-12-09): quả cầu bao nhỏ nhất (MEB)
của một tập điểm trong R^d; trong mô hình streaming một lượt và sliding
window, ngưỡng xấp xỉ tối ưu là 2/sqrt(e) ~= 1,213061 với bộ nhớ tuyến
tính theo chiều, và dưới ngưỡng đó mọi thuật toán ngẫu nhiên cần bộ nhớ
đa thức — kể cả khi chỉ ước lượng bán kính. Fully dynamic đạt cùng hệ số
với update O(d eps^-3 log n).

Abstract không nêu construction nên module này không tái hiện thuật toán
của paper; thay vào đó đo các bản tóm tắt cổ điển so với hai mốc
(1+sqrt(2))/2 ~= 1,207 (cận dưới cũ) và 2/sqrt(e) ~= 1,213:

- oracle chính xác bằng liệt kê tập con tối đa d+1 điểm: MEB luôn xác
  định bởi <= d+1 điểm trên biên, tâm nằm trong bao lồi của chúng;
  circumball của tập con giải bằng hệ Gram, kiểm tra barycentric >= 0
  và bao hết mọi điểm;
- Badoiu-Clarkson offline (dịch tâm về điểm xa nhất, bước 1/(t+1)) —
  hội tụ tỉ lệ 1 + O(1/t) trên các họ kiểm, đếm số vòng tới (1+eps);
- streaming O(d) bộ nhớ: expand-ball tăng dần kiểu Ritter (điểm ngoài
  thì nới bán kính thành (R+dist)/2, tổng quát hóa hệ số alpha), tâm
  trung bình chạy, BC chỉ bước khi điểm nằm ngoài, bước cố định;
- tóm tắt mergeable: hợp hai quả cầu bằng quả cầu nhỏ nhất chứa cả hai
  (binary counter theo khối) — lỗi hợp thành qua các tầng merge;
- coreset farthest-point sampling offline và bản online theo ngưỡng
  tau, reservoir sampling, ước lượng bán kính bằng moment bậc hai;
- sliding window: expand không bao giờ co lại khi cụm trôi, bản theo
  khối bỏ khối cũ; xóa điểm support làm bán kính tối ưu sụt trong khi
  tâm lười biếng giữ nguyên;
- họ cấu hình dạng đóng: simplex đều (chặt bound Jung), cross-polytope,
  vòng tròn thứ tự góc (bẫy thứ tự cho expand), hai cực trị + trùng lặp
  tại gốc (bẫy cho moment/reservoir).

Giới hạn: oracle liệt kê chỉ cho n nhỏ (tập con <= d+1); tỉ lệ quy mô
lớn lấy R_opt dạng đóng của họ cấu trúc hoặc BC chạy dài làm mốc xấp xỉ
trên. Đây là đo cơ chế của các bản tóm tắt cổ điển, không phải kiểm
chứng cận dưới đa thức bộ nhớ của paper.
"""

from __future__ import annotations

import itertools
import math
import random

__all__ = [
    "STREAMING_THRESHOLD",
    "OLD_LOWER_BOUND",
    "dist",
    "radius_of",
    "circumball",
    "exact_meb",
    "badoiu_clarkson",
    "bc_iterations_to",
    "stream_expand",
    "stream_mean",
    "stream_bc_outside",
    "stream_fixed_step",
    "ball_of_balls",
    "mergeable_balls",
    "farthest_point_sample",
    "online_threshold_sample",
    "reservoir_sample",
    "moment_radius_estimate",
    "sliding_window_blocks",
    "simplex_points",
    "cross_polytope_points",
    "circle_points",
    "sphere_points",
    "gaussian_points",
    "jung_ratio",
    "loglog_slope",
]

STREAMING_THRESHOLD = 2.0 / math.sqrt(math.e)  # ~1.213061
OLD_LOWER_BOUND = (1.0 + math.sqrt(2.0)) / 2.0  # ~1.207107

_EPS = 1e-9


def dist(a, b):
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


def radius_of(center, points):
    """Bán kính nhỏ nhất của quả cầu tâm ``center`` bao hết ``points``."""
    return max(dist(center, p) for p in points)


def _solve_linear(A, b):
    """Giải hệ vuông bằng khử Gauss-Jordan; None nếu suy biến."""
    n = len(b)
    M = [list(A[i]) + [b[i]] for i in range(n)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(M[r][col]))
        if abs(M[piv][col]) < 1e-12:
            return None
        M[col], M[piv] = M[piv], M[col]
        for r in range(n):
            if r != col:
                f = M[r][col] / M[col][col]
                for cc in range(col, n + 1):
                    M[r][cc] -= f * M[col][cc]
    return [M[i][n] / M[i][i] for i in range(n)]


def circumball(subset):
    """Quả cầu qua mọi điểm của ``subset``, tâm trong affine hull của chúng.

    Trả (center, radius, barycentric) hoặc None nếu các điểm phụ thuộc
    affine. Với c = p0 + sum a_i (p_i - p0), điều kiện cách đều cho hệ
    Gram 2 (p_i-p0).(p_j-p0) a_j = |p_i-p0|^2.
    """
    p0 = subset[0]
    d = len(p0)
    k = len(subset) - 1
    if k == 0:
        return list(p0), 0.0, [1.0]
    vecs = [[subset[i][j] - p0[j] for j in range(d)] for i in range(1, len(subset))]
    A = [[2.0 * sum(vecs[i][j] * vecs[m][j] for j in range(d)) for m in range(k)]
         for i in range(k)]
    b = [sum(x * x for x in vecs[i]) for i in range(k)]
    a = _solve_linear(A, b)
    if a is None:
        return None
    center = [p0[j] + sum(a[i] * vecs[i][j] for i in range(k)) for j in range(d)]
    barycentric = [1.0 - sum(a)] + list(a)
    return center, dist(center, p0), barycentric


def exact_meb(points):
    """MEB chính xác bằng liệt kê tập con <= d+1 điểm. Oracle cho n nhỏ.

    Trả (center, radius, support_indices). Tâm tối ưu nằm trong bao lồi
    của tối đa d+1 điểm biên (Carathéodory), nên chỉ cần xét circumball
    của các tập con có barycentric không âm và bao hết mọi điểm.
    """
    pts = [tuple(p) for p in points]
    d = len(pts[0])
    best = None
    for k in range(1, min(d + 1, len(pts)) + 1):
        for idx in itertools.combinations(range(len(pts)), k):
            got = circumball([pts[i] for i in idx])
            if got is None:
                continue
            center, radius, bary = got
            if min(bary) < -1e-9:
                continue
            if radius_of(center, pts) <= radius + 1e-9:
                if best is None or radius < best[1] - 1e-12:
                    best = (center, radius, idx)
    return best


def badoiu_clarkson(points, iterations):
    """Badoiu-Clarkson offline: mỗi vòng dịch tâm về điểm xa nhất.

    Bước 1/(t+1) ở vòng t (t từ 1). Trả (center, radius) với radius là
    khoảng cách thật tới điểm xa nhất, không phải ước lượng nội bộ.
    """
    pts = [tuple(p) for p in points]
    center = list(pts[0])
    for t in range(1, iterations + 1):
        far = max(pts, key=lambda p: dist(center, p))
        center = [center[j] + (far[j] - center[j]) / (t + 1) for j in range(len(center))]
    return center, radius_of(center, pts)


def bc_iterations_to(points, r_opt, eps, max_iterations=200000, check_every=1):
    """Số vòng BC đầu tiên (theo lưới check_every) đạt tỉ lệ <= 1+eps."""
    pts = [tuple(p) for p in points]
    center = list(pts[0])
    for t in range(1, max_iterations + 1):
        far = max(pts, key=lambda p: dist(center, p))
        center = [center[j] + (far[j] - center[j]) / (t + 1) for j in range(len(center))]
        if t % check_every == 0 and radius_of(center, pts) <= (1.0 + eps) * r_opt:
            return t
    return None


def stream_expand(points, alpha=0.5):
    """Streaming một lượt O(d): quả cầu chỉ nới ra khi điểm nằm ngoài.

    Điểm cách tâm ``dd > R``: dịch tâm về phía điểm một đoạn
    alpha*(dd-R) và đặt R' = max(R + alpha*(dd-R), dd - alpha*(dd-R))
    để vẫn bao hết. alpha=1/2 là bản Ritter tăng dần cổ điển (R' =
    (R+dd)/2); alpha khác giữ nguyên tính bao nhưng đổi hình học tâm.
    """
    pts = [tuple(p) for p in points]
    center = list(pts[0])
    radius = 0.0
    for p in pts[1:]:
        dd = dist(center, p)
        if dd > radius:
            step = alpha * (dd - radius)
            center = [center[j] + (p[j] - center[j]) * step / dd
                      for j in range(len(center))]
            radius = max(radius + step, dd - step)
    return center, radius


def stream_mean(points):
    """Tâm = trung bình chạy của mọi điểm đã thấy (bộ nhớ O(d))."""
    pts = [tuple(p) for p in points]
    center = [0.0] * len(pts[0])
    for i, p in enumerate(pts):
        center = [center[j] + (p[j] - center[j]) / (i + 1) for j in range(len(center))]
    return center


def stream_bc_outside(points):
    """BC một lượt: chỉ bước 1/(t+1) về điểm khi nó nằm ngoài quả cầu hiện tại.

    t đếm số lần bước, không phải số điểm đã thấy. Trả tâm; bán kính
    thật phải đo lại trên toàn bộ tập (streaming không giữ điểm cũ).
    """
    pts = [tuple(p) for p in points]
    center = list(pts[0])
    radius = 0.0
    steps = 0
    for p in pts[1:]:
        dd = dist(center, p)
        if dd > radius:
            steps += 1
            center = [center[j] + (p[j] - center[j]) / (steps + 1)
                      for j in range(len(center))]
            radius = max(radius, dist(center, p))
    return center


def stream_fixed_step(points, eta):
    """Dịch tâm một tỉ lệ eta cố định về mỗi điểm đến (EMA của vị trí)."""
    pts = [tuple(p) for p in points]
    center = list(pts[0])
    for p in pts[1:]:
        center = [center[j] + eta * (p[j] - center[j]) for j in range(len(center))]
    return center


def ball_of_balls(c1, r1, c2, r2):
    """Quả cầu nhỏ nhất chứa hai quả cầu cho trước (hợp tóm tắt mergeable)."""
    d = dist(c1, c2)
    if d + r2 <= r1:
        return list(c1), r1
    if d + r1 <= r2:
        return list(c2), r2
    radius = (d + r1 + r2) / 2.0
    if d == 0:
        return list(c1), radius
    t = (radius - r1) / d
    return [c1[j] + t * (c2[j] - c1[j]) for j in range(len(c1))], radius


def mergeable_balls(points, block=1):
    """Binary counter: mỗi khối một quả cầu expand, hợp theo tầng 2^k.

    Bộ nhớ O(d log(n/block)) quả cầu trong lúc chạy. Trả (center, radius,
    peak_balls) sau khi hợp mọi quả cầu còn lại.
    """
    pts = [tuple(p) for p in points]
    stack = []  # (level, center, radius)
    peak = 0
    for i in range(0, len(pts), block):
        chunk = pts[i:i + block]
        if len(chunk) == 1:
            center, radius = list(chunk[0]), 0.0
        else:
            center, radius = stream_expand(chunk)
        level = 0
        while stack and stack[-1][0] == level:
            _, c2, r2 = stack.pop()
            center, radius = ball_of_balls(c2, r2, center, radius)
            level += 1
        stack.append((level, center, radius))
        peak = max(peak, len(stack))
    center, radius = stack[0][1], stack[0][2]
    for _, c2, r2 in stack[1:]:
        center, radius = ball_of_balls(center, radius, c2, r2)
    return center, radius, peak


def farthest_point_sample(points, k):
    """Greedy farthest-point sampling (k-center 2-xấp xỉ) làm coreset."""
    pts = [tuple(p) for p in points]
    selected = [pts[0]]
    mind = [dist(p, pts[0]) for p in pts]
    for _ in range(min(k, len(pts)) - 1):
        i = max(range(len(pts)), key=lambda i: mind[i])
        selected.append(pts[i])
        mind = [min(mind[j], dist(pts[j], pts[i])) for j in range(len(pts))]
    return selected


def online_threshold_sample(points, tau):
    """Coreset online: giữ điểm nếu cách mọi điểm đã giữ hơn tau.

    Không biết trước thang đo nên tau cố định: tau nhỏ giữ gần hết,
    tau lớn bỏ sót cực trị. Trả danh sách điểm đã giữ theo thứ tự đến.
    """
    kept = []
    for p in points:
        p = tuple(p)
        if all(dist(p, q) > tau for q in kept):
            kept.append(p)
    return kept


def reservoir_sample(points, k, rng):
    """Reservoir sampling cổ điển: mẫu đều k điểm trong một lượt."""
    reservoir = []
    for i, p in enumerate(points):
        if i < k:
            reservoir.append(tuple(p))
        else:
            j = rng.randint(0, i)
            if j < k:
                reservoir[j] = tuple(p)
    return reservoir


def moment_radius_estimate(points):
    """Ước lượng bán kính từ moment: sqrt(mean |p - mean|^2).

    Luôn <= R_opt (vì max >= trung bình bình phương quanh mọi tâm, và
    mean cực tiểu hóa trung bình đó), nhưng có thể nhỏ hơn tùy ý khi
    cực trị hiếm bị trùng lặp tại tâm pha loãng.
    """
    pts = [tuple(p) for p in points]
    center = stream_mean(pts)
    return math.sqrt(sum(dist(p, center) ** 2 for p in pts) / len(pts))


def sliding_window_blocks(points, window, block):
    """Sliding window theo khối: mỗi khối một quả cầu expand, bỏ khối cũ.

    Trả (center, radius, n_balls) cho ``window`` điểm cuối; các khối
    giao với cửa sổ được hợp bằng ball_of_balls (khối biên có thể chứa
    điểm đã hết hạn — đó là giá của tóm tắt theo khối).
    """
    pts = [tuple(p) for p in points]
    balls = []
    for i in range(0, len(pts), block):
        chunk = pts[i:i + block]
        if len(chunk) == 1:
            center, radius = list(chunk[0]), 0.0
        else:
            center, radius = stream_expand(chunk)
        balls.append((i, center, radius))
    start = len(pts) - window
    selected = [b for b in balls if b[0] + block > start]
    center, radius = selected[0][1], selected[0][2]
    for _, c2, r2 in selected[1:]:
        center, radius = ball_of_balls(center, radius, c2, r2)
    return center, radius, len(selected)


def simplex_points(d):
    """d+1 đỉnh simplex đều cạnh sqrt(2) trong R^(d+1): các vector e_i.

    R_opt = sqrt(d/(d+1)), đường kính sqrt(2): tỉ lệ R_opt/D =
    sqrt(d/(2(d+1))) chạm bound Jung.
    """
    points = []
    for i in range(d + 1):
        p = [0.0] * (d + 1)
        p[i] = 1.0
        points.append(tuple(p))
    return points


def cross_polytope_points(d):
    """2d điểm +-e_i trong R^d; R_opt = 1, tâm gốc tọa độ."""
    points = []
    for i in range(d):
        for s in (1.0, -1.0):
            p = [0.0] * d
            p[i] = s
            points.append(tuple(p))
    return points


def circle_points(n, order="angular"):
    """n điểm trên vòng tròn đơn vị; order: angular / even-odd / shuffled."""
    points = [(math.cos(2 * math.pi * i / n), math.sin(2 * math.pi * i / n))
              for i in range(n)]
    if order == "even-odd":
        return points[::2] + points[1::2]
    if order == "shuffled":
        random.Random(12345).shuffle(points)
        return points
    return points


def sphere_points(n, d, rng, order="random"):
    """n điểm đều trên mặt cầu đơn vị R^d (R_opt <= 1, gần 1 khi n lớn)."""
    points = []
    for _ in range(n):
        v = [rng.gauss(0.0, 1.0) for _ in range(d)]
        norm = math.sqrt(sum(x * x for x in v))
        points.append(tuple(x / norm for x in v))
    if order == "sorted-x":
        points.sort(key=lambda p: p[0])
    return points


def gaussian_points(n, d, rng):
    return [tuple(rng.gauss(0.0, 1.0) for _ in range(d)) for _ in range(n)]


def jung_ratio(d):
    """Bound Jung: R_opt / D <= sqrt(d / (2(d+1))) trong R^d."""
    return math.sqrt(d / (2.0 * (d + 1)))


def loglog_slope(xs, ys):
    """Dốc hồi quy tuyến tính của log(y) theo log(x)."""
    lx = [math.log(x) for x in xs]
    ly = [math.log(y) for y in ys]
    mx = sum(lx) / len(lx)
    my = sum(ly) / len(ly)
    num = sum((a - mx) * (b - my) for a, b in zip(lx, ly))
    den = sum((a - mx) ** 2 for a in lx)
    return num / den
