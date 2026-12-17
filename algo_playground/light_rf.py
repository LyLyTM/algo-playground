"""lightRF: tìm điểm chia CART bằng tối ưu liên tục thay quét exhaustive
(mô phỏng arXiv:2612.10101).

Paper "lightRF: Accelerating Random Forests with Continuous Optimization"
(Swaminathan, Basu, nộp 2026-12-06) thay quét exhaustive mọi điểm chia
CART ở node lớn bằng gradient descent trên một xấp xỉ trơn của tiêu chí
chia. Nền lý thuyết: tối ưu tiêu chí chia tương đương ước lượng một
change-point trong trung bình bằng thống kê CUSUM; split fraction tìm
được là ước lượng nhất quán của change fraction thật và gain chuẩn hóa
tiến tới gain của exhaustive search khi mẫu lớn. Tác giả báo runtime
giảm 45–82% so ranger, 64–98% so randomForest, hiệu năng dự đoán tương
đương (số liệu tác giả, chưa tự tái lập ở đây).

Abstract không nêu dạng xấp xỉ trơn cụ thể, nên bản mô phỏng này dựng
surrogate tự nhiên nhất — soft-split sigmoid — và đo cơ chế bằng oracle
chính xác trên bài toán một feature, một change-point:

- Dữ liệu: ``x ~ Uniform[0,1]``, ``y = mu(x) + nhiễu`` với ``mu`` bậc
  thang tại ``tau`` (cùng các biến thể bump hai change-point, dốc tuyến
  tính, null, đổi phương sai). Gain CART hồi quy của ngưỡng ``t`` là
  giảm SSE: ``G(t) = S_L^2/n_L + S_R^2/n_R - S^2/n``.
- Oracle: quét exhaustive mọi ngưỡng giữa hai ``x`` kề nhau (prefix
  sums sau sort), gain tối ưu chính xác, đếm số candidate.
- Soft-split: trọng số trái ``w_i = sigmoid((t - x_i)/h)``, gain trơn
  cùng công thức với ``W = sum w_i``, ``A = sum w_i y_i``. Gradient
  giải tích một lượt quét; gradient ascent momentum + backtracking.
  Khi ``h -> 0`` gain trơn tiến về gain cứng tại ``t``.
- Chi phí đếm bằng "point evaluation": exhaustive tốn ~n candidate
  O(1) sau sort; mỗi lượt gradient tốn n phép sigmoid. Đây là chỗ
  trung thực quan trọng: GD trên toàn bộ dữ liệu *đắt hơn* exhaustive
  theo số phép tính, chỉ thắng khi đi kèm subsample (m << n) hoặc
  binning (B bin đủ thống kê) — đúng tinh thần "node lớn" của paper,
  nơi hằng số/vector hóa và việc tránh sort từng feature mới là nguồn
  tăng tốc thật.

Mọi tỉ số gain đều là gain cứng tại ngưỡng GD tìm được chia cho gain
exhaustive tối ưu trên cùng dữ liệu đầy đủ.
"""

import math
import random


def _sigmoid(z):
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


def _validate(xs, ys):
    if len(xs) != len(ys):
        raise ValueError("xs và ys phải cùng độ dài")
    if len(xs) < 2:
        raise ValueError("cần ít nhất 2 điểm")


def hard_gain(xs, ys, t):
    """Gain CART cứng tại ngưỡng t (trái: x < t). 0 nếu một phía rỗng."""
    _validate(xs, ys)
    sl = 0.0
    nl = 0
    tot = 0.0
    for x, y in zip(xs, ys):
        tot += y
        if x < t:
            sl += y
            nl += 1
    n = len(ys)
    if nl == 0 or nl == n:
        return 0.0
    return sl * sl / nl + (tot - sl) ** 2 / (n - nl) - tot * tot / n


def exhaustive_split(xs, ys, min_leaf=1):
    """Oracle: quét mọi ngưỡng ứng viên, trả (t*, gain*, số candidate).

    t* là trung điểm hai x kề nhau quanh điểm chia tối ưu; gain* chính
    xác theo prefix sums. Hòa thì lấy ngưỡng nhỏ nhất.
    """
    _validate(xs, ys)
    if min_leaf < 1:
        raise ValueError("min_leaf >= 1")
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    sx = [xs[i] for i in order]
    sy = [ys[i] for i in order]
    n = len(sx)
    tot = sum(sy)
    best_t = None
    best_gain = 0.0
    sl = 0.0
    candidates = 0
    for k in range(n - 1):
        sl += sy[k]
        if sx[k] == sx[k + 1]:
            continue
        nl = k + 1
        nr = n - nl
        if nl < min_leaf or nr < min_leaf:
            continue
        candidates += 1
        gain = sl * sl / nl + (tot - sl) ** 2 / nr - tot * tot / n
        if gain > best_gain:
            best_gain = gain
            best_t = 0.5 * (sx[k] + sx[k + 1])
    return best_t, best_gain, candidates


def soft_gain_grad(xs, ys, t, h):
    """Gain trơn chuẩn hóa G/n và đạo hàm d(G/n)/dt, một lượt quét.

    Chuẩn hóa theo n để learning rate không phụ thuộc cỡ mẫu.
    """
    _validate(xs, ys)
    if h <= 0:
        raise ValueError("h > 0")
    n = len(ys)
    tot = sum(ys)
    W = A = Wp = Ap = 0.0
    for x, y in zip(xs, ys):
        w = _sigmoid((t - x) / h)
        dw = w * (1.0 - w) / h
        W += w
        A += w * y
        Wp += dw
        Ap += dw * y
    if W < 1e-9 or n - W < 1e-9:
        return -1e18, 0.0
    gain = A * A / W + (tot - A) ** 2 / (n - W) - tot * tot / n
    d_gain = (
        2.0 * A * Ap / W
        - A * A * Wp / (W * W)
        - 2.0 * (tot - A) * Ap / (n - W)
        + (tot - A) ** 2 * Wp / (n - W) ** 2
    )
    return gain / n, d_gain / n


def _gd_core(gain_grad, t0, lo, hi, lr=0.5, momentum=0.9, max_steps=300):
    """Gradient ascent momentum + backtracking trên gain chuẩn hóa.

    gain_grad(t) -> (gain, grad). Trả (t, số lượt đánh giá).
    """
    t = min(hi, max(lo, t0))
    gain, grad = gain_grad(t)
    evals = 1
    velocity = 0.0
    for _ in range(max_steps):
        velocity = momentum * velocity + lr * grad
        step = max(-0.25 * (hi - lo), min(0.25 * (hi - lo), velocity))
        t2 = min(hi, max(lo, t + step))
        gain2, grad2 = gain_grad(t2)
        evals += 1
        if gain2 < gain - 1e-12:
            velocity = 0.0
            lr *= 0.5
            if lr < 1e-8:
                break
            continue
        done = abs(t2 - t) < 1e-8 * (hi - lo)
        t, gain, grad = t2, gain2, grad2
        if done:
            break
    return t, evals


def gd_split(xs, ys, t0=0.5, h=0.02, lr=0.5, momentum=0.9, max_steps=300):
    """Tìm ngưỡng bằng GD trên soft-split. Trả (t, point_evaluations).

    point_evaluations = số lượt quét x n (mỗi lượt n phép sigmoid).
    """
    _validate(xs, ys)
    lo, hi = min(xs), max(xs)
    if hi <= lo:
        raise ValueError("x hằng số, không có điểm chia")
    span = hi - lo
    t, evals = _gd_core(
        lambda tt: soft_gain_grad(xs, ys, tt, h * span),
        lo + t0 * span,
        lo + 0.001 * span,
        lo + 0.999 * span,
        lr=lr * span,
        momentum=momentum,
        max_steps=max_steps,
    )
    return t, evals * len(xs)


def gd_split_multistart(xs, ys, starts, h=0.02):
    """GD từ nhiều điểm khởi đầu, chọn theo gain cứng. Trả (t, gain, evals)."""
    best_t, best_gain, total_evals = None, -1.0, 0
    for t0 in starts:
        t, evals = gd_split(xs, ys, t0=t0, h=h)
        total_evals += evals
        gain = hard_gain(xs, ys, t)
        if gain > best_gain:
            best_t, best_gain = t, gain
    return best_t, best_gain, total_evals


def subsample_gd_split(xs, ys, m, rng, t0=0.5, h=0.02):
    """GD trên subsample m điểm. Trả (t, point_evaluations)."""
    _validate(xs, ys)
    if m < 2:
        raise ValueError("m >= 2")
    if m >= len(xs):
        return gd_split(xs, ys, t0=t0, h=h)
    idx = rng.sample(range(len(xs)), m)
    sx = [xs[i] for i in idx]
    sy = [ys[i] for i in idx]
    return gd_split(sx, sy, t0=t0, h=h)


def bin_data(xs, ys, bins):
    """Gom thành `bins` bin đều trên [min x, max x]: (tâm, count, tổng y)."""
    _validate(xs, ys)
    if bins < 2:
        raise ValueError("bins >= 2")
    lo, hi = min(xs), max(xs)
    if hi <= lo:
        raise ValueError("x hằng số, không có điểm chia")
    span = hi - lo
    counts = [0] * bins
    sums = [0.0] * bins
    for x, y in zip(xs, ys):
        b = min(bins - 1, int((x - lo) / span * bins))
        counts[b] += 1
        sums[b] += y
    centers = [lo + (b + 0.5) * span / bins for b in range(bins)]
    return centers, counts, sums


def _soft_gain_grad_weighted(centers, counts, sums, t, h):
    n = sum(counts)
    tot = sum(sums)
    W = A = Wp = Ap = 0.0
    for c, k, s in zip(centers, counts, sums):
        if k == 0:
            continue
        w = _sigmoid((t - c) / h)
        dw = w * (1.0 - w) / h
        W += k * w
        A += w * s
        Wp += k * dw
        Ap += dw * s
    if W < 1e-9 or n - W < 1e-9:
        return -1e18, 0.0
    gain = A * A / W + (tot - A) ** 2 / (n - W) - tot * tot / n
    d_gain = (
        2.0 * A * Ap / W
        - A * A * Wp / (W * W)
        - 2.0 * (tot - A) * Ap / (n - W)
        + (tot - A) ** 2 * Wp / (n - W) ** 2
    )
    return gain / n, d_gain / n


def binned_gd_split(xs, ys, bins, t0=0.5, h=0.02):
    """GD trên dữ liệu đã bin. Trả (t, point_evaluations).

    point_evaluations đếm n cho lượt binning + số lượt quét x bins.
    """
    centers, counts, sums = bin_data(xs, ys, bins)
    lo, hi = centers[0], centers[-1]
    span = hi - lo
    t, evals = _gd_core(
        lambda tt: _soft_gain_grad_weighted(centers, counts, sums, tt, h * span),
        lo + t0 * span,
        lo + 0.001 * span,
        lo + 0.999 * span,
        lr=0.5 * span,
    )
    return t, len(xs) + evals * bins


def pick_feature(features, ys, method="exhaustive", rng=None, m=250, h=0.02):
    """Chọn feature theo gain: exhaustive / gd / subsample.

    Trả (chỉ số feature được chọn, gain cứng tại ngưỡng của nó trên dữ
    liệu đầy đủ, tổng point_evaluations). Với subsample, feature được
    chọn theo gain trên subsample (đây là chỗ winner's curse cắn).
    """
    if not features:
        raise ValueError("cần ít nhất một feature")
    best_j, best_score, best_gain, total_evals = None, None, 0.0, 0
    for j, xs in enumerate(features):
        if method == "exhaustive":
            _, gain, candidates = exhaustive_split(xs, ys)
            score, full_gain, evals = gain, gain, candidates
        elif method == "gd":
            t, evals = gd_split(xs, ys, h=h)
            full_gain = hard_gain(xs, ys, t)
            score = full_gain
        elif method == "subsample":
            if rng is None:
                raise ValueError("subsample cần rng")
            idx = rng.sample(range(len(ys)), min(m, len(ys)))
            sx = [xs[i] for i in idx]
            sy = [ys[i] for i in idx]
            t, evals = gd_split(sx, sy, h=h)
            score = hard_gain(sx, sy, t)
            full_gain = hard_gain(xs, ys, t)
        else:
            raise ValueError(f"method lạ: {method}")
        total_evals += evals
        if best_score is None or score > best_score:
            best_j, best_score, best_gain = j, score, full_gain
    return best_j, best_gain, total_evals


def population_gain(t, tau, jump):
    """Gain quần thể chuẩn hóa (mỗi điểm) của bậc thang jump tại tau,
    x đều [0,1], ngưỡng t: dạng đóng, cực đại tại t=tau."""
    if not (0.0 < t < 1.0):
        return 0.0
    # E[y 1{x<t}] và E[y]: mu = jump * 1{x>=tau}
    left_mass = jump * max(0.0, t - tau)
    total = jump * (1.0 - tau)
    return left_mass * left_mass / t + (total - left_mass) ** 2 / (1.0 - t) - total * total


def gen_step(n, tau=0.4, jump=1.0, sigma=1.0, rng=None):
    rng = rng or random.Random(0)
    xs = [rng.random() for _ in range(n)]
    ys = [(jump if x >= tau else 0.0) + rng.gauss(0.0, sigma) for x in xs]
    return xs, ys


def gen_bump(n, lo=0.3, width=0.3, jump=1.5, sigma=1.0, rng=None):
    """Hai change-point: mu = jump trên [lo, lo+width), 0 ngoài."""
    rng = rng or random.Random(0)
    xs = [rng.random() for _ in range(n)]
    ys = [
        (jump if lo <= x < lo + width else 0.0) + rng.gauss(0.0, sigma)
        for x in xs
    ]
    return xs, ys


def gen_slope(n, slope=2.0, sigma=0.5, rng=None):
    rng = rng or random.Random(0)
    xs = [rng.random() for _ in range(n)]
    ys = [slope * x + rng.gauss(0.0, sigma) for x in xs]
    return xs, ys


def gen_null(n, sigma=1.0, rng=None):
    rng = rng or random.Random(0)
    xs = [rng.random() for _ in range(n)]
    ys = [rng.gauss(0.0, sigma) for _ in xs]
    return xs, ys


def gen_variance_change(n, tau=0.4, ratio=3.0, sigma=1.0, rng=None):
    """Trung bình không đổi, độ lệch chuẩn nhân `ratio` sau tau."""
    rng = rng or random.Random(0)
    xs = [rng.random() for _ in range(n)]
    ys = [rng.gauss(0.0, sigma * (ratio if x >= tau else 1.0)) for x in xs]
    return xs, ys


def gain_ratio(xs, ys, t):
    """Gain cứng tại t / gain exhaustive tối ưu (1.0 nếu gain tối ưu 0)."""
    _, best_gain, _ = exhaustive_split(xs, ys)
    if best_gain <= 0:
        return 1.0
    return hard_gain(xs, ys, t) / best_gain
