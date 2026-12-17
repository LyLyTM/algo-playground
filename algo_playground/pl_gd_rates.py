"""Hệ số co worst-case của GD dưới bất đẳng thức PL (mô phỏng arXiv:2612.26582).

Hàm L-smooth thỏa bất đẳng thức Polyak-Łojasiewicz (PL) với hằng số mu,
(1/2)||grad f(x)||^2 >= mu (f(x) - f*), không nhất thiết lồi. Paper chứng
minh gradient descent bước hằng gamma trên lớp hàm này có hệ số co
worst-case của objective gap *bằng đúng* lớp strongly convex,

    rate(gamma) = max{1 - gamma*mu, gamma*L - 1}^2,

nhưng chỉ trong hai regime gamma*L thuộc (0, 1] hợp [2 - mu/L, 2). Ở regime
giữa paper cho một cận trên khác và không khẳng định chặt. Với proximal GD
(smooth weakly convex + convex, PL dạng subgradient) và gamma*L <= 1, hệ số
cũng khớp strongly convex.

Ba điều module này đo, ngoài việc kiểm chứng công thức:

1. **Bước tối ưu strongly convex nằm trong regime giữa.** gamma* = 2/(L+mu)
   cho gamma*L = 2 - 2mu/(L+mu), luôn nhỏ hơn biên 2 - mu/L khi L > mu.
   Tức bước mà người thực hành chọn theo trực giác strongly convex là đúng
   bước mà bảo đảm PL chặt chưa bao phủ. Hai đầu regime được bảo đảm,
   gamma = 1/L và gamma = (2 - mu/L)/L, cho *cùng* một rate (1 - 1/kappa)^2,
   đắt hơn rate tối ưu ((kappa-1)/(kappa+1))^2 khoảng gấp đôi số bước khi
   kappa lớn: đó là giá của việc ở trong vùng được bảo đảm.
2. **Hai bước cùng rate worst-case không hề tương đương.** gamma = 1/L và
   gamma = (2 - mu/L)/L có cùng hệ số co xác định, nhưng sàn nhiễu gradient
   của bước lớn cao hơn khoảng một bậc độ lớn, và nó nhạy với việc ước
   lượng sai mu/L theo chiều ngược lại. Rate worst-case là một con số; nó
   không nói gì về nhiễu hay độ bền.
3. **Regime giữa có thật sự tệ hơn không?** Trên các họ PL phi lồi dựng được
   (cosine bump, g(x)^2 với g = x + b sin(kx), thung lũng sin 2D) và trên
   tìm kiếm ngẫu nhiên các profile gradient 1D thỏa PL + L-smooth, hệ số co
   đo được không bao giờ vượt công thức strongly convex, kể cả ở regime
   giữa. Đây không phải chứng minh (họ hàm hữu hạn, lưới rời rạc), chỉ là
   bằng chứng số rằng nếu phản ví dụ tồn tại thì nó không nằm ở các họ
   quen thuộc này.

Giới hạn: quadratic đường chéo là strongly convex nên chỉ kiểm chứng tính
chặt của công thức, không kiểm chứng phần PL phi lồi của paper; phần phi
lồi được thăm dò bằng họ hàm cụ thể và tìm kiếm ngẫu nhiên như trên.
"""

from __future__ import annotations

import math
import random


# --------------------------------------------------------------------------
# Công thức rate và regime
# --------------------------------------------------------------------------

def contraction_rate(mu: float, L: float, gamma: float) -> float:
    """Hệ số co worst-case max{1-gamma*mu, gamma*L-1}^2 của paper."""
    return max(1.0 - gamma * mu, gamma * L - 1.0) ** 2


def regime(mu: float, L: float, gamma: float) -> str:
    """'small' | 'middle' | 'large' | 'divergent' theo gamma*L."""
    gl = gamma * L
    if gl >= 2.0:
        return "divergent"
    if gl <= 1.0:
        return "small"
    if gl >= 2.0 - mu / L:
        return "large"
    return "middle"


def optimal_sc_step(mu: float, L: float) -> float:
    """Bước tối ưu cho strongly convex: 2/(L+mu), rate ((k-1)/(k+1))^2."""
    return 2.0 / (L + mu)


def boundary_rate(kappa: float) -> float:
    """Rate tại cả hai biên regime được bảo đảm: (1 - 1/kappa)^2."""
    return (1.0 - 1.0 / kappa) ** 2


def steps_to_eps(rate: float, eps: float = 1e-12) -> float:
    """Số bước (thực) để gap giảm xuống eps lần với hệ số co rate."""
    if rate >= 1.0:
        return math.inf
    if rate <= 0.0:
        return 1.0
    return math.log(eps) / math.log(rate)


# --------------------------------------------------------------------------
# Quadratic đường chéo: oracle dạng đóng từng tọa độ
# --------------------------------------------------------------------------

def quad_gap(lams: list[float], x: list[float]) -> float:
    return sum(0.5 * lam * xi * xi for lam, xi in zip(lams, x))


def gd_quad(lams: list[float], x: list[float], gamma: float,
            steps: int) -> list[float]:
    x = list(x)
    for _ in range(steps):
        x = [(1.0 - gamma * lam) * xi for lam, xi in zip(lams, x)]
    return x


def worst_quad_ratio(mu: float, L: float, gamma: float,
                     n_grid: int = 2001) -> float:
    """max trên lưới lambda log trong [mu, L] của (1-gamma*lambda)^2."""
    worst = 0.0
    for i in range(n_grid):
        lam = mu * (L / mu) ** (i / (n_grid - 1))
        worst = max(worst, (1.0 - gamma * lam) ** 2)
    return worst


def log_lams(mu: float, L: float, n: int) -> list[float]:
    return [mu * (L / mu) ** (i / (n - 1)) for i in range(n)]


# --------------------------------------------------------------------------
# Họ PL phi lồi 1: f(x) = x^2/2 + A(1 - cos(kx)), A*k < 1
# f' triệt tiêu chỉ tại 0; L = 1 + A k^2 chính xác; mu_PL tính số.
# --------------------------------------------------------------------------

def cosine_bump_f(x: float, A: float, k: float) -> float:
    return 0.5 * x * x + A * (1.0 - math.cos(k * x))


def cosine_bump_grad(x: float, A: float, k: float) -> float:
    return x + A * k * math.sin(k * x)


def _grid_min(fn, lo: float, hi: float, n: int = 40001) -> tuple[float, float]:
    best, arg = math.inf, lo
    for i in range(n):
        x = lo + (hi - lo) * i / (n - 1)
        v = fn(x)
        if v < best:
            best, arg = v, x
    return best, arg


def cosine_bump_mu(A: float, k: float, bound: float = 10.0) -> float:
    """mu_PL = min f'^2/(2f) trên lưới mịn (bỏ lân cận 0, giới hạn tại 0 là L)."""
    def ratio(x: float) -> float:
        if abs(x) < 0.02:
            return math.inf
        return cosine_bump_grad(x, A, k) ** 2 / (2.0 * cosine_bump_f(x, A, k))
    return _grid_min(ratio, -bound, bound)[0]


def worst_contraction_1d(f, grad, gamma: float, bound: float,
                         n: int = 16001) -> tuple[float, float]:
    """max f(x - gamma f'(x))/f(x) trên lưới, f* = f(0) = 0."""
    worst, arg = 0.0, 0.0
    for i in range(n):
        x = -bound + 2.0 * bound * i / (n - 1)
        if abs(x) < 1e-3:
            continue
        r = f(x - gamma * grad(x)) / f(x)
        if r > worst:
            worst, arg = r, x
    return worst, arg


# --------------------------------------------------------------------------
# Họ PL phi lồi 2: f(x) = g(x)^2/2, g(x) = x + b sin(kx), b*k < 1
# f'^2/(2f) = g'(x)^2 nên mu = (1 - b k)^2 chính xác; L trên đoạn [-X, X]
# là max |g'^2 + g g''| tính số (ngoài đoạn L không bị chặn).
# --------------------------------------------------------------------------

def squared_g_f(x: float, b: float, k: float) -> float:
    g = x + b * math.sin(k * x)
    return 0.5 * g * g


def squared_g_grad(x: float, b: float, k: float) -> float:
    g = x + b * math.sin(k * x)
    return g * (1.0 + b * k * math.cos(k * x))


def squared_g_mu(b: float, k: float) -> float:
    return (1.0 - b * k) ** 2


def squared_g_L(b: float, k: float, bound: float) -> float:
    def curv(x: float) -> float:
        g = x + b * math.sin(k * x)
        gp = 1.0 + b * k * math.cos(k * x)
        gpp = -b * k * k * math.sin(k * x)
        return abs(gp * gp + g * gpp)
    return -_grid_min(lambda x: -curv(x), -bound, bound)[0]


# --------------------------------------------------------------------------
# Họ PL phi lồi 3: thung lũng sin 2D, f(x, y) = (y - sin x)^2/2
# ||grad f||^2 = (y - sin x)^2 (1 + cos^2 x) = 2f (1 + cos^2 x) >= 2f
# nên mu = 1 chính xác; Hessian tại r = 0 có trị riêng 0 và 1 + cos^2 x <= 2.
# --------------------------------------------------------------------------

def valley_f(x: float, y: float) -> float:
    r = y - math.sin(x)
    return 0.5 * r * r


def valley_grad(x: float, y: float) -> tuple[float, float]:
    r = y - math.sin(x)
    return -r * math.cos(x), r


def valley_worst_contraction(gamma: float,
                             rs: tuple[float, ...] = (0.01, 0.1, 0.5, 1.0)
                             ) -> float:
    worst = 0.0
    for i in range(721):
        x = 2.0 * math.pi * i / 720
        for r in rs:
            y = math.sin(x) + r
            gx, gy = valley_grad(x, y)
            ratio = valley_f(x - gamma * gx, y - gamma * gy) / valley_f(x, y)
            worst = max(worst, ratio)
    return worst


# --------------------------------------------------------------------------
# Tìm kiếm ngẫu nhiên profile gradient 1D thỏa PL + L-smooth trên lưới.
# g tuyến tính từng đoạn, |g'| <= L, g(0) = 0, f = tích phân g (hình thang),
# ràng buộc f >= 0 và g^2 >= 2 mu f tại mọi nút lưới. Mục tiêu: cực đại
# f(1 - gamma g(1)) / f(1). Đây là thăm dò số, không phải chứng minh.
# --------------------------------------------------------------------------

def random_pl_profile_search(mu: float, L: float, gamma: float,
                             trials: int = 4000, seed: int = 0,
                             n: int = 161, bound: float = 2.0) -> float:
    rng = random.Random(seed)
    xs = [-bound + 2.0 * bound * i / (n - 1) for i in range(n)]
    h = xs[1] - xs[0]
    iz = min(range(n), key=lambda i: abs(xs[i]))
    i0 = min(range(n), key=lambda i: abs(xs[i] - 1.0))
    best = 0.0
    for _ in range(trials):
        slopes = []
        s = 0.0
        for _ in range(n - 1):
            s = max(-L, min(L, s + rng.gauss(0.0, 1.5)))
            slopes.append(s)
        g = [0.0] * n
        for i in range(iz, n - 1):
            g[i + 1] = g[i] + slopes[i] * h
        for i in range(iz, 0, -1):
            g[i - 1] = g[i] - slopes[i - 1] * h
        f = [0.0] * n
        for i in range(iz, n - 1):
            f[i + 1] = f[i] + 0.5 * (g[i] + g[i + 1]) * h
        for i in range(iz, 0, -1):
            f[i - 1] = f[i] - 0.5 * (g[i] + g[i - 1]) * h
        if min(f) < -1e-9:
            continue
        if any(gi * gi < 2.0 * mu * fi - 1e-9 for gi, fi in zip(g, f)):
            continue
        x1 = 1.0 - gamma * g[i0]
        if x1 < -bound or x1 > bound or f[i0] <= 0:
            continue
        # nội suy tuyến tính f tại x1
        pos = (x1 + bound) / (2.0 * bound) * (n - 1)
        j = min(n - 2, max(0, int(pos)))
        frac = pos - j
        f1 = f[j] * (1.0 - frac) + f[j + 1] * frac
        best = max(best, f1 / f[i0])
    return best


# --------------------------------------------------------------------------
# Proximal GD: f(x) = sum lam_i (x_i - c_i)^2 / 2 + tau sum |x_i|
# x*_i = shrink(c_i, tau/lam_i) dạng đóng; bước prox là soft-threshold.
# --------------------------------------------------------------------------

def shrink(z: float, t: float) -> float:
    return math.copysign(max(abs(z) - t, 0.0), z)


def prox_l1_optimum(lams: list[float], c: list[float],
                    tau: float) -> list[float]:
    return [shrink(ci, tau / lam) for lam, ci in zip(lams, c)]


def prox_l1_value(lams: list[float], c: list[float], tau: float,
                  x: list[float]) -> float:
    return sum(0.5 * lam * (xi - ci) ** 2 + tau * abs(xi)
               for lam, ci, xi in zip(lams, c, x))


def prox_l1_step(lams: list[float], c: list[float], tau: float,
                 x: list[float], gamma: float) -> list[float]:
    return [shrink(xi - gamma * lam * (xi - ci), gamma * tau)
            for lam, ci, xi in zip(lams, c, x)]


def prox_identification_steps(lams: list[float], c: list[float], tau: float,
                              x0: list[float], gamma: float,
                              max_steps: int = 100000) -> int | None:
    """Số bước prox GD chạm đúng x* (finite identification), None nếu không."""
    x_star = prox_l1_optimum(lams, c, tau)
    x = list(x0)
    for t in range(1, max_steps + 1):
        x = prox_l1_step(lams, c, tau, x, gamma)
        if x == x_star:
            return t
    return None


# Prox với phần smooth weakly convex: F(x) = m x^2/2 + A(1-cos(kx)) + tau|x|.
# Phần A(1-cos) có f'' >= -A k^2 (weakly convex), x* = 0, mu subgradient
# tính số. Đây là dạng bài toán proximal của paper (thu hẹp 1D).

def weakly_convex_prox_f(x: float, m: float, A: float, k: float,
                         tau: float) -> float:
    return 0.5 * m * x * x + A * (1.0 - math.cos(k * x)) + tau * abs(x)


def weakly_convex_prox_mu(m: float, A: float, k: float, tau: float,
                          bound: float = 8.0) -> float:
    def ratio(x: float) -> float:
        if abs(x) < 0.02:
            return math.inf
        sub = m * x + A * k * math.sin(k * x) + tau * (1.0 if x > 0 else -1.0)
        return sub * sub / (2.0 * weakly_convex_prox_f(x, m, A, k, tau))
    return _grid_min(ratio, -bound, bound, n=80001)[0]


def weakly_convex_prox_worst(m: float, A: float, k: float, tau: float,
                             gamma: float, bound: float = 8.0) -> float:
    worst = 0.0
    n = 16001
    for i in range(n):
        x = -bound + 2.0 * bound * i / (n - 1)
        if abs(x) < 0.01:
            continue
        smooth_grad = m * x + A * k * math.sin(k * x)
        x1 = shrink(x - gamma * smooth_grad, gamma * tau)
        r = (weakly_convex_prox_f(x1, m, A, k, tau)
             / weakly_convex_prox_f(x, m, A, k, tau))
        worst = max(worst, r)
    return worst


# --------------------------------------------------------------------------
# Nhiễu gradient: sàn kỳ vọng dạng đóng từng tọa độ quadratic.
# E[x_{t+1}^2] = (1-gamma lam)^2 E[x_t^2] + gamma^2 sigma^2 nên
# gap sàn = (lam/2) gamma^2 sigma^2 / (1 - (1-gamma lam)^2).
# --------------------------------------------------------------------------

def noise_floor(lams: list[float], gamma: float, sigma: float) -> float:
    total = 0.0
    for lam in lams:
        denom = 1.0 - (1.0 - gamma * lam) ** 2
        if denom <= 0:
            return math.inf
        total += 0.5 * lam * gamma * gamma * sigma * sigma / denom
    return total


# --------------------------------------------------------------------------
# Đối chứng tăng tốc: heavy ball tối ưu và chu kỳ bước Chebyshev trên
# quadratic. Cả hai dùng bước ngoài regime được bảo đảm của GD thuần.
# --------------------------------------------------------------------------

def heavy_ball_steps(mu: float, L: float, eps: float = 1e-12,
                     n_lams: int = 41) -> int:
    kappa = L / mu
    gamma = 4.0 / (math.sqrt(L) + math.sqrt(mu)) ** 2
    beta = ((math.sqrt(kappa) - 1.0) / (math.sqrt(kappa) + 1.0)) ** 2
    lams = log_lams(mu, L, n_lams)
    x = [1.0] * n_lams
    x_prev = [1.0] * n_lams
    gap0 = quad_gap(lams, x)
    for t in range(1, 1000000):
        x_new = [xi - gamma * lam * xi + beta * (xi - xpi)
                 for lam, xi, xpi in zip(lams, x, x_prev)]
        x_prev, x = x, x_new
        if quad_gap(lams, x) / gap0 < eps:
            return t
    return -1


def gd_steps(mu: float, L: float, gamma: float, eps: float = 1e-12,
             n_lams: int = 41) -> int:
    lams = log_lams(mu, L, n_lams)
    x = [1.0] * n_lams
    gap0 = quad_gap(lams, x)
    for t in range(1, 1000000):
        x = [(1.0 - gamma * lam) * xi for lam, xi in zip(lams, x)]
        if quad_gap(lams, x) / gap0 < eps:
            return t
    return -1


def chebyshev_steps(mu: float, L: float, k: int) -> list[float]:
    """k bước Chebyshev: gamma_j = 2/(L+mu+(L-mu)cos((2j-1)pi/(2k)))."""
    return [2.0 / (L + mu + (L - mu) * math.cos((2 * j - 1) * math.pi / (2 * k)))
            for j in range(1, k + 1)]


def cycle_worst_ratios(mu: float, L: float, gammas: list[float],
                       n_grid: int = 2001) -> tuple[float, float]:
    """(worst gap ratio trung gian trong chu kỳ, worst cuối chu kỳ)."""
    worst_mid, worst_end = 0.0, 0.0
    for i in range(n_grid):
        lam = mu * (L / mu) ** (i / (n_grid - 1))
        p = 1.0
        for gamma in gammas:
            p *= abs(1.0 - gamma * lam)
            worst_mid = max(worst_mid, p * p)
        worst_end = max(worst_end, p * p)
    return worst_mid, worst_end
