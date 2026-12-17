"""Vách trễ (delay cliff) trong điều khiển liên tục + Smith predictor.

Nguồn cảm hứng: Surviving the Delay Cliff in Continuous Control RL
(arXiv:2612.25689v1, nộp 2026-12-16). Policy huấn luyện không trễ sụp
khi hành động bị trễ vài bước; Smith predictor vòng hở cuộn trạng thái
trễ bằng các hành động đã xếp hàng để khôi phục trạng thái hiện tại,
cộng chính quy hóa mượt hành động chịu nhiễu/lệch mô hình, còn lọc
innovation học được chỉ giúp hẹp. Tác giả báo PPO mất 91% return ở trễ
3-5 bước trên 5 benchmark MuJoCo; trễ 4 + nhiễu sigma=0,05, Smith mượt
khớp IQM 0,750 so với 0,380 mượt nhẹ; lọc học được ở sigma=0,10 chỉ
0,719 -> 0,724 (số liệu tác giả công bố, chưa tự tái lập ở đây).

Module cô lập cơ chế bằng hệ tuyến tính có oracle giải tích:

- **Cây không ổn định 2 trạng thái** ``x'' = a*x + u`` (con lắc ngược
  tuyến tính hóa, ``a = 9,8``, ``dt = 0,05``), policy LQR giải DARE bằng
  lặp giá trị. Trễ vòng lặp ``d``: tại bước ``t`` chỉ thấy ``x_{t-d}``.
- **Naive**: ``u_t = -K x_{t-d}`` — policy không trễ chạy nguyên xi.
- **Smith neo lại (re-anchored rollout)**: cuộn ``x_{t-d}`` tới ``t``
  bằng mô hình ``a_hat`` và các hành động đã áp dụng ``u_{t-d..t-1}``.
  Mô hình đúng + không nhiễu thì khôi phục *chính xác* trạng thái hiện
  tại, bằng oracle không trễ ở mọi ``d``.
- **Smith không neo (open-loop model state)**: trạng thái mô hình tự
  chạy song song, cộng innovation trễ ``x_{t-d} - xm_{t-d}``. Với cây
  không ổn định, ``xm`` tự phân kỳ hàm mũ và phép trừ chỉ hủy được
  phần đã thấy cách đây ``d`` bước — bất ổn nội tại kinh điển.
- **Mượt hành động**: ``u = (u_raw + lam*u_prev)/(1+lam)`` là nghiệm
  của ``min ||u-u_raw||^2 + lam||u-u_prev||^2``.
- **Lọc EMA quan sát**: làm mượt quan sát trễ trước khi cuộn, hệ số
  ``beta`` (1 = không lọc).
- **Giảm gain naive**: ``u = -g*K x_{t-d}`` — cửa sổ gain ổn định co
  lại theo ``d`` rồi biến mất.
- **Hệ vô hướng giải tích**: ``x_{t+1} = a x_t - k x_{t-d}``, đa thức
  đặc trưng ``z^{d+1} - a z^d + k``. Với bộ tích phân ``a=1`` biên ổn
  định dạng đóng ``k_max(d) = 2 sin(pi/(4d+2))``; nghiệm đa thức tìm
  bằng Durand-Kerner đối chiếu. Cây không ổn định ``a>1`` cần thêm
  ``k > a-1`` nên cửa sổ ``(a-1, k_max)`` đóng lại ở ``d`` hữu hạn.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

DT = 0.05
A_TRUE = 9.8
Q_DIAG = (1.0, 0.1)
R_COST = 0.01
FAIL_X = 5.0


def step_state(x, u, a=A_TRUE, dt=DT):
    """Một bước Euler của x'' = a*x + u."""
    return [x[0] + dt * x[1], x[1] + a * dt * x[0] + dt * u]


def lqr_gain(a=A_TRUE, dt=DT, q=Q_DIAG, r=R_COST, tol=1e-13, max_iter=100000):
    """Giải DARE bằng lặp giá trị, trả (K, P) với u = -K.x."""
    A = [[1.0, dt], [a * dt, 1.0]]
    B = [0.0, dt]
    P = [[q[0], 0.0], [0.0, q[1]]]
    for _ in range(max_iter):
        AtP = [[A[0][i] * P[0][j] + A[1][i] * P[1][j] for j in range(2)] for i in range(2)]
        AtPB = [AtP[i][0] * B[0] + AtP[i][1] * B[1] for i in range(2)]
        denom = r + B[0] * (P[0][0] * B[0] + P[0][1] * B[1]) + B[1] * (P[1][0] * B[0] + P[1][1] * B[1])
        Pn = [[(q[i] if i == j else 0.0)
               + AtP[i][0] * A[0][j] + AtP[i][1] * A[1][j]
               - AtPB[i] * AtPB[j] / denom for j in range(2)] for i in range(2)]
        delta = max(abs(Pn[i][j] - P[i][j]) for i in range(2) for j in range(2))
        P = Pn
        if delta < tol:
            break
    BtP = [B[0] * P[0][j] + B[1] * P[1][j] for j in range(2)]
    denom = r + B[0] * (P[0][0] * B[0] + P[0][1] * B[1]) + B[1] * (P[1][0] * B[0] + P[1][1] * B[1])
    K = [(BtP[0] * A[0][j] + BtP[1] * A[1][j]) / denom for j in range(2)]
    return K, P


def dare_residual(K, P, a=A_TRUE, dt=DT, q=Q_DIAG, r=R_COST):
    """Phần dư phương trình Riccati rời rạc tại (K, P): max |P - RHS|."""
    A = [[1.0, dt], [a * dt, 1.0]]
    B = [0.0, dt]
    # P ?= Q + A'PA - A'PB (r+B'PB)^-1 B'PA ; K = (r+B'PB)^-1 B'PA
    AtP = [[A[0][i] * P[0][j] + A[1][i] * P[1][j] for j in range(2)] for i in range(2)]
    worst = 0.0
    for i in range(2):
        for j in range(2):
            rhs = (q[i] if i == j else 0.0) + AtP[i][0] * A[0][j] + AtP[i][1] * A[1][j]
            # A'PB * K_j
            atpb_i = AtP[i][0] * B[0] + AtP[i][1] * B[1]
            rhs -= atpb_i * K[j]
            worst = max(worst, abs(P[i][j] - rhs))
    return worst


@dataclass
class Report:
    cost: float
    failed: bool
    max_abs_x: float
    mean_abs_du: float  # độ giật hành động trung bình |u_t - u_{t-1}|


def simulate(delay, mode="smith", steps=400, sigma=0.0, a_hat=None,
             lam=0.0, beta=1.0, gain=1.0, jitter=0, disturbance=0.0,
             seed=0, x0=(0.3, 0.0), K=None):
    """Mô phỏng vòng kín với trễ quan sát ``delay`` bước.

    mode: "oracle" (thấy trạng thái hiện tại), "naive" (u=-gain*K*x_{t-d}),
    "smith" (cuộn neo lại từ quan sát trễ bằng mô hình a_hat),
    "smith_open" (trạng thái mô hình vòng hở + innovation trễ, lọc EMA
    hệ số beta trên innovation; beta=1 là Smith kinh điển).
    Với "smith", beta<1 lọc EMA quan sát trước khi cuộn.
    jitter: độ trễ thật dao động +-jitter quanh delay mà bộ điều khiển
    không biết (vẫn giả định delay). disturbance: nhiễu quá trình cộng
    vào vận tốc mỗi bước, độ lệch chuẩn disturbance.
    """
    if K is None:
        K, _ = lqr_gain()
    a_model = A_TRUE if a_hat is None else a_hat
    rng = random.Random(seed)
    x = [float(x0[0]), float(x0[1])]
    hist = [x[:]]
    acts = []
    xm = x[:]
    xm_hist = [xm[:]]
    innov_filt = [0.0, 0.0]
    obs_filt = None
    cost = 0.0
    uprev = 0.0
    du_total = 0.0
    max_abs_x = abs(x[0])
    failed = False
    for t in range(steps):
        cost += Q_DIAG[0] * x[0] ** 2 + Q_DIAG[1] * x[1] ** 2
        max_abs_x = max(max_abs_x, abs(x[0]))
        if abs(x[0]) > FAIL_X:
            failed = True
            break
        actual_d = delay + (rng.choice([-jitter, jitter]) if jitter else 0)
        actual_d = max(0, actual_d)
        obs_t = max(0, t - actual_d)
        obs = [hist[obs_t][i] + rng.gauss(0.0, sigma) for i in range(2)]
        if mode == "oracle":
            xhat = x[:]
        elif mode == "naive":
            xhat = obs
        elif mode == "smith":
            if obs_filt is None or beta >= 1.0:
                obs_filt = obs[:]
            else:
                obs_filt = [(1 - beta) * obs_filt[i] + beta * obs[i] for i in range(2)]
            xhat = obs_filt[:]
            for s in range(max(0, t - delay), t):
                xhat = step_state(xhat, acts[s], a_model)
        elif mode == "smith_open":
            innov = [obs[i] - xm_hist[max(0, t - delay)][i] for i in range(2)]
            innov_filt = [(1 - beta) * innov_filt[i] + beta * innov[i] for i in range(2)]
            xhat = [xm[i] + innov_filt[i] for i in range(2)]
        else:
            raise ValueError(f"mode không biết: {mode}")
        u = -gain * (K[0] * xhat[0] + K[1] * xhat[1])
        if lam:
            u = (u + lam * uprev) / (1.0 + lam)
        du_total += abs(u - uprev)
        uprev = u
        acts.append(u)
        cost += R_COST * u * u
        xm = step_state(xm, u, a_model)
        xm_hist.append(xm[:])
        x = step_state(x, u, A_TRUE)
        if disturbance:
            x[1] += rng.gauss(0.0, disturbance)
        hist.append(x[:])
    return Report(cost=cost, failed=failed, max_abs_x=max_abs_x,
                  mean_abs_du=du_total / max(1, len(acts)))


def mean_cost(seeds=30, **kwargs):
    """Chi phí trung bình + tỉ lệ thất bại qua nhiều seed."""
    reps = [simulate(seed=s, **kwargs) for s in range(seeds)]
    return (sum(r.cost for r in reps) / seeds,
            sum(1 for r in reps if r.failed) / seeds)


# --- Hệ vô hướng: biên ổn định giải tích ---------------------------------

def poly_roots(coeffs, tol=1e-14, max_iter=2000):
    """Nghiệm đa thức hệ số thực (bậc cao -> thấp) bằng Durand-Kerner."""
    n = len(coeffs) - 1
    if n == 0:
        return []
    lead = coeffs[0]
    c = [complex(v / lead) for v in coeffs]
    roots = [(0.4 + 0.9j) ** i for i in range(n)]
    for _ in range(max_iter):
        worst = 0.0
        new = []
        for i in range(n):
            z = roots[i]
            val = 0j
            for coef in c:
                val = val * z + coef
            denom = 1 + 0j
            for j in range(n):
                if j != i:
                    denom *= (z - roots[j])
            delta = val / denom if denom != 0 else 0j
            new.append(z - delta)
            worst = max(worst, abs(delta))
        roots = new
        if worst < tol:
            break
    return roots


def scalar_spectral_radius(a, k, delay):
    """Bán kính phổ của x_{t+1} = a x_t - k x_{t-d} (đa thức z^{d+1}-a z^d+k)."""
    coeffs = [0.0] * (delay + 2)
    coeffs[0] = 1.0
    coeffs[1] -= a
    coeffs[-1] += k
    return max(abs(z) for z in poly_roots(coeffs))


def integrator_k_max(delay):
    """Biên ổn định dạng đóng cho a=1: k_max = 2 sin(pi/(4d+2))."""
    return 2.0 * math.sin(math.pi / (4 * delay + 2))


def scalar_k_window(a, delay):
    """Cửa sổ gain ổn định (k_lo, k_hi) cho hệ vô hướng, None nếu đóng.

    k_lo = max(0, a-1) (nghiệm z=1), k_hi tìm bằng chia đôi trên bán
    kính phổ. Trả None khi không tồn tại k ổn định.
    """
    k_lo = max(0.0, a - 1.0)
    # điểm giữa ứng viên: quét thô tìm k ổn định
    grid = [k_lo + 0.01 * i for i in range(1, 400)]
    stable = [k for k in grid if scalar_spectral_radius(a, k, delay) < 1.0]
    if not stable:
        return None
    lo, hi = stable[-1], stable[-1] + 0.01
    while scalar_spectral_radius(a, hi, delay) < 1.0 and hi < 10.0:
        lo, hi = hi, hi + 0.05
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if scalar_spectral_radius(a, mid, delay) < 1.0:
            lo = mid
        else:
            hi = mid
    return (k_lo, lo)
