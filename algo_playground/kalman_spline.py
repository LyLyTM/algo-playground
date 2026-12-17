"""Spline phạt độ trơn: phương trình chuẩn ill-conditioned vs Kalman
smoother ổn định (mô phỏng arXiv:2612.25804).

Bối cảnh: "A stable algorithm for smoothness-regularized
non-parametric regression" (arXiv:2612.25804v1, nộp 2026-12-16).
Spline phạt độ trơn rút về một hệ banded, nhưng phương trình chuẩn
rất ill-conditioned khi điểm thiết kế không đều; tác giả dùng tương
đương state-space: forward Kalman filter + backward modified
Bryson-Frazier smoother O(n k^3). Tác giả báo k=5, n=10^4, phân tán
thiết kế p=0,6, condition number > 10^22: tỉ lệ tọa độ đúng trong
dung sai 0,01 là 99,54% (KF) vs 0,34% (sparse Cholesky) / 0,06%
(sparse QR); relative MAE 0,005 vs 0,755 / 2167,7 (số liệu tác giả
công bố, chưa tự tái lập).

Mô hình đồ chơi giữ đúng cơ chế, cùng một hàm mục tiêu cho mọi bộ
giải để tách lỗi số học khỏi lỗi mô hình:

- Trạng thái tại điểm thiết kế x_i là ``s_i = [f, f', ..., f^(k-1)]``.
  Giữa hai điểm cách nhau h, chuyển trạng thái là ma trận Taylor
  ``T(h)[a][b] = h^(b-a)/(b-a)!`` và nhiễu quá trình là hiệp phương
  sai của Wiener tích phân k lần,
  ``Q(h)[a][b] = sigma2 * h^(2k-1-a-b) /
  ((k-1-a)! (k-1-b)! (2k-1-a-b))``.
- Bài toán MAP (tương đương spline phạt ``int (f^(k))^2`` với
  ``lambda = r / sigma2``): cực tiểu
  ``sum_i (y_i - f_i)^2 / r + sum_i (s_{i+1} - T_i s_i)^T Q_i^-1
  (s_{i+1} - T_i s_i) + s_0^T s_0 / kappa``.
  ``kappa`` lớn = prior khuếch tán (diffuse) cho đa thức null-space.
- Ba bộ giải float64 trên cùng mục tiêu: phương trình chuẩn đầy đủ
  (khử Gauss có pivot), phương trình chuẩn + cân bằng đường chéo
  đối xứng (equilibration, cách cứu rẻ tiền thường được gợi ý),
  Cholesky trên phương trình chuẩn (trả ``None`` khi pivot không
  dương, tức ma trận mất tính xác định dương trong float64), và
  Kalman filter + RTS smoother dạng covariance O(n k^3).
- Oracle chính xác bằng ``fractions.Fraction`` trên cùng hệ (n nhỏ):
  mọi sai số báo cáo là sai số số học thuần túy so với nghiệm đúng
  của đúng bài toán đó, không phải sai số thống kê so với hàm thật.

Điểm cần thấy: khi điểm thiết kế dồn cụm (khoảng cách nhỏ nhất
~1e-4..1e-6 cạnh khoảng cách ~0,05), các khối ``Q_i^-1`` chênh nhau
nhiều bậc độ lớn, phương trình chuẩn mất nghiệm (sai số cỡ 0,03-1,0
trên thang y ~ 1, Cholesky gãy hẳn) trong khi Kalman smoother giữ
sai số ~1e-11 vì nó không bao giờ nghịch đảo ``Q_i`` hay bình
phương condition number. Cân bằng đường chéo không cứu được.
Ngược lại, dạng covariance của RTS cũng có trần của nó: ``kappa``
khuếch tán cực đoan (>= ~1e16) làm hiệp phương sai dự đoán suy biến
số học và smoother gãy — đó là lý do bản gốc dùng modified
Bryson-Frazier / khởi tạo diffuse chính xác thay vì kappa khổng lồ.
"""

from __future__ import annotations

import math
import random
from fractions import Fraction

__all__ = [
    "transition_matrix",
    "process_covariance",
    "kalman_smoother",
    "normal_equations",
    "solve_normal",
    "exact_solve",
    "objective",
    "max_abs_error",
    "fraction_within",
    "diagonal_dynamic_range",
    "uniform_design",
    "clustered_design",
]


# ---------------------------------------------------------------- ma trận nhỏ

def _matvec(A, v):
    return [sum(a * b for a, b in zip(row, v)) for row in A]


def _matmat(A, B):
    Bt = list(zip(*B))
    return [[sum(a * b for a, b in zip(row, col)) for col in Bt] for row in A]


def _transpose(A):
    return [list(row) for row in zip(*A)]


def _solve_dense(A, b):
    """Khử Gauss có pivot từng phần; sửa A, b tại chỗ."""
    n = len(b)
    M = [row[:] + [b[i]] for i, row in enumerate(A)]
    for c in range(n):
        p = max(range(c, n), key=lambda r: abs(M[r][c]))
        if M[p][c] == 0.0:
            raise ZeroDivisionError("ma trận suy biến trong float64")
        M[c], M[p] = M[p], M[c]
        piv = M[c][c]
        for r in range(n):
            if r != c and M[r][c] != 0.0:
                f = M[r][c] / piv
                for j in range(c, n + 1):
                    M[r][j] -= f * M[c][j]
    return [M[i][n] / M[i][i] for i in range(n)]


def _inverse(A):
    n = len(A)
    cols = []
    for j in range(n):
        e = [1.0 if i == j else 0.0 for i in range(n)]
        cols.append(_solve_dense(A, e))
    return _transpose(cols)


# ---------------------------------------------------------------- mô hình

def transition_matrix(h, k):
    """Ma trận Taylor T(h): s(x+h) = T(h) s(x) cho đa thức bậc < k."""
    return [
        [h ** (b - a) / math.factorial(b - a) if b >= a else 0.0
         for b in range(k)]
        for a in range(k)
    ]


def process_covariance(h, k, sigma2):
    """Hiệp phương sai nhiễu Wiener tích phân k lần trên khoảng h."""
    return [
        [sigma2 * h ** (2 * k - 1 - a - b)
         / (math.factorial(k - 1 - a) * math.factorial(k - 1 - b)
            * (2 * k - 1 - a - b))
         for b in range(k)]
        for a in range(k)
    ]


def _check(x, y, k, sigma2, kappa):
    if len(x) != len(y) or len(x) < 2:
        raise ValueError("x và y phải cùng độ dài >= 2")
    if k < 1 or sigma2 <= 0 or kappa <= 0:
        raise ValueError("cần k >= 1, sigma2 > 0, kappa > 0")
    if any(x[i + 1] <= x[i] for i in range(len(x) - 1)):
        raise ValueError("x phải tăng nghiêm ngặt")


def _obs_var(r, i):
    return r[i] if isinstance(r, (list, tuple)) else r


def kalman_smoother(x, y, k=2, sigma2=1e-4, kappa=1e6, r=1.0, full=False):
    """Kalman filter + RTS smoother dạng covariance, O(n k^3).

    ``y[i] is None`` = quan sát thiếu (bỏ qua bước cập nhật).
    ``r`` là phương sai quan sát, vô hướng hoặc danh sách theo điểm.
    Trả về danh sách f_i; ``full=True`` trả về mọi trạng thái s_i.
    """
    _check(x, y, k, sigma2, kappa)
    n, d = len(x), k
    m = [0.0] * d
    P = [[kappa if a == b else 0.0 for b in range(d)] for a in range(d)]
    mf, Pf, mp, Pp, Ts = [], [], [], [], []
    for i in range(n):
        if i > 0:
            h = x[i] - x[i - 1]
            T = transition_matrix(h, k)
            Q = process_covariance(h, k, sigma2)
            m = _matvec(T, m)
            P = _matmat(_matmat(T, P), _transpose(T))
            P = [[P[a][b] + Q[a][b] for b in range(d)] for a in range(d)]
            Ts.append(T)
        mp.append(m[:])
        Pp.append([row[:] for row in P])
        if y[i] is not None:
            S = P[0][0] + _obs_var(r, i)
            K = [P[a][0] / S for a in range(d)]
            innov = y[i] - m[0]
            m = [m[a] + K[a] * innov for a in range(d)]
            P = [[P[a][b] - K[a] * P[0][b] for b in range(d)]
                 for a in range(d)]
        mf.append(m[:])
        Pf.append([row[:] for row in P])
    ms = [None] * n
    ms[n - 1] = mf[n - 1][:]
    for i in range(n - 2, -1, -1):
        # G = Pf[i] T^T Pp[i+1]^-1 ; nghịch đảo này là nơi kappa cực
        # đoan làm dạng covariance gãy (xem docstring module).
        G = _matmat(_matmat(Pf[i], _transpose(Ts[i])), _inverse(Pp[i + 1]))
        diff = [ms[i + 1][a] - mp[i + 1][a] for a in range(d)]
        ms[i] = [mf[i][a] + sum(G[a][b] * diff[b] for b in range(d))
                 for a in range(d)]
    if full:
        return ms
    return [s[0] for s in ms]


# ---------------------------------------------------------------- phương trình chuẩn

def normal_equations(x, y, k=2, sigma2=1e-4, kappa=1e6, r=1.0):
    """Lắp hệ chuẩn (nk x nk) của cùng bài toán MAP. Trả về (A, b)."""
    _check(x, y, k, sigma2, kappa)
    n, d = len(x), k
    N = n * d
    A = [[0.0] * N for _ in range(N)]
    b = [0.0] * N
    for a in range(d):
        A[a][a] += 1.0 / kappa
    for i in range(n):
        if y[i] is not None:
            ri = _obs_var(r, i)
            A[i * d][i * d] += 1.0 / ri
            b[i * d] += y[i] / ri
    for i in range(n - 1):
        h = x[i + 1] - x[i]
        T = transition_matrix(h, k)
        Qi = _inverse(process_covariance(h, k, sigma2))
        M11 = _matmat(_transpose(T), _matmat(Qi, T))
        M12 = _matmat(_transpose(T), Qi)
        for a in range(d):
            for bb in range(d):
                A[i * d + a][i * d + bb] += M11[a][bb]
                A[i * d + a][(i + 1) * d + bb] -= M12[a][bb]
                A[(i + 1) * d + a][i * d + bb] -= M12[bb][a]
                A[(i + 1) * d + a][(i + 1) * d + bb] += Qi[a][bb]
    return A, b


def solve_normal(x, y, k=2, sigma2=1e-4, kappa=1e6, r=1.0,
                 method="gauss", full=False):
    """Giải qua phương trình chuẩn.

    ``method``: ``gauss`` (pivot), ``equilibrated`` (cân bằng đường
    chéo đối xứng trước khi khử), ``cholesky`` (trả ``None`` nếu
    pivot không dương — ma trận đã mất xác định dương trong float64).
    """
    A, b = normal_equations(x, y, k, sigma2, kappa, r)
    N = len(b)
    if method == "gauss":
        s = _solve_dense(A, b)
    elif method == "equilibrated":
        sc = [1.0 / math.sqrt(abs(A[i][i])) for i in range(N)]
        As = [[A[i][j] * sc[i] * sc[j] for j in range(N)] for i in range(N)]
        z = _solve_dense(As, [b[i] * sc[i] for i in range(N)])
        s = [z[i] * sc[i] for i in range(N)]
    elif method == "cholesky":
        L = [[0.0] * N for _ in range(N)]
        for i in range(N):
            for j in range(i + 1):
                v = A[i][j] - sum(L[i][t] * L[j][t] for t in range(j))
                if i == j:
                    if v <= 0.0:
                        return None
                    L[i][j] = math.sqrt(v)
                else:
                    L[i][j] = v / L[j][j]
        z = [0.0] * N
        for i in range(N):
            z[i] = (b[i] - sum(L[i][t] * z[t] for t in range(i))) / L[i][i]
        s = [0.0] * N
        for i in range(N - 1, -1, -1):
            s[i] = (z[i] - sum(L[t][i] * s[t]
                               for t in range(i + 1, N))) / L[i][i]
    else:
        raise ValueError(f"method không biết: {method}")
    states = [s[i * k:(i + 1) * k] for i in range(len(x))]
    return states if full else [st[0] for st in states]


# ---------------------------------------------------------------- oracle chính xác

def exact_solve(x, y, k=2, sigma2=1e-4, kappa=1e6, r=1.0, full=False):
    """Nghiệm chính xác bằng Fraction (chỉ n nhỏ; x/y nên là số thập
    phân ngắn để phân số không phình). Cùng hệ với ``normal_equations``.
    """
    _check(x, y, k, sigma2, kappa)
    n, d = len(x), k
    N = n * d
    if N > 100:
        raise ValueError("exact_solve chỉ cho hệ nhỏ (n*k <= 100)")
    xf = [Fraction(str(v)) for v in x]
    s2, kap = Fraction(str(sigma2)), Fraction(str(kappa))

    def inv_frac(M):
        m = len(M)
        Aug = [M[i][:] + [Fraction(1) if i == j else Fraction(0)
                          for j in range(m)] for i in range(m)]
        for c in range(m):
            p = next(rr for rr in range(c, m) if Aug[rr][c] != 0)
            Aug[c], Aug[p] = Aug[p], Aug[c]
            piv = Aug[c][c]
            Aug[c] = [v / piv for v in Aug[c]]
            for rr in range(m):
                if rr != c and Aug[rr][c] != 0:
                    f = Aug[rr][c]
                    Aug[rr] = [Aug[rr][j] - f * Aug[c][j]
                               for j in range(2 * m)]
        return [row[m:] for row in Aug]

    def mm(P, Q):
        return [[sum(P[a][t] * Q[t][bb] for t in range(d))
                 for bb in range(d)] for a in range(d)]

    A = [[Fraction(0)] * N for _ in range(N)]
    b = [Fraction(0)] * N
    for a in range(d):
        A[a][a] += 1 / kap
    for i in range(n):
        if y[i] is not None:
            ri = Fraction(str(_obs_var(r, i)))
            A[i * d][i * d] += 1 / ri
            b[i * d] += Fraction(str(y[i])) / ri
    for i in range(n - 1):
        h = xf[i + 1] - xf[i]
        T = [[h ** (bb - a) / math.factorial(bb - a) if bb >= a
              else Fraction(0) for bb in range(d)] for a in range(d)]
        Q = [[s2 * h ** (2 * k - 1 - a - bb)
              / (math.factorial(k - 1 - a) * math.factorial(k - 1 - bb)
                 * (2 * k - 1 - a - bb)) for bb in range(d)]
             for a in range(d)]
        Qi = inv_frac(Q)
        Tt = _transpose(T)
        M11, M12 = mm(Tt, mm(Qi, T)), mm(Tt, Qi)
        for a in range(d):
            for bb in range(d):
                A[i * d + a][i * d + bb] += M11[a][bb]
                A[i * d + a][(i + 1) * d + bb] -= M12[a][bb]
                A[(i + 1) * d + a][i * d + bb] -= M12[bb][a]
                A[(i + 1) * d + a][(i + 1) * d + bb] += Qi[a][bb]
    Aug = [A[i][:] + [b[i]] for i in range(N)]
    for c in range(N):
        p = next(rr for rr in range(c, N) if Aug[rr][c] != 0)
        Aug[c], Aug[p] = Aug[p], Aug[c]
        piv = Aug[c][c]
        for rr in range(N):
            if rr != c and Aug[rr][c] != 0:
                f = Aug[rr][c] / piv
                for j in range(c, N + 1):
                    Aug[rr][j] -= f * Aug[c][j]
    s = [float(Aug[i][N] / Aug[i][i]) for i in range(N)]
    states = [s[i * k:(i + 1) * k] for i in range(n)]
    return states if full else [st[0] for st in states]


# ---------------------------------------------------------------- đo lường

def objective(x, y, states, k=2, sigma2=1e-4, kappa=1e6, r=1.0):
    """Hàm mục tiêu MAP tại các trạng thái cho trước (float)."""
    total = sum(v * v for v in states[0]) / kappa
    for i in range(len(x)):
        if y[i] is not None:
            total += (y[i] - states[i][0]) ** 2 / _obs_var(r, i)
    for i in range(len(x) - 1):
        h = x[i + 1] - x[i]
        T = transition_matrix(h, k)
        Qi = _inverse(process_covariance(h, k, sigma2))
        pred = _matvec(T, states[i])
        diff = [states[i + 1][a] - pred[a] for a in range(k)]
        total += sum(diff[a] * sum(Qi[a][bb] * diff[bb] for bb in range(k))
                     for a in range(k))
    return total


def max_abs_error(f, ref):
    return max(abs(a - b) for a, b in zip(f, ref))


def fraction_within(f, ref, tol=0.01):
    """Tỉ lệ tọa độ đúng trong dung sai (thước đo của paper gốc)."""
    return sum(1 for a, b in zip(f, ref) if abs(a - b) <= tol) / len(ref)


def diagonal_dynamic_range(A):
    """max|diag| / min|diag| — proxy rẻ cho độ chênh thang của hệ."""
    diag = [abs(A[i][i]) for i in range(len(A))]
    return max(diag) / min(diag)


# ---------------------------------------------------------------- thiết kế điểm

def uniform_design(n):
    return [round(i / (n - 1), 10) for i in range(n)]


def clustered_design(n, eps, seed=0):
    """Nửa điểm dồn trong [0, eps], nửa còn lại rải trong [0.5, 1]."""
    rng = random.Random(seed)
    half = n // 2
    x = [round(eps * rng.random(), 10) for _ in range(half)]
    x += [round(0.5 + 0.5 * rng.random(), 10) for _ in range(n - half)]
    return sorted(x)
