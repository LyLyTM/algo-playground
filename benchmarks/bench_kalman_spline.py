"""Benchmark spline Kalman vs phương trình chuẩn (arXiv:2612.25804).
Chạy: python benchmarks/bench_kalman_spline.py

Mọi sai số là so với oracle Fraction chính xác của cùng bài toán MAP
(n=20), trừ phần thời gian. y = sin(6x) + nhiễu 0,05, thang y ~ 1.
"""

import math
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from algo_playground.kalman_spline import (
    clustered_design,
    diagonal_dynamic_range,
    exact_solve,
    fraction_within,
    kalman_smoother,
    max_abs_error,
    normal_equations,
    objective,
    solve_normal,
    uniform_design,
)


def make_y(x, seed=2):
    rng = random.Random(seed)
    return [round(math.sin(6 * v) + 0.05 * rng.gauss(0, 1), 10) for v in x]


def row(label, x, y, k, sigma2, kappa):
    ref = exact_solve(x, y, k=k, sigma2=sigma2, kappa=kappa)
    fn = solve_normal(x, y, k=k, sigma2=sigma2, kappa=kappa)
    fe = solve_normal(x, y, k=k, sigma2=sigma2, kappa=kappa,
                      method="equilibrated")
    fc = solve_normal(x, y, k=k, sigma2=sigma2, kappa=kappa,
                      method="cholesky")
    try:
        fk = kalman_smoother(x, y, k=k, sigma2=sigma2, kappa=kappa)
        ek = max_abs_error(fk, ref)
        wk = fraction_within(fk, ref)
    except ZeroDivisionError:
        ek, wk = float("nan"), float("nan")
    print(f"{label:34s} normal={max_abs_error(fn, ref):.3e} "
          f"equil={max_abs_error(fe, ref):.3e} "
          f"chol={'GAY' if fc is None else format(max_abs_error(fc, ref), '.3e')} "
          f"kalman={ek:.3e} | trong0.01: normal={fraction_within(fn, ref):.2f} "
          f"kalman={wk:.2f}")


print("== 1. Dồn cụm eps (n=20, k=3, sigma2=1e-4, kappa=1e6) ==")
for eps in (0.25, 1e-2, 1e-4, 1e-6):
    x = clustered_design(20, eps, seed=2)
    row(f"eps={eps:g}", x, make_y(x), 3, 1e-4, 1e6)

print("\n== 2. Bậc k (eps=1e-4, sigma2=1e-4, kappa=1e6) ==")
x = clustered_design(18, 1e-4, seed=2)
for k in (1, 2, 3, 4, 5):
    row(f"k={k}", x, make_y(x), k, 1e-4, 1e6)

print("\n== 3. sigma2 = r/lambda (eps=1e-4, k=2, kappa=1e6) ==")
for s2 in (1e-8, 1e-6, 1e-4, 1e-2, 1.0, 1e4):
    row(f"sigma2={s2:g}", x, make_y(x), 2, s2, 1e6)

print("\n== 4. kappa prior khuếch tán (eps=1e-4, k=2, sigma2=1e-4) ==")
for kappa in (1e2, 1e6, 1e10, 1e13, 1e16, 1e18):
    row(f"kappa={kappa:g}", x, make_y(x), 2, 1e-4, kappa)

print("\n== 5. Đều vs dồn cụm + chênh thang đường chéo (k=3) ==")
for label, xx in (("uniform", uniform_design(20)),
                  ("clustered eps=1e-5", clustered_design(20, 1e-5, seed=2))):
    yy = make_y(xx)
    A, _ = normal_equations(xx, yy, k=3, sigma2=1e-4, kappa=1e6)
    print(f"{label:22s} diag_range={diagonal_dynamic_range(A):.3e}")
    row(label, xx, yy, 3, 1e-4, 1e6)
    ks = kalman_smoother(xx, yy, k=3, sigma2=1e-4, kappa=1e6, full=True)
    ns = solve_normal(xx, yy, k=3, sigma2=1e-4, kappa=1e6, full=True)
    print(f"{'':22s} objective kalman={objective(xx, yy, ks, k=3, sigma2=1e-4, kappa=1e6):.6f} "
          f"normal={objective(xx, yy, ns, k=3, sigma2=1e-4, kappa=1e6):.6f}")

print("\n== 6. Thời gian theo n (k=3, thiết kế ngẫu nhiên) ==")
rng = random.Random(7)
for n in (100, 500, 2000, 10000):
    xx = sorted(rng.random() for _ in range(n))
    yy = [math.sin(6 * v) for v in xx]
    t = time.time()
    kalman_smoother(xx, yy, k=3, sigma2=1e-4, kappa=1e6)
    print(f"kalman n={n:6d} {time.time() - t:.3f}s")
for n in (50, 100, 150):
    xx = sorted(rng.random() for _ in range(n))
    yy = [math.sin(6 * v) for v in xx]
    t = time.time()
    solve_normal(xx, yy, k=3, sigma2=1e-4, kappa=1e6)
    print(f"normal-dense n={n:6d} {time.time() - t:.3f}s")
