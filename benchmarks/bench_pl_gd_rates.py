"""Benchmark hệ số co worst-case GD dưới PL (arXiv:2612.26582).

Chạy: python benchmarks/bench_pl_gd_rates.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from algo_playground.pl_gd_rates import (  # noqa: E402
    boundary_rate,
    chebyshev_steps,
    contraction_rate,
    cosine_bump_f,
    cosine_bump_grad,
    cosine_bump_mu,
    cycle_worst_ratios,
    gd_steps,
    heavy_ball_steps,
    log_lams,
    noise_floor,
    optimal_sc_step,
    prox_identification_steps,
    random_pl_profile_search,
    regime,
    squared_g_L,
    squared_g_f,
    squared_g_grad,
    squared_g_mu,
    steps_to_eps,
    valley_worst_contraction,
    weakly_convex_prox_mu,
    weakly_convex_prox_worst,
    worst_contraction_1d,
    worst_quad_ratio,
)


def part1_regimes_and_price():
    print("== 1. Regime và giá của vùng được bảo đảm ==")
    for kappa in (4.0, 10.0, 100.0, 1000.0):
        mu, L = 1.0, kappa
        g_star = optimal_sc_step(mu, L)
        r_star = contraction_rate(mu, L, g_star)
        r_bound = boundary_rate(kappa)
        print(f"kappa={kappa:6.0f} gamma*L tối ưu SC={g_star * L:.4f} "
              f"(regime {regime(mu, L, g_star)}, biên lớn {2 - mu / L:.4f}) "
              f"rate*={r_star:.6f} rate biên={r_bound:.6f} "
              f"bước tới 1e-12: {steps_to_eps(r_star):.0f} so "
              f"{steps_to_eps(r_bound):.0f} "
              f"(x{steps_to_eps(r_bound) / steps_to_eps(r_star):.2f})")


def part2_quadratic_exactness():
    print("\n== 2. Quadratic: worst trên lưới lambda = công thức mọi gamma ==")
    for gl in (0.5, 1.0, 1.3, 1.6, 1.9, 1.99, 2.1):
        gamma = gl / 100.0
        print(f"gamma*L={gl:4.2f} regime={regime(1.0, 100.0, gamma):9s} "
              f"worst lưới={worst_quad_ratio(1.0, 100.0, gamma):.6f} "
              f"công thức={contraction_rate(1.0, 100.0, gamma):.6f}")


def part3_nonconvex_families():
    print("\n== 3. Họ PL phi lồi: worst contraction đo được so công thức ==")
    A, k = 0.4, 2.0
    mu, L = cosine_bump_mu(A, k), 1.0 + A * k * k
    print(f"cosine bump A={A} k={k}: mu_PL={mu:.4f} L={L:.2f} kappa={L / mu:.1f}")
    for gl in (0.5, 1.0, 1.3, 1.6, 1.9):
        gamma = gl / L
        worst, arg = worst_contraction_1d(
            lambda x: cosine_bump_f(x, A, k),
            lambda x: cosine_bump_grad(x, A, k), gamma, bound=8.0)
        print(f"  gamma*L={gl:3.1f} ({regime(mu, L, gamma):6s}) "
              f"worst={worst:.4f} công thức={contraction_rate(mu, L, gamma):.4f} "
              f"tại x={arg:.2f}")
    b, k2, bound = 0.4, 2.0, 3.0
    mu2, L2 = squared_g_mu(b, k2), squared_g_L(b, k2, bound)
    print(f"g(x)^2/2 b={b} k={k2}: mu={mu2:.4f} L trên [-3,3]={L2:.3f}")
    for gl in (0.5, 1.0, 1.5, 1.95):
        gamma = gl / L2
        worst, arg = worst_contraction_1d(
            lambda x: squared_g_f(x, b, k2),
            lambda x: squared_g_grad(x, b, k2), gamma, bound=bound)
        print(f"  gamma*L={gl:4.2f} worst={worst:.4f} "
              f"công thức={contraction_rate(mu2, L2, gamma):.4f} tại x={arg:.2f}")
    print("thung lũng sin 2D (mu=1, L cục bộ=2):")
    for gamma in (0.25, 0.5, 0.6, 0.75, 0.9):
        print(f"  gamma={gamma:.2f} worst={valley_worst_contraction(gamma):.4f} "
              f"công thức={contraction_rate(1.0, 2.0, gamma):.4f}")


def part4_random_profiles():
    print("\n== 4. Tìm kiếm ngẫu nhiên profile gradient PL 1D (mu=1, L=4) ==")
    for gl in (0.8, 1.2, 1.4, 1.6, 1.9):
        gamma = gl / 4.0
        best = random_pl_profile_search(1.0, 4.0, gamma, trials=8000, seed=0)
        print(f"gamma*L={gl:3.1f} ({regime(1.0, 4.0, gamma):6s}) "
              f"tốt nhất tìm được={best:.4f} "
              f"công thức={contraction_rate(1.0, 4.0, gamma):.4f}")


def part5_proximal():
    print("\n== 5. Proximal GD ==")
    steps = prox_identification_steps([1.0, 100.0], [0.3, -1.0], 2.0,
                                      [5.0, 5.0], 0.01)
    print(f"quadratic + l1 (lam 1/100, tau=2): chạm đúng x* sau {steps} bước "
          f"gamma=1/L (finite identification)")
    m, A, k, tau = 1.0, 0.4, 2.0, 0.3
    mu = weakly_convex_prox_mu(m, A, k, tau)
    L = m + A * k * k
    print(f"smooth weakly convex + l1: mu subgradient={mu:.4f} L={L:.2f}")
    for gl in (0.5, 1.0, 1.3):
        gamma = gl / L
        worst = weakly_convex_prox_worst(m, A, k, tau, gamma)
        print(f"  gamma*L={gl:3.1f} worst={worst:.4f} "
              f"công thức={contraction_rate(mu, L, gamma):.4f}")


def part6_noise_and_misestimation():
    print("\n== 6. Cùng rate, khác sàn nhiễu; ước lượng sai mu/L ==")
    lams = log_lams(1.0, 100.0, 41)
    for name, gamma in (("gamma=1/L", 0.01),
                        ("gamma tối ưu SC", optimal_sc_step(1.0, 100.0)),
                        ("gamma biên lớn", (2.0 - 0.01) / 100.0)):
        print(f"{name:18s} rate={contraction_rate(1.0, 100.0, gamma):.4f} "
              f"sàn nhiễu sigma=1 (41 tọa độ log)={noise_floor(lams, gamma, 1.0):.4f}")
    for mu_hat in (1.0, 5.0, 10.0, 50.0):
        gamma = (2.0 - mu_hat / 100.0) / 100.0
        print(f"mu_hat={mu_hat:5.1f} (thật 1): hứa rate "
              f"{boundary_rate(100.0 / mu_hat):.4f}, worst thật "
              f"{worst_quad_ratio(1.0, 100.0, gamma):.4f}")
    for L_hat in (100.0, 95.0, 90.0, 80.0):
        gamma = 1.9 / L_hat
        print(f"L_hat={L_hat:5.0f} (thật 100), gamma=1.9/L_hat: "
              f"gamma*L thật={gamma * 100:.3f} "
              f"worst={worst_quad_ratio(1.0, 100.0, gamma):.4f}")


def part7_acceleration():
    print("\n== 7. Đối chứng tăng tốc trên quadratic kappa=100 ==")
    print(f"GD gamma=1/L: {gd_steps(1.0, 100.0, 0.01)} bước; "
          f"GD gamma tối ưu: {gd_steps(1.0, 100.0, optimal_sc_step(1.0, 100.0))} bước; "
          f"heavy ball tối ưu: {heavy_ball_steps(1.0, 100.0)} bước (gap tới 1e-12)")
    for kk in (4, 8, 16):
        gammas = chebyshev_steps(1.0, 100.0, kk)
        mid_asc, end = cycle_worst_ratios(1.0, 100.0, sorted(gammas))
        mid_desc, _ = cycle_worst_ratios(1.0, 100.0, sorted(gammas, reverse=True))
        print(f"Chebyshev k={kk:2d}: gamma*L tối đa={max(gammas) * 100:.1f} "
              f"worst cuối chu kỳ={end:.3e} (mỗi bước {end ** (1.0 / kk):.4f}) "
              f"trung gian tăng dần={mid_asc:.3f} giảm dần={mid_desc:.3e}")


if __name__ == "__main__":
    part1_regimes_and_price()
    part2_quadratic_exactness()
    part3_nonconvex_families()
    part4_random_profiles()
    part5_proximal()
    part6_noise_and_misestimation()
    part7_acceleration()
