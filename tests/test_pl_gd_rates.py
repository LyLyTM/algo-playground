import math
import random
import unittest

from algo_playground.pl_gd_rates import (
    boundary_rate,
    chebyshev_steps,
    contraction_rate,
    cosine_bump_f,
    cosine_bump_grad,
    cosine_bump_mu,
    cycle_worst_ratios,
    gd_quad,
    gd_steps,
    heavy_ball_steps,
    log_lams,
    noise_floor,
    optimal_sc_step,
    prox_identification_steps,
    prox_l1_optimum,
    prox_l1_step,
    prox_l1_value,
    quad_gap,
    random_pl_profile_search,
    regime,
    shrink,
    squared_g_L,
    squared_g_f,
    squared_g_grad,
    squared_g_mu,
    steps_to_eps,
    valley_f,
    valley_grad,
    valley_worst_contraction,
    weakly_convex_prox_mu,
    weakly_convex_prox_worst,
    worst_contraction_1d,
    worst_quad_ratio,
)


class TestRateFormula(unittest.TestCase):
    def test_formula_endpoints(self):
        # gamma = 1/L: rate = (1 - mu/L)^2; gamma -> 2/L: rate -> 1
        self.assertAlmostEqual(contraction_rate(1.0, 100.0, 0.01), 0.9801)
        self.assertAlmostEqual(contraction_rate(1.0, 100.0, 0.02), 1.0)
        self.assertGreater(contraction_rate(1.0, 100.0, 0.021), 1.0)

    def test_regime_boundaries(self):
        mu, L = 1.0, 100.0
        self.assertEqual(regime(mu, L, 1.0 / L), "small")
        self.assertEqual(regime(mu, L, 1.5 / L), "middle")
        self.assertEqual(regime(mu, L, (2.0 - mu / L) / L), "large")
        self.assertEqual(regime(mu, L, 2.0 / L), "divergent")

    def test_optimal_sc_step_always_in_middle_regime(self):
        for kappa in (1.5, 2.0, 4.0, 10.0, 100.0, 1000.0):
            mu, L = 1.0, kappa
            gamma = optimal_sc_step(mu, L)
            self.assertEqual(regime(mu, L, gamma), "middle")
            self.assertAlmostEqual(
                contraction_rate(mu, L, gamma),
                ((kappa - 1.0) / (kappa + 1.0)) ** 2,
            )

    def test_both_guaranteed_boundaries_same_rate(self):
        for kappa in (2.0, 10.0, 100.0):
            mu, L = 1.0, kappa
            r_small = contraction_rate(mu, L, 1.0 / L)
            r_large = contraction_rate(mu, L, (2.0 - mu / L) / L)
            self.assertAlmostEqual(r_small, boundary_rate(kappa))
            self.assertAlmostEqual(r_large, boundary_rate(kappa))

    def test_price_of_guaranteed_regime_about_double_steps(self):
        kappa = 100.0
        mu, L = 1.0, kappa
        ratio = (steps_to_eps(boundary_rate(kappa))
                 / steps_to_eps(contraction_rate(mu, L, optimal_sc_step(mu, L))))
        self.assertGreater(ratio, 1.9)
        self.assertLess(ratio, 2.1)


class TestQuadraticOracle(unittest.TestCase):
    def test_worst_over_eigenvalue_grid_equals_formula(self):
        for gl in (0.3, 0.5, 1.0, 1.3, 1.6, 1.9, 1.99, 2.1):
            gamma = gl / 100.0
            self.assertAlmostEqual(
                worst_quad_ratio(1.0, 100.0, gamma),
                contraction_rate(1.0, 100.0, gamma),
                places=9,
            )

    def test_endpoint_coordinates_attain_rate(self):
        # Tọa độ lambda = mu đạt rate ở regime nhỏ, lambda = L ở regime lớn.
        lams = [1.0, 100.0]
        for gamma, idx in ((0.005, 0), (0.0199, 1)):
            x = [0.0, 0.0]
            x[idx] = 1.0
            ratio = quad_gap(lams, gd_quad(lams, x, gamma, 1)) / quad_gap(lams, x)
            self.assertAlmostEqual(ratio, contraction_rate(1.0, 100.0, gamma))

    def test_gap_contraction_every_step_bounded_by_rate(self):
        rng = random.Random(3)
        lams = log_lams(1.0, 100.0, 41)
        x = [rng.gauss(0, 1) for _ in lams]
        gamma = 1.5 / 100.0
        rate = contraction_rate(1.0, 100.0, gamma)
        for _ in range(50):
            x_next = gd_quad(lams, x, gamma, 1)
            self.assertLessEqual(quad_gap(lams, x_next) / quad_gap(lams, x),
                                 rate + 1e-12)
            x = x_next

    def test_divergence_beyond_2_over_L(self):
        lams = [1.0, 100.0]
        x = gd_quad(lams, [0.0, 1.0], 2.1 / 100.0, 10)
        self.assertGreater(quad_gap(lams, x), 0.5 * 100.0)


class TestNonconvexPLFamilies(unittest.TestCase):
    def test_cosine_bump_pl_constant_and_contraction(self):
        A, k = 0.4, 2.0
        mu = cosine_bump_mu(A, k)
        L = 1.0 + A * k * k
        self.assertAlmostEqual(mu, 0.3496, places=3)
        self.assertLess(mu, 1.0)  # phi lồi: mu_PL nhỏ hơn độ cong tại 0
        for gl in (0.5, 1.0, 1.3, 1.6, 1.9):
            gamma = gl / L
            worst, _ = worst_contraction_1d(
                lambda x: cosine_bump_f(x, A, k),
                lambda x: cosine_bump_grad(x, A, k),
                gamma, bound=8.0,
            )
            self.assertLessEqual(worst, contraction_rate(mu, L, gamma) + 1e-9)

    def test_cosine_bump_tight_at_large_step(self):
        # gamma*L = 1.9: worst đạt tại lân cận 0 nơi độ cong = L, bằng công thức.
        A, k = 0.4, 2.0
        mu = cosine_bump_mu(A, k)
        L = 1.0 + A * k * k
        gamma = 1.9 / L
        worst, arg = worst_contraction_1d(
            lambda x: cosine_bump_f(x, A, k),
            lambda x: cosine_bump_grad(x, A, k),
            gamma, bound=8.0,
        )
        self.assertAlmostEqual(worst, contraction_rate(mu, L, gamma), places=3)
        self.assertLess(abs(arg), 0.1)

    def test_squared_g_exact_mu(self):
        b, k = 0.4, 2.0
        self.assertAlmostEqual(squared_g_mu(b, k), 0.04)
        # f'^2/(2f) = g'(x)^2 >= (1-bk)^2 tại mọi x != 0
        for i in range(1, 200):
            x = -3.0 + 6.0 * i / 200
            if abs(x) < 0.01:
                continue
            ratio = squared_g_grad(x, b, k) ** 2 / (2.0 * squared_g_f(x, b, k))
            self.assertGreaterEqual(ratio, squared_g_mu(b, k) - 1e-12)

    def test_squared_g_contraction_below_formula(self):
        b, k, bound = 0.4, 2.0, 3.0
        mu = squared_g_mu(b, k)
        L = squared_g_L(b, k, bound)
        for gl in (0.5, 1.0, 1.5, 1.95):
            gamma = gl / L
            worst, _ = worst_contraction_1d(
                lambda x: squared_g_f(x, b, k),
                lambda x: squared_g_grad(x, b, k),
                gamma, bound=bound,
            )
            self.assertLessEqual(worst, contraction_rate(mu, L, gamma) + 1e-9)

    def test_valley_mu_one_and_contraction_equals_formula(self):
        # ||grad f||^2 = 2f(1+cos^2 x) >= 2f nên mu = 1; worst contraction
        # trên lưới khớp công thức với L = 2 tới sai số lưới.
        for i in range(50):
            x = 2.0 * math.pi * i / 50
            y = math.sin(x) + 0.3
            gx, gy = valley_grad(x, y)
            self.assertAlmostEqual(gx * gx + gy * gy,
                                   2.0 * valley_f(x, y) * (1.0 + math.cos(x) ** 2))
        for gamma in (0.25, 0.5, 0.6, 0.75, 0.9):
            self.assertAlmostEqual(valley_worst_contraction(gamma),
                                   contraction_rate(1.0, 2.0, gamma), places=3)

    def test_random_pl_profiles_never_exceed_formula(self):
        mu, L = 1.0, 4.0
        for gl in (0.8, 1.2, 1.4, 1.6):
            gamma = gl / L
            best = random_pl_profile_search(mu, L, gamma, trials=3000, seed=1)
            self.assertLessEqual(best, contraction_rate(mu, L, gamma) + 1e-9)


class TestProximal(unittest.TestCase):
    def test_shrink_and_optimum_closed_form(self):
        self.assertEqual(shrink(3.0, 1.0), 2.0)
        self.assertEqual(shrink(0.5, 1.0), 0.0)
        self.assertEqual(shrink(-3.0, 1.0), -2.0)
        x_star = prox_l1_optimum([1.0, 100.0], [0.3, -1.0], 2.0)
        self.assertEqual(x_star, [0.0, -0.98])

    def test_prox_contraction_below_formula(self):
        rng = random.Random(5)
        lams, c, tau = [1.0, 100.0], [0.3, -1.0], 2.0
        f_star = prox_l1_value(lams, c, tau, prox_l1_optimum(lams, c, tau))
        for gl in (0.5, 1.0, 1.5):
            gamma = gl / 100.0
            worst = 0.0
            for _ in range(8000):
                x = [rng.uniform(-3, 3) for _ in lams]
                gap = prox_l1_value(lams, c, tau, x) - f_star
                if gap < 1e-9:
                    continue
                x1 = prox_l1_step(lams, c, tau, x, gamma)
                worst = max(worst,
                            (prox_l1_value(lams, c, tau, x1) - f_star) / gap)
            self.assertLessEqual(worst,
                                 contraction_rate(1.0, 100.0, gamma) + 1e-9)

    def test_prox_finite_identification(self):
        steps = prox_identification_steps([1.0, 100.0], [0.3, -1.0], 2.0,
                                          [5.0, 5.0], 0.01)
        self.assertEqual(steps, 137)

    def test_weakly_convex_prox_below_formula(self):
        m, A, k, tau = 1.0, 0.4, 2.0, 0.3
        mu = weakly_convex_prox_mu(m, A, k, tau)
        L = m + A * k * k
        self.assertAlmostEqual(mu, 0.4189, places=3)
        for gl in (0.5, 1.0, 1.3):
            gamma = gl / L
            worst = weakly_convex_prox_worst(m, A, k, tau, gamma)
            self.assertLessEqual(worst, contraction_rate(mu, L, gamma) + 1e-9)


class TestNoiseAndMisestimation(unittest.TestCase):
    def test_noise_floor_closed_form_vs_recurrence(self):
        lams = [10.0]
        gamma, sigma = 0.05, 2.0
        ex2 = 0.0
        for _ in range(5000):
            ex2 = (1.0 - gamma * 10.0) ** 2 * ex2 + gamma ** 2 * sigma ** 2
        self.assertAlmostEqual(noise_floor(lams, gamma, sigma),
                               0.5 * 10.0 * ex2, places=9)

    def test_same_rate_steps_differ_wildly_in_noise_floor(self):
        lams = log_lams(1.0, 100.0, 41)
        g_small = 1.0 / 100.0
        g_large = (2.0 - 0.01) / 100.0
        self.assertAlmostEqual(contraction_rate(1.0, 100.0, g_small),
                               contraction_rate(1.0, 100.0, g_large))
        ratio = noise_floor(lams, g_large, 1.0) / noise_floor(lams, g_small, 1.0)
        self.assertGreater(ratio, 10.0)

    def test_overestimated_mu_breaks_large_regime_prediction(self):
        # mu thật = 1, mu_hat = 10: bước biên regime lớn theo mu_hat hứa
        # rate 0.81 nhưng worst thật 0.9624.
        gamma = (2.0 - 10.0 / 100.0) / 100.0
        self.assertAlmostEqual(boundary_rate(10.0), 0.81)
        self.assertAlmostEqual(worst_quad_ratio(1.0, 100.0, gamma), 0.9624,
                               places=4)

    def test_underestimated_L_diverges(self):
        # gamma = 1.9/L_hat với L_hat thấp hơn L thật 10% -> gamma*L > 2.
        gamma = 1.9 / 90.0
        self.assertEqual(regime(1.0, 100.0, gamma), "divergent")
        self.assertGreater(worst_quad_ratio(1.0, 100.0, gamma), 1.2)


class TestAccelerationContrasts(unittest.TestCase):
    def test_heavy_ball_beats_gd_steps(self):
        self.assertEqual(gd_steps(1.0, 100.0, 0.01), 1040)
        self.assertEqual(gd_steps(1.0, 100.0, optimal_sc_step(1.0, 100.0)), 636)
        self.assertLess(heavy_ball_steps(1.0, 100.0), 100)

    def test_chebyshev_cycle_beats_constant_step_per_step(self):
        gammas = chebyshev_steps(1.0, 100.0, 8)
        _, worst_end = cycle_worst_ratios(1.0, 100.0, gammas)
        per_step = worst_end ** (1.0 / 8)
        self.assertLess(per_step,
                        contraction_rate(1.0, 100.0,
                                         optimal_sc_step(1.0, 100.0)))

    def test_chebyshev_ordering_decides_intermediate_blowup(self):
        gammas = chebyshev_steps(1.0, 100.0, 8)
        mid_asc, end_asc = cycle_worst_ratios(1.0, 100.0, sorted(gammas))
        mid_desc, end_desc = cycle_worst_ratios(
            1.0, 100.0, sorted(gammas, reverse=True))
        self.assertAlmostEqual(end_asc, end_desc, places=9)
        self.assertLess(mid_asc, 1.0)
        self.assertGreater(mid_desc, 1e6)

    def test_chebyshev_steps_far_outside_guaranteed_regime(self):
        gammas = chebyshev_steps(1.0, 100.0, 16)
        self.assertGreater(max(gammas) * 100.0, 80.0)


if __name__ == "__main__":
    unittest.main()
