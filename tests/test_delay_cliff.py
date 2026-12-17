"""Test vách trễ + Smith predictor: oracle giải tích + mô phỏng tái lập."""

import math
import unittest

from algo_playground.delay_cliff import (
    A_TRUE,
    dare_residual,
    integrator_k_max,
    lqr_gain,
    mean_cost,
    poly_roots,
    scalar_k_window,
    scalar_spectral_radius,
    simulate,
    step_state,
)

K, P = lqr_gain()


class TestLQR(unittest.TestCase):
    def test_dare_residual_tiny(self):
        self.assertLess(dare_residual(K, P), 1e-10)

    def test_closed_loop_stable_and_cost_matches_P(self):
        # Chi phí vô hạn horizon từ x0 đúng bằng x0' P x0 (oracle DARE).
        x0 = (0.3, 0.0)
        rep = simulate(0, "oracle", steps=2000, K=K)
        expect = P[0][0] * x0[0] ** 2
        self.assertAlmostEqual(rep.cost, expect, places=6)
        self.assertFalse(rep.failed)

    def test_step_state_hand(self):
        self.assertEqual(step_state([1.0, 2.0], 0.0, a=0.0, dt=0.5), [2.0, 2.0])


class TestCliff(unittest.TestCase):
    def test_zero_delay_all_modes_equal(self):
        costs = [simulate(0, m, K=K).cost for m in ("oracle", "naive", "smith", "smith_open")]
        for c in costs[1:]:
            self.assertAlmostEqual(c, costs[0], places=12)

    def test_smith_exact_model_equals_oracle_every_delay(self):
        oracle = simulate(0, "oracle", K=K).cost
        for d in range(0, 13):
            self.assertAlmostEqual(simulate(d, "smith", K=K).cost, oracle, places=9)

    def test_naive_cliff_at_delay_4(self):
        oracle = simulate(0, "oracle", K=K).cost
        self.assertLess(simulate(3, "naive", K=K).cost, 10 * oracle)
        self.assertGreater(simulate(4, "naive", K=K).cost, 100 * oracle)
        self.assertTrue(simulate(5, "naive", K=K).failed)

    def test_gain_detuning_rescues_then_window_vanishes(self):
        # Giảm gain cứu được d=4..5, nhưng d>=7 không gain nào trong lưới cứu nổi.
        best4 = min(simulate(4, "naive", gain=g / 20, K=K).cost for g in range(2, 31))
        best7 = min(simulate(7, "naive", gain=g / 20, K=K).cost for g in range(2, 31))
        self.assertLess(best4, 3.0)
        self.assertGreater(best7, 100.0)

    def test_best_gain_shrinks_with_delay(self):
        best = []
        for d in range(0, 6):
            g = min(range(2, 31), key=lambda g: simulate(d, "naive", gain=g / 20, K=K).cost)
            best.append(g / 20)
        self.assertEqual(best, sorted(best, reverse=True))


class TestSmithRobustness(unittest.TestCase):
    def test_mismatch_degrades_but_survives(self):
        exact = simulate(4, "smith", K=K).cost
        for ratio in (0.5, 0.7, 1.3, 1.5):
            rep = simulate(4, "smith", a_hat=A_TRUE * ratio, K=K)
            self.assertFalse(rep.failed)
            self.assertGreater(rep.cost, exact)

    def test_open_loop_smith_dies_under_mismatch_or_disturbance(self):
        # Bất ổn nội tại: mô hình vòng hở không neo lại tự phân kỳ.
        _, fail_mis = mean_cost(delay=4, mode="smith_open", a_hat=A_TRUE * 0.95, beta=0.3, K=K)
        _, fail_dist = mean_cost(delay=4, mode="smith_open", disturbance=0.05, beta=0.3, K=K)
        _, fail_roll = mean_cost(delay=4, mode="smith", a_hat=A_TRUE * 0.95, K=K)
        self.assertEqual(fail_mis, 1.0)
        self.assertEqual(fail_dist, 1.0)
        self.assertEqual(fail_roll, 0.0)

    def test_innovation_filter_helps_pure_noise_only(self):
        raw, _ = mean_cost(delay=4, mode="smith", sigma=0.1, K=K)
        filt, _ = mean_cost(delay=4, mode="smith_open", sigma=0.1, beta=0.1, K=K)
        self.assertLess(filt, raw / 5)

    def test_smoothing_helps_noise_and_cuts_jerk(self):
        raw, _ = mean_cost(delay=4, mode="smith", sigma=0.1, K=K)
        smooth, _ = mean_cost(delay=4, mode="smith", sigma=0.1, lam=2.0, K=K)
        self.assertLess(smooth, raw)
        du_raw = sum(simulate(4, "smith", sigma=0.1, seed=s, K=K).mean_abs_du for s in range(10))
        du_smooth = sum(simulate(4, "smith", sigma=0.1, lam=2.0, seed=s, K=K).mean_abs_du
                        for s in range(10))
        self.assertLess(du_smooth, du_raw / 2)

    def test_excess_smoothing_kills(self):
        _, fail = mean_cost(delay=4, mode="smith", sigma=0.1, lam=10.0, K=K)
        self.assertGreater(fail, 0.5)

    def test_ema_obs_filter_u_shape(self):
        raw, _ = mean_cost(delay=4, mode="smith", sigma=0.1, K=K)
        mid, _ = mean_cost(delay=4, mode="smith", sigma=0.1, beta=0.4, K=K)
        _, fail_low = mean_cost(delay=4, mode="smith", sigma=0.1, beta=0.2, K=K)
        self.assertLess(mid, raw)
        self.assertGreater(fail_low, 0.5)  # lọc quá tay = thêm trễ pha

    def test_ema_hurts_under_disturbance(self):
        raw, _ = mean_cost(delay=4, mode="smith", disturbance=0.05, K=K)
        filt, _ = mean_cost(delay=4, mode="smith", disturbance=0.05, beta=0.5, K=K)
        self.assertGreater(filt, raw)

    def test_disturbance_cost_grows_faster_than_oracle(self):
        smith, _ = mean_cost(delay=4, mode="smith", disturbance=0.1, K=K)
        oracle, _ = mean_cost(delay=4, mode="oracle", disturbance=0.1, K=K)
        self.assertGreater(smith, 2 * oracle)

    def test_jitter_mild_then_catastrophic(self):
        c1, f1 = mean_cost(delay=4, mode="smith", jitter=1, K=K)
        _, f2 = mean_cost(delay=4, mode="smith", jitter=2, K=K)
        self.assertEqual(f1, 0.0)
        self.assertLess(c1, 3.0)
        self.assertGreater(f2, 0.0)


class TestScalarAnalytic(unittest.TestCase):
    def test_poly_roots_known(self):
        roots = poly_roots([1.0, -3.0, 2.0])  # (z-1)(z-2)
        self.assertAlmostEqual(sorted(z.real for z in roots)[0], 1.0, places=9)
        self.assertAlmostEqual(sorted(z.real for z in roots)[1], 2.0, places=9)

    def test_integrator_k_max_closed_form(self):
        for d in range(0, 9):
            km = integrator_k_max(d)
            self.assertAlmostEqual(scalar_spectral_radius(1.0, km, d), 1.0, places=5)
            self.assertLess(scalar_spectral_radius(1.0, km * 0.99, d), 1.0)
            self.assertGreater(scalar_spectral_radius(1.0, km * 1.01, d), 1.0)

    def test_k_max_shrinks_like_pi_over_2d_plus_1(self):
        for d in (10, 20, 40):
            self.assertAlmostEqual(integrator_k_max(d) * (2 * d + 1), math.pi, delta=0.05)

    def test_unstable_window_closes(self):
        # a=1,2: cửa sổ (0,2; k_max) đóng hẳn từ d=5.
        self.assertIsNotNone(scalar_k_window(1.2, 4))
        self.assertIsNone(scalar_k_window(1.2, 5))
        lo, hi = scalar_k_window(1.2, 4)
        self.assertAlmostEqual(lo, 0.2, places=9)
        self.assertLess(scalar_spectral_radius(1.2, 0.5 * (lo + hi), 4), 1.0)
        self.assertGreater(scalar_spectral_radius(1.2, hi * 1.02, 4), 1.0)
        self.assertGreater(scalar_spectral_radius(1.2, lo * 0.98, 4), 1.0)

    def test_stable_plant_always_has_window(self):
        for d in (0, 3, 8):
            self.assertIsNotNone(scalar_k_window(0.9, d))


if __name__ == "__main__":
    unittest.main()
