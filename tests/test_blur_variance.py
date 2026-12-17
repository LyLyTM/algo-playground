import math
import unittest

from algo_playground.blur_variance import (
    MixtureScene, Scene, deficit_recursion_step, denoiser_gain,
    posterior_cov_2mode, posterior_var, power_grid, propagate_variance,
    simulate, snr, total_deficit, uniform_grid,
)


class TestClosedForms(unittest.TestCase):
    def setUp(self):
        self.sc = Scene()

    def test_w_over_p_is_one_over_one_plus_snr(self):
        for t in (0.2, 0.5, 1.0):
            for i in range(32):
                self.assertAlmostEqual(
                    posterior_var(self.sc, t, i) / self.sc.spectrum(i),
                    1.0 / (1.0 + snr(self.sc, t, i)), places=12)

    def test_var_decomposition(self):
        # Var(X) = Var(E[X|Y]) + W, với Var(E[X|Y]) = g^2 Var(Y)
        for t in (0.1, 0.7, 1.0):
            for i in (0, 3, 9, 20):
                g = denoiser_gain(self.sc, t, i)
                self.assertAlmostEqual(
                    g * g * self.sc.marginal_var(t, i)
                    + posterior_var(self.sc, t, i),
                    self.sc.spectrum(i), places=12)

    def test_no_noise_no_deficit(self):
        sc = Scene(sigma_max=0.0)
        self.assertAlmostEqual(total_deficit(sc, uniform_grid(5)), 0.0, places=12)
        for i in range(32):
            self.assertEqual(posterior_var(sc, 1.0, i), 0.0)

    def test_fully_blurred_w_equals_p(self):
        # tần số cao a~0: quan sát không còn thông tin, W -> P
        i = 31
        self.assertAlmostEqual(posterior_var(self.sc, 1.0, i),
                               self.sc.spectrum(i), places=9)

    def test_single_step_deficit_is_sum_w(self):
        self.assertAlmostEqual(
            total_deficit(self.sc, uniform_grid(1)),
            sum(posterior_var(self.sc, 1.0, i) for i in range(32)), places=12)


class TestPropagation(unittest.TestCase):
    def setUp(self):
        self.sc = Scene()

    def test_corrected_exact_any_grid(self):
        grids = [uniform_grid(n) for n in (1, 2, 5, 20, 100)]
        grids += [power_grid(10, p) for p in (0.5, 2.0, 3.0)]
        grids.append([1.0, 0.93, 0.5, 0.49, 0.1, 0.0])
        for ts in grids:
            self.assertAlmostEqual(
                total_deficit(self.sc, ts, correction=1.0), 0.0, places=9)

    def test_more_steps_do_not_fix_naive(self):
        d1 = total_deficit(self.sc, uniform_grid(1))
        d400 = total_deficit(self.sc, uniform_grid(400))
        self.assertGreater(d400, 0.9 * d1)  # thâm hụt không biến mất theo lưới
        self.assertGreater(total_deficit(self.sc, uniform_grid(20)), d1)

    def test_deficit_recursion_matches_propagation(self):
        ts = uniform_grid(7)
        vs = propagate_variance(self.sc, ts)
        for i in (0, 5, 15):
            d = 0.0
            for t, s in zip(ts, ts[1:]):
                d = deficit_recursion_step(self.sc, t, s, i, d)
            self.assertAlmostEqual(d, self.sc.spectrum(i) - vs[i], places=12)

    def test_correction_linear(self):
        d0 = total_deficit(self.sc, uniform_grid(10), correction=0.0)
        for c in (0.5, 1.5, 2.0):
            self.assertAlmostEqual(
                total_deficit(self.sc, uniform_grid(10), correction=c),
                (1 - c) * d0, places=9)

    def test_power_grid_concentrating_near_zero_helps_naive(self):
        d_sparse = total_deficit(self.sc, power_grid(10, 0.5))
        d_dense = total_deficit(self.sc, power_grid(10, 3.0))
        self.assertLess(d_dense, d_sparse)

    def test_pure_noise_start_deficit_decays_with_steps_corrected(self):
        d1 = total_deficit(self.sc, uniform_grid(1), correction=1.0,
                           start="pure_noise")
        d50 = total_deficit(self.sc, uniform_grid(50), correction=1.0,
                            start="pure_noise")
        self.assertGreater(d1, 2.0)
        self.assertLess(d50, 0.05)

    def test_eta_below_one_breaks_exactness(self):
        self.assertGreater(
            total_deficit(self.sc, uniform_grid(10), correction=1.0, eta=0.5),
            1.0)

    def test_mc_matches_analytic_variance(self):
        ts = uniform_grid(5)
        analytic = propagate_variance(self.sc, ts)
        sim = simulate(self.sc, ts, correction=0.0, n=3000, seed=1)
        self.assertAlmostEqual(sum(sim["var"]), sum(analytic), delta=0.35)
        sim_c = simulate(self.sc, ts, correction=1.0, n=3000, seed=1)
        true = sum(self.sc.spectrum(i) for i in range(32))
        self.assertAlmostEqual(sum(sim_c["var"]), true, delta=0.35)

    def test_corrected_paired_mse_worse(self):
        ts = uniform_grid(5)
        naive = simulate(self.sc, ts, 0.0, n=3000, seed=2)["paired_mse"]
        corr = simulate(self.sc, ts, 1.0, n=3000, seed=2)["paired_mse"]
        self.assertGreater(corr, naive * 1.3)


class TestMisspecification(unittest.TestCase):
    def setUp(self):
        self.sc = Scene()

    def test_w_only_misspec_gentle_and_signed(self):
        under = total_deficit(self.sc, uniform_grid(10), correction=1.0,
                              p_hat_factor=0.5)
        over = total_deficit(self.sc, uniform_grid(10), correction=1.0,
                             p_hat_factor=2.0)
        self.assertGreater(under, 0.0)
        self.assertLess(over, 0.0)
        self.assertLess(abs(over), 1.0)  # bị chặn, không khuếch đại

    def test_gain_misspec_amplified_by_feedback(self):
        w_only = total_deficit(self.sc, uniform_grid(10), correction=1.0,
                               p_hat_factor=2.0)
        gain_too = total_deficit(self.sc, uniform_grid(10), correction=1.0,
                                 p_hat_factor=2.0, gain_p_hat_factor=2.0)
        self.assertGreater(abs(gain_too), 5 * abs(w_only))

    def test_shrink_below_one_deficit_above_one_excess(self):
        self.assertGreater(total_deficit(self.sc, uniform_grid(10),
                                         correction=1.0, shrink=0.9), 0.0)
        self.assertLess(total_deficit(self.sc, uniform_grid(10),
                                      correction=1.0, shrink=1.05), -1.0)


class TestCorrelatedAndMixture(unittest.TestCase):
    def test_rho_zero_posterior_diagonal(self):
        pc = posterior_cov_2mode(0.0, 0.9, 0.3, 0.4)
        self.assertAlmostEqual(pc[0][1], 0.0, places=12)
        # đường chéo khớp W từng mode độc lập: P sigma^2/(a^2 P+sigma^2)
        self.assertAlmostEqual(pc[0][0], 0.16 / (0.81 + 0.16), places=12)
        self.assertAlmostEqual(pc[1][1], 0.16 / (0.09 + 0.16), places=12)

    def test_diagonal_correction_misses_covariance(self):
        pc = posterior_cov_2mode(0.9, 0.9, 0.3, 0.4)
        self.assertGreater(pc[0][1], 0.1)  # phần sửa đường chéo bỏ sót
        corr = pc[0][1] / math.sqrt(pc[0][0] * pc[1][1])
        self.assertGreater(corr, 0.5)

    def test_mixture_w_depends_on_y(self):
        mix = MixtureScene()
        self.assertGreater(mix.posterior(0.0)[1], 4 * mix.posterior(2.0)[1])

    def test_const_correction_matches_variance_not_shape(self):
        mix = MixtureScene()
        mo = mix.moments()
        self.assertAlmostEqual(mo["var_const_corrected"], mix.var_x, places=6)
        self.assertGreater(abs(mo["kurtosis_const_corrected"]
                               - mix.kurtosis_x), 0.05)
        self.assertGreater(mo["sd_w"], 0.1)

    def test_law_total_variance_mixture(self):
        mix = MixtureScene()
        mo = mix.moments()
        self.assertAlmostEqual(
            mo["var_posterior_mean"] + mo["expected_w"], mix.var_x, places=6)

    def test_wasserstein_const_positive(self):
        self.assertGreater(MixtureScene().wasserstein1_const(), 0.03)


if __name__ == "__main__":
    unittest.main()
