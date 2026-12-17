"""Test Draft the Gap: oracle Gaussian dạng đóng + bất biến phân phối."""

import math
import random
import unittest

from algo_playground.draft_gap import (
    MODES,
    Scene,
    break_even_trajectories,
    conditional_energy,
    denoiser,
    energy_distance,
    evaluate,
    exact_draft_coeffs,
    features,
    fit_ridge,
    generate,
    indep_draw_mse_closed,
    mean,
    mse,
    no_draw_mse_closed,
    predict,
    reuse_mse_closed,
    scale_to_match_variance,
    stochastic_draft,
    variance,
)

GAUSS = Scene(mean_sep=0.0, comp_sd=1.0, sigma_prev=1.0, sigma_next=0.7)
MIX = Scene()


class TestDenoiser(unittest.TestCase):
    def test_gaussian_closed_form(self):
        for sigma in (0.1, 0.7, 2.0):
            for x in (-3.0, 0.0, 1.5):
                self.assertAlmostEqual(
                    denoiser(x, sigma, GAUSS), x / (1.0 + sigma * sigma), places=12
                )

    def test_mixture_symmetry_and_bounds(self):
        for x in (0.3, 1.0, 4.0):
            self.assertAlmostEqual(
                denoiser(x, 0.7, MIX), -denoiser(-x, 0.7, MIX), places=12
            )
        self.assertEqual(denoiser(0.0, 0.7, MIX), 0.0)
        # posterior mean bị chặn giữa hai mode cộng co rút về x
        self.assertLess(abs(denoiser(10.0, 0.7, MIX)), 10.0)

    def test_sigma_zero_is_identity(self):
        self.assertEqual(denoiser(2.5, 0.0, MIX), 2.5)

    def test_small_sigma_recovers_x(self):
        self.assertAlmostEqual(denoiser(1.2, 1e-6, MIX), 1.2, places=4)

    def test_mixture_denoiser_is_affine_plus_tanh(self):
        # D(x) = a*x + b*tanh(c*x) chính xác cho hỗn hợp hai thành phần:
        # đây là lý do head tanh gần như oracle trong đồ chơi 1D.
        m, s0, sigma = MIX.mean_sep, MIX.comp_sd, 0.7
        var_post = 1.0 / (1.0 / s0**2 + 1.0 / sigma**2)
        a = var_post / sigma**2
        b = var_post * m / s0**2
        c = m / (s0**2 + sigma**2)
        for x in (-4.0, -1.0, 0.2, 2.0, 5.0):
            self.assertAlmostEqual(
                denoiser(x, sigma, MIX), a * x + b * math.tanh(c * x), places=10
            )


class TestGaussianOracle(unittest.TestCase):
    def test_exact_coeffs_reproduce_y(self):
        samples = generate(500, GAUSS, seed=3)
        pred = predict(samples, "draft", exact_draft_coeffs(GAUSS))
        self.assertLess(mse(pred, [s.y for s in samples]), 1e-24)

    def test_fitted_draft_recovers_exact_coeffs(self):
        e = evaluate(GAUSS, "draft", n_train=20000, n_test=2000)
        for got, want in zip(e.coeffs, exact_draft_coeffs(GAUSS)):
            self.assertAlmostEqual(got, want, delta=0.01)
        self.assertLess(e.mse, 1e-4)

    def test_closed_form_mses_match_monte_carlo(self):
        n = 40000
        samples = generate(n, GAUSS, seed=5)
        ys = [s.y for s in samples]
        reuse = mse([s.h for s in samples], ys)
        self.assertAlmostEqual(reuse, reuse_mse_closed(GAUSS), delta=0.01)
        # no_draw hệ số tối ưu = hệ số h của draft
        a = exact_draft_coeffs(GAUSS)[1]
        nodraw = mse([a * s.h for s in samples], ys)
        self.assertAlmostEqual(nodraw, no_draw_mse_closed(GAUSS), delta=0.01)
        rng = random.Random(6)
        coeffs = exact_draft_coeffs(GAUSS)
        indep = predict(
            samples, "draft", coeffs, [rng.gauss(0.0, 1.0) for _ in samples]
        )
        self.assertAlmostEqual(mse(indep, ys), indep_draw_mse_closed(GAUSS), delta=0.02)

    def test_indep_draw_is_twice_no_draw_closed(self):
        for sn in (0.1, 0.7, 2.0):
            scene = Scene(0.0, 1.0, 1.0, sn)
            self.assertAlmostEqual(
                indep_draw_mse_closed(scene), 2.0 * no_draw_mse_closed(scene)
            )
            self.assertGreater(reuse_mse_closed(scene), no_draw_mse_closed(scene))

    def test_gap_vanishes_with_sigma_next(self):
        # sigma_next -> 0: không draw mới, reuse gần như đúng.
        scene = Scene(0.0, 1.0, 1.0, 0.01)
        self.assertLess(reuse_mse_closed(scene), 1e-3)
        self.assertLess(no_draw_mse_closed(scene), reuse_mse_closed(scene))


class TestMixtureMechanism(unittest.TestCase):
    def test_draft_beats_no_draw_and_reuse_paired(self):
        draft = evaluate(MIX, "draft")
        nodraw = evaluate(MIX, "no_draw")
        reuse = evaluate(MIX, "reuse")
        self.assertLess(draft.mse, 0.4 * nodraw.mse)
        self.assertLess(nodraw.mse, reuse.mse)

    def test_indep_draw_kills_advantage(self):
        draft = evaluate(MIX, "draft")
        indep = evaluate(MIX, "draft", indep_draw=True)
        nodraw = evaluate(MIX, "no_draw")
        self.assertGreater(indep.mse, nodraw.mse)
        self.assertGreater(indep.mse, 4.0 * draft.mse)

    def test_old_estimate_adds_nothing(self):
        # h_old không mang thông tin ngoài h trong đồ chơi này.
        draft = evaluate(MIX, "draft")
        old = evaluate(MIX, "draft_old")
        self.assertAlmostEqual(old.mse, draft.mse, delta=0.005)
        self.assertLess(abs(old.coeffs[1]), 0.05)

    def test_quad_features_add_nothing(self):
        draft = evaluate(MIX, "draft")
        quad = evaluate(MIX, "draft_quad")
        self.assertAlmostEqual(quad.mse, draft.mse, delta=0.005)

    def test_tanh_head_preserves_modes(self):
        draft = evaluate(MIX, "draft")
        tanh = evaluate(MIX, "draft_tanh")
        self.assertLess(tanh.mse, 0.2 * draft.mse)
        self.assertLess(tanh.energy, draft.energy)
        self.assertLess(tanh.cond_energy, 0.25 * draft.cond_energy)

    def test_paired_win_can_lose_unconditional_energy(self):
        # Kết quả âm trung tâm: draft thắng paired 3x+ nhưng thua reuse
        # về energy distance vô điều kiện (lấp thung lũng giữa hai mode).
        draft = evaluate(MIX, "draft")
        reuse = evaluate(MIX, "reuse")
        self.assertLess(draft.mse, reuse.mse / 3.0)
        self.assertGreater(draft.energy, 5.0 * reuse.energy)
        # nhưng có điều kiện theo h (8 bin) draft thắng rõ
        self.assertLess(draft.cond_energy, 0.6 * reuse.cond_energy)

    def test_conditional_energy_cannot_see_indep_draw(self):
        # z độc lập với h nên phân phối pred | h giống hệt dù draw thật
        # hay độc lập: energy có điều kiện theo h mù trước cơ chế,
        # chỉ paired MSE mới phân biệt được.
        draft = evaluate(MIX, "draft")
        indep = evaluate(MIX, "draft", indep_draw=True)
        self.assertAlmostEqual(draft.cond_energy, indep.cond_energy, delta=0.01)
        self.assertGreater(indep.mse, 4.0 * draft.mse)

    def test_more_training_helps_then_saturates(self):
        small = evaluate(MIX, "draft", n_train=20)
        big = evaluate(MIX, "draft", n_train=4000)
        self.assertGreater(small.mse, big.mse)
        huge = evaluate(MIX, "draft", n_train=20000)
        self.assertAlmostEqual(huge.mse, big.mse, delta=0.005)


class TestDistributionIdentities(unittest.TestCase):
    def test_energy_distance_matches_brute_force(self):
        rng = random.Random(1)
        a = [rng.gauss(0.0, 1.0) for _ in range(60)]
        b = [rng.gauss(0.5, 1.3) for _ in range(50)]
        brute = (
            2.0 * mean([abs(x - y) for x in a for y in b])
            - mean([abs(x - y) for x in a for y in a])
            - mean([abs(x - y) for x in b for y in b])
        )
        self.assertAlmostEqual(energy_distance(a, b), brute, places=9)

    def test_energy_distance_zero_for_identical(self):
        a = [1.0, 2.0, 3.0]
        self.assertAlmostEqual(energy_distance(a, a), 0.0, places=12)
        self.assertGreater(energy_distance(a, [x + 1.0 for x in a]), 0.0)

    def test_variance_shrinkage_identity(self):
        # OLS có intercept: Var(y) = Var(pred) + MSE dư, chính xác in-sample.
        samples = generate(3000, MIX, seed=11)
        coeffs = fit_ridge(samples, "draft")
        pred = predict(samples, "draft", coeffs)
        ys = [s.y for s in samples]
        self.assertAlmostEqual(
            variance(ys), variance(pred) + mse(pred, ys), delta=1e-6
        )
        self.assertLess(variance(pred), variance(ys))

    def test_scaling_to_match_variance_costs_paired(self):
        samples = generate(4000, MIX, seed=12)
        coeffs = fit_ridge(generate(4000, MIX, seed=0), "draft")
        pred = predict(samples, "draft", coeffs)
        ys = [s.y for s in samples]
        scaled = scale_to_match_variance(pred, variance(ys))
        self.assertAlmostEqual(variance(scaled), variance(ys), places=9)
        self.assertGreater(mse(scaled, ys), mse(pred, ys))

    def test_stochastic_draft_restores_variance_costs_paired(self):
        samples = generate(8000, GAUSS, seed=13)
        coeffs = fit_ridge(generate(4000, GAUSS, seed=0), "no_draw")
        pred = predict(samples, "no_draw", coeffs)
        ys = [s.y for s in samples]
        resid_sd = math.sqrt(mse(pred, ys))
        stoch = stochastic_draft(pred, resid_sd, seed=14)
        # phương sai khớp, paired MSE xấp xỉ gấp đôi, energy cải thiện
        self.assertAlmostEqual(variance(stoch), variance(ys), delta=0.05)
        self.assertAlmostEqual(mse(stoch, ys), 2.0 * mse(pred, ys), delta=0.05)
        self.assertLess(energy_distance(stoch, ys), energy_distance(pred, ys))

    def test_stochastic_draft_hurts_mixture_shape(self):
        # Dư hỗn hợp không phải nhiễu Gaussian đồng nhất: cộng nhiễu làm
        # cả paired lẫn energy tệ hơn (hình dạng đã quá khuếch tán).
        draft = evaluate(MIX, "draft")
        samples = generate(4000, MIX, seed=1000)
        coeffs = fit_ridge(generate(4000, MIX, seed=0), "draft")
        pred = predict(samples, "draft", coeffs)
        ys = [s.y for s in samples]
        stoch = stochastic_draft(pred, math.sqrt(draft.mse), seed=7)
        self.assertGreater(mse(stoch, ys), mse(pred, ys))
        self.assertGreater(energy_distance(stoch, ys), energy_distance(pred, ys))


class TestBookkeeping(unittest.TestCase):
    def test_features_shapes(self):
        s = generate(1, MIX, seed=0)[0]
        self.assertEqual(len(features(s, "reuse")), 1)
        self.assertEqual(len(features(s, "no_draw")), 2)
        self.assertEqual(len(features(s, "draft")), 3)
        self.assertEqual(len(features(s, "draft_old")), 4)
        with self.assertRaises(ValueError):
            features(s, "khong_co")

    def test_all_modes_evaluate(self):
        for mode in MODES:
            e = evaluate(MIX, mode, n_train=500, n_test=500)
            self.assertGreaterEqual(e.mse, 0.0)
            self.assertGreater(e.var_ratio, 0.0)

    def test_break_even(self):
        self.assertEqual(break_even_trajectories(4000), 4000.0)
        self.assertEqual(break_even_trajectories(4000, gaps_per_trajectory=4), 1000.0)

    def test_conditional_energy_finer_bins_punish_reuse(self):
        samples = generate(4000, MIX, seed=1000)
        reuse_pred = [s.h for s in samples]
        coarse = conditional_energy(reuse_pred, samples, bins=2)
        fine = conditional_energy(reuse_pred, samples, bins=16)
        self.assertGreater(fine, 3.0 * coarse)


if __name__ == "__main__":
    unittest.main()
