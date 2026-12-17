"""Test cơ sở trực giao học được cho nén activation (mô phỏng arXiv:2612.25732)."""

import itertools
import math
import random
import unittest

from algo_playground.learned_rotation import (
    allocate_bits,
    analytic_distortion,
    analytic_fixed,
    compression_ratio,
    coordinate_stats,
    distortion_factor,
    empirical_sigma,
    energy_concentration,
    evaluate_basis,
    evaluate_fixed,
    hadamard_basis,
    identity,
    learn_multistart,
    learn_rotation,
    logits,
    make_profile,
    make_scene,
    matmul,
    orthogonality_error,
    permute_by_importance,
    pipeline_quantize,
    quad_diag,
    quantize_scalar,
    quantize_vector,
    random_basis,
    sample_activations,
    shifted_scene,
    transpose,
)


class TestBasics(unittest.TestCase):
    def test_bases_orthogonal(self):
        sc = make_scene()
        for q in (identity(16), random_basis(16, random.Random(2)),
                  hadamard_basis(16), sc.q_act, sc.q_head):
            self.assertLess(orthogonality_error(q), 1e-12)

    def test_hadamard_needs_power_of_two(self):
        with self.assertRaises(ValueError):
            hadamard_basis(12)

    def test_scene_spectra_and_head(self):
        sc = make_scene()
        self.assertAlmostEqual(sum(sc.lam) / 16, 1.0)
        self.assertAlmostEqual(sum(sc.sens) / 16, 1.0)
        # Q_act^T Sigma Q_act = diag(lam); W^T W = S chính xác.
        self.assertTrue(all(abs(a - b) < 1e-9 for a, b in zip(quad_diag(sc.q_act, sc.sigma), sc.lam)))
        wtw = matmul(transpose(sc.w_mat), sc.w_mat)
        err = max(abs(wtw[i][j] - sc.s_mat[i][j]) for i in range(16) for j in range(16))
        self.assertLess(err, 1e-9)

    def test_lloyd_distortion_known_values(self):
        self.assertEqual(distortion_factor(0), 1.0)
        self.assertAlmostEqual(distortion_factor(1), 0.36338, places=4)
        self.assertAlmostEqual(distortion_factor(2), 0.11748, places=4)
        vals = [distortion_factor(b) for b in range(7)]
        self.assertTrue(all(a > b for a, b in zip(vals, vals[1:])))

    def test_quantize_scalar(self):
        self.assertEqual(quantize_scalar(5.0, 2.0, 0), 0.0)
        # 1 bit: tâm Lloyd-Max là +-sqrt(2/pi)*sigma.
        self.assertAlmostEqual(quantize_scalar(0.1, 2.0, 1), math.sqrt(2 / math.pi) * 2)
        self.assertAlmostEqual(quantize_scalar(-0.1, 2.0, 1), -math.sqrt(2 / math.pi) * 2)
        ys = [quantize_scalar(y / 10, 1.0, 3) for y in range(-30, 31)]
        self.assertTrue(all(a <= b for a, b in zip(ys, ys[1:])))

    def test_allocate_bits_greedy_is_optimal_small(self):
        rng = random.Random(0)
        for _ in range(30):
            imp = [rng.random() * 4 for _ in range(6)]
            bits = allocate_bits(imp, 7, max_bits=3)
            self.assertEqual(sum(bits), 7)
            greedy = sum(distortion_factor(b) * a for b, a in zip(bits, imp))
            brute = min(
                sum(distortion_factor(b) * a for b, a in zip(combo, imp))
                for combo in itertools.product(range(4), repeat=6)
                if sum(combo) == 7
            )
            self.assertAlmostEqual(greedy, brute, places=9)

    def test_profile_and_compression(self):
        prof = make_profile(16, 22)
        self.assertEqual(sum(prof), 22)
        self.assertTrue(all(a >= b for a, b in zip(prof, prof[1:])))
        self.assertAlmostEqual(compression_ratio(16, 22), 256 / 22)

    def test_energy_concentration_pca_is_max(self):
        sc = make_scene()
        pca = energy_concentration(sc.q_act, sc, 4)
        self.assertAlmostEqual(pca, sum(sorted(sc.lam, reverse=True)[:4]) / sum(sc.lam))
        self.assertGreater(pca, energy_concentration(identity(16), sc, 4))
        self.assertGreater(pca, energy_concentration(random_basis(16, random.Random(2)), sc, 4))

    def test_isotropic_scene_all_bases_equal(self):
        sc = make_scene(decay=1.0, sens_decay=1.0)
        prof = make_profile(16, 22)
        vals = [analytic_fixed(q, sc, prof) for q in
                (identity(16), sc.q_act, sc.q_head, random_basis(16, random.Random(1)))]
        self.assertTrue(all(abs(v - vals[0]) < 1e-9 for v in vals))

    def test_permute_by_importance_descending(self):
        sc = make_scene()
        qp = permute_by_importance(identity(16), sc)
        _, _, imp = coordinate_stats(qp, sc)
        self.assertTrue(all(a >= b for a, b in zip(imp, imp[1:])))

    def test_high_bits_near_lossless(self):
        sc = make_scene(d=8)
        samples = sample_activations(sc, 50, seed=1)
        var, _, _ = coordinate_stats(sc.q_act, sc)
        sigmas = [math.sqrt(v) for v in var]
        err = sum(
            sum((a - b) ** 2 for a, b in zip(x, quantize_vector(x, sc.q_act, [6] * 8, sigmas)))
            for x in samples
        ) / len(samples)
        self.assertLess(err, 0.02 * sum(sc.lam))

    def test_sens_reverse_allocates_bits_to_tail(self):
        sc = make_scene(align="same", sens_reverse=True)
        samples = sample_activations(sc, 20, seed=1)
        bits = evaluate_basis(sc.q_act, sc, 22, samples)["bits"]
        self.assertGreater(bits[-1], bits[0])


class TestLearned(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scene = make_scene()  # indep
        cls.profile = make_profile(16, 22)
        cls.learned, cls.inits = learn_multistart(cls.scene, 22, iters=250)
        cls.samples = sample_activations(cls.scene, 500, seed=9)

    def test_learned_stays_orthogonal_and_beats_identity(self):
        self.assertLess(orthogonality_error(self.learned), 1e-9)
        ana_id = analytic_fixed(identity(16), self.scene, self.profile)
        ana_l = analytic_fixed(self.learned, self.scene, self.profile)
        self.assertLess(ana_l, ana_id / 5)
        self.assertLess(ana_l, analytic_fixed(self.scene.q_act, self.scene, self.profile))

    def test_learned_kl_and_top1(self):
        e_id = evaluate_fixed(identity(16), self.scene, self.profile, self.samples)
        e_l = evaluate_fixed(self.learned, self.scene, self.profile, self.samples)
        self.assertLess(e_l["kl"], e_id["kl"] / 3)
        self.assertGreater(e_l["top1_agree"], e_id["top1_agree"] + 0.1)

    def test_analytic_matches_sample_logit_mse(self):
        for q in (self.scene.q_act, self.scene.q_head):
            e = evaluate_fixed(q, self.scene, self.profile, self.samples)
            self.assertLess(abs(e["logit_mse"] / e["analytic_logit"] - 1), 0.25)

    def test_logit_basis_sacrifices_mse(self):
        e_pca = evaluate_fixed(self.scene.q_act, self.scene, self.profile, self.samples)
        e_l = evaluate_fixed(self.learned, self.scene, self.profile, self.samples)
        self.assertLess(e_l["analytic_logit"], e_pca["analytic_logit"])
        self.assertGreater(e_l["mse"], 3 * e_pca["mse"])

    def test_flexible_allocation_shrinks_gap(self):
        # Hồ sơ cố định: identity thua learned hơn 5 lần. Phân bổ bit linh
        # hoạt từng cơ sở (đối chứng) thu hẹp khoảng cách rõ rệt.
        def flex(q):
            _, _, imp = coordinate_stats(q, self.scene)
            return analytic_distortion(q, self.scene, allocate_bits(imp, 22))
        fixed_ratio = (analytic_fixed(identity(16), self.scene, self.profile)
                       / analytic_fixed(self.learned, self.scene, self.profile))
        flex_ratio = flex(identity(16)) / flex(self.learned)
        self.assertGreater(fixed_ratio, 5)
        self.assertLess(flex_ratio, fixed_ratio)

    def test_history_monotone(self):
        sc = make_scene(d=12)
        prof = make_profile(12, 18)
        q, hist = learn_rotation(sc.sigma, sc.s_mat, prof, identity(12), iters=120)
        self.assertTrue(all(a >= b - 1e-12 for a, b in zip(hist, hist[1:])))
        self.assertLess(hist[-1], hist[0] / 3)
        self.assertLess(orthogonality_error(q), 1e-9)

    def test_pca_is_stationary_saddle_when_aligned(self):
        # Q_head = Q_act: gradient tại PCA bằng 0 (kẹt), nhưng học từ đơn vị
        # trộn hướng và thắng PCA dưới cùng hồ sơ cố định.
        sc = make_scene(align="same")
        prof = make_profile(16, 22)
        _, hist = learn_rotation(sc.sigma, sc.s_mat, prof, sc.q_act, iters=50)
        self.assertLessEqual(len(hist), 2)
        q_id, _ = learn_rotation(sc.sigma, sc.s_mat, prof, identity(16), iters=250)
        self.assertLess(analytic_fixed(q_id, sc, prof),
                        analytic_fixed(sc.q_act, sc, prof))

    def test_mse_objective_pca_is_optimum(self):
        sc = make_scene(d=12)
        prof = make_profile(12, 18)
        q, _ = learn_rotation(sc.sigma, identity(12), prof, identity(12), iters=200)
        ana_pca = analytic_fixed(sc.q_act, sc, prof, "mse")
        ana_l = analytic_fixed(q, sc, prof, "mse")
        ana_id = analytic_fixed(identity(12), sc, prof, "mse")
        self.assertLessEqual(ana_pca, ana_l + 1e-9)
        self.assertLess(ana_l, ana_id)

    def test_shift_hurts_learned(self):
        base = analytic_fixed(self.learned, self.scene, self.profile)
        small = analytic_fixed(self.learned, shifted_scene(self.scene, 0.15), self.profile)
        large = analytic_fixed(self.learned, shifted_scene(self.scene, 0.6), self.profile)
        self.assertGreater(small, base)
        self.assertGreater(large, small)

    def test_empirical_sigma_converges(self):
        sc = make_scene(d=8)
        samples = sample_activations(sc, 4000, seed=3)
        est = empirical_sigma(samples)
        num = sum((est[i][j] - sc.sigma[i][j]) ** 2 for i in range(8) for j in range(8))
        den = sum(sc.sigma[i][j] ** 2 for i in range(8) for j in range(8))
        self.assertLess(math.sqrt(num / den), 0.15)

    def test_pipeline_same_basis_idempotent(self):
        sc = self.scene
        var, _, _ = coordinate_stats(sc.q_act, sc)
        sigmas = [math.sqrt(v) for v in var]
        x = self.samples[0]
        once = pipeline_quantize(x, [sc.q_act], [self.profile], [sigmas])
        thrice = pipeline_quantize(
            x, [sc.q_act] * 3, [self.profile] * 3, [sigmas] * 3)
        self.assertTrue(all(abs(a - b) < 1e-12 for a, b in zip(once, thrice)))
        # Stage sau đổi cơ sở: lỗi tích lũy thêm.
        var_id, _, _ = coordinate_stats(identity(16), sc)
        sig_id = [math.sqrt(v) for v in var_id]
        mixed = pipeline_quantize(
            x, [sc.q_act, identity(16)], [self.profile] * 2, [sigmas, sig_id])
        err_once = sum((a - b) ** 2 for a, b in zip(x, once))
        err_mixed = sum((a - b) ** 2 for a, b in zip(x, mixed))
        self.assertGreater(err_mixed, err_once)


if __name__ == "__main__":
    unittest.main()
