"""Test cập nhật residual trực giao (OLT) đối chiếu oracle hình học chính xác."""

import math
import random
import unittest

from algo_playground.orthogonal_loop import (
    MODES,
    apply_update,
    cosine,
    dot,
    norm,
    novelty_task,
    orthogonal_component,
    orthonormal_basis,
    parallel_component,
    quadratic_descent,
    random_block_loops,
    retained_fraction,
    run_loops,
    target_reaching,
)


def random_vec(rng, d, scale=1.0):
    return [rng.gauss(0.0, scale) for _ in range(d)]


class TestProjectionIdentities(unittest.TestCase):
    def test_perp_is_orthogonal_and_pythagoras(self):
        rng = random.Random(0)
        for _ in range(200):
            h = random_vec(rng, 16)
            delta = random_vec(rng, 16)
            perp = orthogonal_component(delta, h)
            par = parallel_component(delta, h)
            self.assertAlmostEqual(dot(perp, h), 0.0, places=9)
            self.assertAlmostEqual(dot(perp, par), 0.0, places=9)
            self.assertAlmostEqual(
                norm(delta) ** 2, norm(perp) ** 2 + norm(par) ** 2, places=8
            )
            for d, a, b in zip(delta, perp, par):
                self.assertAlmostEqual(d, a + b, places=12)

    def test_orthogonal_norm_pythagoras(self):
        # ||h'||^2 = ||h||^2 + ||delta_perp||^2 chính xác từng vòng.
        rng = random.Random(1)
        for _ in range(200):
            h = random_vec(rng, 12)
            delta = random_vec(rng, 12)
            new_h = apply_update(h, delta, "orthogonal")
            self.assertAlmostEqual(
                norm(new_h) ** 2,
                norm(h) ** 2 + norm(orthogonal_component(delta, h)) ** 2,
                places=8,
            )

    def test_parallel_delta_is_deleted(self):
        h = [3.0, -1.0, 2.0]
        for scale in (-2.0, 0.5, 5.0):
            delta = [scale * x for x in h]
            self.assertEqual(apply_update(h, delta, "orthogonal"), h)
            # Rescale cũng không cứu được: phần trực giao bằng 0.
            self.assertEqual(apply_update(h, delta, "orthogonal_rescaled"), h)
            self.assertEqual(retained_fraction(delta, h), 0.0)

    def test_perpendicular_delta_passes_through(self):
        basis = orthonormal_basis(8, 2, seed=2)
        h, delta = basis[0], [2.5 * x for x in basis[1]]
        for mode in ("standard", "orthogonal", "orthogonal_rescaled"):
            self.assertEqual(apply_update(h, delta, mode),
                             [a + b for a, b in zip(h, delta)])
        self.assertEqual(apply_update(h, delta, "parallel"), h)
        self.assertAlmostEqual(retained_fraction(delta, h), 1.0, places=12)

    def test_retained_fraction_is_sin_squared(self):
        basis = orthonormal_basis(8, 2, seed=3)
        for deg in (5, 15, 30, 45, 60, 80):
            theta = math.radians(deg)
            delta = [math.cos(theta) * basis[0][i] + math.sin(theta) * basis[1][i]
                     for i in range(8)]
            self.assertAlmostEqual(
                retained_fraction(delta, basis[0]), math.sin(theta) ** 2, places=12
            )

    def test_rescaled_step_matches_delta_norm(self):
        rng = random.Random(4)
        for _ in range(100):
            h = random_vec(rng, 10)
            delta = random_vec(rng, 10)
            new_h = apply_update(h, delta, "orthogonal_rescaled")
            step = [n - o for n, o in zip(new_h, h)]
            self.assertAlmostEqual(norm(step), norm(delta), places=9)
            self.assertAlmostEqual(dot(step, h), 0.0, places=9)

    def test_zero_h_and_zero_delta(self):
        delta = [1.0, -2.0, 3.0]
        self.assertEqual(orthogonal_component(delta, [0.0, 0.0, 0.0]), delta)
        self.assertEqual(parallel_component(delta, [0.0, 0.0, 0.0]), [0.0, 0.0, 0.0])
        self.assertEqual(retained_fraction([0.0, 0.0], [1.0, 1.0]), 1.0)
        self.assertEqual(cosine([0.0, 0.0], [1.0, 0.0]), 0.0)

    def test_invalid_mode_and_lengths(self):
        with self.assertRaises(ValueError):
            apply_update([1.0], [1.0], "diagonal")
        with self.assertRaises(ValueError):
            apply_update([1.0, 2.0], [1.0], "orthogonal")
        with self.assertRaises(ValueError):
            orthonormal_basis(4, 5, seed=0)


class TestNormMonotonicity(unittest.TestCase):
    def test_orthogonal_norm_never_decreases(self):
        rng = random.Random(5)
        for mode in ("orthogonal", "orthogonal_rescaled"):
            for _ in range(50):
                h0 = random_vec(rng, 16)
                deltas = [random_vec(rng, 16, scale=0.7) for _ in range(20)]
                trace = run_loops(h0, deltas, mode)
                seq = [norm(h0)] + trace.norms
                for before, after in zip(seq, seq[1:]):
                    self.assertGreaterEqual(after, before - 1e-12)

    def test_standard_can_shrink_norm(self):
        h = [2.0, 0.0]
        self.assertLess(norm(apply_update(h, [-1.5, 0.0], "standard")), 2.0)
        self.assertEqual(norm(apply_update(h, [-1.5, 0.0], "orthogonal")), 2.0)


class TestNoveltyTask(unittest.TestCase):
    def test_orthogonal_recovers_components_exactly(self):
        for beta in (0.0, 0.5, 1.0, 2.0, 8.0):
            for components in (2, 4, 8, 16):
                result = novelty_task(components=components, beta=beta,
                                      mode="orthogonal")
                self.assertLess(result["relative_error"], 1e-9)
                for coeff in result["coefficients"]:
                    self.assertAlmostEqual(coeff, 1.0, places=9)

    def test_standard_skews_toward_early_components(self):
        result = novelty_task(components=8, beta=1.0, mode="standard")
        coeffs = result["coefficients"]
        self.assertEqual(coeffs, sorted(coeffs, reverse=True))
        self.assertGreater(coeffs[0], 5.0)   # đo được ~7,02
        self.assertAlmostEqual(coeffs[-1], 1.0, places=9)
        self.assertGreater(result["relative_error"], 2.0)

    def test_rescaled_overweights_late_components_uniformly(self):
        beta = 1.0
        result = novelty_task(components=8, beta=beta,
                              mode="orthogonal_rescaled")
        # Mỗi bước trực giao bị phóng sqrt(1 + beta^2) lần.
        for coeff in result["coefficients"][1:]:
            self.assertAlmostEqual(coeff, math.sqrt(1.0 + beta * beta), places=9)
        self.assertAlmostEqual(result["coefficients"][0], 1.0, places=12)
        # Hướng vẫn gần đúng dù độ lớn sai: cosine cao, lỗi tương đối lớn.
        self.assertGreater(result["cosine_to_target"], 0.99)
        self.assertGreater(result["relative_error"], 0.3)

    def test_parallel_learns_nothing_new(self):
        result = novelty_task(components=8, beta=1.0, mode="parallel")
        self.assertAlmostEqual(result["cosine_to_target"], 1.0 / math.sqrt(8),
                               places=9)
        for coeff in result["coefficients"][1:]:
            self.assertAlmostEqual(coeff, 0.0, places=9)

    def test_beta_zero_all_modes_exact(self):
        for mode in ("standard", "orthogonal", "orthogonal_rescaled"):
            result = novelty_task(components=8, beta=0.0, mode=mode)
            self.assertLess(result["relative_error"], 1e-9)


class TestTargetReaching(unittest.TestCase):
    def setUp(self):
        self.basis = orthonormal_basis(16, 2, seed=1)

    def _case(self, angle_deg, ratio):
        a = math.radians(angle_deg)
        h0 = list(self.basis[0])
        target = [ratio * (math.cos(a) * self.basis[0][i]
                           + math.sin(a) * self.basis[1][i]) for i in range(16)]
        return h0, target

    def test_standard_converges_geometrically_exact(self):
        h0, target = self._case(30, 0.5)
        result = target_reaching(h0, target, alpha=0.5, mode="standard", steps=20)
        err0 = result["errors"][0]
        for k, err in enumerate(result["errors"]):
            self.assertAlmostEqual(err, err0 * 0.5 ** k, places=12)

    def test_orthogonal_cannot_reach_smaller_target(self):
        # Sàn sai số: ||h|| >= ||h0|| = 1 > ||target|| = 0,5 nên lỗi >= 0,5.
        h0, target = self._case(30, 0.5)
        result = target_reaching(h0, target, alpha=0.5, mode="orthogonal",
                                 steps=64)
        self.assertGreaterEqual(result["errors"][-1], 0.5)
        self.assertGreaterEqual(result["norms"][-1], 1.0)
        # Nhưng hướng thì hội tụ: góc về ~0, lỗi còn lại thuần độ lớn.
        self.assertLess(result["angles_deg"][-1], 0.01)

    def test_orthogonal_pure_scaling_makes_zero_progress(self):
        for ratio in (0.5, 2.0):
            h0, target = self._case(0, ratio)
            result = target_reaching(h0, target, alpha=0.5, mode="orthogonal",
                                     steps=16)
            self.assertEqual(result["final"], h0)
            self.assertAlmostEqual(result["errors"][-1], abs(1.0 - ratio))

    def test_rescaled_diverges_when_target_smaller(self):
        h0, target = self._case(30, 0.5)
        result = target_reaching(h0, target, alpha=0.5,
                                 mode="orthogonal_rescaled", steps=32)
        self.assertGreater(result["norms"][-1], 5.0)  # đo được ~9,05
        self.assertGreater(result["errors"][-1], result["errors"][0])

    def test_rescaled_helps_when_target_larger(self):
        h0, target = self._case(30, 2.0)
        orth = target_reaching(h0, target, alpha=0.5, mode="orthogonal",
                               steps=32)
        resc = target_reaching(h0, target, alpha=0.5,
                               mode="orthogonal_rescaled", steps=32)
        self.assertLess(resc["errors"][-1], orth["errors"][-1] / 2.0)


class TestQuadraticDescent(unittest.TestCase):
    def _setup(self, kappa, d=32):
        eig = [kappa ** (i / (d - 1)) for i in range(d)]
        rng = random.Random(3)
        target = [rng.gauss(0.0, 1.0) for _ in range(d)]
        return eig, [0.0] * d, target

    def test_standard_matches_closed_form(self):
        eig, h0, target = self._setup(100.0)
        eta, steps = 0.01, 50
        result = quadratic_descent(eig, h0, target, eta=eta, mode="standard",
                                   steps=steps)
        expected = 0.5 * sum(
            lam * ((1.0 - eta * lam) ** steps * t) ** 2
            for lam, t in zip(eig, target)
        )
        self.assertAlmostEqual(result["energies"][-1], expected, places=9)

    def test_orthogonal_floors_at_conservative_eta(self):
        eig, h0, target = self._setup(100.0)
        eta = 1.0 / 100.0
        std = quadratic_descent(eig, h0, target, eta=eta, mode="standard",
                                steps=200)
        orth = quadratic_descent(eig, h0, target, eta=eta, mode="orthogonal",
                                steps=200)
        self.assertGreater(orth["energies"][-1], 100.0 * std["energies"][-1])

    def test_orthogonal_acts_as_trust_region_at_aggressive_eta(self):
        # eta tối ưu cho standard ở kappa=1000 làm tọa độ cứng dao động gần
        # như không tắt; phép chiếu chặn chuẩn nên năng lượng thấp hơn hẳn.
        eig, h0, target = self._setup(1000.0)
        eta = 2.0 / 1001.0
        std = quadratic_descent(eig, h0, target, eta=eta, mode="standard",
                                steps=200)
        orth = quadratic_descent(eig, h0, target, eta=eta, mode="orthogonal",
                                steps=200)
        self.assertLess(orth["energies"][-1], std["energies"][-1] / 10.0)


class TestRandomBlockLoops(unittest.TestCase):
    def test_same_seed_same_block(self):
        a = random_block_loops(loops=8, mode="orthogonal", seed=7)
        b = random_block_loops(loops=8, mode="orthogonal", seed=7)
        self.assertEqual(a.final, b.final)
        self.assertEqual(a.norms, b.norms)

    def test_orthogonal_steps_are_perpendicular_to_h(self):
        # Khôi phục h trước mỗi vòng từ bước cộng dồn, kiểm tính trực giao.
        trace = random_block_loops(loops=8, mode="orthogonal", seed=0)
        # h0 không lưu trong trace; kiểm qua Pythagoras từng vòng thay thế:
        # ||h_{k+1}||^2 - ||h_k||^2 = ||step_k||^2.
        norms_sq = [n * n for n in trace.norms]
        for k in range(1, len(trace.steps)):
            self.assertAlmostEqual(
                norms_sq[k] - norms_sq[k - 1], norm(trace.steps[k]) ** 2,
                places=6,
            )

    def test_participation_ratio_bounds(self):
        same = run_loops([0.0, 0.0], [[1.0, 0.0]] * 4, "standard")
        self.assertAlmostEqual(same.step_participation_ratio, 1.0, places=12)
        basis = orthonormal_basis(8, 4, seed=6)
        orth = run_loops([0.0] * 8, basis, "standard")
        self.assertAlmostEqual(orth.step_participation_ratio, 4.0, places=9)

    def test_orthogonal_more_diverse_and_slower_norm_growth(self):
        loops = 16
        std = [random_block_loops(loops=loops, mode="standard", seed=s)
               for s in range(12)]
        orth = [random_block_loops(loops=loops, mode="orthogonal", seed=s)
                for s in range(12)]
        mean = lambda xs: sum(xs) / len(xs)
        self.assertGreater(mean([t.step_participation_ratio for t in orth]),
                           2.0 * mean([t.step_participation_ratio for t in std]))
        self.assertLess(mean([t.norms[-1] for t in orth]),
                        mean([t.norms[-1] for t in std]) / 3.0)

    def test_alignment_self_reinforces(self):
        # cos(delta, h) tăng theo vòng ở cả hai chế độ: lớp tự đề xuất hướng
        # song song ngày càng nhiều, retained sụp dần.
        for mode in ("standard", "orthogonal"):
            traces = [random_block_loops(loops=16, mode=mode, seed=s)
                      for s in range(12)]
            mean = lambda xs: sum(xs) / len(xs)
            first_cos = mean([t.cos_delta_h[0] for t in traces])
            last_cos = mean([t.cos_delta_h[-1] for t in traces])
            first_ret = mean([t.retained[0] for t in traces])
            last_ret = mean([t.retained[-1] for t in traces])
            self.assertGreater(last_cos, first_cos + 0.5)
            self.assertLess(last_ret, first_ret / 3.0)


if __name__ == "__main__":
    unittest.main()
