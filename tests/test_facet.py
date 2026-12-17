import math
import random
import unittest

from algo_playground.facet import (
    approx_log_mass,
    approx_output,
    error_contribution,
    evaluate,
    exact_chunk,
    log_mass_bracket,
    make_scene,
    output_error_bound,
    summarize,
)


def rand_chunk(rng, m=24, d=6, dv=4, spread=0.5):
    center = [rng.gauss(0, 1) for _ in range(d)]
    keys = [[center[j] + rng.gauss(0, spread) for j in range(d)] for _ in range(m)]
    values = [[rng.gauss(0, 1) for _ in range(dv)] for _ in range(m)]
    return keys, values


class TestSummaryMath(unittest.TestCase):
    def test_exact_at_anchor(self):
        rng = random.Random(1)
        keys, values = rand_chunk(rng)
        anchor = [rng.gauss(0, 0.5) for _ in range(6)]
        s = summarize(keys, values, anchor)
        lm, out = exact_chunk(keys, values, anchor)
        self.assertAlmostEqual(approx_log_mass(s, anchor), lm, places=12)
        self.assertAlmostEqual(approx_log_mass(s, anchor, order=1), lm, places=12)
        for a, b in zip(approx_output(s, anchor), out):
            self.assertAlmostEqual(a, b, places=12)
        lo, hi = log_mass_bracket(s, anchor)
        self.assertAlmostEqual(lo, lm, places=12)
        self.assertAlmostEqual(hi, lm, places=12)
        self.assertEqual(output_error_bound(s, anchor), 0.0)

    def test_gradient_and_hessian_finite_difference(self):
        rng = random.Random(2)
        keys, values = rand_chunk(rng)
        anchor = [rng.gauss(0, 0.5) for _ in range(6)]
        s = summarize(keys, values, anchor)
        eps = 1e-6
        for j in range(6):
            plus = list(anchor); plus[j] += eps
            minus = list(anchor); minus[j] -= eps
            fd = (exact_chunk(keys, values, plus)[0]
                  - exact_chunk(keys, values, minus)[0]) / (2 * eps)
            self.assertAlmostEqual(fd, s.grad[j], places=5)
            # Hessian column = derivative of the gradient.
            gp = summarize(keys, values, plus).grad
            gm = summarize(keys, values, minus).grad
            for i in range(6):
                self.assertAlmostEqual((gp[i] - gm[i]) / (2 * eps),
                                       s.hess[i][j], places=4)

    def test_cross_covariance_is_output_jacobian(self):
        rng = random.Random(3)
        keys, values = rand_chunk(rng)
        anchor = [rng.gauss(0, 0.5) for _ in range(6)]
        s = summarize(keys, values, anchor)
        eps = 1e-6
        for j in range(6):
            plus = list(anchor); plus[j] += eps
            minus = list(anchor); minus[j] -= eps
            op = exact_chunk(keys, values, plus)[1]
            om = exact_chunk(keys, values, minus)[1]
            for i in range(4):
                self.assertAlmostEqual((op[i] - om[i]) / (2 * eps),
                                       s.cross[i][j], places=5)

    def test_bracket_always_contains_log_mass(self):
        rng = random.Random(4)
        for trial in range(60):
            keys, values = rand_chunk(rng, spread=rng.choice([0.1, 0.5, 1.5]))
            anchor = [rng.gauss(0, 1) for _ in range(6)]
            s = summarize(keys, values, anchor)
            for scale in (0.01, 0.3, 1.0, 3.0):
                q = [a + rng.gauss(0, scale) for a in anchor]
                lm, _ = exact_chunk(keys, values, q)
                lo, hi = log_mass_bracket(s, q)
                self.assertLessEqual(lo, lm + 1e-9)
                self.assertLessEqual(lm, hi + 1e-9)

    def test_bracket_width_quadratic_in_distance(self):
        rng = random.Random(5)
        keys, values = rand_chunk(rng)
        anchor = [0.0] * 6
        s = summarize(keys, values, anchor)
        direction = [rng.gauss(0, 1) for _ in range(6)]
        norm = math.sqrt(sum(x * x for x in direction))
        widths = []
        for dist in (0.2, 0.4, 0.8):
            q = [dist * x / norm for x in direction]
            lo, hi = log_mass_bracket(s, q)
            widths.append(hi - lo)
        self.assertAlmostEqual(widths[1] / widths[0], 4.0, places=9)
        self.assertAlmostEqual(widths[2] / widths[1], 4.0, places=9)

    def test_taylor2_error_shrinks_faster_than_tangent(self):
        rng = random.Random(6)
        keys, values = rand_chunk(rng)
        anchor = [rng.gauss(0, 0.5) for _ in range(6)]
        s = summarize(keys, values, anchor)
        direction = [rng.gauss(0, 1) for _ in range(6)]
        norm = math.sqrt(sum(x * x for x in direction))
        ratios = []
        for dist in (0.4, 0.2, 0.1):
            q = [anchor[j] + dist * direction[j] / norm for j in range(6)]
            lm, _ = exact_chunk(keys, values, q)
            ratios.append((abs(approx_log_mass(s, q, order=1) - lm),
                           abs(approx_log_mass(s, q, order=2) - lm)))
        # Tangent error ~ dist^2, Taylor-2 error ~ dist^3: halving the
        # distance should cut them by ~4x and ~8x respectively.
        self.assertGreater(ratios[0][0] / ratios[1][0], 3.0)
        self.assertGreater(ratios[0][1] / ratios[1][1], 5.0)
        self.assertLess(ratios[1][1], ratios[1][0])

    def test_output_error_bound_never_violated(self):
        rng = random.Random(7)
        for trial in range(60):
            keys, values = rand_chunk(rng, spread=rng.choice([0.1, 0.5, 1.5]))
            anchor = [rng.gauss(0, 1) for _ in range(6)]
            s = summarize(keys, values, anchor)
            for scale in (0.05, 0.5, 2.0):
                q = [a + rng.gauss(0, scale) for a in anchor]
                _, out = exact_chunk(keys, values, q)
                approx = approx_output(s, q)
                err = math.sqrt(sum((a - b) ** 2 for a, b in zip(approx, out)))
                self.assertLessEqual(err, output_error_bound(s, q) + 1e-9)

    def test_single_key_chunk_is_exact_everywhere(self):
        keys = [[1.0, -2.0, 0.5]]
        values = [[3.0, -1.0]]
        s = summarize(keys, values, [0.3, 0.1, -0.2])
        self.assertEqual(s.key_diameter, 0.0)
        for q in ([0.0, 0.0, 0.0], [5.0, -5.0, 2.0]):
            lm, out = exact_chunk(keys, values, q)
            self.assertAlmostEqual(approx_log_mass(s, q), lm, places=12)
            self.assertEqual(approx_output(s, q), out)
            lo, hi = log_mass_bracket(s, q)
            self.assertAlmostEqual(lo, hi, places=12)

    def test_zero_anchor_is_uniform_summary(self):
        rng = random.Random(8)
        keys, values = rand_chunk(rng, m=16)
        s = summarize(keys, values, [0.0] * 6)
        self.assertAlmostEqual(s.log_mass, math.log(16), places=12)
        for j in range(6):
            self.assertAlmostEqual(
                s.grad[j], sum(k[j] for k in keys) / 16, places=12)

    def test_diag_hessian_keeps_diagonal(self):
        rng = random.Random(9)
        keys, values = rand_chunk(rng)
        anchor = [rng.gauss(0, 0.5) for _ in range(6)]
        full = summarize(keys, values, anchor)
        diag = summarize(keys, values, anchor, hess_mode="diag")
        for i in range(6):
            self.assertAlmostEqual(diag.hess[i][i], full.hess[i][i], places=12)
            for j in range(6):
                if i != j:
                    self.assertEqual(diag.hess[i][j], 0.0)
        self.assertLess(diag.setup_ops, full.setup_ops)
        self.assertLess(diag.approx_ops, full.approx_ops)

    def test_error_contribution_scales_with_share(self):
        rng = random.Random(10)
        keys, values = rand_chunk(rng)
        s = summarize(keys, values, [0.0] * 6)
        q = [0.4, -0.2, 0.1, 0.0, 0.3, -0.1]
        self.assertAlmostEqual(error_contribution(s, q, 0.5) * 2,
                               error_contribution(s, q, 1.0), places=12)
        self.assertEqual(error_contribution(s, q, 0.0), 0.0)


class TestPolicies(unittest.TestCase):
    def small_scene(self, **kw):
        kw.setdefault("n_chunks", 12)
        kw.setdefault("chunk_size", 32)
        kw.setdefault("n_queries", 16)
        return make_scene(seed=11, **kw)

    def test_exact_policy_has_zero_error(self):
        r = evaluate(self.small_scene(), "exact")
        self.assertEqual(r.output_err, 0.0)
        self.assertEqual(r.log_mass_err, 0.0)
        self.assertEqual(r.exact_chunks, 12)

    def test_hybrid_full_budget_is_exact(self):
        scene = self.small_scene()
        r = evaluate(scene, "hybrid", exact_budget=12)
        self.assertAlmostEqual(r.output_err, 0.0, places=12)
        self.assertEqual(r.exact_chunks, 12)

    def test_hybrid_zero_budget_is_summary(self):
        scene = self.small_scene()
        hybrid = evaluate(scene, "hybrid", exact_budget=0)
        summary = evaluate(scene, "summary")
        self.assertAlmostEqual(hybrid.output_err, summary.output_err, places=12)
        self.assertAlmostEqual(hybrid.ops_per_query, summary.ops_per_query,
                               places=9)

    def test_prune_all_chunks_is_exact(self):
        r = evaluate(self.small_scene(), "prune", exact_budget=12)
        self.assertAlmostEqual(r.output_err, 0.0, places=12)

    def test_summary_beats_prune_at_same_exact_budget(self):
        # Diffuse mass: dropping 8 of 12 chunks loses their whole share,
        # summarizing them keeps it approximately.
        scene = self.small_scene()
        prune = evaluate(scene, "prune", exact_budget=4)
        hybrid = evaluate(scene, "hybrid", exact_budget=4)
        self.assertLess(hybrid.output_err, prune.output_err / 5)

    def test_anchor_summary_beats_zero_anchor_when_block_is_tight(self):
        scene = self.small_scene(query_spread=0.05)
        anchor = evaluate(scene, "summary")
        zero = evaluate(scene, "summary_zero")
        self.assertLess(anchor.log_mass_err, zero.log_mass_err)
        self.assertLess(anchor.output_err, zero.output_err)

    def test_hybrid_error_decreases_with_budget(self):
        scene = self.small_scene(query_spread=0.4)
        errs = [evaluate(scene, "hybrid", exact_budget=r).output_err
                for r in (0, 2, 4, 8)]
        for earlier, later in zip(errs, errs[1:]):
            self.assertLessEqual(later, earlier + 1e-9)

    def test_tol_drives_exact_count(self):
        scene = self.small_scene()
        loose = evaluate(scene, "hybrid", tol=1e9)
        self.assertEqual(loose.exact_chunks, 0)
        strict = evaluate(scene, "hybrid", tol=1e-12)
        self.assertEqual(strict.exact_chunks, 12)
        self.assertAlmostEqual(strict.output_err, 0.0, places=12)

    def test_setup_amortizes_over_query_block(self):
        few = evaluate(self.small_scene(n_queries=4), "summary")
        many = evaluate(self.small_scene(n_queries=64), "summary")
        self.assertLess(many.ops_per_query, few.ops_per_query)

    def test_unknown_policy_rejected(self):
        with self.assertRaises(ValueError):
            evaluate(self.small_scene(), "nope")
        with self.assertRaises(ValueError):
            summarize([[0.0]], [[0.0]], [0.0], hess_mode="nope")


if __name__ == "__main__":
    unittest.main()
