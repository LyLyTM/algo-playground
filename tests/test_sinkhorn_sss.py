"""Test semi-stochastic Sinkhorn: oracle dạng đóng, bất biến, đối chứng."""

import math
import random
import unittest

from algo_playground.sinkhorn_sss import (
    Problem,
    block_sinkhorn,
    dual_objective,
    evals_to_tol,
    full_sinkhorn,
    make_problem,
    marginal_error,
    marginals,
    minibatch_colsum_estimate,
    plan,
    primal_objective,
    sss_sinkhorn,
)


class TestProblemAndOracles(unittest.TestCase):
    def test_make_problem_shapes_and_marginals(self):
        p = make_problem(50, 7, eps=0.1, seed=3)
        self.assertEqual((p.m, p.n), (50, 7))
        self.assertAlmostEqual(sum(p.a), 1.0, places=12)
        self.assertAlmostEqual(sum(p.b), 1.0, places=12)
        self.assertTrue(all(c >= 0.0 for row in p.cost for c in row))

    def test_single_cell_closed_form(self):
        p = Problem(a=[1.0], b=[1.0], cost=[[2.5]], eps=0.3)
        r = full_sinkhorn(p, tol=1e-12)
        self.assertAlmostEqual(plan(p, r.f, r.g)[0][0], 1.0, places=9)
        self.assertLess(r.history[-1][1], 1e-12)

    def test_huge_eps_plan_is_outer_product(self):
        p = make_problem(30, 6, eps=1e7, seed=1)
        r = full_sinkhorn(p, tol=1e-10)
        P = plan(p, r.f, r.g)
        for i in range(p.m):
            for j in range(p.n):
                self.assertAlmostEqual(P[i][j], p.a[i] * p.b[j], delta=1e-6)

    def test_full_converges_and_dual_matches_primal(self):
        p = make_problem(120, 15, eps=0.05, seed=2)
        r = full_sinkhorn(p, tol=1e-10)
        self.assertLess(marginal_error(p, r.f, r.g), 1e-9)
        gap = primal_objective(p, plan(p, r.f, r.g)) - dual_objective(p, r.f, r.g)
        self.assertAlmostEqual(gap, 0.0, delta=1e-7)

    def test_weak_duality_any_potentials(self):
        p = make_problem(40, 9, eps=0.08, seed=4)
        rng = random.Random(0)
        f = [rng.gauss(0, 0.1) for _ in range(p.m)]
        g = [rng.gauss(0, 0.1) for _ in range(p.n)]
        outer = [[p.a[i] * p.b[j] for j in range(p.n)] for i in range(p.m)]
        self.assertLessEqual(
            dual_objective(p, f, g), primal_objective(p, outer) + 1e-12
        )

    def test_plan_marginals_consistent(self):
        p = make_problem(25, 5, eps=0.1, seed=5)
        r = full_sinkhorn(p, tol=1e-10)
        P = plan(p, r.f, r.g)
        row, col = marginals(p, r.f, r.g)
        for i in range(p.m):
            self.assertAlmostEqual(sum(P[i]), row[i], places=12)
        for j in range(p.n):
            self.assertAlmostEqual(sum(P[i][j] for i in range(p.m)), col[j], places=12)

    def test_cost_shift_invariance(self):
        p = make_problem(60, 10, eps=0.05, seed=6)
        shifted = Problem(p.a, p.b, [[c + 3.0 for c in row] for row in p.cost], p.eps)
        P1 = plan(p, *self._fg(full_sinkhorn(p, tol=1e-10)))
        P2 = plan(shifted, *self._fg(full_sinkhorn(shifted, tol=1e-10)))
        for i in range(p.m):
            for j in range(p.n):
                self.assertAlmostEqual(P1[i][j], P2[i][j], delta=1e-8)

    def test_row_permutation_invariance(self):
        p = make_problem(60, 10, eps=0.05, seed=7)
        perm = list(range(p.m))
        random.Random(1).shuffle(perm)
        pp = Problem([p.a[i] for i in perm], p.b, [p.cost[i] for i in perm], p.eps)
        P1 = plan(p, *self._fg(full_sinkhorn(p, tol=1e-10)))
        P2 = plan(pp, *self._fg(full_sinkhorn(pp, tol=1e-10)))
        for k, i in enumerate(perm):
            for j in range(p.n):
                self.assertAlmostEqual(P1[i][j], P2[k][j], delta=1e-8)

    @staticmethod
    def _fg(r):
        return r.f, r.g


class TestBlockGaussSeidel(unittest.TestCase):
    def test_block_full_size_equals_one_full_iteration(self):
        p = make_problem(80, 12, eps=0.05, seed=8)
        full = full_sinkhorn(p, tol=0.0, max_iter=1)
        block = block_sinkhorn(p, block=p.m, tol=0.0, max_steps=1)
        for x, y in zip(full.f, block.f):
            self.assertAlmostEqual(x, y, places=10)
        for x, y in zip(full.g, block.g):
            self.assertAlmostEqual(x, y, places=10)
        # Block trả thêm một lượt quét khởi tạo mn.
        self.assertEqual(block.kernel_evals - full.kernel_evals, p.m * p.n)

    def test_column_marginal_exact_after_every_step(self):
        p = make_problem(90, 11, eps=0.05, seed=9)
        for steps in (1, 2, 5, 13):
            r = block_sinkhorn(p, block=10, tol=0.0, max_steps=steps)
            _, col = marginals(p, r.f, r.g)
            self.assertLess(max(abs(c - b) for c, b in zip(col, p.b)), 1e-12)
            for maintained, actual in zip(r.maintained_colsum, col):
                self.assertAlmostEqual(maintained, actual, delta=1e-12)

    def test_dual_monotone_nondecreasing(self):
        p = make_problem(150, 15, eps=0.05, seed=10)
        r = block_sinkhorn(p, block=15, tol=0.0, max_steps=60)
        duals = [h[2] for h in r.history]
        for x, y in zip(duals, duals[1:]):
            self.assertGreaterEqual(y, x - 1e-12)

    def test_kernel_eval_accounting(self):
        p = make_problem(100, 10, eps=0.1, seed=11)
        self.assertEqual(full_sinkhorn(p, tol=0.0, max_iter=3).kernel_evals, 3 * 1000)
        self.assertEqual(
            block_sinkhorn(p, block=25, tol=0.0, max_steps=4).kernel_evals,
            1000 + 4 * 250,
        )
        self.assertEqual(
            sss_sinkhorn(p, batch=25, tol=0.0, max_steps=4).kernel_evals, 4 * 250
        )

    def test_cyclic_block_beats_full_and_random(self):
        p = make_problem(400, 20, eps=0.05, seed=0)
        full = full_sinkhorn(p, tol=1e-6)
        cyclic = block_sinkhorn(p, block=20, tol=1e-6, record_every=5)
        rand = block_sinkhorn(p, block=20, tol=1e-6, order="random",
                              seed=0, record_every=5)
        self.assertLess(cyclic.kernel_evals, full.kernel_evals)
        self.assertGreater(rand.kernel_evals, cyclic.kernel_evals)

    def test_block_converges_to_same_dual_as_full(self):
        p = make_problem(200, 20, eps=0.05, seed=12)
        full = full_sinkhorn(p, tol=1e-10)
        block = block_sinkhorn(p, block=20, tol=1e-10, record_every=10)
        self.assertAlmostEqual(
            dual_objective(p, full.f, full.g),
            dual_objective(p, block.f, block.g),
            delta=1e-7,
        )


class TestMinibatchSSS(unittest.TestCase):
    def test_estimate_unbiased_uniform_and_mass(self):
        p = make_problem(60, 8, eps=0.1, seed=13, marginal="skew")
        r = full_sinkhorn(p, tol=1e-10)
        _, col = marginals(p, r.f, r.g)
        rng = random.Random(0)
        for probs, draw in (
            (None, lambda: rng.randrange(p.m)),
            (p.a, lambda: rng.choices(range(p.m), weights=p.a)[0]),
        ):
            acc = [0.0] * p.n
            trials = 4000
            for _ in range(trials):
                rows = [draw() for _ in range(10)]
                est = minibatch_colsum_estimate(p, r.f, r.g, rows, probs=probs)
                for j in range(p.n):
                    acc[j] += est[j] / trials
            for j in range(p.n):
                self.assertAlmostEqual(acc[j], col[j], delta=0.02)

    def test_no_importance_scales_estimate_down(self):
        p = make_problem(50, 6, eps=0.1, seed=14)
        rows = [0, 3, 3, 7, 20]
        f, g = [0.0] * p.m, [0.0] * p.n
        with_imp = minibatch_colsum_estimate(p, f, g, rows, importance=True)
        without = minibatch_colsum_estimate(p, f, g, rows, importance=False)
        for x, y in zip(with_imp, without):
            self.assertAlmostEqual(x, y * p.m / len(rows), places=10)

    def test_eta_one_oscillates_small_eta_better(self):
        p = make_problem(400, 20, eps=0.05, seed=0)
        hot = sss_sinkhorn(p, batch=20, eta=1.0, tol=0.0,
                           max_steps=800, record_every=50)
        calm = sss_sinkhorn(p, batch=20, eta=0.05, tol=0.0,
                            max_steps=800, record_every=50)
        self.assertGreater(hot.history[-1][1], 1.0)
        self.assertLess(calm.history[-1][1], hot.history[-1][1])

    def test_no_importance_diverges(self):
        p = make_problem(400, 20, eps=0.05, seed=0)
        ok = sss_sinkhorn(p, batch=20, eta=0.2, tol=0.0,
                          max_steps=400, record_every=50)
        bad = sss_sinkhorn(p, batch=20, eta=0.2, tol=0.0, max_steps=400,
                           record_every=50, importance=False)
        self.assertGreater(bad.history[-1][1], 100 * max(ok.history[-1][1], 1.0))

    def test_mass_sampling_helps_skewed_marginals(self):
        p = make_problem(1000, 20, eps=0.05, seed=0, marginal="skew")
        uniform = sss_sinkhorn(p, batch=50, eta=0.2, tol=0.0,
                               max_steps=2000, record_every=100)
        mass = sss_sinkhorn(p, batch=50, eta=0.2, tol=0.0, max_steps=2000,
                            record_every=100, sampling="mass")
        self.assertLess(mass.history[-1][1], uniform.history[-1][1])

    def test_deterministic_per_seed(self):
        p = make_problem(100, 10, eps=0.05, seed=15)
        r1 = sss_sinkhorn(p, batch=10, eta=0.2, tol=0.0, max_steps=50)
        r2 = sss_sinkhorn(p, batch=10, eta=0.2, tol=0.0, max_steps=50)
        r3 = sss_sinkhorn(p, batch=10, eta=0.2, tol=0.0, max_steps=50, seed=1)
        self.assertEqual(r1.g, r2.g)
        self.assertNotEqual(r1.g, r3.g)

    def test_evals_to_tol(self):
        p = make_problem(100, 10, eps=0.1, seed=16)
        r = full_sinkhorn(p, tol=1e-8)
        self.assertIsNotNone(evals_to_tol(r, 1e-6))
        self.assertIsNone(evals_to_tol(r, 1e-15))
        self.assertLessEqual(evals_to_tol(r, 1e-2), evals_to_tol(r, 1e-6))

    def test_invalid_arguments(self):
        p = make_problem(20, 5, eps=0.1, seed=17)
        with self.assertRaises(ValueError):
            block_sinkhorn(p, block=21)
        with self.assertRaises(ValueError):
            block_sinkhorn(p, block=5, order="spiral")
        with self.assertRaises(ValueError):
            sss_sinkhorn(p, batch=5, sampling="latin")
        with self.assertRaises(ValueError):
            make_problem(10, 5, marginal="zipf")


if __name__ == "__main__":
    unittest.main()
