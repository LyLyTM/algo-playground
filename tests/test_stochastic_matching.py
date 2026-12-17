"""Test stochastic matching (arXiv:2612.26918): oracle liệt kê chính xác."""

import itertools
import math
import random
import unittest

from algo_playground.stochastic_matching import (
    BipartiteInstance,
    Edge,
    StochasticGraph,
    bridge_instance,
    conditional_use_probability,
    greedy_marginal,
    mean_sampled_ratio,
    optimal_query,
    random_edges,
    random_instance,
    sampled_union,
    star_budget_for_ratio,
    star_edges,
    star_ratio,
    top_p,
    top_w,
    top_wp,
    weighted_trap_instance,
)


class TestExactOracle(unittest.TestCase):
    def test_sos_matches_bruteforce(self):
        g = random_instance(8, 14, p=0.3, seed=3)
        rng = random.Random(0)
        for _ in range(30):
            q = rng.randrange(1 << g.m)
            self.assertAlmostEqual(g.expected_value(q),
                                   g.expected_value_bruteforce(q), places=9)

    def test_sos_with_forced_edges(self):
        edges = [Edge(0, 1, 2.0, 1.0), Edge(1, 2, 3.0, 0.5),
                 Edge(2, 3, 1.0, 1.0), Edge(0, 3, 4.0, 0.25)]
        g = StochasticGraph(edges)
        for q in range(1 << g.m):
            self.assertAlmostEqual(g.expected_value(q),
                                   g.expected_value_bruteforce(q), places=9)

    def test_best_matching_is_valid_and_optimal(self):
        g = random_instance(9, 16, p=0.4, seed=5)
        rng = random.Random(1)
        for _ in range(50):
            mask = rng.randrange(1 << g.m)
            matching = g.best_matching(mask)
            self.assertEqual(matching & ~mask, 0)
            used = []
            value = 0.0
            for i, e in enumerate(g.edges):
                if matching >> i & 1:
                    used += [e.u, e.v]
                    value += e.w
            self.assertEqual(len(used), len(set(used)))
            self.assertAlmostEqual(value, g.best_value(mask), places=9)

    def test_query_all_and_empty(self):
        g = random_instance(8, 12, p=0.2, seed=2)
        self.assertAlmostEqual(g.ratio((1 << g.m) - 1), 1.0, places=9)
        self.assertEqual(g.expected_value(0), 0.0)
        self.assertGreater(g.expected_optimum(), 0.0)

    def test_expected_value_monotone_in_query(self):
        g = random_instance(8, 14, p=0.25, seed=6)
        rng = random.Random(2)
        for _ in range(50):
            q = rng.randrange(1 << g.m)
            i = rng.randrange(g.m)
            self.assertGreaterEqual(g.expected_value(q | (1 << i)) + 1e-12,
                                    g.expected_value(q))

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            StochasticGraph([Edge(0, 0, 1.0, 0.5)])
        with self.assertRaises(ValueError):
            StochasticGraph([Edge(0, 1, 1.0, 0.0)])
        with self.assertRaises(ValueError):
            StochasticGraph([Edge(0, 1, -1.0, 0.5)])


class TestStarLowerBound(unittest.TestCase):
    def test_star_formula_matches_enumeration(self):
        g = StochasticGraph(star_edges(10, 0.2))
        q = (1 << 3) - 1  # truy vấn 3 cạnh đầu
        self.assertAlmostEqual(g.ratio(q), star_ratio(10, 0.2, 3), places=9)

    def test_fixed_budget_collapses_as_p_shrinks(self):
        ratios = [star_ratio(10000, p, 3) for p in (0.5, 0.1, 0.02, 0.01)]
        self.assertEqual(ratios, sorted(ratios, reverse=True))
        self.assertLess(ratios[-1], 0.03)

    def test_budget_scales_like_one_over_p(self):
        for p in (0.2, 0.1, 0.05, 0.01):
            b = star_budget_for_ratio(p, 0.95)
            self.assertAlmostEqual(b * p, math.log(20), delta=0.31)
            self.assertGreaterEqual(1 - (1 - p) ** b, 0.95)
            self.assertLess(1 - (1 - p) ** (b - 1), 0.95)

    def test_c_over_p_keeps_constant_ratio(self):
        for p in (0.1, 0.05, 0.02, 0.01):
            ratio = star_ratio(100000, p, math.ceil(3 / p))
            self.assertGreater(ratio, 0.95)
            self.assertLess(ratio, 0.965)


class TestSampledUnion(unittest.TestCase):
    def test_degree_never_exceeds_r(self):
        g = random_instance(10, 18, p=0.3, seed=1)
        rng = random.Random(4)
        for r in (1, 3, 8):
            for _ in range(30):
                self.assertLessEqual(g.max_degree(sampled_union(g, r, rng)), r)

    def test_ratio_grows_with_r(self):
        g = random_instance(10, 18, p=0.2, seed=1)
        ratios = [mean_sampled_ratio(g, r, trials=60, seed=7)["ratio"]
                  for r in (1, 4, 13, 34)]
        self.assertEqual(ratios, sorted(ratios))
        self.assertLess(ratios[0], 0.3)
        self.assertGreater(ratios[-1], 0.95)

    def test_actual_degree_far_below_r(self):
        g, _ = bridge_instance()
        stats = mean_sampled_ratio(g, 60, trials=200, seed=3)
        self.assertLess(stats["max_degree"], 4.0)  # r=60 nhưng bậc ~2,6
        self.assertGreater(stats["ratio"], 0.97)

    def test_heuristics_respect_budget(self):
        g = random_instance(10, 18, p=0.2, seed=1, p_spread=0.8)
        rng = random.Random(0)
        for budget in (1, 2, 3):
            for q in (top_p(g, budget), top_w(g, budget), top_wp(g, budget),
                      random_edges(g, budget, rng),
                      greedy_marginal(g, budget)):
                self.assertLessEqual(g.max_degree(q), budget)

    def test_greedy_marginal_myopic_under_degree_cap(self):
        # Ngay cả greedy marginal dùng oracle kỳ vọng chính xác cũng thua
        # optimum tập truy vấn rõ rệt ở ngân sách nhỏ: chọn một cạnh khóa
        # bậc của hai đầu mút, cái giá chỉ lộ ở các bước sau.
        g = random_instance(7, 11, p=0.3, seed=8)
        _, opt1 = optimal_query(g, 1)
        self.assertAlmostEqual(g.ratio(greedy_marginal(g, 1)), 0.3911,
                               places=3)
        self.assertAlmostEqual(opt1, 0.5579, places=3)
        self.assertLess(g.ratio(greedy_marginal(g, 1)), opt1 - 0.15)
        for budget in (1, 2, 3):
            _, opt_ratio = optimal_query(g, budget)
            self.assertLessEqual(g.ratio(greedy_marginal(g, budget)),
                                 opt_ratio + 1e-9)
            self.assertLessEqual(g.ratio(top_wp(g, budget)), opt_ratio + 1e-9)

    def test_score_greedy_beats_sampled_on_random_instance(self):
        # Kết quả âm: hợp mẫu là bảo đảm worst-case, không tối ưu instance.
        g = random_instance(10, 18, p=0.2, seed=1)
        sampled = mean_sampled_ratio(g, 13, trials=60, seed=7)
        self.assertGreater(g.ratio(top_w(g, 3)), sampled["ratio"])
        self.assertLess(sampled["max_degree"], 6.0)


class TestBridgeAndTrap(unittest.TestCase):
    def test_bridge_conditional_use_is_one(self):
        g, bi = bridge_instance()
        self.assertAlmostEqual(conditional_use_probability(g, bi), 1.0,
                               places=9)

    def test_bridge_inclusion_probability(self):
        g, bi = bridge_instance(p_bridge=0.05)
        rng = random.Random(3)
        trials = 400
        hits = sum(1 for _ in range(trials)
                   if sampled_union(g, 20, rng) >> bi & 1)
        self.assertAlmostEqual(hits / trials, 1 - 0.95 ** 20, delta=0.06)

    def test_score_heuristics_miss_bridge(self):
        g, bi = bridge_instance()
        for budget in (1, 2):
            self.assertFalse(top_p(g, budget) >> bi & 1)
            self.assertFalse(top_wp(g, budget) >> bi & 1)
        self.assertTrue(top_w(g, 1) >> bi & 1)
        # Không truy vấn cầu thì tỉ lệ trần đúng 0,803 dù truy vấn hết còn lại
        full = (1 << g.m) - 1
        self.assertAlmostEqual(g.ratio(full ^ (1 << bi)), 0.803, places=3)

    def test_optimal_budget_one_contains_bridge_but_greedy_misses(self):
        g, bi = bridge_instance()
        mask, ratio = optimal_query(g, 1)
        self.assertTrue(mask >> bi & 1)
        self.assertAlmostEqual(ratio, 0.9244, places=3)
        self.assertFalse(greedy_marginal(g, 1) >> bi & 1)
        self.assertLess(g.ratio(greedy_marginal(g, 1)), ratio - 0.15)

    def test_trap_budget_one_ceiling(self):
        g = weighted_trap_instance()
        _, opt_ratio = optimal_query(g, 1)
        self.assertAlmostEqual(opt_ratio, 1.0 / 1.95, places=6)
        self.assertLess(g.ratio(top_p(g, 1)), opt_ratio - 0.04)
        self.assertAlmostEqual(g.ratio(top_wp(g, 1)), opt_ratio, places=9)
        # Ngân sách 2: top_p vẫn thua xa vì bỏ cạnh nặng
        self.assertLess(g.ratio(top_p(g, 2)), g.ratio(top_wp(g, 2)) - 0.4)


class TestMisspecification(unittest.TestCase):
    def setUp(self):
        self.g = random_instance(10, 18, p=0.15, seed=2, p_spread=1.0)

    def test_uniform_and_permuted_p_collapse(self):
        g = self.g
        true = mean_sampled_ratio(g, 4, trials=100, seed=11)["ratio"]
        uniform = mean_sampled_ratio(g, 4, trials=100, seed=11,
                                     p_hat=[0.15] * g.m)["ratio"]
        rng = random.Random(0)
        perm = [e.p for e in g.edges]
        rng.shuffle(perm)
        permuted = mean_sampled_ratio(g, 4, trials=100, seed=11,
                                      p_hat=perm)["ratio"]
        self.assertLess(uniform, true - 0.25)
        self.assertLess(permuted, true - 0.25)

    def test_overestimating_p_is_harmless(self):
        g = self.g
        true = mean_sampled_ratio(g, 4, trials=100, seed=11)
        double = mean_sampled_ratio(
            g, 4, trials=100, seed=11,
            p_hat=[min(0.99, e.p * 2) for e in g.edges])
        self.assertGreaterEqual(double["ratio"], true["ratio"] - 0.02)
        self.assertGreater(double["size"], true["size"])


class TestConditionalUse(unittest.TestCase):
    def test_inclusion_equals_p_times_conditional_use(self):
        g = random_instance(8, 14, p=0.2, seed=4)
        rng = random.Random(9)
        trials = 4000
        counts = [0] * g.m
        for _ in range(trials):
            q = sampled_union(g, 1, rng)
            for i in range(g.m):
                if q >> i & 1:
                    counts[i] += 1
        for i, e in enumerate(g.edges):
            exact = e.p * conditional_use_probability(g, i)
            self.assertAlmostEqual(counts[i] / trials, exact, delta=0.025)


class TestBipartite(unittest.TestCase):
    def test_matching_matches_bruteforce(self):
        inst = BipartiteInstance.random(5, p=0.5, seed=2)
        rng = random.Random(0)
        for _ in range(30):
            present = inst.sample_present(rng)
            value, matching = inst.max_weight_matching(present)
            cells = [(i, j) for i in range(5) for j in range(5)
                     if present[i] >> j & 1]
            brute = 0.0
            for size in range(6):
                for combo in itertools.combinations(cells, size):
                    rows = [i for i, _ in combo]
                    cols = [j for _, j in combo]
                    if len(set(rows)) == size and len(set(cols)) == size:
                        brute = max(brute,
                                    sum(inst.w[i][j] for i, j in combo))
            self.assertAlmostEqual(value, brute, places=9)
            self.assertAlmostEqual(
                sum(inst.w[i][j] for i, j in matching), value, places=9)

    def test_greedy_query_degree_cap(self):
        inst = BipartiteInstance.random(8, p=0.1, seed=1)
        q = inst.greedy_query(2, lambda i, j: inst.w[i][j] * inst.p[i][j])
        rows, cols = inst.query_degrees(q)
        self.assertLessEqual(max(rows + cols), 2)

    def test_ratio_collapses_on_r_times_p(self):
        # Cùng r*p=1,6 với p khác nhau 4 lần cho tỉ lệ gần nhau.
        ratios = []
        for p, r in ((0.05, 32), (0.1, 16), (0.2, 8)):
            inst = BipartiteInstance.random(8, p=p, seed=1)
            rng = random.Random(42)
            evals = [inst.sample_present(rng) for _ in range(200)]
            opt = inst.optimum_mc(evals)
            vals = [inst.evaluate(inst.sampled_union_query(r, rng), evals)
                    / opt for _ in range(20)]
            ratios.append(sum(vals) / len(vals))
        for ratio in ratios:
            self.assertGreater(ratio, 0.6)
            self.assertLess(ratio, 0.9)
        self.assertLess(max(ratios) - min(ratios), 0.15)


if __name__ == "__main__":
    unittest.main()
