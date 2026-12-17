import itertools
import math
import random
import unittest

from algo_playground.weakly_modular import (
    SetFunction,
    batch_greedy,
    coverage,
    guarantee,
    guarantee_no_curvature,
    local_swap,
    modular,
    pairwise,
    random_coverage,
    random_pairwise,
    sampled_ratios,
    soft_coverage,
)


def clones_instance():
    sets = [{0, 10 + i} for i in range(5)] + [{i} for i in range(1, 8)]
    ew = [10] + [9] * 7 + [0] * 3 + [0.01] * 5
    return SetFunction(coverage(sets, ew), 12)


def synergy_trap(n_decoy=4):
    n = n_decoy + 4
    a = [3.0] * n_decoy + [2.9] * 4
    pair = [[0.0] * n for _ in range(n)]
    for i in range(n_decoy, n):
        for j in range(n_decoy, n):
            if i != j:
                pair[i][j] = 2.0
    return SetFunction(pairwise(a, pair), n)


class TestParameters(unittest.TestCase):
    def test_modular_parameters_and_optimality(self):
        rng = random.Random(7)
        sf = SetFunction(modular([rng.uniform(0.2, 2) for _ in range(12)]), 12)
        gamma, eta = sf.ratios()
        alpha, inverse = sf.curvature()
        self.assertAlmostEqual(gamma, 1.0, places=9)
        self.assertAlmostEqual(eta, 1.0, places=9)
        self.assertAlmostEqual(alpha, 0.0, places=9)
        self.assertAlmostEqual(inverse, 0.0, places=9)
        self.assertAlmostEqual(guarantee(alpha, gamma, eta), 1.0, places=9)
        opt, _ = sf.opt(5)
        for b in (1, 2, 3, 5):
            mask, _, _ = batch_greedy(sf, 5, b)
            self.assertAlmostEqual(sf.value(mask), opt, places=9)

    def test_old_guarantee_caps_at_one_minus_inv_e(self):
        # Ngay trên hàm modular (batch greedy tối ưu), bảo đảm cũ chỉ 1-1/e.
        self.assertAlmostEqual(
            guarantee_no_curvature(1.0, 1.0), 1 - 1 / math.e, places=12)
        self.assertAlmostEqual(guarantee(1.0, 1.0, 1.0), 1 - 1 / math.e,
                               places=12)

    def test_guarantee_alpha_limit_and_monotonicity(self):
        self.assertAlmostEqual(guarantee(0.0, 0.6, 0.8), 0.48, places=12)
        self.assertAlmostEqual(guarantee(1e-9, 0.6, 0.8), 0.48, places=6)
        vals = [guarantee(a, 1.0, 1.0) for a in (0, 0.1, 0.25, 0.5, 1.0)]
        self.assertEqual(vals, sorted(vals, reverse=True))
        self.assertAlmostEqual(vals[3], 0.7869, places=3)

    def test_coverage_is_submodular_side(self):
        sf = SetFunction(random_coverage(12, 30, 0.25, random.Random(3)), 12)
        gamma, eta = sf.ratios()
        alpha, inverse = sf.curvature()
        self.assertAlmostEqual(gamma, 1.0, places=9)
        self.assertLess(eta, 0.6)
        self.assertAlmostEqual(alpha, 1.0, places=9)
        self.assertAlmostEqual(inverse, 0.0, places=9)

    def test_synergy_is_supermodular_side_alpha_blind(self):
        sf = SetFunction(random_pairwise(12, random.Random(4), 0.0, 0.35), 12)
        gamma, eta = sf.ratios()
        alpha, inverse = sf.curvature()
        self.assertLess(gamma, 0.8)
        self.assertAlmostEqual(eta, 1.0, places=9)
        # Alpha chỉ nhìn chiều mất mát: synergy thuần alpha=0 dù hàm xa modular.
        self.assertAlmostEqual(alpha, 0.0, places=9)
        self.assertGreater(inverse, 1.0)

    def test_redundancy_pairwise(self):
        sf = SetFunction(random_pairwise(12, random.Random(4), -0.25, 0.0), 12)
        gamma, eta = sf.ratios()
        alpha, inverse = sf.curvature()
        self.assertAlmostEqual(gamma, 1.0, places=9)
        self.assertLess(eta, 0.8)
        self.assertGreater(alpha, 0.9)
        self.assertAlmostEqual(inverse, 0.0, places=9)

    def test_mixed_both_ratios_below_one(self):
        sf = SetFunction(random_pairwise(12, random.Random(4), -0.2, 0.25), 12)
        gamma, eta = sf.ratios()
        alpha, inverse = sf.curvature()
        self.assertLess(gamma, 1.0)
        self.assertLess(eta, 1.0)
        self.assertTrue(0.0 < alpha < 1.0)
        self.assertGreater(inverse, 0.0)

    def test_soft_coverage(self):
        rng = random.Random(11)
        x = [[rng.random() ** 2 for _ in range(20)] for _ in range(12)]
        v = [rng.uniform(0.5, 1.5) for _ in range(20)]
        sf = SetFunction(soft_coverage(x, v), 12)
        gamma, eta = sf.ratios()
        alpha, _ = sf.curvature()
        self.assertAlmostEqual(gamma, 1.0, places=9)
        self.assertLess(eta, 1.0)
        self.assertTrue(0.0 < alpha <= 1.0)
        self.assertTrue(sf.is_monotone())

    def test_ratios_match_naive_definition(self):
        sf = SetFunction(random_pairwise(8, random.Random(2), -0.2, 0.3), 8)
        gamma = eta = math.inf
        for L in range(1 << 8):
            rest = [j for j in range(8) if not L >> j & 1]
            for r in range(1, len(rest) + 1):
                for comb in itertools.combinations(rest, r):
                    S = sum(1 << j for j in comb)
                    joint = sf.values[L | S] - sf.values[L]
                    indiv = sum(sf.marginal(L, j) for j in comb)
                    if joint > 1e-12:
                        gamma = min(gamma, indiv / joint)
                    if indiv > 1e-12:
                        eta = min(eta, joint / indiv)
        g2, e2 = sf.ratios()
        self.assertAlmostEqual(gamma, g2, places=9)
        self.assertAlmostEqual(eta, e2, places=9)

    def test_curvature_dp_matches_brute_pairs(self):
        sf = SetFunction(random_pairwise(8, random.Random(2), -0.2, 0.3), 8)
        alpha = inverse = 0.0
        for j in range(8):
            masks = [m for m in range(1 << 8) if not m >> j & 1]
            for L in masks:
                gL = sf.marginal(L, j)
                if gL <= 1e-12:
                    continue
                for S in masks:
                    if L & ~S == 0:  # L con của S
                        ratio = sf.marginal(S, j) / gL
                        alpha = max(alpha, 1.0 - ratio)
                        inverse = max(inverse, ratio - 1.0)
        a2, i2 = sf.curvature()
        self.assertAlmostEqual(alpha, a2, places=9)
        self.assertAlmostEqual(inverse, i2, places=9)


class TestGuaranteeInAction(unittest.TestCase):
    def test_bound_holds_random_families(self):
        gens = [
            lambda r: random_coverage(12, 30, 0.18, r),
            lambda r: random_pairwise(12, r, -0.25, 0.0),
            lambda r: random_pairwise(12, r, 0.0, 0.35),
            lambda r: random_pairwise(12, r, -0.2, 0.25),
        ]
        for gen in gens:
            for seed in (100, 101, 102):
                sf = SetFunction(gen(random.Random(seed)), 12)
                gamma, eta = sf.ratios(max_batch=5)
                alpha, _ = sf.curvature()
                bound = guarantee(alpha, gamma, eta)
                opt, _ = sf.opt(5)
                for b in (1, 2, 5):
                    mask, _, _ = batch_greedy(sf, 5, b)
                    self.assertGreaterEqual(sf.value(mask) / opt,
                                            bound - 1e-9)

    def test_clones_batch_collapses_sequential_optimal(self):
        sf = clones_instance()
        opt, _ = sf.opt(5)
        self.assertAlmostEqual(opt, 46.01, places=6)
        ratios = {}
        for b in (1, 2, 5):
            mask, _, _ = batch_greedy(sf, 5, b)
            ratios[b] = sf.value(mask) / opt
        self.assertAlmostEqual(ratios[1], 1.0, places=9)
        self.assertTrue(0.7 < ratios[2] < 0.9)
        self.assertAlmostEqual(ratios[5], 0.2182, places=3)
        gamma, eta = sf.ratios(max_batch=5)
        alpha, _ = sf.curvature()
        self.assertLessEqual(guarantee(alpha, gamma, eta), ratios[5])

    def test_synergy_trap_bound_nearly_tight(self):
        sf = synergy_trap()
        opt, _ = sf.opt(4)
        self.assertAlmostEqual(opt, 23.6, places=9)
        for b in (1, 2, 4):
            mask, _, _ = batch_greedy(sf, 4, b)
            self.assertAlmostEqual(sf.value(mask) / opt, 0.5085, places=3)
        gamma, eta = sf.ratios(max_batch=4)
        alpha, inverse = sf.curvature()
        self.assertAlmostEqual(alpha, 0.0, places=9)
        self.assertGreater(inverse, 2.0)
        bound = guarantee(alpha, gamma, eta)
        self.assertAlmostEqual(bound, 0.4915, places=3)
        self.assertLess(0.5085 - bound, 0.02)  # gần chặt

    def test_restricting_ratios_to_batch_size_breaks_bound(self):
        # Gamma phải xét |S| tới k (cỡ OPT), không phải cỡ lô: với lô 2,
        # gamma giới hạn cho "bảo đảm" 0,74 > tỉ lệ thật 0,51 — sai.
        sf = synergy_trap()
        opt, _ = sf.opt(4)
        mask, _, _ = batch_greedy(sf, 4, 2)
        ratio = sf.value(mask) / opt
        g_small, e_small = sf.ratios(max_batch=2)
        alpha, _ = sf.curvature()
        self.assertGreater(guarantee(alpha, g_small, e_small), ratio)
        g_k, e_k = sf.ratios(max_batch=4)
        self.assertLessEqual(guarantee(alpha, g_k, e_k), ratio + 1e-9)

    def test_random_beats_bound_on_clones(self):
        sf = clones_instance()
        opt, _ = sf.opt(5)
        exact_random = sum(
            sf.value(sum(1 << i for i in c))
            for c in itertools.combinations(range(12), 5)) / 792
        gamma, eta = sf.ratios(max_batch=5)
        alpha, _ = sf.curvature()
        # Bảo đảm worst-case 0,18 nằm xa dưới kỳ vọng ngẫu nhiên 0,78.
        self.assertGreater(exact_random / opt, 0.75)
        self.assertLess(guarantee(alpha, gamma, eta), 0.25)

    def test_modular_floor_lowers_alpha_raises_bound(self):
        base = random_coverage(12, 30, 0.25, random.Random(3))
        alphas, bounds = [], []
        for c in (0.0, 0.3, 1.0, 3.0, 10.0):
            sf = SetFunction(lambda S, c=c: c * len(S) + base(S), 12)
            gamma, eta = sf.ratios(max_batch=5)
            alpha, _ = sf.curvature()
            alphas.append(alpha)
            bounds.append(guarantee(alpha, gamma, eta))
        self.assertEqual(alphas, sorted(alphas, reverse=True))
        self.assertEqual(bounds, sorted(bounds))
        self.assertAlmostEqual(alphas[0], 1.0, places=9)
        self.assertLess(alphas[-1], 0.5)


class TestRepairsAndEstimation(unittest.TestCase):
    def test_local_swap_rescues_redundancy_not_synergy(self):
        sf = clones_instance()
        opt, _ = sf.opt(5)
        mask, _, _ = batch_greedy(sf, 5, 5)
        fixed, swaps = local_swap(sf, mask)
        self.assertAlmostEqual(sf.value(fixed), opt, places=9)
        self.assertEqual(swaps, 4)

        trap = synergy_trap()
        mask, _, _ = batch_greedy(trap, 4, 4)
        fixed, swaps = local_swap(trap, mask)
        # Hoán đổi 1-1 không thoát được bẫy synergy: cần đổi cả cụm.
        self.assertEqual(swaps, 0)
        self.assertAlmostEqual(trap.value(fixed), trap.value(mask), places=9)

    def test_sampled_ratios_optimistic_and_bound_plug_in_false(self):
        for sf, k in ((clones_instance(), 5), (synergy_trap(), 4)):
            gamma, eta = sf.ratios(max_batch=k)
            alpha, _ = sf.curvature()
            g_hat, e_hat, a_hat = sampled_ratios(sf, random.Random(5), 200)
            self.assertGreaterEqual(g_hat, gamma - 1e-9)
            self.assertGreaterEqual(e_hat, eta - 1e-9)
            self.assertLessEqual(a_hat, alpha + 1e-9)
            opt, _ = sf.opt(k)
            mask, _, _ = batch_greedy(sf, k, k)
            ratio = sf.value(mask) / opt
            # Cắm ước lượng mẫu vào công thức cho "bảo đảm" bị vi phạm thật.
            self.assertGreater(guarantee(a_hat, g_hat, e_hat), ratio)

    def test_batch_rounds_and_evals(self):
        sf = clones_instance()
        _, rounds, evals = batch_greedy(sf, 5, 1)
        self.assertEqual((rounds, evals), (5, 50))
        _, rounds, evals = batch_greedy(sf, 5, 2)
        self.assertEqual((rounds, evals), (3, 30))
        _, rounds, evals = batch_greedy(sf, 5, 5)
        self.assertEqual((rounds, evals), (1, 12))

    def test_monotone_families(self):
        gens = [
            lambda r: random_coverage(10, 20, 0.2, r),
            lambda r: random_pairwise(10, r, -0.3, 0.3),
        ]
        for gen in gens:
            sf = SetFunction(gen(random.Random(1)), 10)
            self.assertTrue(sf.is_monotone())

    def test_invalid_inputs(self):
        sf = clones_instance()
        with self.assertRaises(ValueError):
            batch_greedy(sf, 0, 1)
        with self.assertRaises(ValueError):
            batch_greedy(sf, 5, 0)
        with self.assertRaises(ValueError):
            SetFunction(modular([1.0]), 0)


if __name__ == "__main__":
    unittest.main()
