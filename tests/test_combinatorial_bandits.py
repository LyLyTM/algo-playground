"""Test combinatorial bandits (arXiv:2612.26992): oracle liệt kê chính xác."""

import itertools
import math
import random
import unittest
from fractions import Fraction

from algo_playground.combinatorial_bandits import (
    Coverage,
    alpha_k,
    best_set,
    cut_value,
    estimator_mc,
    estimator_second_moment,
    etc_arms,
    exp3_arms,
    explore_exploit_regret,
    greedy,
    greedy_slacks,
    hedge_full_info,
    identifiability_pair,
    item_plugin,
    loglog_slope,
    optimal_sampling,
    planted_coverage,
    random_arm_mean,
    random_subset_expectation,
    run_switch,
    sparse_modular,
    symmetric_weights,
    tight_greedy_instance,
)


class TestGreedyTight(unittest.TestCase):
    def test_alpha_k_values(self):
        self.assertAlmostEqual(alpha_k(1), 1.0)
        self.assertAlmostEqual(alpha_k(2), 0.75)
        self.assertAlmostEqual(alpha_k(3), 19 / 27)
        self.assertGreater(alpha_k(100), 1 - 1 / math.e)
        self.assertLess(alpha_k(100), alpha_k(3))

    def test_tight_instance_ratio_exact(self):
        for k in (2, 3, 4, 5, 6):
            cov = tight_greedy_instance(k)
            G, _ = greedy(cov.value, 2 * k, k)
            _, fo = best_set(cov.value, 2 * k, k)
            self.assertEqual(G, tuple(range(k)))  # hòa phá về mồi
            self.assertAlmostEqual(cov.value(G) / fo, alpha_k(k), places=12)
            self.assertAlmostEqual(fo, k, places=12)

    def test_tie_break_decides_everything(self):
        # phá hòa về phía tối ưu thì greedy đạt tối ưu tuyệt đối
        k = 4
        cov = tight_greedy_instance(k)
        order = list(range(k, 2 * k)) + list(range(k))
        G, _ = greedy(cov.value, 2 * k, k, order=order)
        self.assertAlmostEqual(cov.value(G), k, places=12)

    def test_slack_identity_random_coverage(self):
        for seed in range(5):
            r = random.Random(seed)
            U = 20
            cov = Coverage([r.random() for _ in range(U)],
                           [set(r.sample(range(U), 5)) for _ in range(12)])
            _, slacks, weights, lhs, rhs = greedy_slacks(cov.value, 12, 3)
            self.assertTrue(all(s >= -1e-9 for s in slacks))
            self.assertAlmostEqual(sum(weights), 1.0, places=12)
            self.assertAlmostEqual(lhs, rhs, places=9)
            self.assertLessEqual(lhs, 1e-9)

    def test_slacks_zero_on_tight_instance(self):
        cov = tight_greedy_instance(3)
        _, slacks, _, lhs, rhs = greedy_slacks(cov.value, 6, 3)
        self.assertTrue(all(abs(s) < 1e-12 for s in slacks))
        self.assertAlmostEqual(lhs, 0.0, places=12)
        self.assertAlmostEqual(rhs, 0.0, places=12)

    def test_greedy_never_below_alpha_random(self):
        for seed in range(10):
            r = random.Random(100 + seed)
            U = 24
            cov = Coverage([r.random() ** 2 for _ in range(U)],
                           [set(r.sample(range(U), 6)) for _ in range(12)])
            G, _ = greedy(cov.value, 12, 3)
            _, fo = best_set(cov.value, 12, 3)
            self.assertGreaterEqual(cov.value(G), alpha_k(3) * fo - 1e-12)


class TestIdentifiability(unittest.TestCase):
    def test_feasible_values_identical_infeasible_differs(self):
        for k in (2, 3, 4):
            _, _, v0 = identifiability_pair(k, Fraction(0))
            _, _, v1 = identifiability_pair(k, Fraction(1))
            _, _, v2 = identifiability_pair(k, Fraction(2))
            self.assertEqual(v0[:k + 1], v1[:k + 1])
            self.assertEqual(v1[:k + 1], v2[:k + 1])
            self.assertEqual(abs(v2[k + 1] - v0[k + 1]), 2)

    def test_weights_nonnegative_on_family(self):
        for k in (2, 3, 4, 5):
            for t in (Fraction(0), Fraction(1, 2), Fraction(1),
                      Fraction(3, 2), Fraction(2)):
                self.assertTrue(all(a >= 0 for a in symmetric_weights(k, t)))

    def test_marginal_of_infeasible_addition_unidentifiable(self):
        # k=3: marginal item thứ 4 là 2, 1 hoặc 0 tùy t, giá trị khả thi y hệt
        marginals = []
        for t in (Fraction(0), Fraction(1), Fraction(2)):
            _, _, vals = identifiability_pair(3, t)
            marginals.append(vals[4] - vals[3])
        self.assertEqual(marginals, [Fraction(2), Fraction(1), Fraction(0)])

    def test_all_feasible_sets_agree_not_just_sizes(self):
        k = 3
        _, f0, _ = identifiability_pair(k, Fraction(0))
        _, f2, _ = identifiability_pair(k, Fraction(2))
        for s in range(k + 1):
            for S in itertools.combinations(range(k + 1), s):
                self.assertEqual(f0(S), f2(S))
        self.assertNotEqual(f0((0, 1, 2, 3)), f2((0, 1, 2, 3)))


class TestEstimator(unittest.TestCase):
    def test_concentrated_coefficient_uniform_sampling(self):
        A = 220
        c = [0.0] * A
        c[0] = 1.0
        fv = [0.5] * A
        q = [1 / A] * A
        # moment bậc hai phình đúng A/2: hệ số lấy mẫu c/q = 220 không chặn
        self.assertAlmostEqual(estimator_second_moment(c, fv, q), A / 2)

    def test_optimal_sampling_concentrates(self):
        A = 220
        c = [0.0] * A
        c[0] = 1.0
        fv = [0.5] * A
        q = optimal_sampling(c, fv)
        self.assertAlmostEqual(q[0], 1.0)
        self.assertAlmostEqual(estimator_second_moment(c, fv, q), 0.5)

    def test_optimal_sampling_formula(self):
        c = [1.0, -2.0, 0.5]
        fv = [0.25, 0.5, 1.0]
        q = optimal_sampling(c, fv)
        raw = [abs(ci) * math.sqrt(v) for ci, v in zip(c, fv)]
        for qi, ri in zip(q, raw):
            self.assertAlmostEqual(qi, ri / sum(raw), places=12)
        # moment tối ưu = (sum |c| sqrt(f))^2
        self.assertAlmostEqual(estimator_second_moment(c, fv, q),
                               sum(raw) ** 2, places=12)

    def test_estimator_unbiased_mc(self):
        c = [1.0, -1.0, 2.0]
        fv = [0.3, 0.6, 0.5]
        q = [1 / 3] * 3
        mean, second = estimator_mc(c, fv, q, 60000, seed=3)
        self.assertAlmostEqual(mean, sum(ci * v for ci, v in zip(c, fv)),
                               delta=0.05)
        self.assertAlmostEqual(second, estimator_second_moment(c, fv, q),
                               delta=0.6)

    def test_bounded_sampling_coefficient_bounds_moment(self):
        # |c_S|/q_S <= B mọi S  =>  E[est^2] <= B * sum |c_S| f_S
        r = random.Random(0)
        A = 50
        c = [r.uniform(-1, 1) for _ in range(A)]
        fv = [r.random() for _ in range(A)]
        q = optimal_sampling(c, fv)
        B = max(abs(ci) / qi for ci, qi in zip(c, q) if qi > 0)
        self.assertLessEqual(estimator_second_moment(c, fv, q),
                             B * sum(abs(ci) * v for ci, v in zip(c, fv))
                             + 1e-9)


class TestRandomPlay(unittest.TestCase):
    def test_random_subset_at_least_p_full(self):
        cov = planted_coverage()
        full = cov.value(tuple(range(12)))
        for p in (0.1, 0.25, 0.5, 0.75):
            self.assertGreaterEqual(
                random_subset_expectation(cov.value, 12, p), p * full - 1e-12)

    def test_random_arm_mean_planted(self):
        cov = planted_coverage()
        _, fo = best_set(cov.value, 12, 3)
        rho = random_arm_mean(cov.value, 12, 3) / fo
        # khám phá ngẫu nhiên đã đạt 71,7% tối ưu > alpha_3 = 70,4%
        self.assertAlmostEqual(rho, 0.56484375 / 0.7875, places=9)
        self.assertGreater(rho, alpha_k(3))

    def test_random_arm_mean_sparse(self):
        _, fm = sparse_modular()
        _, fo = best_set(fm, 12, 3)
        self.assertAlmostEqual(random_arm_mean(fm, 12, 3) / fo, 0.275,
                               places=9)

    def test_cut_random_subset_closed_form(self):
        cut = cut_value(12)
        # E|S|(12-|S|)/36 với S~Bin(12,p): (12*11 p(1-p))/36
        for p in (0.25, 0.5, 0.75):
            self.assertAlmostEqual(random_subset_expectation(cut, 12, p),
                                   132 * p * (1 - p) / 36, places=12)
        self.assertAlmostEqual(random_subset_expectation(cut, 12, 0.5),
                               11 / 12, places=12)


class TestExploreExploitCurve(unittest.TestCase):
    def test_alpha_regret_grows_two_thirds(self):
        # exploit đúng alpha*best, khám phá nghèo hơn: regret ~ T^{2/3}
        _, fm = sparse_modular()
        b = best_set(fm, 12, 3)[1]
        mean = random_arm_mean(fm, 12, 3)
        Ts = [1000, 10000, 100000]
        regs = [explore_exploit_regret(alpha_k(3), b, alpha_k(3) * b, mean, T)
                for T in Ts]
        self.assertTrue(all(x > 0 for x in regs))
        self.assertAlmostEqual(loglog_slope(Ts, regs), 2 / 3, delta=0.03)

    def test_smaller_alpha_regret_bounded(self):
        _, fm = sparse_modular()
        b = best_set(fm, 12, 3)[1]
        mean = random_arm_mean(fm, 12, 3)
        # alpha' = alpha - 0,05: regret đạt đỉnh rồi giảm, bị chặn độc lập T
        vals = [explore_exploit_regret(alpha_k(3) - 0.05, b,
                                       alpha_k(3) * b, mean, T)
                for T in (10, 100, 1000, 10000, 100000)]
        self.assertLess(vals[-1], vals[1])
        self.assertLess(max(vals), 5.0)


class TestLearners(unittest.TestCase):
    def test_plugin_beats_exp3_arms_coverage(self):
        cov = planted_coverage()
        b = best_set(cov.value, 12, 3)[1]
        T = 2000
        reg_plugin = sum(b * T - item_plugin(cov.value, 12, 3, T, s)[0]
                         for s in range(4)) / 4
        reg_exp3 = sum(b * T - exp3_arms(cov.value, 12, 3, T, s)
                       for s in range(4)) / 4
        self.assertLess(reg_plugin, reg_exp3 / 3)

    def test_plugin_beats_etc_sparse(self):
        _, fm = sparse_modular()
        b = best_set(fm, 12, 3)[1]
        T = 2000
        reg_plugin = sum(b * T - item_plugin(fm, 12, 3, T, s)[0]
                         for s in range(4)) / 4
        reg_etc = sum(b * T - etc_arms(fm, 12, 3, T, int(6 * T ** (2 / 3)), s)
                      for s in range(4)) / 4
        self.assertLess(reg_plugin, reg_etc / 3)

    def test_hedge_full_info_regret_sqrt_scale(self):
        cov = planted_coverage()
        b = best_set(cov.value, 12, 3)[1]
        regs = [b * T - hedge_full_info(cov.value, 12, 3, T)
                for T in (500, 2000, 8000)]
        self.assertTrue(all(x > 0 for x in regs))
        self.assertAlmostEqual(loglog_slope([500, 2000, 8000], regs), 0.5,
                               delta=0.05)

    def test_etc_collapses_under_switch_plugin_survives(self):
        T = 4000
        reg_etc = sum(0.5 * T - run_switch("etc", T, s) for s in range(4)) / 4
        reg_plugin = sum(0.5 * T - run_switch("plugin", T, s)
                         for s in range(4)) / 4
        # commit vào tập pha 1: regret tuyến tính ~0,15T; plugin thích ứng
        self.assertGreater(reg_etc, 0.1 * T)
        self.assertLess(reg_plugin, 0.05 * T)

    def test_exp3_arms_pays_for_arm_count(self):
        # regret EXP3 trên 220 tập ở T=8000 vẫn cỡ tuyến tính thực dụng
        cov = planted_coverage()
        b = best_set(cov.value, 12, 3)[1]
        T = 8000
        reg = sum(b * T - exp3_arms(cov.value, 12, 3, T, s)
                  for s in range(3)) / 3
        self.assertGreater(reg, 0.1 * T)


if __name__ == "__main__":
    unittest.main()
