"""Test submodular knapsack (mô phỏng arXiv:2612.21633)."""

import math
import random
import statistics
import unittest

from algo_playground.submodular_knapsack import (
    ONE_MINUS_INV_E,
    CoverageInstance,
    brute_force_optimum,
    density_greedy,
    density_plus_singleton,
    density_trap,
    enumerated_greedy,
    enumeration_trap,
    gain_greedy,
    gain_trap,
    lazy_density_greedy,
    random_instance,
    ratio,
    threshold_greedy,
    tight_cardinality,
)


class TestOracleAndValidation(unittest.TestCase):
    def test_optimum_matches_naive(self):
        rng = random.Random(1)
        for _ in range(20):
            inst = random_instance(rng, n=12)
            opt = brute_force_optimum(inst)
            best = 0.0
            for mask in range(1 << inst.n):
                chosen = [i for i in range(inst.n) if mask >> i & 1]
                if inst.cost_of(chosen) <= inst.budget + 1e-12:
                    covered = set()
                    for i in chosen:
                        covered |= inst.sets[i]
                    best = max(best, sum(inst.weights[e] for e in covered))
            self.assertAlmostEqual(opt.value, best, places=9)
            self.assertLessEqual(opt.cost, inst.budget + 1e-9)

    def test_submodular_diminishing_returns(self):
        rng = random.Random(2)
        inst = random_instance(rng, n=14)
        for _ in range(200):
            a = {i for i in range(inst.n) if rng.random() < 0.3}
            b = a | {i for i in range(inst.n) if rng.random() < 0.3}
            rest = [i for i in range(inst.n) if i not in b]
            if not rest:
                continue
            i = rng.choice(rest)
            gain_a = inst.value_free(a | {i}) - inst.value_free(a)
            gain_b = inst.value_free(b | {i}) - inst.value_free(b)
            self.assertGreaterEqual(gain_a + 1e-12, gain_b)
            self.assertGreaterEqual(gain_b, -1e-12)

    def test_validation(self):
        with self.assertRaises(ValueError):
            CoverageInstance([frozenset({0})], [1.0], [0.0], 1.0)
        with self.assertRaises(ValueError):
            CoverageInstance([frozenset({5})], [1.0], [1.0], 1.0)
        with self.assertRaises(ValueError):
            CoverageInstance([frozenset({0})], [1.0], [1.0, 2.0], 1.0)

    def test_query_counting(self):
        inst = density_trap()
        inst.reset_queries()
        inst.value({0})
        inst.value({1})
        self.assertEqual(inst.queries, 2)
        inst.value_free({0, 1})
        self.assertEqual(inst.queries, 2)


class TestTraps(unittest.TestCase):
    def test_density_trap(self):
        inst = density_trap(eps=0.01)
        opt = brute_force_optimum(inst)
        self.assertAlmostEqual(opt.value, 1.0)
        self.assertAlmostEqual(ratio(density_greedy(inst), opt), 0.02)
        self.assertAlmostEqual(ratio(density_plus_singleton(inst), opt), 1.0)
        self.assertAlmostEqual(ratio(gain_greedy(inst), opt), 1.0)

    def test_density_trap_worsens_with_eps(self):
        for eps in (0.1, 0.01, 0.001):
            inst = density_trap(eps)
            opt = brute_force_optimum(inst)
            self.assertAlmostEqual(ratio(density_greedy(inst), opt), 2 * eps)

    def test_gain_trap(self):
        inst = gain_trap(m=10)
        opt = brute_force_optimum(inst)
        self.assertAlmostEqual(opt.value, 1.5)
        self.assertAlmostEqual(ratio(gain_greedy(inst), opt), 1.01 / 1.5)
        self.assertAlmostEqual(ratio(density_greedy(inst), opt), 1.0)

    def test_enumeration_trap(self):
        inst = enumeration_trap()
        opt = brute_force_optimum(inst)
        self.assertAlmostEqual(opt.value, 1.0)
        self.assertAlmostEqual(ratio(density_greedy(inst), opt), 0.52)
        self.assertAlmostEqual(ratio(density_plus_singleton(inst), opt), 0.52)
        self.assertAlmostEqual(ratio(enumerated_greedy(inst, 1), opt), 1.0)

    def test_tight_cardinality_closed_form(self):
        for k in (2, 3, 5, 10, 20):
            inst = tight_cardinality(k)
            r = density_greedy(inst)
            self.assertAlmostEqual(
                r.value / k, 1 - (1 - 1 / k) ** k, delta=1e-4
            )
            self.assertEqual(len(r.chosen), k)

    def test_tight_cardinality_approaches_bound(self):
        ratios = []
        for k in (2, 5, 20, 50):
            inst = tight_cardinality(k)
            ratios.append(density_greedy(inst).value / k)
        self.assertTrue(all(a > b for a, b in zip(ratios, ratios[1:])))
        self.assertAlmostEqual(ratios[-1], ONE_MINUS_INV_E, delta=0.005)
        self.assertGreater(ratios[-1], ONE_MINUS_INV_E)

    def test_tight_optimum_is_k(self):
        for k in (2, 3, 5):
            inst = tight_cardinality(k)
            self.assertAlmostEqual(brute_force_optimum(inst).value, float(k))


class TestRandomInstances(unittest.TestCase):
    def test_lazy_matches_density_exactly(self):
        rng = random.Random(3)
        for _ in range(30):
            inst = random_instance(rng, n=16)
            d = density_greedy(inst)
            lazy = lazy_density_greedy(inst)
            self.assertEqual(d.chosen, lazy.chosen)
            self.assertAlmostEqual(d.value, lazy.value)

    def test_lazy_uses_fewer_queries(self):
        rng = random.Random(4)
        dq, lq = [], []
        for _ in range(30):
            inst = random_instance(rng, n=16, budget_frac=0.35)
            dq.append(density_greedy(inst).queries)
            lq.append(lazy_density_greedy(inst).queries)
        self.assertLess(statistics.mean(lq), 0.65 * statistics.mean(dq))

    def test_density_beats_gain_on_average(self):
        rng = random.Random(5)
        dr, gr = [], []
        for _ in range(40):
            inst = random_instance(rng, n=16, budget_frac=0.2)
            opt = brute_force_optimum(inst)
            dr.append(ratio(density_greedy(inst), opt))
            gr.append(ratio(gain_greedy(inst), opt))
        self.assertGreater(statistics.mean(dr), statistics.mean(gr) + 0.03)

    def test_enumeration_improves_and_costs_queries(self):
        rng = random.Random(6)
        r0, r1, r2, q0, q1, q2 = [], [], [], [], [], []
        for _ in range(15):
            inst = random_instance(rng, n=16, budget_frac=0.35)
            opt = brute_force_optimum(inst)
            a = enumerated_greedy(inst, 0)
            b = enumerated_greedy(inst, 1)
            c = enumerated_greedy(inst, 2)
            r0.append(ratio(a, opt)); r1.append(ratio(b, opt)); r2.append(ratio(c, opt))
            q0.append(a.queries); q1.append(b.queries); q2.append(c.queries)
        self.assertLessEqual(statistics.mean(r0), statistics.mean(r1))
        self.assertLessEqual(statistics.mean(r1), statistics.mean(r2))
        self.assertGreater(statistics.mean(r2), 0.99)
        self.assertLess(statistics.mean(q0), statistics.mean(q1))
        self.assertLess(statistics.mean(q1), statistics.mean(q2))

    def test_singleton_helps_tiny_budget(self):
        rng = random.Random(9)
        dr, sr = [], []
        for _ in range(40):
            inst = random_instance(rng, n=16, budget_frac=0.06)
            opt = brute_force_optimum(inst)
            dr.append(ratio(density_greedy(inst), opt))
            sr.append(ratio(density_plus_singleton(inst), opt))
        self.assertGreater(statistics.mean(sr), statistics.mean(dr) + 0.03)

    def test_unit_cost_greedy_above_bound(self):
        rng = random.Random(17)
        for _ in range(40):
            inst = random_instance(
                rng, n=16, budget_frac=0.3, cost_lo=1.0, cost_hi=1.0
            )
            opt = brute_force_optimum(inst)
            self.assertGreaterEqual(
                ratio(density_greedy(inst), opt), ONE_MINUS_INV_E - 1e-9
            )

    def test_feasibility_all_algorithms(self):
        rng = random.Random(8)
        for _ in range(20):
            inst = random_instance(rng, n=14)
            for f in (density_greedy, gain_greedy, density_plus_singleton,
                      lazy_density_greedy):
                self.assertLessEqual(f(inst).cost, inst.budget + 1e-9)
            self.assertLessEqual(
                enumerated_greedy(inst, 2).cost, inst.budget + 1e-9
            )
            self.assertLessEqual(
                threshold_greedy(inst, tau=0.5).cost, inst.budget + 1e-9
            )


class TestThresholdAndNoise(unittest.TestCase):
    def test_threshold_cheap_but_weaker(self):
        rng = random.Random(5)
        tr, dr, tq, dq = [], [], [], []
        for _ in range(40):
            inst = random_instance(rng, n=16, budget_frac=0.35)
            opt = brute_force_optimum(inst)
            t = threshold_greedy(inst, tau=ONE_MINUS_INV_E * opt.value / inst.budget)
            d = density_greedy(inst)
            tr.append(ratio(t, opt)); dr.append(ratio(d, opt))
            tq.append(t.queries); dq.append(d.queries)
        self.assertLess(statistics.mean(tr), statistics.mean(dr) - 0.05)
        self.assertLess(statistics.mean(tq), 0.35 * statistics.mean(dq))

    def test_threshold_order_sensitive(self):
        rng = random.Random(21)
        spreads = []
        for _ in range(20):
            inst = random_instance(rng, n=16, budget_frac=0.35)
            opt = brute_force_optimum(inst)
            vals = []
            for _ in range(8):
                perm = list(range(inst.n))
                rng.shuffle(perm)
                shuffled = CoverageInstance(
                    [inst.sets[i] for i in perm],
                    inst.weights,
                    [inst.costs[i] for i in perm],
                    inst.budget,
                )
                vals.append(
                    ratio(
                        threshold_greedy(
                            shuffled,
                            tau=ONE_MINUS_INV_E * opt.value / inst.budget,
                        ),
                        opt,
                    )
                )
            spreads.append(max(vals) - min(vals))
        self.assertGreater(statistics.mean(spreads), 0.05)

    def test_threshold_huge_tau_picks_nothing(self):
        inst = random_instance(random.Random(1), n=10)
        self.assertEqual(threshold_greedy(inst, tau=1e9).chosen, ())

    def test_noise_hurts_and_repeats_recover(self):
        def run(noise, repeats):
            rng = random.Random(13)
            rs, qs = [], []
            for _ in range(25):
                inst = random_instance(rng, n=16, budget_frac=0.35)
                opt = brute_force_optimum(inst)
                r = density_greedy(inst, noise=noise, rng=rng, repeats=repeats)
                rs.append(ratio(r, opt))
                qs.append(r.queries)
            return statistics.mean(rs), statistics.mean(qs)

        clean, clean_q = run(0.0, 1)
        noisy, _ = run(1.0, 1)
        recovered, recovered_q = run(1.0, 4)
        self.assertLess(noisy, clean - 0.04)
        self.assertGreater(recovered, noisy + 0.02)
        self.assertGreater(recovered_q, 3 * clean_q)

    def test_query_scaling_density_vs_lazy(self):
        rng = random.Random(3)
        inst = random_instance(rng, n=160, universe=120, budget_frac=0.3)
        d = density_greedy(inst)
        lazy = lazy_density_greedy(inst)
        self.assertEqual(d.chosen, lazy.chosen)
        self.assertLess(lazy.queries, 0.5 * d.queries)

    def test_enumerated_query_growth(self):
        rng = random.Random(3)
        inst = random_instance(rng, n=20, universe=60, budget_frac=0.3)
        q1 = enumerated_greedy(inst, 1).queries
        q2 = enumerated_greedy(inst, 2).queries
        self.assertGreater(q2, 4 * q1)


if __name__ == "__main__":
    unittest.main()
