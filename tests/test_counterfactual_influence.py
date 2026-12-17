import math
import random
import statistics
import unittest

from algo_playground.counterfactual_influence import (
    aggregate_families,
    and_fn,
    answer_dist,
    bernoulli_entropy,
    conditional_influence,
    entropy,
    estimate_influence_mc,
    estimate_paired_flip_mc,
    greedy_set_selection,
    jsd,
    knapsack_exact,
    knapsack_greedy_ratio,
    majority_fn,
    make_trace,
    mutual_information,
    or_fn,
    pair_scan_selection,
    paired_flip_rate,
    recovery,
    set_influence,
    single_influence,
    synergy,
    topk,
    tv_distance,
    weighted_vote_fn,
    xor_fn,
)

LN2 = math.log(2.0)


class TestMeasures(unittest.TestCase):
    def test_jsd_bounds(self):
        self.assertAlmostEqual(jsd({0: 1.0}, {0: 1.0}), 0.0)
        self.assertAlmostEqual(jsd({0: 1.0}, {1: 1.0}), LN2)
        self.assertAlmostEqual(jsd({0: 0.5, 1: 0.5}, {0: 0.5, 1: 0.5}), 0.0)

    def test_jsd_symmetric_and_tv(self):
        p, q = {0: 0.9, 1: 0.1}, {0: 0.2, 1: 0.8}
        self.assertAlmostEqual(jsd(p, q), jsd(q, p))
        self.assertAlmostEqual(tv_distance(p, q), 0.7)
        self.assertLessEqual(jsd(p, q), LN2)

    def test_entropy(self):
        self.assertAlmostEqual(entropy({0: 0.5, 1: 0.5}), LN2)
        self.assertAlmostEqual(bernoulli_entropy(0.5), LN2)
        self.assertEqual(bernoulli_entropy(0.0), 0.0)
        self.assertEqual(bernoulli_entropy(1.0), 0.0)


class TestExactInfluence(unittest.TestCase):
    def test_answer_dist_sums_to_one(self):
        p = [0.3, 0.7, 0.5]
        f = majority_fn((0, 1, 2))
        self.assertAlmostEqual(sum(answer_dist(p, f).values()), 1.0)
        self.assertAlmostEqual(
            sum(answer_dist(p, f, {0: 1}).values()), 1.0)

    def test_decoy_influence_exactly_zero(self):
        p = [0.5, 0.5, 0.5]
        f = majority_fn((0, 1))
        self.assertEqual(single_influence(p, f, 2), 0.0)
        self.assertEqual(paired_flip_rate(p, f, 2), 0.0)
        self.assertEqual(mutual_information(p, f, (2,)), 0.0)

    def test_dictator_max_influence(self):
        p = [0.5, 0.5]
        f = lambda x: x[0]
        f.relevant = (0,)
        self.assertAlmostEqual(single_influence(p, f, 0), LN2)
        self.assertAlmostEqual(paired_flip_rate(p, f, 0), 1.0)
        self.assertAlmostEqual(mutual_information(p, f, (0,)), LN2)

    def test_set_influence_empty_and_monotone(self):
        p = [0.4, 0.6, 0.5]
        f = majority_fn((0, 1, 2))
        self.assertEqual(set_influence(p, f, ()), 0.0)
        self.assertLessEqual(set_influence(p, f, (0,)),
                             set_influence(p, f, (0, 1)) + 1e-12)
        self.assertLessEqual(set_influence(p, f, (0, 1)),
                             set_influence(p, f, (0, 1, 2)) + 1e-12)

    def test_relevant_optimization_matches_brute(self):
        # f không khai báo relevant -> liệt kê toàn bộ; kết quả phải khớp.
        p = [0.3, 0.8, 0.5, 0.2]
        tagged = majority_fn((0, 1, 2))
        plain = lambda x: 1 if x[0] + x[1] + x[2] >= 2 else 0
        self.assertAlmostEqual(single_influence(p, tagged, 0),
                               single_influence(p, plain, 0))
        self.assertAlmostEqual(paired_flip_rate(p, tagged, 1),
                               paired_flip_rate(p, plain, 1))


class TestXorBlindness(unittest.TestCase):
    def setUp(self):
        self.p = [0.5, 0.5, 0.5]
        self.f = xor_fn((0, 1))

    def test_single_influence_zero(self):
        self.assertEqual(single_influence(self.p, self.f, 0), 0.0)
        self.assertEqual(single_influence(self.p, self.f, 1), 0.0)
        self.assertEqual(mutual_information(self.p, self.f, (0,)), 0.0)

    def test_pair_influence_maximal(self):
        self.assertAlmostEqual(set_influence(self.p, self.f, (0, 1)), LN2)
        self.assertAlmostEqual(mutual_information(self.p, self.f, (0, 1)), LN2)
        self.assertAlmostEqual(synergy(self.p, self.f, 0, 1), LN2)

    def test_paired_flip_sees_what_jsd_misses(self):
        self.assertEqual(paired_flip_rate(self.p, self.f, 0), 1.0)
        self.assertEqual(paired_flip_rate(self.p, self.f, 1), 1.0)

    def test_conditional_influence_reveals(self):
        self.assertAlmostEqual(
            conditional_influence(self.p, self.f, 0, (1,)), LN2)
        # Điều kiện hóa lên decoy không giúp gì.
        self.assertEqual(conditional_influence(self.p, self.f, 0, (2,)), 0.0)

    def test_biased_partner_reveals_single(self):
        # Bạn cặp càng chắc chắn, influence đơn càng lộ: 0 -> ln2.
        vals = [single_influence([0.5, q], xor_fn((0, 1)), 0)
                for q in (0.5, 0.7, 0.9, 0.99)]
        self.assertEqual(vals, sorted(vals))
        self.assertAlmostEqual(vals[0], 0.0)
        self.assertGreater(vals[-1], 0.6)
        # Paired flip không đổi theo độ lệch của bạn cặp.
        for q in (0.5, 0.9):
            self.assertEqual(paired_flip_rate([0.5, q], xor_fn((0, 1)), 0), 1.0)

    def test_greedy_set_blind_but_pair_scan_finds(self):
        p = [0.5] * 6
        f = xor_fn((2, 4))
        greedy, _ = greedy_set_selection(p, f, 2)
        self.assertEqual(recovery(greedy, {2, 4}), 0.0)
        scanned, evals = pair_scan_selection(p, f, 2)
        self.assertEqual(set(scanned), {2, 4})
        self.assertEqual(evals, 15)  # C(6,2)

    def test_topk_single_misses_xor_among_pivotal(self):
        # Majority 3 bước + cặp XOR quyết định khi majority hòa theo parity:
        # y = majority XOR x3 XOR x4; bước XOR influence đơn vẫn đúng 0.
        # Decoy đứng trước: y = majority(2,3,4) XOR x5 XOR x6. Cặp XOR đều
        # làm y đều bất kể mọi bước còn lại, nên influence đơn của *mọi*
        # bước (kể cả majority) đúng bằng 0 — một cặp XOR đầu độc cả trace.
        base = majority_fn((2, 3, 4))
        f = lambda x: base(x) ^ x[5] ^ x[6]
        f.relevant = (2, 3, 4, 5, 6)
        p = [0.5] * 7
        infl = [single_influence(p, f, i) for i in range(7)]
        for v in infl:
            self.assertAlmostEqual(v, 0.0, places=12)
        self.assertEqual(recovery(topk(infl, 5), {2, 3, 4, 5, 6}), 0.6)
        paired = [paired_flip_rate(p, f, i) for i in range(7)]
        self.assertEqual(paired[5], 1.0)
        self.assertAlmostEqual(paired[2], 0.5)
        self.assertEqual(recovery(topk(paired, 5), {2, 3, 4, 5, 6}), 1.0)


class TestDilution(unittest.TestCase):
    def test_and_influence_scales_with_partner(self):
        vals = [single_influence([0.5, q], and_fn((0, 1)), 0)
                for q in (0.1, 0.5, 0.9)]
        self.assertEqual(vals, sorted(vals))
        self.assertAlmostEqual(paired_flip_rate([0.5, 0.1], and_fn((0, 1)), 0),
                               0.1)

    def test_or_redundancy_dilutes(self):
        vals = []
        for k in (1, 2, 3, 5, 8):
            p = [0.5] * k
            vals.append(single_influence(p, or_fn(tuple(range(k))), 0))
        self.assertEqual(vals, sorted(vals, reverse=True))
        self.assertAlmostEqual(vals[0], LN2)
        self.assertLess(vals[-1], 0.01)
        # Paired flip loãng đúng 2^{-(k-1)}.
        self.assertAlmostEqual(
            paired_flip_rate([0.5] * 5, or_fn((0, 1, 2, 3, 4)), 0), 1 / 16)

    def test_weighted_vote_heavier_step_more_influence(self):
        f = weighted_vote_fn([3.0, 1.0, 1.0, 0.0])
        p = [0.5] * 4
        self.assertGreater(single_influence(p, f, 0),
                           single_influence(p, f, 1))
        self.assertEqual(single_influence(p, f, 3), 0.0)


class TestStressTrace(unittest.TestCase):
    def test_influence_recovers_entropy_does_not(self):
        rng = random.Random(0)
        rec_i, rec_e = [], []
        for _ in range(200):
            p, f, piv = make_trace(rng, pivotal_p=(0.3, 0.5),
                                   decoy_p=(0.3, 0.7))
            infl = [single_influence(p, f, i) for i in range(20)]
            ent = [bernoulli_entropy(q) for q in p]
            rec_i.append(recovery(topk(infl, 5), piv))
            rec_e.append(recovery(topk(ent, 5), piv))
        self.assertEqual(statistics.mean(rec_i), 1.0)
        self.assertLess(statistics.mean(rec_e), 0.4)


class TestFiniteProbe(unittest.TestCase):
    def test_plugin_jsd_positive_bias_floor(self):
        rng = random.Random(1)
        p, f, piv = make_trace(random.Random(3))
        decoy = [i for i in range(20) if i not in piv][0]
        self.assertAlmostEqual(single_influence(p, f, decoy), 0.0, places=12)
        floors = {}
        for m in (4, 64):
            floors[m] = statistics.mean(
                estimate_influence_mc(p, f, decoy, m, rng)
                for _ in range(200))
        self.assertGreater(floors[4], 0.03)
        self.assertLess(floors[64], floors[4] / 4)

    def test_paired_estimator_unbiased_and_beats_jsd_probe(self):
        rng = random.Random(7)
        rec_jsd, rec_paired = [], []
        for _ in range(40):
            p, f, piv = make_trace(rng, pivotal_p=(0.2, 0.45),
                                   decoy_p=(0.3, 0.7))
            est = [estimate_influence_mc(p, f, i, 4, rng) for i in range(20)]
            estp = [estimate_paired_flip_mc(p, f, i, 4, rng)
                    for i in range(20)]
            rec_jsd.append(recovery(topk(est, 5), piv))
            rec_paired.append(recovery(topk(estp, 5), piv))
        self.assertGreater(statistics.mean(rec_paired),
                           statistics.mean(rec_jsd) + 0.15)

    def test_paired_mc_converges_to_exact(self):
        rng = random.Random(2)
        p, f = [0.5, 0.5], xor_fn((0, 1))
        self.assertEqual(estimate_paired_flip_mc(p, f, 0, 50, rng), 1.0)


class TestFamiliesAndBudget(unittest.TestCase):
    def test_sum_lets_duplicates_dominate(self):
        leaves = [("decoy", 0.1)] * 10 + [("pivotal", 0.5)]
        self.assertGreater(aggregate_families(leaves, "sum")["decoy"],
                           aggregate_families(leaves, "sum")["pivotal"])
        for mode in ("max", "mean", "dedup"):
            agg = aggregate_families(leaves, mode)
            self.assertGreater(agg["pivotal"], agg["decoy"], mode)

    def test_aggregate_unknown_mode(self):
        with self.assertRaises(ValueError):
            aggregate_families([("a", 1.0)], "median")

    def test_knapsack_exact_beats_ratio_greedy(self):
        # Bẫy tỉ lệ kinh điển: món nhỏ tỉ lệ cao chặn món lớn.
        scores = [6.0, 10.0, 12.0]
        costs = [1, 2, 3]
        chosen, value = knapsack_exact(scores, costs, 3)
        self.assertEqual(value, 16.0)
        _, greedy_value = knapsack_greedy_ratio(scores, costs, 3)
        self.assertLessEqual(greedy_value, value)

    def test_knapsack_respects_budget(self):
        rng = random.Random(5)
        scores = [rng.random() for _ in range(15)]
        costs = [rng.randint(1, 5) for _ in range(15)]
        chosen, value = knapsack_exact(scores, costs, 10)
        self.assertLessEqual(sum(costs[i] for i in chosen), 10)
        self.assertAlmostEqual(value, sum(scores[i] for i in chosen))

    def test_topk_ties_by_index(self):
        self.assertEqual(topk([0.0, 0.0, 0.0], 2), [0, 1])
        self.assertEqual(recovery([0, 1], {1, 2}), 0.5)
        self.assertEqual(recovery([], set()), 1.0)


if __name__ == "__main__":
    unittest.main()
