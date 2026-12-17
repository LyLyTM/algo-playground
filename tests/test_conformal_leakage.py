"""Test conformal leakage: oracle giải tích + mô phỏng tái lập."""

import math
import random
import unittest

from algo_playground.conformal_leakage import (
    Example,
    add_fresh,
    conformal_quantile,
    corrected_quantile,
    coverage_floor,
    evaluate,
    expected_coverage_clean,
    make_calibration,
    make_example,
    membership_filter,
    mondrian_evaluate,
    oracle_filter,
    power_model_coverage,
    prediction_set,
)


def power_examples(rng, n, gamma, leak_fraction=0.0, memorization=0.0):
    """Ví dụ có score ~ F(s)=s^gamma, phần lộ co score theo (1-m)."""
    out = []
    for _ in range(n):
        s = rng.random() ** (1.0 / gamma)
        if rng.random() < leak_fraction:
            s *= 1.0 - memorization
        rest = s / 3.0
        out.append(Example((1.0 - s, rest, rest, rest)))
    return out


class TestCore(unittest.TestCase):
    def test_quantile_rank_exact(self):
        scores = [i / 100 for i in range(1, 101)]  # n=100
        # k = ceil(101*0.9) = 91
        self.assertAlmostEqual(conformal_quantile(scores, 0.1), 0.91)
        # k = ceil(101*0.5) = 51
        self.assertAlmostEqual(conformal_quantile(scores, 0.5), 0.51)

    def test_quantile_inf_when_alpha_too_small(self):
        self.assertEqual(conformal_quantile([0.1] * 9, 0.05), math.inf)
        self.assertEqual(prediction_set([0.7, 0.3], math.inf), [0, 1])

    def test_prediction_set_and_empty(self):
        self.assertEqual(prediction_set([0.6, 0.3, 0.1], 0.75), [0, 1])
        self.assertEqual(prediction_set([0.6, 0.3, 0.1], 0.35), [])

    def test_expected_coverage_clean_bounds(self):
        for n in (9, 99, 999, 1000):
            cov = expected_coverage_clean(n, 0.1)
            self.assertGreaterEqual(cov, 0.9)
            self.assertLessEqual(cov, 0.9 + 1.0 / (n + 1) + 1e-12)

    def test_probs_sum_to_one_and_boost_raises_p_true(self):
        rng = random.Random(0)
        plain = [make_example(rng).probs[0] for _ in range(2000)]
        rng = random.Random(0)
        boosted = [make_example(rng, boost=2.0).probs[0] for _ in range(2000)]
        self.assertTrue(all(b > p for b, p in zip(boosted, plain)))
        ex = make_example(random.Random(1))
        self.assertAlmostEqual(sum(ex.probs), 1.0, places=12)


class TestAnalytic(unittest.TestCase):
    def test_coverage_floor_values(self):
        self.assertAlmostEqual(coverage_floor(0.0, 0.1), 0.9)
        self.assertAlmostEqual(coverage_floor(0.5, 0.1), 0.8)
        self.assertAlmostEqual(coverage_floor(0.25, 0.1), 0.65 / 0.75)
        self.assertEqual(coverage_floor(0.9, 0.1), 0.0)
        self.assertEqual(coverage_floor(1.0, 0.1), 0.0)

    def test_power_model_special_cases(self):
        self.assertAlmostEqual(power_model_coverage(0.0, 0.9, 2.0, 0.1), 0.9)
        self.assertAlmostEqual(power_model_coverage(0.7, 0.0, 2.0, 0.1), 0.9)
        # f=1, m=0.5, gamma=1: 0.9 / 2 = 0.45
        self.assertAlmostEqual(power_model_coverage(1.0, 0.5, 1.0, 0.1), 0.45)

    def test_power_model_monotone_in_f_and_m(self):
        by_f = [power_model_coverage(f, 0.6, 1.5, 0.1) for f in (0, 0.25, 0.5, 1.0)]
        by_m = [power_model_coverage(0.5, m, 1.5, 0.1) for m in (0, 0.3, 0.6, 0.9)]
        self.assertEqual(by_f, sorted(by_f, reverse=True))
        self.assertEqual(by_m, sorted(by_m, reverse=True))

    def test_power_model_matches_numeric_mixture_root(self):
        # Giải F_cal(q)=0.9 bằng chia đôi, coverage = q^gamma.
        f, m, gamma, alpha = 0.4, 0.7, 1.8, 0.1
        lo, hi = 0.0, 1.0
        for _ in range(200):
            mid = (lo + hi) / 2
            cdf = (1 - f) * mid**gamma + f * min(1.0, mid / (1 - m)) ** gamma
            if cdf < 1 - alpha:
                lo = mid
            else:
                hi = mid
        self.assertAlmostEqual(
            ((lo + hi) / 2) ** gamma,
            power_model_coverage(f, m, gamma, alpha),
            places=9,
        )

    def test_power_model_matches_simulation(self):
        gamma, f, m = 1.5, 0.5, 0.6
        cal = power_examples(random.Random(11), 20000, gamma, f, m)
        q = conformal_quantile([ex.score for ex in cal], 0.1)
        test = power_examples(random.Random(12), 20000, gamma)
        cov = sum(ex.score <= q for ex in test) / len(test)
        self.assertAlmostEqual(cov, power_model_coverage(f, m, gamma, 0.1), delta=0.01)

    def test_scale_invariance_when_both_sides_transformed(self):
        # Co mọi score (cả hiệu chuẩn lẫn test) cùng hệ số: tập dự báo
        # của từng ví dụ không đổi — giỏi lên thật không phá coverage.
        cal = power_examples(random.Random(21), 500, 1.5)
        test = power_examples(random.Random(22), 500, 1.5)
        q = conformal_quantile([ex.score for ex in cal], 0.1)
        factor = 0.4
        q_scaled = conformal_quantile([ex.score * factor for ex in cal], 0.1)
        self.assertAlmostEqual(q_scaled, q * factor, places=12)
        for ex in test:
            self.assertEqual(ex.score <= q, ex.score * factor <= q_scaled)


class TestSimulation(unittest.TestCase):
    def test_clean_coverage_nominal(self):
        cal, _ = make_calibration(random.Random(7), 1000, 0.0, boost=1.3)
        r = evaluate(cal, random.Random(8))
        self.assertAlmostEqual(r.coverage, 0.9, delta=0.02)
        self.assertEqual(r.empty_rate, 0.0)

    def test_full_leak_collapses_coverage_and_size(self):
        cal, _ = make_calibration(random.Random(7), 1000, 1.0, boost=1.3)
        r = evaluate(cal, random.Random(8))
        self.assertLess(r.coverage, 0.65)
        self.assertLess(r.mean_set_size, 1.1)
        self.assertGreater(r.empty_rate, 0.05)

    def test_half_leak_near_floor(self):
        cal, _ = make_calibration(random.Random(7), 2000, 0.5, boost=6.0)
        r = evaluate(cal, random.Random(8), n_test=8000)
        self.assertAlmostEqual(r.coverage, coverage_floor(0.5, 0.1), delta=0.02)

    def test_leak_without_memorization_is_harmless(self):
        cal, _ = make_calibration(random.Random(7), 1000, 1.0, boost=0.0)
        r = evaluate(cal, random.Random(8))
        self.assertAlmostEqual(r.coverage, 0.9, delta=0.02)

    def test_general_improvement_preserves_coverage(self):
        # Boost áp dụng cho cả hiệu chuẩn lẫn test: coverage giữ danh
        # nghĩa, tập nhỏ đi — đối chứng với lộ chỉ phía hiệu chuẩn.
        cal, _ = make_calibration(random.Random(7), 1000, 1.0, boost=1.3)
        r = evaluate(cal, random.Random(8), test_boost=1.3)
        self.assertAlmostEqual(r.coverage, 0.9, delta=0.02)
        self.assertLess(r.mean_set_size, 1.6)

    def test_oracle_filter_restores(self):
        cal, leaked = make_calibration(random.Random(7), 1000, 0.5, boost=1.3)
        r = evaluate(oracle_filter(cal, leaked), random.Random(8))
        self.assertAlmostEqual(r.coverage, 0.9, delta=0.02)

    def test_membership_filter_between_naive_and_oracle(self):
        cal, leaked = make_calibration(random.Random(7), 1000, 0.5, boost=1.3)
        naive = evaluate(cal, random.Random(8))
        filtered = evaluate(membership_filter(cal, 0.5), random.Random(8))
        oracle = evaluate(oracle_filter(cal, leaked), random.Random(8))
        self.assertGreater(filtered.coverage, naive.coverage)
        self.assertAlmostEqual(filtered.coverage, oracle.coverage, delta=0.03)

    def test_membership_overfilter_overcovers(self):
        cal, _ = make_calibration(random.Random(7), 1000, 0.5, boost=1.3)
        r = evaluate(membership_filter(cal, 0.75), random.Random(8))
        self.assertGreater(r.coverage, 0.93)

    def test_corrected_quantile_with_true_params(self):
        gamma, f, m = 1.5, 0.5, 0.6
        cal = power_examples(random.Random(31), 20000, gamma, f, m)
        q = corrected_quantile(cal, 0.1, f, m, gamma)
        test = power_examples(random.Random(32), 20000, gamma)
        cov = sum(ex.score <= q for ex in test) / len(test)
        self.assertAlmostEqual(cov, 0.9, delta=0.01)

    def test_corrected_quantile_wrong_m_undercorrects(self):
        # Chế độ chưa bão hòa (f=1): ước lượng thấp m thì sửa thiếu.
        gamma, f, m = 1.5, 1.0, 0.6
        cal = power_examples(random.Random(31), 20000, gamma, f, m)
        q = corrected_quantile(cal, 0.1, f, 0.2, gamma)  # ước lượng thấp m
        test = power_examples(random.Random(32), 20000, gamma)
        cov = sum(ex.score <= q for ex in test) / len(test)
        self.assertLess(cov, 0.87)

    def test_corrected_quantile_saturated_insensitive_to_m(self):
        # Chế độ bão hòa (f=0.5): coverage chỉ phụ thuộc f, nên sửa
        # ngưỡng đúng ngay cả khi ước lượng sai m — miễn là còn bão hòa.
        gamma, f, m = 1.5, 0.5, 0.6
        cal = power_examples(random.Random(31), 20000, gamma, f, m)
        q = corrected_quantile(cal, 0.1, f, 0.2, gamma)
        test = power_examples(random.Random(32), 20000, gamma)
        cov = sum(ex.score <= q for ex in test) / len(test)
        self.assertAlmostEqual(cov, 0.9, delta=0.01)

    def test_fresh_supplement_monotone_but_slow(self):
        coverages = []
        for n_fresh in (0, 1000, 4000):
            cal, _ = make_calibration(random.Random(7), 1000, 1.0, boost=1.3)
            cal = add_fresh(cal, random.Random(9), n_fresh)
            coverages.append(evaluate(cal, random.Random(8)).coverage)
        self.assertEqual(coverages, sorted(coverages))
        # Gấp 4 lần dữ liệu tươi vẫn chưa về danh nghĩa.
        self.assertLess(coverages[-1], 0.9)

    def test_larger_calibration_does_not_fix_bias(self):
        means = []
        for n in (200, 5000):
            covs = []
            for seed in range(6):
                cal, _ = make_calibration(random.Random(seed), n, 1.0, boost=1.3)
                covs.append(evaluate(cal, random.Random(100 + seed), n_test=2000).coverage)
            means.append(sum(covs) / len(covs))
        self.assertLess(means[0], 0.65)
        self.assertLess(means[1], 0.65)
        self.assertAlmostEqual(means[0], means[1], delta=0.04)

    def test_mondrian_marginal_masks_leaked_class(self):
        r = mondrian_evaluate(random.Random(3))
        self.assertLess(r.per_class_coverage[0], 0.7)
        for cov in r.per_class_coverage[1:]:
            self.assertGreater(cov, 0.87)
        self.assertGreater(r.marginal_coverage, r.per_class_coverage[0] + 0.15)


if __name__ == "__main__":
    unittest.main()
