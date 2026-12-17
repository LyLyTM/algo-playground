"""Test routing mirage (arXiv:2612.26120): oracle liệt kê nhị thức chính xác."""

import math
import random
import unittest
from fractions import Fraction

from algo_playground.routing_mirage import (
    apparent_vs_true,
    best_split,
    binom_cdf,
    binom_pmf,
    evals_needed,
    expected_max_score,
    mirage_asymptotic,
    mirage_gain,
    mirage_gain_exact_half,
    pair_regret,
    recoverable_gain,
    recognition_needed,
    selection_probs,
    selection_value,
    simulate_tasks,
    wrong_pick_prob,
)


class TestBinom(unittest.TestCase):
    def test_pmf_sums_to_one_large_r(self):
        for r, p in [(10, 0.5), (1000, 0.3), (5000, 0.02)]:
            self.assertAlmostEqual(sum(binom_pmf(r, p)), 1.0, places=9)

    def test_cdf_endpoints_and_mean(self):
        cdf = binom_cdf(20, 0.4)
        self.assertEqual(cdf[-1], 1.0)
        mean = sum(k * f for k, f in enumerate(binom_pmf(20, 0.4)))
        self.assertAlmostEqual(mean, 8.0, places=9)

    def test_degenerate_p(self):
        self.assertEqual(binom_pmf(5, 0.0), [1.0, 0, 0, 0, 0, 0])
        self.assertEqual(binom_pmf(5, 1.0)[-1], 1.0)
        self.assertEqual(mirage_gain(0.0, 10, 4), 0.0)
        self.assertEqual(mirage_gain(1.0, 10, 4), 0.0)


class TestMirage(unittest.TestCase):
    def test_paper_headline_881(self):
        # Hai mô hình giống hệt p=0,5, 10 lần đánh giá: 8,81 điểm %.
        self.assertAlmostEqual(mirage_gain(0.5, 10, 2), 0.0881, places=4)
        exact = mirage_gain_exact_half(10, 2)
        self.assertIsInstance(exact, Fraction)
        self.assertAlmostEqual(float(exact), mirage_gain(0.5, 10, 2), places=12)
        self.assertAlmostEqual(float(exact) * 100, 8.81, places=2)

    def test_single_model_no_mirage(self):
        for p in (0.1, 0.5, 0.9):
            self.assertAlmostEqual(mirage_gain(p, 10, 1), 0.0, places=12)

    def test_mirage_grows_with_pool(self):
        gains = [mirage_gain(0.5, 10, m) for m in (2, 4, 8, 16, 64)]
        self.assertEqual(gains, sorted(gains))
        self.assertGreater(gains[-1], 0.35)  # 64 bản sao: ảo ảnh 35 điểm %

    def test_mirage_shrinks_like_inverse_sqrt_r(self):
        scaled = [mirage_gain(0.5, r, 2) * math.sqrt(r)
                  for r in (10, 100, 1000)]
        theory = math.sqrt(0.25 / math.pi)
        for v in scaled:
            self.assertLess(v, theory)  # tiệm cận từ dưới
        self.assertAlmostEqual(scaled[-1], theory, places=3)
        self.assertAlmostEqual(mirage_asymptotic(0.5, 1000),
                               mirage_gain(0.5, 1000, 2), delta=0.001)

    def test_mirage_symmetric_p(self):
        for p in (0.05, 0.1, 0.3):
            self.assertAlmostEqual(mirage_gain(p, 10, 2),
                                   mirage_gain(1 - p, 10, 2), places=12)

    def test_mirage_max_at_half(self):
        gains = [mirage_gain(p / 20, 10, 2) for p in range(1, 20)]
        self.assertEqual(max(gains), gains[9])  # p = 0,5

    def test_fixed_total_budget_mirage_saturates(self):
        # Ngân sách tổng 80: thêm mô hình -> r mỗi mô hình teo -> ảo ảnh
        # phình tới trần 0,5 (gần như chắc có mô hình đạt điểm tuyệt đối).
        gains = [mirage_gain(0.5, max(1, 80 // m), m)
                 for m in (2, 4, 8, 16, 40)]
        self.assertEqual(gains, sorted(gains))
        self.assertAlmostEqual(gains[-1], 0.5, places=4)

    def test_expected_max_matches_monte_carlo(self):
        rng = random.Random(3)
        ps, r, n = [0.6, 0.55, 0.4], 10, 40000
        mc = sum(max(sum(rng.random() < p for _ in range(r)) for p in ps)
                 for _ in range(n)) / (n * r)
        self.assertAlmostEqual(mc, expected_max_score(ps, r), delta=0.01)


class TestSelectionValue(unittest.TestCase):
    def test_probs_sum_to_one(self):
        for ps in ([0.5, 0.5], [0.6] + [0.55] * 9, [0.9, 0.1, 0.5]):
            self.assertAlmostEqual(sum(selection_probs(ps, 10)), 1.0, places=9)

    def test_identical_models_value_is_p(self):
        # Ảo ảnh biểu kiến dương nhưng giá trị thật đúng bằng p.
        self.assertAlmostEqual(selection_value([0.5] * 8, 10), 0.5, places=12)
        self.assertGreater(mirage_gain(0.5, 10, 8), 0.22)

    def test_adding_worse_clones_hurts_true_value(self):
        values = [selection_value([0.6] + [0.55] * (m - 1), 10)
                  for m in (1, 2, 3, 5, 10, 20, 50)]
        self.assertEqual(values, sorted(values, reverse=True))
        self.assertAlmostEqual(values[0], 0.6, places=12)
        self.assertLess(values[-1], 0.553)  # tiến về p của clone

    def test_apparent_rises_while_true_falls(self):
        for m in (2, 10, 50):
            ps = [0.6] + [0.55] * (m - 1)
            self.assertGreater(expected_max_score(ps, 10), 0.6)
            self.assertLess(selection_value(ps, 10), 0.6)

    def test_fixed_budget_pool_hurts_more(self):
        # Cùng ngân sách tổng 80, pool 16 (r=5) tệ hơn pool 2 (r=40)
        # cả về giá trị thật, dù điểm biểu kiến cao hơn hẳn.
        v2 = selection_value([0.6, 0.55], 40)
        v16 = selection_value([0.6] + [0.55] * 15, 5)
        self.assertLess(v16, v2)
        self.assertGreater(expected_max_score([0.6] + [0.55] * 15, 5),
                           expected_max_score([0.6, 0.55], 40))

    def test_selection_value_matches_monte_carlo(self):
        rng = random.Random(5)
        ps, r, n = [0.6, 0.55, 0.55], 10, 40000
        total = 0.0
        for _ in range(n):
            s = [sum(rng.random() < p for _ in range(r)) for p in ps]
            best = max(s)
            winners = [i for i, x in enumerate(s) if x == best]
            total += ps[rng.choice(winners)]
        self.assertAlmostEqual(total / n, selection_value(ps, r), delta=0.01)

    def test_inflation_shrinks_with_real_gap(self):
        infl = [apparent_vs_true([0.5 + d, 0.5 - d], 10)["inflation"]
                for d in (0.0, 0.05, 0.1, 0.2, 0.3)]
        self.assertEqual(infl, sorted(infl, reverse=True))
        self.assertAlmostEqual(infl[0], mirage_gain(0.5, 10, 2), places=12)
        self.assertLess(infl[-1], 0.002)  # gap thật lớn: gần như không ảo


class TestIdentification(unittest.TestCase):
    def test_wrong_pick_equal_p_is_half(self):
        self.assertAlmostEqual(wrong_pick_prob(0.5, 0.5, 10, 10), 0.5,
                               places=12)
        # p bằng nhau nhưng r lệch nhau thì P thắng lệch khỏi 1/2
        # (rời rạc + lệch phân phối ở p != 0,5): đo được 0,5366.
        self.assertAlmostEqual(wrong_pick_prob(0.3, 0.3, 7, 13), 0.5366,
                               places=3)

    def test_wrong_pick_matches_brute_force(self):
        p1, p2, r1, r2 = 0.6, 0.45, 6, 9
        f1, f2 = binom_pmf(r1, p1), binom_pmf(r2, p2)
        brute = sum(f1[a] * f2[b] * (1.0 if b * r1 > a * r2
                                      else 0.5 if b * r1 == a * r2 else 0.0)
                    for a in range(r1 + 1) for b in range(r2 + 1))
        self.assertAlmostEqual(wrong_pick_prob(p1, p2, r1, r2), brute,
                               places=12)

    def test_regret_hump_in_delta(self):
        # So sánh khó nhất (delta nhỏ) ít hệ quả nhất: regret đỉnh ở
        # delta trung gian, không phải delta nhỏ nhất.
        regs = [pair_regret(0.5 + d, 0.5, 10, 10)
                for d in (0.0, 0.02, 0.05, 0.1, 0.2, 0.3, 0.4)]
        self.assertEqual(regs[0], 0.0)
        self.assertEqual(max(regs), regs[4])  # delta = 0,2
        self.assertGreater(regs[4], regs[1] * 3)

    def test_best_split_allocates_to_uncertain_model(self):
        # p1=0,9 gần như không nhiễu: ngân sách dồn cho mô hình 0,8.
        r1, reg = best_split(0.9, 0.8, 20)
        self.assertLessEqual(r1, 3)
        self.assertLess(reg, pair_regret(0.9, 0.8, 10, 10) * 0.5)

    def test_best_split_near_uniform_when_symmetric(self):
        r1, reg = best_split(0.6, 0.5, 20)
        self.assertIn(r1, (9, 10, 11))
        # Phân bổ tối ưu biết trước p cũng chỉ hơn đều vài phần trăm
        # khi hai phương sai gần nhau — khớp "modest" của paper.
        self.assertGreater(reg, pair_regret(0.6, 0.5, 10, 10) * 0.9)

    def test_evals_needed_inverse_square(self):
        ns = [evals_needed(0.5 + d, 0.5) for d in (0.02, 0.05, 0.1, 0.2)]
        scaled = [n * d * d for n, d in zip(ns, (0.02, 0.05, 0.1, 0.2))]
        for v in scaled:
            self.assertAlmostEqual(v, scaled[0], delta=0.1)
        self.assertGreater(ns[0], 3000)  # delta=0,02 cần >3.000 lần/mô hình

    def test_evals_needed_boundary(self):
        n = evals_needed(0.6, 0.5)
        self.assertLessEqual(wrong_pick_prob(0.6, 0.5, n, n), 0.05)
        self.assertGreater(wrong_pick_prob(0.6, 0.5, n - 1, n - 1), 0.05)


class TestLearnability(unittest.TestCase):
    def test_recoverable_gain_endpoints(self):
        self.assertEqual(recoverable_gain(0.1, 0.5), 0.0)   # đoán mò: 0
        self.assertAlmostEqual(recoverable_gain(0.1, 1.0), 0.1)
        self.assertAlmostEqual(recoverable_gain(0.1, 0.75), 0.05)
        self.assertLess(recoverable_gain(0.1, 0.4), 0.0)    # tệ hơn tĩnh

    def test_recognition_needed(self):
        self.assertAlmostEqual(recognition_needed(0.1, 0.5), 0.75)
        self.assertAlmostEqual(
            recoverable_gain(0.2, recognition_needed(0.2, 0.8)), 0.16)


class TestSimulate(unittest.TestCase):
    def test_null_apparent_only(self):
        out = simulate_tasks(0.0, 10, 4000, seed=7)
        self.assertAlmostEqual(out["apparent"], mirage_gain(0.5, 10, 2),
                               delta=0.01)
        for k in ("fresh", "split", "corrected"):
            self.assertAlmostEqual(out[k], 0.0, delta=0.01)

    def test_fresh_unbiased_for_true_value(self):
        out = simulate_tasks(0.1, 10, 8000, seed=7)
        exact_gain = selection_value([0.6, 0.4], 10) - 0.5
        self.assertAlmostEqual(out["fresh"], exact_gain, delta=0.01)
        self.assertGreater(out["apparent"], out["fresh"] * 1.7)

    def test_correction_overcorrects_real_specialization(self):
        # Trừ mirage null sửa quá tay khi chuyên biệt hóa thật: lạm phát
        # thật nhỏ hơn mirage tại p trung bình.
        out = simulate_tasks(0.2, 10, 8000, seed=7)
        self.assertLess(out["corrected"], out["fresh"] - 0.04)
        self.assertLess(out["split"], out["fresh"])  # chọn bằng nửa mẫu

    def test_rejects_odd_r(self):
        with self.assertRaises(ValueError):
            simulate_tasks(0.1, 9, 10)


if __name__ == "__main__":
    unittest.main()
