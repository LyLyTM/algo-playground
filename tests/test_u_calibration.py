"""Test U-calibration (arXiv:2612.25866): regret worst-case chính xác bằng
DP lưới đếm, oracle minimax từng loss, L_F Bernstein, phân rã BTPL."""

import math
import random
import unittest

from algo_playground.u_calibration import (
    LOSSES,
    PROPER_LOSSES,
    benchmark_loss,
    bernstein_gap,
    betainc,
    digamma,
    expected_loss,
    expected_potential,
    iid_expected_regret,
    minimax_regret,
    point_loss,
    potential,
    regret_decomposition,
    sequence_regret,
    worst_case_path,
    worst_case_regret,
)


class TestSpecialFunctions(unittest.TestCase):
    def test_digamma_known_values(self):
        self.assertAlmostEqual(digamma(1.0), -0.5772156649015329, places=9)
        self.assertAlmostEqual(digamma(0.5), -0.5772156649015329 - 2 * math.log(2), places=9)
        self.assertAlmostEqual(digamma(5.0), 25 / 12 - 0.5772156649015329, places=9)

    def test_betainc_known_values(self):
        self.assertAlmostEqual(betainc(0.5, 2.0, 2.0), 0.5, places=12)
        self.assertAlmostEqual(betainc(0.3, 1.0, 1.0), 0.3, places=12)
        self.assertAlmostEqual(betainc(0.5, 3.0, 1.0), 0.125, places=12)
        # Beta(2,5) CDF tại 0.4 đối chiếu tích phân số Simpson
        n = 20000
        total = 0.0
        for i in range(n + 1):
            x = 0.4 * i / n
            w = 1 if i in (0, n) else (4 if i % 2 else 2)
            total += w * x * (1 - x) ** 4
        numeric = total * (0.4 / n) / 3 / (math.gamma(2) * math.gamma(5) / math.gamma(7))
        self.assertAlmostEqual(betainc(0.4, 2.0, 5.0), numeric, places=8)


class TestPropernessAndBenchmark(unittest.TestCase):
    def test_proper_losses_minimized_at_truth(self):
        # E_{y~q} l(p, y) nhỏ nhất tại p = q (proper), riêng zero_one/pinball
        # chỉ cần p cùng phía ngưỡng/argmax với q
        for name in ("brier", "log"):
            for q1 in (0.2, 0.5, 0.8):
                q = (1 - q1, q1)
                at_truth = sum(q[y] * point_loss(name, q, y) for y in (0, 1))
                for p1 in (0.05, 0.35, 0.65, 0.95):
                    p = (1 - p1, p1)
                    other = sum(q[y] * point_loss(name, p, y) for y in (0, 1))
                    self.assertLessEqual(at_truth, other + 1e-12)

    def test_linear_loss_is_not_proper(self):
        # 1 - p_y: kỳ vọng dưới q giảm khi p dồn về đỉnh argmax q, không phải p=q
        q = (0.3, 0.7)
        at_truth = sum(q[y] * point_loss("linear", q, y) for y in (0, 1))
        at_vertex = sum(q[y] * point_loss("linear", (0.0, 1.0), y) for y in (0, 1))
        self.assertLess(at_vertex, at_truth)

    def test_benchmark_matches_grid_minimization(self):
        counts = (37, 63)
        for name in LOSSES:
            grid_best = min(
                counts[0] * point_loss(name, (1 - i / 2000, i / 2000), 0)
                + counts[1] * point_loss(name, (1 - i / 2000, i / 2000), 1)
                for i in range(1, 2000)
            )
            self.assertAlmostEqual(benchmark_loss(name, counts), grid_best, delta=0.05)


class TestExpectedLoss(unittest.TestCase):
    def test_sample_matches_monte_carlo(self):
        rng = random.Random(7)
        a = (3.0, 7.0)
        for name in PROPER_LOSSES:
            for y in (0, 1):
                draws = []
                for _ in range(40000):
                    g0 = rng.gammavariate(a[0], 1.0)
                    g1 = rng.gammavariate(a[1], 1.0)
                    p = (g0 / (g0 + g1), g1 / (g0 + g1))
                    draws.append(point_loss(name, p, y))
                self.assertAlmostEqual(
                    expected_loss(name, "sample", a, y), sum(draws) / len(draws), delta=0.01
                )

    def test_jensen_tax_smooth_losses(self):
        # Lấy mẫu tệ hơn trung bình ở loss lồi theo p (Brier/log)
        a = (4.0, 6.0)
        for name in ("brier", "log"):
            for y in (0, 1):
                self.assertGreater(
                    expected_loss(name, "sample", a, y),
                    expected_loss(name, "mean", a, y),
                )

    def test_linear_sampling_changes_nothing(self):
        a = (4.0, 6.0)
        for y in (0, 1):
            self.assertAlmostEqual(
                expected_loss("linear", "sample", a, y),
                expected_loss("linear", "mean", a, y),
            )

    def test_expected_potential_monte_carlo(self):
        rng = random.Random(11)
        a = (2.0, 5.0)
        for name in PROPER_LOSSES:
            draws = []
            for _ in range(40000):
                g0 = rng.gammavariate(a[0], 1.0)
                g1 = rng.gammavariate(a[1], 1.0)
                draws.append(potential(name, (g0 / (g0 + g1), g1 / (g0 + g1))))
            self.assertAlmostEqual(
                expected_potential(name, a), sum(draws) / len(draws), delta=0.01
            )


class TestWorstCaseRegret(unittest.TestCase):
    def test_universal_within_factor_of_minimax(self):
        # T=200: thuật toán paper trong ~2,3x minimax riêng từng loss
        for name in PROPER_LOSSES:
            ratio = worst_case_regret(name, "sample", 200) / minimax_regret(name, 200)
            self.assertGreater(ratio, 1.5)
            self.assertLess(ratio, 2.5)

    def test_mean_collapses_on_nonsmooth(self):
        # Dự báo xác định: regret tuyến tính ở zero_one/pinball (T/4 và 0,16T)
        self.assertAlmostEqual(worst_case_regret("zero_one", "mean", 200), 50.0, places=9)
        self.assertAlmostEqual(worst_case_regret("pinball", "mean", 200), 32.0, places=9)
        self.assertAlmostEqual(worst_case_regret("zero_one", "mean", 50), 12.5, places=9)

    def test_mean_wins_smooth(self):
        for name in ("brier", "log"):
            self.assertLess(
                worst_case_regret(name, "mean", 200, alpha=0.5),
                worst_case_regret(name, "sample", 200),
            )

    def test_improper_linear_linear_regret(self):
        # Loss không proper: cả sample lẫn mean regret ~0,19T, lấy mẫu không cứu
        sample = worst_case_regret("linear", "sample", 200)
        mean = worst_case_regret("linear", "mean", 200)
        self.assertAlmostEqual(sample, mean, places=9)
        self.assertGreater(sample, 0.15 * 200)

    def test_scaling_rates(self):
        # zero_one ~ sqrt(T), brier/log ~ log T: tỉ số regret khi T x4
        zo = worst_case_regret("zero_one", "sample", 200) / worst_case_regret(
            "zero_one", "sample", 50
        )
        self.assertGreater(zo, 1.8)
        self.assertLess(zo, 2.3)
        for name in ("brier", "log"):
            ratio = worst_case_regret(name, "sample", 200) / worst_case_regret(
                name, "sample", 50
            )
            self.assertGreater(ratio, 1.1)
            self.assertLess(ratio, 1.6)

    def test_worst_path_reproduces_dp(self):
        for name in PROPER_LOSSES:
            path = worst_case_path(name, "sample", 80)
            self.assertAlmostEqual(
                sequence_regret(name, "sample", path),
                worst_case_regret(name, "sample", 80),
                places=9,
            )

    def test_adversary_alternates_then_runs(self):
        # Mean/zero_one: adversary luân phiên thuần túy — argmax xác định
        # luôn trỏ về nhãn vừa thấy nhiều hơn, nhãn kế tiếp luôn là nhãn
        # còn lại; đếm cuối cân bằng mà regret vẫn T/4
        path = worst_case_path("zero_one", "mean", 200)
        self.assertLessEqual(abs(path.count(0) - path.count(1)), 2)
        # Linear (improper): luân phiên một đoạn rồi chạy dài một nhãn
        path_lin = worst_case_path("linear", "mean", 200)
        self.assertGreater(max(path_lin.count(0), path_lin.count(1)), 140)

    def test_alpha_tradeoff(self):
        # alpha nhỏ giết log loss (nhãn chưa thấy), alpha=1 gần tối ưu phổ quát
        self.assertGreater(worst_case_regret("log", "sample", 200, alpha=0.1), 15.0)
        for name in PROPER_LOSSES:
            self.assertLess(
                worst_case_regret(name, "sample", 200, alpha=1.0),
                worst_case_regret(name, "sample", 200, alpha=0.1),
            )

    def test_temperature_tradeoff(self):
        # c lớn (mẫu sắc hơn): tốt cho Brier, tệ cho zero_one; c=1 cân bằng
        self.assertLess(
            worst_case_regret("brier", "sample", 200, c=4.0),
            worst_case_regret("brier", "sample", 200, c=1.0),
        )
        self.assertGreater(
            worst_case_regret("zero_one", "sample", 200, c=4.0),
            worst_case_regret("zero_one", "sample", 200, c=1.0),
        )
        self.assertGreater(
            worst_case_regret("zero_one", "sample", 200, c=0.25),
            worst_case_regret("zero_one", "sample", 200, c=1.0),
        )


class TestMinimaxAndBernstein(unittest.TestCase):
    def test_minimax_equals_bernstein_gap_nonsmooth(self):
        # Đặc trưng hóa L_F chặt đúng ở loss không trơn
        for name in ("zero_one", "pinball"):
            gap, _ = bernstein_gap(name, 200)
            self.assertAlmostEqual(minimax_regret(name, 200), gap, delta=0.01)

    def test_bernstein_gap_loose_by_log_smooth(self):
        # Brier: L_F hằng số 0,5 nhưng minimax tăng log T (paper ghi rõ)
        gap50, _ = bernstein_gap("brier", 50)
        gap200, _ = bernstein_gap("brier", 200)
        self.assertAlmostEqual(gap50, 0.5, delta=0.01)
        self.assertAlmostEqual(gap200, 0.5, delta=0.01)
        self.assertGreater(minimax_regret("brier", 200), 3 * gap200)
        gap_log, _ = bernstein_gap("log", 200)
        self.assertGreater(minimax_regret("log", 200), 4 * gap_log)

    def test_bernstein_gap_argmax(self):
        _, q_zo = bernstein_gap("zero_one", 200)
        self.assertAlmostEqual(q_zo, 0.5, delta=0.01)
        _, q_pin = bernstein_gap("pinball", 200)
        self.assertAlmostEqual(q_pin, 0.2, delta=0.01)

    def test_minimax_lower_bounds_algorithm(self):
        for name in PROPER_LOSSES:
            self.assertLessEqual(
                minimax_regret(name, 100), worst_case_regret(name, "sample", 100) + 1e-9
            )


class TestDecompositionAndIid(unittest.TestCase):
    def test_btpl_stability_identity(self):
        rng = random.Random(3)
        seq = [rng.randrange(2) for _ in range(120)]
        for name in PROPER_LOSSES:
            regret, btpl, stability = regret_decomposition(name, seq)
            self.assertAlmostEqual(regret, btpl + stability, places=8)
            self.assertGreaterEqual(stability, 0.0)

    def test_stability_terms_nonnegative(self):
        # delta^i(a) >= 0 từng trạng thái (Lemma 1.6 phía dưới)
        for name in PROPER_LOSSES:
            for n0 in range(0, 30, 7):
                for n1 in range(0, 30, 5):
                    a = (n0 + 1.0, n1 + 1.0)
                    for y in (0, 1):
                        a_next = list(a)
                        a_next[y] += 1.0
                        delta = expected_loss(name, "sample", a, y) - expected_loss(
                            name, "sample", tuple(a_next), y
                        )
                        self.assertGreaterEqual(delta, -1e-12)

    def test_iid_regret_below_worst_case(self):
        for name in PROPER_LOSSES:
            self.assertLess(
                iid_expected_regret(name, "sample", 200, 0.5),
                worst_case_regret(name, "sample", 200) + 1e-9,
            )

    def test_iid_zero_one_equals_bernstein_at_half(self):
        # q=1/2: regret kỳ vọng i.i.d. của thuật toán trùng L_F (cận dưới chặt)
        gap, _ = bernstein_gap("zero_one", 200)
        self.assertAlmostEqual(
            iid_expected_regret("zero_one", "sample", 200, 0.5), gap, delta=0.01
        )

    def test_sequence_types(self):
        # Luân phiên đều tệ hơn khối chuyển pha ở Brier/zero_one (benchmark
        # cân bằng mạnh, thuật toán trả giá mỗi vòng; khối thì regret
        # zero_one âm). Log loss chỉ phụ thuộc đếm cuối (exchangeable):
        # hai dãy cùng đếm cho regret bằng hệt nhau.
        alternating = [i % 2 for i in range(200)]
        block = [0] * 100 + [1] * 100
        for name in ("brier", "zero_one"):
            self.assertGreater(
                sequence_regret(name, "sample", alternating),
                sequence_regret(name, "sample", block),
            )
        self.assertLess(sequence_regret("zero_one", "sample", block), 0.0)
        self.assertAlmostEqual(
            sequence_regret("log", "sample", alternating),
            sequence_regret("log", "sample", block),
            places=9,
        )


if __name__ == "__main__":
    unittest.main()
