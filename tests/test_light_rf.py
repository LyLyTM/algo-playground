import math
import random
import unittest

from algo_playground.light_rf import (
    bin_data,
    binned_gd_split,
    exhaustive_split,
    gain_ratio,
    gd_split,
    gd_split_multistart,
    gen_bump,
    gen_null,
    gen_slope,
    gen_step,
    gen_variance_change,
    hard_gain,
    pick_feature,
    population_gain,
    soft_gain_grad,
    subsample_gd_split,
)


def naive_best_gain(xs, ys):
    """Oracle ngây thơ: thử mọi ngưỡng giữa hai x kề, tính gain từ đầu."""
    sx = sorted(set(xs))
    best = 0.0
    for a, b in zip(sx, sx[1:]):
        best = max(best, hard_gain(xs, ys, 0.5 * (a + b)))
    return best


class TestExhaustiveOracle(unittest.TestCase):
    def test_matches_naive(self):
        rng = random.Random(42)
        for _ in range(30):
            xs, ys = gen_step(60, rng=rng)
            _, gain, candidates = exhaustive_split(xs, ys)
            self.assertAlmostEqual(gain, naive_best_gain(xs, ys), places=9)
            self.assertLessEqual(candidates, 59)

    def test_known_split(self):
        xs = [0.1, 0.2, 0.8, 0.9]
        ys = [0.0, 0.0, 2.0, 2.0]
        t, gain, _ = exhaustive_split(xs, ys)
        self.assertAlmostEqual(t, 0.5)
        # S_L=0, S_R=4, S=4: gain = 0 + 16/2 - 16/4 = 4
        self.assertAlmostEqual(gain, 4.0)

    def test_hard_gain_edges(self):
        xs, ys = gen_step(100, rng=random.Random(1))
        self.assertEqual(hard_gain(xs, ys, -1.0), 0.0)
        self.assertEqual(hard_gain(xs, ys, 2.0), 0.0)

    def test_min_leaf_blocks_edge(self):
        # Một outlier duy nhất ở biên: min_leaf=1 chia ngay cạnh nó,
        # min_leaf lớn cấm.
        xs = [i / 100 for i in range(100)]
        ys = [0.0] * 99 + [10.0]
        t1, g1, _ = exhaustive_split(xs, ys, min_leaf=1)
        t2, g2, _ = exhaustive_split(xs, ys, min_leaf=20)
        self.assertGreater(t1, 0.98)
        self.assertLess(t2, 0.85)
        self.assertGreater(g1, g2)

    def test_constant_y_zero_gain(self):
        xs = [0.1, 0.4, 0.6, 0.9]
        ys = [3.0, 3.0, 3.0, 3.0]
        _, gain, _ = exhaustive_split(xs, ys)
        self.assertAlmostEqual(gain, 0.0, places=12)


class TestSoftGain(unittest.TestCase):
    def test_gradient_matches_numeric(self):
        xs, ys = gen_step(300, rng=random.Random(7))
        for t in (0.2, 0.4, 0.65):
            _, grad = soft_gain_grad(xs, ys, t, 0.03)
            eps = 1e-6
            numeric = (
                soft_gain_grad(xs, ys, t + eps, 0.03)[0]
                - soft_gain_grad(xs, ys, t - eps, 0.03)[0]
            ) / (2 * eps)
            self.assertAlmostEqual(grad, numeric, places=5)

    def test_soft_tends_to_hard_as_h_shrinks(self):
        xs, ys = gen_step(500, rng=random.Random(3))
        t = 0.45
        hard = hard_gain(xs, ys, t) / len(ys)
        soft_small, _ = soft_gain_grad(xs, ys, t, 1e-4)
        soft_big, _ = soft_gain_grad(xs, ys, t, 0.2)
        self.assertAlmostEqual(soft_small, hard, places=3)
        self.assertLess(soft_big, hard)

    def test_population_gain_closed_form(self):
        # Cực đại tại t=tau, giá trị jump^2 * tau * (1-tau).
        self.assertAlmostEqual(population_gain(0.4, 0.4, 1.0), 0.24)
        self.assertAlmostEqual(population_gain(0.4, 0.4, 2.0), 0.96)
        for t in (0.1, 0.25, 0.55, 0.8):
            self.assertLess(population_gain(t, 0.4, 1.0), 0.24)
        self.assertEqual(population_gain(0.0, 0.4, 1.0), 0.0)
        self.assertEqual(population_gain(1.0, 0.4, 1.0), 0.0)


class TestGdSplit(unittest.TestCase):
    def test_recovers_changepoint_large_n(self):
        xs, ys = gen_step(8000, tau=0.4, rng=random.Random(11))
        t, _ = gd_split(xs, ys)
        self.assertLess(abs(t - 0.4), 0.02)
        self.assertGreater(gain_ratio(xs, ys, t), 0.95)

    def test_ratio_improves_with_n(self):
        means = []
        for n in (200, 8000):
            ratios = []
            rng = random.Random(5)
            for _ in range(15):
                xs, ys = gen_step(n, rng=rng)
                t, _ = gd_split(xs, ys)
                ratios.append(gain_ratio(xs, ys, t))
            means.append(sum(ratios) / len(ratios))
        self.assertGreater(means[1], means[0])
        self.assertGreater(means[1], 0.97)

    def test_gd_cost_exceeds_exhaustive_candidates(self):
        # Trung thực về chi phí: GD toàn dữ liệu tốn nhiều point
        # evaluation hơn số candidate exhaustive quét.
        xs, ys = gen_step(2000, rng=random.Random(2))
        _, _, candidates = exhaustive_split(xs, ys)
        _, evals = gd_split(xs, ys)
        self.assertGreater(evals, 10 * candidates)

    def test_bandwidth_too_large_biases(self):
        # h lớn làm mềm bậc thang: ngưỡng lệch và gain cứng tụt.
        ratios_small, ratios_big = [], []
        rng = random.Random(9)
        for _ in range(15):
            xs, ys = gen_step(2000, rng=rng)
            t_small, _ = gd_split(xs, ys, h=0.005)
            t_big, _ = gd_split(xs, ys, h=0.3)
            ratios_small.append(gain_ratio(xs, ys, t_small))
            ratios_big.append(gain_ratio(xs, ys, t_big))
        self.assertGreater(
            sum(ratios_small) / len(ratios_small),
            sum(ratios_big) / len(ratios_big) + 0.03,
        )

    def test_bump_two_basins(self):
        # Hai change-point: gain có hai cực đại địa phương, GD phụ
        # thuộc điểm khởi đầu; multi-start chọn được bồn tốt hơn.
        xs, ys = gen_bump(4000, rng=random.Random(3))
        t_left, _ = gd_split(xs, ys, t0=0.1)
        t_right, _ = gd_split(xs, ys, t0=0.9)
        self.assertLess(gain_ratio(xs, ys, t_left), 0.65)
        self.assertGreater(gain_ratio(xs, ys, t_right), 0.85)
        t_multi, _, _ = gd_split_multistart(xs, ys, [0.1, 0.3, 0.5, 0.7, 0.9])
        self.assertGreater(gain_ratio(xs, ys, t_multi), 0.85)

    def test_slope_no_changepoint_still_fine(self):
        xs, ys = gen_slope(4000, rng=random.Random(6))
        t, _ = gd_split(xs, ys)
        self.assertGreater(gain_ratio(xs, ys, t), 0.95)
        self.assertLess(abs(t - 0.5), 0.1)

    def test_weak_signal_ratio_collapses(self):
        ratios_strong, ratios_weak = [], []
        for jump, bucket in ((1.0, ratios_strong), (0.1, ratios_weak)):
            rng = random.Random(13)
            for _ in range(15):
                xs, ys = gen_step(2000, jump=jump, rng=rng)
                t, _ = gd_split(xs, ys)
                bucket.append(gain_ratio(xs, ys, t))
        self.assertGreater(
            sum(ratios_strong) / len(ratios_strong),
            sum(ratios_weak) / len(ratios_weak) + 0.15,
        )


class TestNullAndVariance(unittest.TestCase):
    def test_null_max_gain_grows_slowly(self):
        # Không có tín hiệu: gain exhaustive tối ưu vẫn dương (quét
        # nhiều candidate là overfit), tăng chậm theo n, còn gain
        # chuẩn hóa theo n tiến về 0.
        means = []
        for n in (200, 8000):
            gains = []
            rng = random.Random(4)
            for _ in range(20):
                xs, ys = gen_null(n, rng=rng)
                _, gain, _ = exhaustive_split(xs, ys)
                gains.append(gain)
            means.append(sum(gains) / len(gains))
        self.assertGreater(means[0], 2.0)
        self.assertGreater(means[1], means[0])
        self.assertLess(means[1] / 8000, means[0] / 200)

    def test_variance_change_invisible_to_mean_split(self):
        # Đổi phương sai, trung bình không đổi: gain tối ưu chỉ ở
        # thang nhiễu null, không ở thang tín hiệu thật.
        xs, ys = gen_variance_change(4000, rng=random.Random(6))
        _, gain_var, _ = exhaustive_split(xs, ys, min_leaf=50)
        xs2, ys2 = gen_step(4000, rng=random.Random(6))
        _, gain_step, _ = exhaustive_split(xs2, ys2, min_leaf=50)
        self.assertLess(gain_var, 0.1 * gain_step)


class TestCheapVariants(unittest.TestCase):
    def test_subsample_keeps_most_gain(self):
        ratios = []
        rng = random.Random(21)
        for _ in range(15):
            xs, ys = gen_step(8000, rng=rng)
            t, evals = subsample_gd_split(xs, ys, 500, rng)
            ratios.append(gain_ratio(xs, ys, t))
            self.assertLess(evals, 500 * 200)
        self.assertGreater(sum(ratios) / len(ratios), 0.9)

    def test_binned_keeps_most_gain_and_is_cheap(self):
        ratios = []
        rng = random.Random(22)
        for _ in range(15):
            xs, ys = gen_step(8000, rng=rng)
            t, evals = binned_gd_split(xs, ys, 64)
            ratios.append(gain_ratio(xs, ys, t))
            # binning n + quét bin: rẻ hơn hẳn GD toàn dữ liệu (~80n)
            self.assertLess(evals, 8000 + 64 * 200)
        self.assertGreater(sum(ratios) / len(ratios), 0.9)

    def test_bin_data_conserves_mass(self):
        xs, ys = gen_step(1000, rng=random.Random(1))
        centers, counts, sums = bin_data(xs, ys, 32)
        self.assertEqual(sum(counts), 1000)
        self.assertAlmostEqual(sum(sums), sum(ys), places=9)
        self.assertEqual(len(centers), 32)


class TestPickFeature(unittest.TestCase):
    def _features(self, rng, n=2000, d=20, jump=1.0):
        xs_true = [rng.random() for _ in range(n)]
        ys = [(jump if x >= 0.4 else 0.0) + rng.gauss(0, 1) for x in xs_true]
        feats = [xs_true] + [[rng.random() for _ in range(n)] for _ in range(d - 1)]
        return feats, ys

    def test_exhaustive_picks_true_feature(self):
        rng = random.Random(31)
        picks = 0
        for _ in range(10):
            feats, ys = self._features(rng)
            j, _, _ = pick_feature(feats, ys, method="exhaustive")
            picks += j == 0
        self.assertEqual(picks, 10)

    def test_subsample_loses_weak_feature(self):
        # Feature thật yếu + nhiều feature nhiễu: chọn theo gain
        # subsample bị winner's curse, exhaustive vẫn đúng nhiều hơn.
        picks_exh = picks_sub = 0
        trials = 20
        rng = random.Random(32)
        for _ in range(trials):
            feats, ys = self._features(rng, jump=0.25)
            j_exh, _, _ = pick_feature(feats, ys, method="exhaustive")
            j_sub, _, _ = pick_feature(
                feats, ys, method="subsample", rng=rng, m=250
            )
            picks_exh += j_exh == 0
            picks_sub += j_sub == 0
        self.assertGreater(picks_exh, picks_sub)

    def test_binary_y_gini_equivalence(self):
        # y nhị phân: gain hồi quy = (n/2) * giảm Gini có trọng số.
        rng = random.Random(33)
        n = 1000
        xs = [rng.random() for _ in range(n)]
        ys = [1.0 if rng.random() < (0.8 if x >= 0.4 else 0.2) else 0.0 for x in xs]
        t = 0.4
        left = [y for x, y in zip(xs, ys) if x < t]
        right = [y for x, y in zip(xs, ys) if x >= t]

        def gini(vals):
            p = sum(vals) / len(vals)
            return 2 * p * (1 - p)

        gini_gain = gini(ys) - (
            len(left) * gini(left) + len(right) * gini(right)
        ) / n
        self.assertAlmostEqual(hard_gain(xs, ys, t), 0.5 * n * gini_gain, places=6)


class TestValidation(unittest.TestCase):
    def test_bad_inputs(self):
        with self.assertRaises(ValueError):
            exhaustive_split([0.1], [1.0])
        with self.assertRaises(ValueError):
            exhaustive_split([0.1, 0.2], [1.0])
        with self.assertRaises(ValueError):
            soft_gain_grad([0.1, 0.2], [1.0, 2.0], 0.15, 0.0)
        with self.assertRaises(ValueError):
            gd_split([0.5, 0.5], [1.0, 2.0])
        with self.assertRaises(ValueError):
            pick_feature([], [1.0, 2.0])
        with self.assertRaises(ValueError):
            pick_feature([[0.1, 0.2]], [1.0, 2.0], method="lạ")

    def test_scale_invariance(self):
        # Nhân x với 100: ngưỡng nhân 100, tỉ số gain không đổi.
        xs, ys = gen_step(2000, rng=random.Random(41))
        t1, _ = gd_split(xs, ys)
        xs_big = [100.0 * x for x in xs]
        t2, _ = gd_split(xs_big, ys)
        self.assertAlmostEqual(t2, 100.0 * t1, delta=2.0)
        self.assertAlmostEqual(
            gain_ratio(xs, ys, t1), gain_ratio(xs_big, ys, t2), places=6
        )


if __name__ == "__main__":
    unittest.main()
