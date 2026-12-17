"""Test đặt knot LUT thích ứng + UWE (mô phỏng AKQ+UWE, arXiv:2612.26217):
bước đều/mật độ độ cong/greedy chèn dần/DP tối ưu đúng từng mục tiêu,
lệch phân phối truy vấn, sàn trọng số phòng thủ, phân bổ knot hai trục."""

import itertools
import math
import unittest

from algo_playground.lut_knots import (
    SegmentCosts,
    allocate_axes,
    axis_error_curve,
    curvature,
    evaluate_knots,
    floored_weights,
    interpolate,
    knots_density,
    knots_dp,
    knots_greedy,
    knots_uniform,
    lut_function,
    make_grid,
    storage_bytes,
    uniform_storage_bytes,
    usage_weights,
)


class TestSegmentCosts(unittest.TestCase):
    def setUp(self):
        self.xs = make_grid(65)
        self.fs = lut_function(self.xs)
        self.w = usage_weights(self.xs)
        self.costs = SegmentCosts(self.xs, self.fs, self.w)

    def test_mse_matches_brute_force(self):
        for i, j in [(0, 64), (3, 40), (10, 11), (20, 21), (0, 1), (30, 33)]:
            approx = interpolate(self.xs, self.fs, [i, j]) if j > i else None
            brute = sum(self.w[t] * (self.fs[t] - approx[t]) ** 2
                        for t in range(i, j + 1)) if j > i else 0.0
            self.assertAlmostEqual(self.costs.mse(i, j), brute, places=12)

    def test_max_err_matches_brute_force(self):
        i, j = 5, 50
        approx = interpolate(self.xs, self.fs, [i, j])
        brute = max(abs(self.fs[t] - approx[t]) for t in range(i, j + 1))
        self.assertAlmostEqual(self.costs.max_err(i, j), brute, places=12)

    def test_adjacent_segment_zero_cost(self):
        self.assertEqual(self.costs.mse(7, 8), 0.0)
        self.assertEqual(self.costs.max_err(7, 8), 0.0)


class TestPolicies(unittest.TestCase):
    def setUp(self):
        self.xs = make_grid(257)
        self.fs = lut_function(self.xs)
        self.w = usage_weights(self.xs)
        self.cw = SegmentCosts(self.xs, self.fs, self.w)
        self.cp = SegmentCosts(self.xs, self.fs, [1.0 / 257] * 257)

    def test_endpoints_and_count(self):
        for kn in (knots_uniform(257, 17),
                   knots_density(self.xs, self.fs, self.w, 17),
                   knots_greedy(self.cw, 17),
                   knots_dp(self.cw, 17),
                   knots_dp(self.cw, 17, "minimax")):
            self.assertEqual(kn[0], 0)
            self.assertEqual(kn[-1], 256)
            self.assertEqual(len(kn), 17)
            self.assertEqual(kn, sorted(set(kn)))

    def test_full_knots_zero_error(self):
        kn = knots_dp(self.cw, 257)
        e = evaluate_knots(self.xs, self.fs, self.w, kn)
        self.assertEqual(e.weighted_mse, 0.0)
        self.assertEqual(e.max_err, 0.0)

    def test_linear_function_two_knots_exact(self):
        fs = [2.0 * x - 1.0 for x in self.xs]
        costs = SegmentCosts(self.xs, fs, self.w)
        e = evaluate_knots(self.xs, fs, self.w, knots_dp(costs, 2))
        self.assertAlmostEqual(e.max_err, 0.0, places=12)

    def test_dp_is_floor_for_its_objective(self):
        k = 17
        dp_w = evaluate_knots(self.xs, self.fs, self.w, knots_dp(self.cw, k))
        dp_p = evaluate_knots(self.xs, self.fs, self.w, knots_dp(self.cp, k))
        dp_m = evaluate_knots(self.xs, self.fs, self.w,
                              knots_dp(self.cw, k, "minimax"))
        for kn in (knots_uniform(257, k),
                   knots_density(self.xs, self.fs, self.w, k),
                   knots_greedy(self.cw, k)):
            e = evaluate_knots(self.xs, self.fs, self.w, kn)
            self.assertLessEqual(dp_w.weighted_mse, e.weighted_mse + 1e-15)
            self.assertLessEqual(dp_p.plain_mse, e.plain_mse + 1e-15)
            self.assertLessEqual(dp_m.max_err, e.max_err + 1e-15)

    def test_objectives_conflict(self):
        # Tối ưu mục tiêu này thì thua ở mục tiêu kia.
        k = 17
        dp_w = evaluate_knots(self.xs, self.fs, self.w, knots_dp(self.cw, k))
        dp_p = evaluate_knots(self.xs, self.fs, self.w, knots_dp(self.cp, k))
        dp_m = evaluate_knots(self.xs, self.fs, self.w,
                              knots_dp(self.cw, k, "minimax"))
        self.assertLess(dp_w.weighted_mse, dp_p.weighted_mse)
        self.assertLess(dp_p.plain_mse, dp_w.plain_mse)
        self.assertLess(dp_m.max_err, dp_w.max_err)
        self.assertGreater(dp_m.weighted_mse, dp_w.weighted_mse)

    def test_dp_matches_brute_force_small(self):
        xs = make_grid(13)
        fs = lut_function(xs)
        w = usage_weights(xs)
        costs = SegmentCosts(xs, fs, w)
        best = min(
            evaluate_knots(xs, fs, w, [0, *mid, 12]).weighted_mse
            for mid in itertools.combinations(range(1, 12), 3))
        got = evaluate_knots(xs, fs, w, knots_dp(costs, 5)).weighted_mse
        self.assertAlmostEqual(got, best, places=12)

    def test_dp_error_monotone_in_k(self):
        errs = [evaluate_knots(self.xs, self.fs, self.w,
                               knots_dp(self.cw, k)).weighted_mse
                for k in (5, 9, 17, 33)]
        self.assertEqual(errs, sorted(errs, reverse=True))

    def test_greedy_nested_and_monotone(self):
        prev = None
        prev_err = float("inf")
        for k in (5, 9, 17):
            kn = knots_greedy(self.cw, k)
            if prev is not None:
                self.assertTrue(set(prev) <= set(kn))
            err = evaluate_knots(self.xs, self.fs, self.w, kn).weighted_mse
            self.assertLess(err, prev_err)
            prev, prev_err = kn, err

    def test_density_alpha_zero_is_uniform(self):
        kn = knots_density(self.xs, self.fs, self.w, 17, alpha=0.0)
        uni = knots_uniform(257, 17)
        self.assertEqual(len(kn), len(uni))
        for a, b in zip(kn, uni):
            self.assertLessEqual(abs(a - b), 1)

    def test_density_beats_uniform_and_greedy_at_small_k(self):
        k = 17
        e_dens = evaluate_knots(self.xs, self.fs, self.w,
                                knots_density(self.xs, self.fs, self.w, k))
        e_uni = evaluate_knots(self.xs, self.fs, self.w, knots_uniform(257, k))
        e_greedy = evaluate_knots(self.xs, self.fs, self.w,
                                  knots_greedy(self.cw, k))
        self.assertLess(e_dens.weighted_mse, e_uni.weighted_mse / 5)
        self.assertLess(e_dens.weighted_mse, e_greedy.weighted_mse)

    def test_curvature_peaks_at_bump(self):
        curv = curvature(self.xs, self.fs)
        peak = max(range(257), key=lambda t: curv[t])
        self.assertLess(abs(self.xs[peak] - 0.72), 0.05)

    def test_kink_gets_a_knot(self):
        # Điểm gãy tại x=0,37: DP đặt knot đúng tại đó (lưới 257 có điểm
        # gần nhất 95/256=0,371) vì một knot ở gãy khôi phục bậc hội tụ.
        fs = lut_function(self.xs, kink=3.0)
        costs = SegmentCosts(self.xs, fs, [1.0 / 257] * 257)
        kn = knots_dp(costs, 17)
        self.assertTrue(any(abs(self.xs[t] - 0.37) < 0.01 for t in kn))


class TestUsageShift(unittest.TestCase):
    def setUp(self):
        self.xs = make_grid(257)
        self.fs = lut_function(self.xs)
        self.w_train = usage_weights(self.xs, center=0.30)
        self.w_test = usage_weights(self.xs, center=0.72)

    def test_floored_weights_extremes(self):
        self.assertEqual(floored_weights(self.w_train, 0.0), self.w_train)
        flat = floored_weights(self.w_train, 1.0)
        self.assertTrue(all(abs(v - 1.0 / 257) < 1e-15 for v in flat))
        self.assertAlmostEqual(sum(floored_weights(self.w_train, 0.3)), 1.0)

    def test_uwe_wins_at_home_loses_away(self):
        k = 17
        kn_uwe = knots_dp(SegmentCosts(self.xs, self.fs, self.w_train), k)
        kn_plain = knots_dp(
            SegmentCosts(self.xs, self.fs, [1.0 / 257] * 257), k)
        home_uwe = evaluate_knots(self.xs, self.fs, self.w_train,
                                  kn_uwe).weighted_mse
        home_plain = evaluate_knots(self.xs, self.fs, self.w_train,
                                    kn_plain).weighted_mse
        away_uwe = evaluate_knots(self.xs, self.fs, self.w_test,
                                  kn_uwe).weighted_mse
        away_plain = evaluate_knots(self.xs, self.fs, self.w_test,
                                    kn_plain).weighted_mse
        self.assertLess(home_uwe, home_plain)
        self.assertGreater(away_uwe, away_plain)

    def test_small_floor_buys_shift_robustness_cheap(self):
        k = 17
        kn0 = knots_dp(SegmentCosts(self.xs, self.fs, self.w_train), k)
        kn_floor = knots_dp(
            SegmentCosts(self.xs, self.fs,
                         floored_weights(self.w_train, 0.05)), k)
        home0 = evaluate_knots(self.xs, self.fs, self.w_train,
                               kn0).weighted_mse
        home_f = evaluate_knots(self.xs, self.fs, self.w_train,
                                kn_floor).weighted_mse
        away0 = evaluate_knots(self.xs, self.fs, self.w_test,
                               kn0).weighted_mse
        away_f = evaluate_knots(self.xs, self.fs, self.w_test,
                                kn_floor).weighted_mse
        self.assertLess(home_f, home0 * 1.2)      # trả giá nhỏ ở nhà
        self.assertLess(away_f, away0 * 0.75)     # mua bảo hiểm lớn khi lệch


class TestStorageAndAxes(unittest.TestCase):
    def test_adaptive_knots_pay_index_bytes(self):
        self.assertEqual(storage_bytes(17, value_bytes=1), 34)
        self.assertEqual(uniform_storage_bytes(17, value_bytes=1), 17)
        # Giá trị càng lớn, chi phí chỉ số càng không đáng kể.
        ratio1 = storage_bytes(17, 1) / uniform_storage_bytes(40, 1)
        ratio8 = storage_bytes(17, 8) / uniform_storage_bytes(40, 8)
        self.assertGreater(ratio1, ratio8)

    def test_allocate_axes_respects_budget(self):
        xs = make_grid(129)
        g = lut_function(xs)
        h = [0.5 * math.sin(math.pi * x) for x in xs]
        w = usage_weights(xs)
        curves = [axis_error_curve(xs, g, w, 49),
                  axis_error_curve(xs, h, [1.0 / 129] * 129, 49)]
        for budget in (256, 1024):
            ks = allocate_axes(curves, budget, "greedy")
            self.assertLessEqual(ks[0] * ks[1], budget)
            ke = allocate_axes(curves, budget, "equal")
            err_g = curves[0][ks[0] - 2] + curves[1][ks[1] - 2]
            err_e = curves[0][ke[0] - 2] + curves[1][ke[1] - 2]
            self.assertLess(err_g, err_e)
            # Trục cong + truy vấn tập trung nhận nhiều knot hơn trục hiền.
            self.assertGreater(ks[0], ks[1])


if __name__ == "__main__":
    unittest.main()
