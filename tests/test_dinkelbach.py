"""Test gốc Dinkelbach trực tuyến cho F1/Jaccard (mô phỏng arXiv:2612.26310)."""

import math
import statistics as st
import unittest

from algo_playground.dinkelbach import (
    DinkelbachRoot,
    FixedThreshold,
    PilotThreshold,
    PluginRoot,
    beta_mixture_dist,
    best_threshold_grid,
    dinkelbach_root,
    h_value,
    hindsight_best,
    point_dist,
    realized_f1,
    run_stream,
    threshold_stats,
)

RARE = beta_mixture_dist([(0.97, 1, 30), (0.03, 4, 2)])
BALANCED = beta_mixture_dist([(0.7, 1, 9), (0.3, 5, 2)])


class TestPopulationTheory(unittest.TestCase):
    def test_root_is_optimal_f1(self):
        for dist in (RARE, BALANCED):
            lam = dinkelbach_root(dist)
            self.assertAlmostEqual(h_value(dist, lam), 0.0, places=9)
            self.assertAlmostEqual(threshold_stats(dist, lam / 2)["f1"], lam, places=9)

    def test_root_matches_grid_oracle(self):
        for dist in (RARE, BALANCED):
            lam = dinkelbach_root(dist)
            _, grid_f1 = best_threshold_grid(dist)
            self.assertAlmostEqual(lam, grid_f1, places=6)

    def test_h_decreasing_and_slope_identity(self):
        lam = dinkelbach_root(RARE)
        self.assertGreater(h_value(RARE, lam - 0.05), 0.0)
        self.assertLess(h_value(RARE, lam + 0.05), 0.0)
        slope = (h_value(RARE, lam + 1e-5) - h_value(RARE, lam - 1e-5)) / 2e-5
        expected = -(threshold_stats(RARE, lam / 2)["pred_rate"] + RARE.pi)
        self.assertAlmostEqual(slope, expected, places=4)

    def test_jaccard_same_decisions(self):
        lam = dinkelbach_root(RARE)
        stats = threshold_stats(RARE, lam / 2)
        jac = stats["jaccard"]
        self.assertAlmostEqual(lam, 2 * jac / (1 + jac), places=9)
        self.assertAlmostEqual(lam / 2, jac / (1 + jac), places=9)

    def test_constant_p_closed_form(self):
        dist = point_dist([(0.3, 1.0)])
        self.assertAlmostEqual(dinkelbach_root(dist), 2 * 0.3 / 1.3, places=9)
        # ngưỡng tối ưu dưới p nên dự đoán tất cả
        self.assertEqual(threshold_stats(dist, dinkelbach_root(dist) / 2)["pred_rate"], 1.0)

    def test_perfect_scores(self):
        dist = point_dist([(0.0, 0.9), (1.0, 0.1)])
        self.assertAlmostEqual(dinkelbach_root(dist), 1.0, places=9)

    def test_no_positives(self):
        dist = point_dist([(0.0, 1.0)])
        self.assertEqual(dinkelbach_root(dist), 0.0)

    def test_predict_all_formula(self):
        stats = threshold_stats(RARE, -1.0)
        self.assertAlmostEqual(stats["f1"], 2 * RARE.pi / (1 + RARE.pi), places=12)

    def test_threshold_half_loses_when_rare(self):
        lam = dinkelbach_root(RARE)
        self.assertLess(threshold_stats(RARE, 0.5)["f1"], lam - 0.01)
        self.assertLess(lam / 2, 0.3)  # ngưỡng tối ưu xa 0,5

    def test_hindsight_matches_brute(self):
        ps = [0.9, 0.8, 0.4, 0.35, 0.2, 0.1]
        ys = [1, 0, 1, 1, 0, 0]
        _, f1 = hindsight_best(ps, ys)
        brute = max(
            realized_f1(
                sum(1 for p, y in zip(ps, ys) if p > t and y),
                sum(1 for p, y in zip(ps, ys) if p > t and not y),
                sum(1 for p, y in zip(ps, ys) if p <= t and y),
            )
            for t in [-1, 0.15, 0.3, 0.37, 0.6, 0.85, 1.0]
        )
        self.assertAlmostEqual(f1, brute, places=12)


class TestOnlinePolicies(unittest.TestCase):
    def test_dinkelbach_converges_near_oracle(self):
        lam = dinkelbach_root(RARE)
        f1 = st.mean(
            run_stream(DinkelbachRoot(c=4.0), [(RARE, 20000)], seed=s)["f1"]
            for s in range(10)
        )
        oracle = st.mean(
            run_stream(FixedThreshold(lam / 2), [(RARE, 20000)], seed=s)["f1"]
            for s in range(10)
        )
        self.assertGreater(f1, oracle - 0.01)
        self.assertGreater(
            f1,
            st.mean(
                run_stream(FixedThreshold(0.5), [(RARE, 20000)], seed=s)["f1"]
                for s in range(10)
            )
            + 0.01,
        )

    def test_lambda_error_shrinks(self):
        lam = dinkelbach_root(RARE)
        err_small = st.mean(
            abs(run_stream(DinkelbachRoot(c=12.0), [(RARE, 1000)], seed=s)["lam_final"] - lam)
            for s in range(15)
        )
        err_big = st.mean(
            abs(run_stream(DinkelbachRoot(c=12.0), [(RARE, 40000)], seed=s)["lam_final"] - lam)
            for s in range(15)
        )
        self.assertLess(err_big, err_small)

    def test_step_constant_must_match_curvature(self):
        # |h'(lambda*)| = pred_rate + pi ~ 0,08 nên c tối ưu ~ 1/0,08 ~ 12;
        # c=1 cho sai số lambda lớn hơn hẳn ở cùng n
        lam = dinkelbach_root(RARE)
        err_c1 = st.mean(
            abs(run_stream(DinkelbachRoot(c=1.0), [(RARE, 20000)], seed=s)["lam_final"] - lam)
            for s in range(20)
        )
        err_c12 = st.mean(
            abs(run_stream(DinkelbachRoot(c=12.0), [(RARE, 20000)], seed=s)["lam_final"] - lam)
            for s in range(20)
        )
        self.assertLess(err_c12, err_c1)

    def test_plugin_root_converges(self):
        lam = dinkelbach_root(RARE)
        err = st.mean(
            abs(run_stream(PluginRoot(refresh=100), [(RARE, 20000)], seed=s)["lam_final"] - lam)
            for s in range(5)
        )
        self.assertLess(err, 0.03)

    def test_pilot_small_overfits_below_fixed_half(self):
        f1_pilot = st.mean(
            run_stream(PilotThreshold(500), [(RARE, 20000)], seed=s)["f1"]
            for s in range(15)
        )
        f1_half = st.mean(
            run_stream(FixedThreshold(0.5), [(RARE, 20000)], seed=s)["f1"]
            for s in range(15)
        )
        self.assertLess(f1_pilot, f1_half)

    def test_miscalibration_use_y_rescues(self):
        # q = sqrt(p): score thổi phồng; bản dùng y nhắm F1 thật, bản dùng
        # q như xác suất (và plug-in) sụp
        tr = lambda p: math.sqrt(p)
        f1_y = st.mean(
            run_stream(DinkelbachRoot(c=4.0), [(RARE, 20000)], seed=s, score_transform=tr)["f1"]
            for s in range(10)
        )
        f1_p = st.mean(
            run_stream(
                DinkelbachRoot(c=4.0, use_y=False), [(RARE, 20000)], seed=s, score_transform=tr
            )["f1"]
            for s in range(10)
        )
        self.assertGreater(f1_y, f1_p + 0.1)

    def test_shift_constant_step_adapts(self):
        rich = beta_mixture_dist([(0.4, 1, 4), (0.6, 6, 2)])
        lam2 = dinkelbach_root(rich)
        lam_inv = st.mean(
            run_stream(DinkelbachRoot(c=4.0), [(RARE, 10000), (rich, 10000)], seed=s)["lam_final"]
            for s in range(10)
        )
        lam_const = st.mean(
            run_stream(
                DinkelbachRoot(c=0.01, step="const"), [(RARE, 10000), (rich, 10000)], seed=s
            )["lam_final"]
            for s in range(10)
        )
        self.assertLess(abs(lam_const - lam2), abs(lam_inv - lam2) + 0.02)
        self.assertLess(abs(lam_const - lam2), 0.05)

    def test_lambda_stays_in_unit_interval(self):
        pol = DinkelbachRoot(c=50.0, lam0=0.99)
        run_stream(pol, [(RARE, 5000)], seed=1)
        self.assertTrue(0.0 <= pol.lam <= 1.0)

    def test_invalid_step_rejected(self):
        with self.assertRaises(ValueError):
            DinkelbachRoot(step="bogus")

    def test_realized_f1_jaccard_relation(self):
        r = run_stream(FixedThreshold(0.25), [(RARE, 5000)], seed=3)
        self.assertAlmostEqual(r["f1"], 2 * r["jaccard"] / (1 + r["jaccard"]), places=12)


if __name__ == "__main__":
    unittest.main()
