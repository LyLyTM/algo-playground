"""Test smoothed online learning (arXiv:2612.24094) đối chiếu oracle/dạng đóng."""

import math
import random
import unittest

from algo_playground import smoothed_online as so
from algo_playground.smoothed_online import (
    alternating_amplitude,
    alternating_z,
    best_constant,
    brute_force_oracle,
    chase_path,
    dp_oracle,
    ew_movement_path,
    ew_static_path,
    hitting,
    jump_height,
    jump_threshold,
    jump_z,
    lazy_path,
    loglog_slope,
    make_grid,
    ogd_prox_path,
    path_cost,
    path_length,
    piecewise_z,
    quad_switch_decay,
    rademacher_z,
    ramp_z,
    regret,
    stay_path,
)


class TestOracle(unittest.TestCase):
    def test_dp_matches_brute_force(self):
        rng = random.Random(11)
        grid = make_grid(-1.0, 1.0, 5)
        for loss in ("quad", "abs"):
            for switch in ("l1", "quad"):
                z = [rng.uniform(-1, 1) for _ in range(6)]
                _, dp_cost = dp_oracle(z, grid, a=1.3, c=0.4, loss=loss,
                                       x0=0.2, switch=switch)
                _, bf_cost = brute_force_oracle(z, grid, a=1.3, c=0.4,
                                                loss=loss, x0=0.2,
                                                switch=switch)
                self.assertAlmostEqual(dp_cost, bf_cost, places=9)

    def test_distance_transform_matches_naive(self):
        rng = random.Random(3)
        grid = make_grid(-2.0, 2.0, 41)
        values = [rng.uniform(0, 5) for _ in grid]
        best, arg = so._min_plus_l1(values, grid, 0.7)
        for i, g in enumerate(grid):
            naive = min(values[j] + 0.7 * abs(g - grid[j])
                        for j in range(len(grid)))
            self.assertAlmostEqual(best[i], naive, places=9)
            self.assertAlmostEqual(values[arg[i]]
                                   + 0.7 * abs(g - grid[arg[i]]), naive,
                                   places=9)

    def test_softmin_matches_naive(self):
        grid = make_grid(-2.0, 2.0, 41)
        values = [(x - 0.3) ** 2 + 0.1 * i for i, x in enumerate(grid)]
        sm = so._softmin_l1(values, grid, 0.4, 2.0)
        for i, g in enumerate(grid):
            naive = -math.log(sum(
                math.exp(-2.0 * (values[j] + 0.4 * abs(g - grid[j])))
                for j in range(len(grid)))) / 2.0
            self.assertAlmostEqual(sm[i], naive, places=9)

    def test_softmin_large_eta_no_underflow(self):
        grid = make_grid(-2.5, 2.5, 51)
        values = [abs(g) for g in grid]
        sm = so._softmin_l1(values, grid, 3.0, 200.0)
        self.assertTrue(all(math.isfinite(v) for v in sm))

    def test_c_zero_is_per_round_minimizer(self):
        z = [0.0, 0.5, -0.5, 1.0, -1.0]
        grid = make_grid(-1.0, 1.0, 41)
        path, cost = dp_oracle(z, grid, a=1.0, c=0.0, x0=0.0)
        self.assertEqual(path, z)
        self.assertAlmostEqual(cost, 0.0)

    def test_c_huge_is_constant(self):
        z = piecewise_z([0.0, 1.5, -1.0], 50, sigma=0.3, seed=1)
        grid = make_grid(-2.5, 2.5, 101)
        path, _ = dp_oracle(z, grid, a=1.0, c=100.0, x0=0.0)
        self.assertLess(path_length(path, 0.0), 0.25)
        # Hằng số tối ưu có tính switching từ x0 bị shrink về 0.
        x_star, _ = best_constant(z, 1.0, 100.0, "quad", 0.0)
        self.assertAlmostEqual(path[-1], x_star, delta=0.1)

    def test_best_constant_mean_median_and_shrink(self):
        z = [0.0, 1.0, 2.0, 9.0]
        x, _ = best_constant(z, 1.0, 0.0, "quad", None)
        self.assertAlmostEqual(x, 3.0)
        x, _ = best_constant(z, 1.0, 0.0, "abs", None)
        self.assertAlmostEqual(x, 1.5)
        # Có x0: hằng số tối ưu bị shrink về phía x0.
        x_free, _ = best_constant(z, 1.0, 0.0, "quad", None)
        x_shrunk, _ = best_constant(z, 1.0, 5.0, "quad", 0.0)
        self.assertLess(x_shrunk, x_free)
        self.assertGreater(x_shrunk, 0.0)

    def test_grid_refinement_lowers_oracle_cost(self):
        z = alternating_z(0.8, 100)
        costs = []
        for k in (11, 41, 161):
            grid = make_grid(-2.0, 2.0, k)
            _, cost = dp_oracle(z, grid, a=1.0, c=0.25, x0=0.0)
            costs.append(cost)
        self.assertGreater(costs[0], costs[1])
        self.assertGreaterEqual(costs[1], costs[2] - 1e-9)

    def test_oracle_movement_nonincreasing_in_c(self):
        z = piecewise_z([0.0, 1.5, -1.0, 0.8], 100, sigma=0.3, seed=1)
        grid = make_grid(-2.5, 2.5, 101)
        moves = []
        for c in (0.0, 0.05, 0.1, 0.3, 1.0, 3.0, 10.0):
            path, _ = dp_oracle(z, grid, a=1.0, c=c, x0=0.0)
            moves.append(path_length(path, 0.0))
        for earlier, later in zip(moves, moves[1:]):
            self.assertGreaterEqual(earlier + 1e-9, later)


class TestClosedForms(unittest.TestCase):
    def test_alternating_amplitude_formula(self):
        grid = make_grid(-2.0, 2.0, 161)
        for d in (0.1, 0.3, 0.8, 1.2):
            z = alternating_z(d, 200)
            path, _ = dp_oracle(z, grid, a=1.0, c=0.25, x0=0.0)
            amp = max(abs(x) for x in path[50:150])
            self.assertAlmostEqual(amp, alternating_amplitude(d, 1.0, 0.25),
                                   places=6)

    def test_dead_zone_oracle_stays_put(self):
        # d=0.3 < 2c/a=0.5: oracle đứng yên tuyệt đối dù hitting dương.
        z = alternating_z(0.3, 200)
        grid = make_grid(-2.0, 2.0, 161)
        path, cost = dp_oracle(z, grid, a=1.0, c=0.25, x0=0.0)
        # Đứng yên mọi vòng trừ vòng cuối (cuối chân trời không còn
        # switching quay lại nên nhích một chút về phía z_T).
        self.assertTrue(all(x == 0.0 for x in path[:-1]))
        self.assertLessEqual(
            cost, path_cost(stay_path(z), z, 1.0, 0.25, x0=0.0))

    def test_ramp_no_interior_lag_but_end_effect(self):
        z = ramp_z(0.05, 100)
        grid = make_grid(-1.0, 6.0, 701)
        path, _ = dp_oracle(z, grid, a=1.0, c=0.5, x0=0.0)
        interior = max(abs(x - zt) for x, zt in zip(path[5:-5], z[5:-5]))
        self.assertLess(interior, 1e-9)
        self.assertLess(path[-1], z[-1])  # hụt ở cuối chân trời

    def test_jump_height_soft_threshold_and_timing(self):
        grid = make_grid(-0.5, 1.5, 401)
        for d in (0.015, 0.1, 0.5, 1.0):
            z = jump_z(d, 50, 50)
            path, _ = dp_oracle(z, grid, a=1.0, c=0.5, x0=0.0)
            self.assertAlmostEqual(max(path), jump_height(d, 1.0, 0.5, 50),
                                   places=6)
            # Nhảy ngay vòng đầu tiên của mức mới, không trải.
            self.assertAlmostEqual(path[50], max(path), places=9)
            self.assertTrue(all(x == 0.0 for x in path[:50]))

    def test_jump_below_threshold_swallowed(self):
        self.assertAlmostEqual(jump_threshold(1.0, 0.5, 50), 0.01)
        z = jump_z(0.005, 50, 50)
        grid = make_grid(-0.5, 1.5, 401)
        path, _ = dp_oracle(z, grid, a=1.0, c=0.5, x0=0.0)
        self.assertTrue(all(x == 0.0 for x in path))

    def test_quad_switching_spreads_jump_geometrically(self):
        r = quad_switch_decay(1.0, 100.0)
        self.assertAlmostEqual(-1.0 / math.log(r), 10.0, delta=0.05)
        z = jump_z(1.0, 5, 80)
        grid = make_grid(-0.5, 1.5, 401)
        path, _ = dp_oracle(z, grid, a=1.0, c=100.0, x0=0.0, switch="quad")
        gaps = [1.0 - x for x in path[10:20]]
        ratios = [g2 / g1 for g1, g2 in zip(gaps, gaps[1:])]
        for ratio in ratios:
            self.assertAlmostEqual(ratio, r, delta=0.02)
        # Khác L1: vòng đầu chỉ đi một phần nhỏ.
        self.assertLess(path[5], 0.5)


class TestOnlineAlgorithms(unittest.TestCase):
    def test_static_ew_quad_regret_is_log_scale(self):
        grid = make_grid(-1.5, 1.5, 31)
        regs = []
        for t in (250, 1000, 4000, 16000):
            z = rademacher_z(t, seed=3)
            path = ew_static_path(z, grid, eta=0.2, a=1.0, loss="quad")
            regs.append(regret(path, z, 1.0, 0.0, "quad", 0.0))
        self.assertLess(regs[-1], 6.0)
        self.assertLess(loglog_slope([250, 1000, 4000, 16000], regs), 0.2)

    def test_static_ew_abs_regret_is_sqrt_scale(self):
        grid = make_grid(-1.5, 1.5, 31)
        regs = []
        for t in (250, 1000, 4000, 16000):
            z = rademacher_z(t, seed=3)
            eta = 2.0 / math.sqrt(t)
            path = ew_static_path(z, grid, eta=eta, a=1.0, loss="abs")
            regs.append(regret(path, z, 1.0, 0.0, "abs", 0.0))
        self.assertGreater(regs[-1], 4.0 * regs[0])
        self.assertGreater(loglog_slope([250, 1000, 4000, 16000], regs), 0.3)

    def test_movement_ew_zero_c_hat_forgets_history(self):
        grid = make_grid(-2.0, 2.0, 41)
        z1 = [1.0] * 20 + [0.5, 0.0]
        z2 = [-1.0] * 20 + [0.5, 0.0]
        p1 = ew_movement_path(z1, grid, eta=2.0, c_hat=0.0)
        p2 = ew_movement_path(z2, grid, eta=2.0, c_hat=0.0)
        # Vòng cuối chỉ phụ thuộc z vòng trước (0.5) khi c_hat=0.
        self.assertAlmostEqual(p1[-1], p2[-1], places=9)
        p3 = ew_movement_path(z1, grid, eta=2.0, c_hat=1.0)
        p4 = ew_movement_path(z2, grid, eta=2.0, c_hat=1.0)
        self.assertNotAlmostEqual(p3[-1], p4[-1], places=3)

    def test_movement_ew_beats_chase_and_stay_on_piecewise(self):
        z = piecewise_z([0.0, 1.5, -1.0, 0.8, -0.5, 1.2], 100,
                        sigma=0.3, seed=1)
        grid = make_grid(-2.5, 2.5, 51)
        path = ew_movement_path(z, grid, eta=100.0, c_hat=1.0)
        mine = path_cost(path, z, 1.0, 0.3, x0=0.0)
        self.assertLess(mine, path_cost(chase_path(z), z, 1.0, 0.3, x0=0.0))
        self.assertLess(mine, path_cost(stay_path(z), z, 1.0, 0.3, x0=0.0))

    def test_movement_ew_loses_to_stay_on_rademacher(self):
        # Kết quả âm: EW phạt di chuyển đuổi nhiễu, thua đứng yên.
        z = rademacher_z(2000, seed=3)
        grid = make_grid(-1.5, 1.5, 31)
        path = ew_movement_path(z, grid, eta=4.0, c_hat=0.3)
        self.assertGreater(path_cost(path, z, 1.0, 0.3, x0=0.0),
                           path_cost(stay_path(z), z, 1.0, 0.3, x0=0.0))

    def test_ogd_prox_dead_zone_never_moves(self):
        z = rademacher_z(500, seed=3)
        path = ogd_prox_path(z, eta=0.1, a=1.0, c_hat=1.0)
        self.assertTrue(all(x == 0.0 for x in path))

    def test_ogd_prox_beats_chase_on_noisy_piecewise(self):
        z = piecewise_z([0.0, 1.5, -1.0, 0.8, -0.5, 1.2], 100,
                        sigma=0.3, seed=1)
        path = ogd_prox_path(z, eta=0.5, a=1.0, c_hat=0.3)
        self.assertLess(path_cost(path, z, 1.0, 0.3, x0=0.0),
                        path_cost(chase_path(z), z, 1.0, 0.3, x0=0.0))

    def test_lazy_threshold(self):
        z = [1.0] * 50
        self.assertTrue(all(x == 0.0 for x in lazy_path(z, 1e9)))
        path = lazy_path(z, 3.0)
        self.assertEqual(path[-1], 1.0)
        self.assertLess(path_length(path, 0.0), 1.01)  # nhảy một lần

    def test_chase_disaster_under_switching(self):
        z = rademacher_z(2000, seed=3)
        grid = make_grid(-1.5, 1.5, 31)
        _, dyn = dp_oracle(z, grid, a=1.0, c=0.3, x0=0.0)
        stay = path_cost(stay_path(z), z, 1.0, 0.3, x0=0.0)
        chase = path_cost(chase_path(z), z, 1.0, 0.3, x0=0.0)
        self.assertLess(dyn, stay)
        self.assertGreater(chase, 2.5 * stay)

    def test_dynamic_regret_nonnegative_on_grid_path(self):
        z = rademacher_z(200, seed=3)
        grid = make_grid(-1.5, 1.5, 31)
        self.assertGreaterEqual(
            regret(chase_path(z), z, 1.0, 0.3, "quad", 0.0,
                   comparator="dynamic", grid=grid), 0.0)


class TestAccounting(unittest.TestCase):
    def test_path_cost_and_length_manual(self):
        path = [0.0, 1.0, 1.0]
        z = [0.0, 1.0, 0.0]
        # hitting: 0 + 0 + 0.5 ; switching c=2: 2*1 + 0
        self.assertAlmostEqual(path_cost(path, z, 1.0, 2.0, x0=0.0), 2.5)
        self.assertAlmostEqual(path_length(path, 0.0), 1.0)
        self.assertAlmostEqual(hitting(1.0, 0.0, 2.0, "abs"), 2.0)

    def test_jensen_mean_beats_sampling(self):
        grid = [-1.0, 0.0, 1.0]
        probs = [0.25, 0.5, 0.25]
        mean = sum(p * x for p, x in zip(probs, grid))
        exp_hit = sum(p * hitting(x, 0.7) for p, x in zip(probs, grid))
        exp_switch = sum(p1 * p2 * abs(x1 - x2)
                         for p1, x1 in zip(probs, grid)
                         for p2, x2 in zip(probs, grid))
        self.assertGreater(exp_hit, hitting(mean, 0.7))
        self.assertGreater(exp_switch, 0.0)  # mean đứng yên: switching 0

    def test_loglog_slope_power_law(self):
        xs = [10, 100, 1000, 10000]
        ys = [math.sqrt(x) for x in xs]
        self.assertAlmostEqual(loglog_slope(xs, ys), 0.5, places=9)


if __name__ == "__main__":
    unittest.main()
