import random
import unittest

from algo_playground.line_aggregation import (
    bursts,
    expected_cost_random_alpha,
    grid_instances,
    ladder,
    near_far,
    offline_bruteforce,
    offline_optimum,
    plan_cost,
    random_instances,
    ratio,
    simulate,
    staggered_ladder,
    summarize_ratios,
    trickle,
)


class TestOfflineOracle(unittest.TestCase):
    def test_single_request(self):
        cost, plan = offline_optimum([(3.0, 7.0, 2.0)])
        self.assertEqual(cost, 7.0)
        self.assertEqual(plan, [(3.0, 7.0, 1)])

    def test_empty(self):
        self.assertEqual(offline_optimum([]), (0.0, []))
        self.assertEqual(simulate([])["cost"], 0.0)

    def test_near_far_together_when_cheap(self):
        # Phục vụ chung tại t=0 tốn 10; tách chuyến tốn 1 + 10 = 11.
        cost, plan = offline_optimum(near_far())
        self.assertEqual(cost, 10.0)
        self.assertEqual(len(plan), 1)

    def test_near_far_separate_when_far_late(self):
        # Gần tại 0, xa x=2 đến t=10: tách 1 + 2 = 3 thắng chờ chung 2+10.
        cost, plan = offline_optimum([(0.0, 1.0, 1.0), (10.0, 2.0, 1.0)])
        self.assertEqual(cost, 3.0)
        self.assertEqual(len(plan), 2)

    def test_dp_matches_bruteforce_random(self):
        rng = random.Random(11)
        for _ in range(60):
            n = rng.randint(1, 7)
            reqs = [(rng.choice([0.0, 0.5, 1.0, 2.0]),
                     rng.choice([1.0, 2.0, 4.0, 8.0]),
                     rng.choice([0.5, 1.0, 3.0])) for _ in range(n)]
            self.assertAlmostEqual(offline_optimum(reqs)[0],
                                   offline_bruteforce(reqs), places=9)

    def test_plan_cost_recomputed(self):
        for inst in random_instances(seed=3, count=20, heterogeneous=True):
            cost, plan = offline_optimum(inst)
            self.assertAlmostEqual(plan_cost(inst, plan), cost, places=9)
            self.assertEqual(sum(c for _t, _L, c in plan), len(inst))

    def test_optimum_at_least_max_position(self):
        for inst in random_instances(seed=5, count=30, heterogeneous=True):
            self.assertGreaterEqual(offline_optimum(inst)[0],
                                    max(x for _a, x, _w in inst) - 1e-9)


class TestThresholdPolicies(unittest.TestCase):
    def test_single_request_ratio_one_plus_alpha(self):
        for alpha in (0.0, 0.25, 0.5, 1.0, 2.0):
            self.assertAlmostEqual(
                ratio([(0.0, 10.0, 1.0)], alpha=alpha), 1.0 + alpha)

    def test_simultaneous_all_ratio_one_plus_alpha(self):
        # Mọi yêu cầu đến cùng lúc: threshold_all chờ đúng alpha*L_max.
        reqs = [(0.0, 1.0, 1.0), (0.0, 10.0, 1.0)]
        for alpha in (0.25, 0.5, 1.0):
            self.assertAlmostEqual(
                ratio(reqs, policy="threshold_all", alpha=alpha),
                1.0 + alpha)

    def test_alpha_zero_prefix_pays_each_distinct_length(self):
        res = simulate(ladder(4), alpha=0.0)
        self.assertEqual(res["cost"], 1.0 + 2.0 + 4.0 + 8.0)
        self.assertEqual(res["waiting_cost"], 0.0)

    def test_ladder_prefix_closed_form(self):
        # Mỗi bậc 2^k phục vụ riêng tại t=alpha*2^k: chi phí (1+alpha)*2^k.
        for k in (3, 5, 8):
            for alpha in (0.25, 0.5, 1.0):
                expected = (1.0 + alpha) * (2 ** k - 1) / 2 ** (k - 1)
                self.assertAlmostEqual(ratio(ladder(k), alpha=alpha),
                                       expected, places=9)

    def test_ladder_prefix_ratio_approaches_two_one_plus_alpha(self):
        self.assertAlmostEqual(ratio(ladder(12), alpha=1.0), 4.0, delta=0.01)
        self.assertAlmostEqual(ratio(ladder(12), alpha=0.5), 3.0, delta=0.01)

    def test_extension_factor_fixes_ladder_not_bursts(self):
        plain = ratio(ladder(8), alpha=0.5)
        ext = ratio(ladder(8), alpha=0.5, extend="factor", extend_param=4.0)
        self.assertLess(ext, plain - 1.0)
        # Xa x=32, gần x=1: factor 4 không với tới yêu cầu xa nên không đổi.
        inst = bursts(far_w=0.01, near_w=5.0)
        self.assertAlmostEqual(
            ratio(inst, alpha=0.5, extend="factor", extend_param=4.0),
            ratio(inst, alpha=0.5))

    def test_extension_theta_extends_ladder(self):
        ext = ratio(ladder(8), alpha=0.5, extend="theta", extend_param=0.25)
        self.assertLess(ext, ratio(ladder(8), alpha=0.5) - 1.0)

    def test_extension_all_hurts_patient_far(self):
        inst = bursts(far_w=0.01, near_w=5.0)
        self.assertGreater(ratio(inst, alpha=0.5, extend="all"),
                           ratio(inst, alpha=0.5) + 1.0)

    def test_partial_service_rescues_patient_far(self):
        # threshold_all kéo yêu cầu xa kiên nhẫn vào mọi đợt gần khẩn cấp.
        inst = bursts(far_w=0.01, near_w=5.0)
        self.assertGreater(ratio(inst, policy="threshold_all", alpha=0.5), 4.0)
        self.assertLess(ratio(inst, alpha=0.5), 1.6)

    def test_trickle_batching_needs_waiting(self):
        inst = trickle(dt=0.05)
        self.assertGreater(ratio(inst, policy="immediate"), 6.0)
        self.assertLess(ratio(inst, alpha=1.0), 1.2)
        self.assertLess(ratio(inst, alpha=1.0), ratio(inst, alpha=0.25))

    def test_deadline_ignores_pending_count(self):
        # Hạn từng yêu cầu không thấy số lượng đang chờ: trickle dày bị
        # phục vụ quá thường xuyên so với ngưỡng tích lũy.
        inst = trickle(dt=0.05)
        self.assertGreater(ratio(inst, policy="deadline_all", beta=0.5),
                           ratio(inst, alpha=0.5) + 1.0)

    def test_urgent_near_served_before_patient_far(self):
        res = simulate(near_far(near_w=10.0, far_w=0.1), alpha=0.5)
        self.assertEqual(res["services"][0][1], 1.0)
        self.assertEqual(res["services"][-1][1], 10.0)

    def test_cost_decomposition_and_all_served(self):
        for inst in random_instances(seed=9, count=20, heterogeneous=True):
            for policy in ("immediate", "threshold_all", "threshold_prefix",
                           "deadline_all", "deadline_prefix", "periodic",
                           "wait_fixed"):
                res = simulate(inst, policy=policy)
                self.assertAlmostEqual(
                    res["cost"],
                    res["service_cost"] + res["waiting_cost"], places=9)
                self.assertEqual(res["n_served"], len(inst))

    def test_periodic_and_wait_fixed(self):
        reqs = [(0.1, 2.0, 1.0), (0.2, 2.0, 1.0)]
        res = simulate(reqs, policy="periodic", period=1.0)
        self.assertEqual(res["services"], [(1.0, 2.0, 2)])
        res = simulate(reqs, policy="wait_fixed", delay=0.5)
        self.assertAlmostEqual(res["services"][0][0], 0.6)

    def test_scale_invariance(self):
        # Nhân vị trí với c (tốc độ chờ giữ nguyên): thời gian và chi phí
        # nhân c, tỉ số không đổi.
        inst = bursts(far_w=0.1, near_w=3.0)
        scaled = [(a * 5.0, x * 5.0, w) for a, x, w in inst]
        self.assertAlmostEqual(ratio(scaled, alpha=0.5),
                               ratio(inst, alpha=0.5), places=9)
        self.assertAlmostEqual(offline_optimum(scaled)[0],
                               5.0 * offline_optimum(inst)[0], places=9)

    def test_time_shift_invariance(self):
        inst = staggered_ladder(6)
        shifted = [(a + 100.0, x, w) for a, x, w in inst]
        self.assertAlmostEqual(ratio(shifted, alpha=0.5),
                               ratio(inst, alpha=0.5), places=9)


class TestAdversarialAndRandom(unittest.TestCase):
    def test_grid_worst_known_values(self):
        grid = grid_instances()
        self.assertEqual(len(grid), 2056)
        self.assertAlmostEqual(
            summarize_ratios(grid, policy="threshold_all", alpha=0.5)["max"],
            2.0, places=9)
        self.assertAlmostEqual(
            summarize_ratios(grid, alpha=0.5)["max"], 2.75, places=9)
        self.assertLess(
            summarize_ratios(grid, alpha=0.35, extend="factor")["max"], 2.1)

    def test_random_instances_extension_helps_mean(self):
        insts = random_instances(seed=7, count=150, heterogeneous=True)
        plain = summarize_ratios(insts, alpha=0.5)["mean"]
        ext = summarize_ratios(insts, alpha=0.35, extend="theta",
                               extend_param=0.25)["mean"]
        self.assertLess(ext, plain)

    def test_random_alpha_expectation_matches_monte_carlo(self):
        inst = trickle(dt=0.2)
        exact = expected_cost_random_alpha(inst, points=801)
        rng = random.Random(4)
        mc = sum(simulate(inst, alpha=rng.random())["cost"]
                 for _ in range(4000)) / 4000
        self.assertAlmostEqual(exact, mc, delta=0.15)

    def test_random_alpha_ladder_linear(self):
        # Chi phí thang tuyến tính theo alpha nên kỳ vọng = alpha trung bình.
        self.assertAlmostEqual(
            expected_cost_random_alpha(ladder(5)),
            simulate(ladder(5), alpha=0.5)["cost"], places=6)

    def test_validation(self):
        with self.assertRaises(ValueError):
            simulate([(0.0, -1.0, 1.0)])
        with self.assertRaises(ValueError):
            simulate([(0.0, 1.0, 0.0)])
        with self.assertRaises(ValueError):
            simulate([(0.0, 1.0, 1.0)], policy="khong_co")
        with self.assertRaises(ValueError):
            simulate([(0.0, 1.0, 1.0)], extend="khong_co")


if __name__ == "__main__":
    unittest.main()
