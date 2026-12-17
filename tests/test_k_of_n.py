import itertools
import random
import statistics
import unittest

from algo_playground.k_of_n import (
    EpsilonGreedy,
    OptimisticPlugin,
    PluginGreedy,
    Thompson,
    best_static,
    cumulative,
    heuristic_perm,
    loglog_slope,
    optimal_policy,
    optimal_value,
    policy_value,
    random_instance,
    run_learner,
    simulate_episode,
    static_value,
)


class TestOptimalDP(unittest.TestCase):
    def test_deterministic_stopping(self):
        # k=2: đạt, đạt -> dừng sau 2 test, không chạy test thứ ba
        cost, seen = simulate_episode(
            [1.0, 1.0, 1.0], [1.0, 2.0, 4.0], 2,
            lambda m, pa: next(i for i in range(3) if not m >> i & 1),
            random.Random(0))
        self.assertEqual([i for i, _ in seen], [0, 1])
        self.assertEqual(cost, 3.0)
        # k=2, n=3: trượt, trượt -> thất bại chắc chắn, dừng
        cost, seen = simulate_episode(
            [0.0, 0.0, 0.0], [1.0, 2.0, 4.0], 2,
            lambda m, pa: next(i for i in range(3) if not m >> i & 1),
            random.Random(0))
        self.assertEqual(len(seen), 2)
        self.assertEqual(cost, 3.0)

    def test_dp_matches_monte_carlo(self):
        rng = random.Random(7)
        p, c = random_instance(6, rng)
        pol = optimal_policy(p, c, 3)
        costs = [simulate_episode(p, c, 3, pol, rng)[0]
                 for _ in range(20000)]
        self.assertAlmostEqual(statistics.mean(costs),
                               optimal_value(p, c, 3), delta=0.05)

    def test_policy_value_of_optimal_equals_dp(self):
        for s in range(20):
            rng = random.Random(s)
            p, c = random_instance(6, rng)
            k = rng.randint(1, 6)
            self.assertAlmostEqual(
                policy_value(p, c, k, optimal_policy(p, c, k)),
                optimal_value(p, c, k), places=10)

    def test_static_value_matches_outcome_enumeration(self):
        p = [0.2, 0.7, 0.5, 0.9]
        c = [1.0, 3.0, 0.5, 2.0]
        k, perm = 3, [2, 0, 3, 1]
        brute = 0.0
        for outcomes in itertools.product([0, 1], repeat=4):
            prob = 1.0
            for i, o in enumerate(outcomes):
                prob *= p[i] if o else 1 - p[i]
            passes = fails = 0
            for i in perm:
                brute += prob * c[i]
                if outcomes[i]:
                    passes += 1
                else:
                    fails += 1
                if passes >= k or fails > 4 - k:
                    break
        self.assertAlmostEqual(static_value(p, c, k, perm), brute, places=10)

    def test_static_perm_as_policy_matches_static_value(self):
        rng = random.Random(3)
        p, c = random_instance(6, rng)
        perm = [3, 1, 4, 0, 5, 2]
        pol = lambda m, pa: next(i for i in perm if not m >> i & 1)  # noqa
        self.assertAlmostEqual(policy_value(p, c, 3, pol),
                               static_value(p, c, 3, perm), places=10)

    def test_k1_ratio_order_optimal(self):
        # k=1: sắp theo c/p tăng dần là tối ưu, thích ứng không thêm gì
        for s in range(30):
            rng = random.Random(100 + s)
            p, c = random_instance(7, rng)
            perm = heuristic_perm(p, c, 1, "ratio_k1")
            self.assertAlmostEqual(static_value(p, c, 1, perm),
                                   optimal_value(p, c, 1), places=9)

    def test_kn_ratio_order_optimal(self):
        # k=n: sắp theo c/(1-p) tăng dần (fail-fast) là tối ưu
        for s in range(30):
            rng = random.Random(200 + s)
            p, c = random_instance(7, rng)
            perm = heuristic_perm(p, c, 7, "ratio_kn")
            self.assertAlmostEqual(static_value(p, c, 7, perm),
                                   optimal_value(p, c, 7), places=9)

    def test_adaptivity_gap_middle_k(self):
        # Instance tìm bằng quét ngẫu nhiên: tĩnh tốt nhất thua thích ứng >15%
        p = [0.831, 0.185, 0.476, 0.912, 0.12, 0.518, 0.594]
        c = [2.784, 2.892, 1.203, 2.213, 2.044, 0.763, 2.486]
        v = optimal_value(p, c, 4)
        _, sv = best_static(p, c, 4)
        self.assertGreater(sv / v, 1.15)
        # hai đầu k thì khoảng cách biến mất
        for k in (1, 7):
            _, sv = best_static(p, c, k)
            self.assertAlmostEqual(sv, optimal_value(p, c, k), places=9)

    def test_adaptivity_gap_grows_toward_middle(self):
        gaps = {}
        for k in (1, 2, 4, 7):
            vals = []
            for s in range(15):
                rng = random.Random(s)
                p, c = random_instance(7, rng)
                _, sv = best_static(p, c, k)
                vals.append(sv / optimal_value(p, c, k) - 1)
            gaps[k] = statistics.mean(vals)
        self.assertAlmostEqual(gaps[1], 0.0, places=9)
        self.assertAlmostEqual(gaps[7], 0.0, places=9)
        self.assertGreater(gaps[4], gaps[2])
        self.assertGreater(gaps[4], 0.03)

    def test_cost_scaling_linear(self):
        rng = random.Random(5)
        p, c = random_instance(6, rng)
        v = optimal_value(p, c, 3)
        self.assertAlmostEqual(optimal_value(p, [7 * x for x in c], 3),
                               7 * v, places=9)

    def test_value_hump_in_k(self):
        p = [0.81, 0.73, 0.43, 0.28, 0.51, 0.41]
        c = [2.39, 1.05, 1.53, 1.83, 2.74, 1.61]
        vals = [optimal_value(p, c, k) for k in range(1, 7)]
        self.assertEqual(max(range(6), key=lambda i: vals[i]), 3)
        self.assertLess(vals[0], vals[3])
        self.assertLess(vals[5], vals[3])


class TestNonMonotonicity(unittest.TestCase):
    def test_p_increase_raises_cost_when_kn(self):
        # k=n: test dễ đạt hơn -> fail-fast kém đi -> chi phí tối ưu tăng
        ups = 0
        for s in range(100):
            rng = random.Random(s)
            p, c = random_instance(5, rng)
            v0 = optimal_value(p, c, 5)
            p2 = p[:]
            p2[0] = min(1.0, p2[0] + 0.2)
            if optimal_value(p2, c, 5) > v0 + 1e-9:
                ups += 1
        self.assertGreater(ups, 50)

    def test_p_increase_never_raises_cost_when_k1(self):
        for s in range(100):
            rng = random.Random(s)
            p, c = random_instance(5, rng)
            v0 = optimal_value(p, c, 1)
            p2 = p[:]
            p2[0] = min(1.0, p2[0] + 0.2)
            self.assertLessEqual(optimal_value(p2, c, 1), v0 + 1e-9)

    def test_p_increase_evicts_first_test(self):
        # Tăng p_2 đẩy test 2 ra khỏi vị trí đầu (mất giá trị fail-fast, k=n)
        p = [0.8637333772027137, 0.3184759659214968, 0.08280315936449298,
             0.15764648047301416, 0.0727234310478602]
        c = [2.3631497186298467, 2.637027636226897, 0.9304327686969407,
             2.79291387061222, 1.1129967845367057]
        first0 = optimal_policy(p, c, 5)[(0, 0)]
        p2 = p[:]
        p2[2] = min(0.99, p2[2] + 0.3)
        first1 = optimal_policy(p2, c, 5)[(0, 0)]
        self.assertEqual(first0, 2)
        self.assertNotEqual(first1, 2)


class TestHeuristics(unittest.TestCase):
    def test_cheap_beats_high_p(self):
        ratios = {"cheap": [], "high_p": [], "p_over_c": []}
        for s in range(100):
            rng = random.Random(s)
            p, c = random_instance(9, rng)
            k = rng.randint(1, 9)
            v = optimal_value(p, c, k)
            for name in ratios:
                perm = heuristic_perm(p, c, k, name)
                ratios[name].append(static_value(p, c, k, perm) / v)
        self.assertLess(statistics.mean(ratios["cheap"]),
                        statistics.mean(ratios["high_p"]))
        self.assertLess(statistics.mean(ratios["cheap"]),
                        statistics.mean(ratios["p_over_c"]))
        self.assertLess(statistics.mean(ratios["cheap"]), 1.3)


class TestLearners(unittest.TestCase):
    FREEZE_P = [0.8, 1.0]
    FREEZE_C = [0.8, 1.05]

    def test_regret_nonnegative_and_counts_only_tested(self):
        rng = random.Random(11)
        p, c = random_instance(6, rng)
        L = PluginGreedy(c, 3, rng=random.Random(0))
        total_seen = 0
        for _ in range(50):
            regret, seen = L.run_round(p)
            self.assertGreaterEqual(regret, -1e-9)
            total_seen += len(seen)
        self.assertEqual(sum(L.counts()), total_seen)

    def test_plugin_freezes_with_positive_probability(self):
        # A rẻ, p=0,8; B đắt hơn chút nhưng luôn đạt. A trượt vòng đầu
        # (20%) -> p_hat tụt, B đi trước mãi mãi, A không bao giờ được
        # test lại: regret tuyến tính. Oracle 1,01 so B-trước 1,05.
        self.assertAlmostEqual(
            optimal_value(self.FREEZE_P, self.FREEZE_C, 1), 1.01, places=9)
        frozen, late = 0, []
        for s in range(200):
            L = PluginGreedy(self.FREEZE_C, 1, rng=random.Random(s))
            r = run_learner(L, self.FREEZE_P, 400)
            if L.counts()[0] <= 1:
                frozen += 1
                late.append(statistics.mean(r[-50:]))
        self.assertGreater(frozen / 200, 0.08)
        self.assertLess(frozen / 200, 0.32)
        for x in late:
            self.assertAlmostEqual(x, 0.04, places=6)

    def test_thompson_and_optimistic_escape_freeze(self):
        for cls, kw in [(Thompson, {}),
                        (OptimisticPlugin, {"mode": "high"}),
                        (OptimisticPlugin, {"mode": "both"})]:
            frozen = 0
            for s in range(100):
                L = cls(self.FREEZE_C, 1, rng=random.Random(s), **kw)
                run_learner(L, self.FREEZE_P, 400)
                if L.counts()[0] <= 1:
                    frozen += 1
            self.assertEqual(frozen, 0, cls.__name__)

    def test_optimistic_low_freezes_like_plugin(self):
        frozen = 0
        for s in range(100):
            L = OptimisticPlugin(self.FREEZE_C, 1, mode="low",
                                 rng=random.Random(s))
            run_learner(L, self.FREEZE_P, 400)
            if L.counts()[0] <= 1:
                frozen += 1
        self.assertGreater(frozen / 100, 0.08)

    def test_optimistic_both_picks_regime_end(self):
        # k=1: both trùng high; k=n: both trùng low (so chính sách đầu)
        rng = random.Random(500)
        p, c = random_instance(6, rng)
        for k, mode in [(1, "high"), (6, "low")]:
            both = OptimisticPlugin(c, k, mode="both", rng=random.Random(0))
            end = OptimisticPlugin(c, k, mode=mode, rng=random.Random(0))
            self.assertEqual(both.policy(), end.policy())

    def test_epsilon_zero_equals_plugin(self):
        rng = random.Random(9)
        p, c = random_instance(6, rng)
        a = EpsilonGreedy(c, 3, eps0=0.0, rng=random.Random(0))
        b = PluginGreedy(c, 3, rng=random.Random(0))
        self.assertEqual(a.policy(), b.policy())

    def test_plugin_beats_exploration_on_random_instances(self):
        # Phản hồi semi-bandit giàu: khám phá chủ động là thuế thuần
        # trên instance ngẫu nhiên (nhưng xem test đóng băng ở trên).
        totals = {"plugin": [], "thompson": []}
        for s in range(16):
            rng = random.Random(500 + s)
            p, c = random_instance(6, rng)
            for name, cls in [("plugin", PluginGreedy),
                              ("thompson", Thompson)]:
                L = cls(c, 3, rng=random.Random(s))
                totals[name].append(sum(run_learner(L, p, 300)))
        self.assertLess(statistics.mean(totals["plugin"]),
                        statistics.mean(totals["thompson"]))

    def test_known_p_learner_has_zero_regret(self):
        rng = random.Random(21)
        p, c = random_instance(6, rng)
        L = PluginGreedy(c, 3, rng=random.Random(0))
        L.a = [1 + 10000 * x for x in p]
        L.b = [1 + 10000 * (1 - x) for x in p]
        r = run_learner(L, p, 20)
        self.assertLess(max(r), 0.01)


class TestUtilities(unittest.TestCase):
    def test_cumulative_and_slope(self):
        self.assertEqual(cumulative([1, 2, 3]), [1, 3, 6])
        xs = [10, 100, 1000]
        self.assertAlmostEqual(loglog_slope(xs, [x ** 0.5 for x in xs]),
                               0.5, places=9)

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            optimal_value([0.5], [1.0, 2.0], 1)
        with self.assertRaises(ValueError):
            optimal_value([0.5, 0.5], [1.0, 1.0], 3)
        with self.assertRaises(ValueError):
            optimal_value([1.5, 0.5], [1.0, 1.0], 1)
        with self.assertRaises(ValueError):
            static_value([0.5, 0.5], [1.0, 1.0], 1, [0, 0])
        with self.assertRaises(ValueError):
            heuristic_perm([0.5], [1.0], 1, "nope")
        with self.assertRaises(ValueError):
            OptimisticPlugin([1.0], 1, mode="sideways")


if __name__ == "__main__":
    unittest.main()
