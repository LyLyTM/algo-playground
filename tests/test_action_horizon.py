"""Test độ dài chunk hành động thích ứng (v0.29.0)."""

import random
import unittest

from algo_playground.action_horizon import (
    Aggregate,
    Disturbance,
    EpisodeConfig,
    Policy,
    generate_disturbances,
    pareto_frontier,
    run_episode,
    should_replan,
    simulate,
)

CALM = EpisodeConfig(noise_sigma=0.0)
GUSTY = EpisodeConfig(
    noise_sigma=0.01, gust_prob=0.04, gust_magnitude=0.06, slip_prob=0.02
)
STORM = EpisodeConfig(
    noise_sigma=0.02, gust_prob=0.08, gust_magnitude=0.09, slip_prob=0.05
)


def zero_disturbances(config=CALM):
    return [Disturbance(0.0, 0.0) for _ in range(config.max_steps)]


class TestDeterministic(unittest.TestCase):
    def test_no_disturbance_all_policies_succeed(self):
        # distance 3.0, step 0.1, bán kính thành công 0.08 -> 30 bước.
        for policy in (
            Policy("fixed", chunk=1),
            Policy("fixed", chunk=16),
            Policy("adaptive", threshold=0.1),
            Policy("oracle", threshold=0.1),
        ):
            r = run_episode(CALM, policy, zero_disturbances())
            self.assertTrue(r.success)
            self.assertEqual(r.steps, 30)
            self.assertEqual(r.mean_divergence, 0.0)

    def test_fixed_chunk_call_count_exact(self):
        r = run_episode(CALM, Policy("fixed", chunk=16), zero_disturbances())
        self.assertEqual(r.policy_calls, 2)  # bước 0 và bước 16
        r = run_episode(CALM, Policy("fixed", chunk=1), zero_disturbances())
        self.assertEqual(r.policy_calls, 30)

    def test_adaptive_never_replans_without_divergence(self):
        # Không lệch thì tín hiệu = 0, chỉ trần max_chunk mới ép replan.
        r = run_episode(
            CALM, Policy("adaptive", threshold=0.0, max_chunk=16),
            zero_disturbances(),
        )
        self.assertEqual(r.policy_calls, 2)
        r = run_episode(
            CALM, Policy("adaptive", threshold=0.0, max_chunk=100),
            zero_disturbances(),
        )
        self.assertEqual(r.policy_calls, 1)


class TestReplanRule(unittest.TestCase):
    def test_should_replan_fixed(self):
        p = Policy("fixed", chunk=4)
        self.assertFalse(should_replan(p, 0, 999.0))
        self.assertFalse(should_replan(p, 3, 999.0))
        self.assertTrue(should_replan(p, 4, 0.0))

    def test_should_replan_adaptive_threshold_and_cap(self):
        p = Policy("adaptive", threshold=0.1, max_chunk=16)
        self.assertFalse(should_replan(p, 5, 0.1))   # bằng ngưỡng: chưa dừng
        self.assertTrue(should_replan(p, 5, 0.1001))
        self.assertTrue(should_replan(p, 16, 0.0))   # trần chunk


class TestDisturbances(unittest.TestCase):
    def test_common_random_numbers_reproducible(self):
        a = generate_disturbances(GUSTY, random.Random(7))
        b = generate_disturbances(GUSTY, random.Random(7))
        self.assertEqual(a, b)
        self.assertEqual(len(a), GUSTY.max_steps)

    def test_gust_persists_for_duration(self):
        cfg = EpisodeConfig(
            noise_sigma=0.0, gust_prob=1.0, gust_magnitude=0.05,
            gust_duration=6, max_steps=12,
        )
        d = generate_disturbances(cfg, random.Random(3))
        # noise_sigma=0 nên dx/dy chính là vector gió, không đổi trong cơn.
        for i in range(5):
            self.assertEqual((d[i].dx, d[i].dy), (d[i + 1].dx, d[i + 1].dy))
        for i in range(6, 11):
            self.assertEqual((d[i].dx, d[i].dy), (d[i + 1].dx, d[i + 1].dy))

    def test_slip_factor_applied(self):
        cfg = EpisodeConfig(noise_sigma=0.0, slip_prob=1.0, slip_factor=0.3)
        d = generate_disturbances(cfg, random.Random(0))
        self.assertTrue(all(x.slip == 0.3 for x in d))


class TestAdaptiveBehaviour(unittest.TestCase):
    def test_constant_lateral_drift_fixed16_fails_adaptive_succeeds(self):
        # Gió ngang không đổi 0,04/bước: chunk 16 trôi 0,64 khỏi đường thẳng
        # và không bao giờ sửa kịp; replan theo tín hiệu thì sửa liên tục.
        drift = [Disturbance(0.0, 0.04) for _ in range(CALM.max_steps)]
        fixed = run_episode(CALM, Policy("fixed", chunk=16), drift)
        adaptive = run_episode(
            CALM, Policy("adaptive", threshold=0.1, max_chunk=16), drift
        )
        reactive = run_episode(CALM, Policy("fixed", chunk=1), drift)
        self.assertFalse(fixed.success)
        self.assertTrue(adaptive.success)
        self.assertTrue(reactive.success)
        self.assertLess(adaptive.policy_calls, reactive.policy_calls)
        self.assertGreater(fixed.max_divergence, adaptive.max_divergence)

    def test_zero_threshold_equals_reactive_under_drift(self):
        drift = [Disturbance(0.0, 0.05) for _ in range(CALM.max_steps)]
        adaptive = run_episode(
            CALM, Policy("adaptive", threshold=0.0, max_chunk=16), drift
        )
        reactive = run_episode(CALM, Policy("fixed", chunk=1), drift)
        self.assertEqual(adaptive.steps, reactive.steps)
        self.assertEqual(adaptive.policy_calls, reactive.policy_calls)

    def test_huge_threshold_equals_fixed_max_chunk(self):
        a = simulate(STORM, Policy("adaptive", threshold=1e9, max_chunk=16),
                     episodes=100, seed=5)
        b = simulate(STORM, Policy("fixed", chunk=16), episodes=100, seed=5)
        self.assertEqual(a, b)

    def test_oracle_equals_clean_adaptive(self):
        oracle = simulate(STORM, Policy("oracle", threshold=0.1),
                          episodes=100, seed=5)
        clean = simulate(
            STORM,
            Policy("adaptive", threshold=0.1, signal_noise=0.0,
                   signal_scale=1.0),
            episodes=100, seed=5,
        )
        self.assertEqual(oracle, clean)

    def test_blind_signal_never_replans_early(self):
        # signal_scale=0: tín hiệu luôn 0 (không nhiễu) -> như fixed max_chunk.
        blind = simulate(
            STORM,
            Policy("adaptive", threshold=0.1, signal_scale=0.0),
            episodes=100, seed=5,
        )
        fixed = simulate(STORM, Policy("fixed", chunk=16), episodes=100, seed=5)
        self.assertEqual(blind, fixed)


class TestAggregate(unittest.TestCase):
    def test_simulate_deterministic_same_seed(self):
        p = Policy("adaptive", threshold=0.1, signal_noise=0.02)
        self.assertEqual(simulate(GUSTY, p, 50, seed=2),
                         simulate(GUSTY, p, 50, seed=2))

    def test_adaptive_dominates_fixed16_in_storm(self):
        adaptive = simulate(
            STORM, Policy("adaptive", threshold=0.15, signal_noise=0.02),
            episodes=400, seed=1,
        )
        fixed16 = simulate(STORM, Policy("fixed", chunk=16),
                           episodes=400, seed=1)
        fixed4 = simulate(STORM, Policy("fixed", chunk=4),
                          episodes=400, seed=1)
        # Thích ứng: thành công như chunk ngắn, gọi ít hơn chunk 4.
        self.assertGreater(adaptive.success_rate, fixed16.success_rate + 0.1)
        self.assertGreaterEqual(adaptive.success_rate, fixed4.success_rate)
        self.assertLess(adaptive.mean_policy_calls, fixed4.mean_policy_calls)

    def test_signal_noise_costs_calls_not_success(self):
        # Nhiễu đo đối xứng chủ yếu gây báo động giả: tốn lần gọi,
        # thành công không sụp (hướng fail-safe).
        clean = simulate(STORM, Policy("adaptive", threshold=0.1),
                         episodes=400, seed=1)
        noisy = simulate(
            STORM, Policy("adaptive", threshold=0.1, signal_noise=0.1),
            episodes=400, seed=1,
        )
        self.assertGreater(noisy.mean_policy_calls, clean.mean_policy_calls)
        self.assertGreaterEqual(noisy.success_rate, clean.success_rate - 0.02)

    def test_underreporting_signal_costs_success(self):
        # Tín hiệu báo thiếu (scale nhỏ) mới là hướng nguy hiểm.
        honest = simulate(STORM, Policy("adaptive", threshold=0.1),
                          episodes=400, seed=1)
        blind = simulate(
            STORM, Policy("adaptive", threshold=0.1, signal_scale=0.15),
            episodes=400, seed=1,
        )
        self.assertLess(blind.success_rate, honest.success_rate - 0.05)
        self.assertLess(blind.mean_policy_calls, honest.mean_policy_calls)

    def test_pareto_frontier(self):
        def agg(calls, succ):
            return Aggregate(100, succ, 30.0, calls, 0.05, 0.05)
        points = [
            ("cheap_bad", agg(2.0, 0.80)),
            ("mid", agg(5.0, 0.95)),
            ("dominated", agg(6.0, 0.94)),
            ("pricey_best", agg(10.0, 0.99)),
        ]
        self.assertEqual(
            pareto_frontier(points), ["cheap_bad", "mid", "pricey_best"]
        )

    def test_validation(self):
        with self.assertRaises(ValueError):
            EpisodeConfig(distance=0)
        with self.assertRaises(ValueError):
            EpisodeConfig(gust_prob=1.5)
        with self.assertRaises(ValueError):
            Policy(kind="whatever")
        with self.assertRaises(ValueError):
            Policy(chunk=0)
        with self.assertRaises(ValueError):
            run_episode(CALM, Policy(), [Disturbance(0.0, 0.0)])
        with self.assertRaises(ValueError):
            simulate(CALM, Policy(), episodes=0)


if __name__ == "__main__":
    unittest.main()
