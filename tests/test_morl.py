"""Test huấn luyện pool orchestration (mô phỏng MORL/D-MORL arXiv:2612.24687)."""

import math
import random
import unittest

from algo_playground.morl import (
    BanditAllocator,
    dead_group_prob,
    expected_signal,
    group_advantages,
    lone_success_advantage,
    make_allocator,
    make_pool,
    oracle_dp,
    oracle_signal_expected,
    run_average,
    simulate,
    success_prob,
)


class TestPrimitives(unittest.TestCase):
    def test_group_advantages_normalized(self):
        adv = group_advantages([1, 1, 0, 1, 0, 0, 1, 0])
        self.assertAlmostEqual(sum(adv), 0.0, places=12)
        var = sum(a * a for a in adv) / len(adv)
        self.assertAlmostEqual(var, 1.0, places=12)

    def test_dead_group_advantages_zero(self):
        self.assertEqual(group_advantages([1] * 8), [0.0] * 8)
        self.assertEqual(group_advantages([0] * 8), [0.0] * 8)

    def test_lone_success_advantage_closed_form(self):
        for g in (2, 4, 8, 16, 32):
            rewards = [1] + [0] * (g - 1)
            adv = group_advantages(rewards)
            self.assertAlmostEqual(adv[0], math.sqrt(g - 1), places=12)
            self.assertAlmostEqual(lone_success_advantage(g), math.sqrt(g - 1), places=12)

    def test_dead_group_prob_closed_form_vs_simulation(self):
        rng = random.Random(7)
        for p, g in ((0.5, 8), (0.1, 8), (0.9, 4), (0.03, 16)):
            trials = 40000
            dead = 0
            for _ in range(trials):
                hits = sum(1 for _ in range(g) if rng.random() < p)
                if hits == 0 or hits == g:
                    dead += 1
            self.assertAlmostEqual(dead / trials, dead_group_prob(p, g), delta=0.01)

    def test_dead_group_prob_extremes_and_group_size(self):
        self.assertAlmostEqual(dead_group_prob(0.0, 8), 1.0)
        self.assertAlmostEqual(dead_group_prob(1.0, 8), 1.0)
        # Nhóm lớn hơn chết ít hơn ở cùng p trung gian.
        probs = [dead_group_prob(0.3, g) for g in (2, 4, 8, 16, 32)]
        self.assertEqual(probs, sorted(probs, reverse=True))

    def test_signal_zero_at_cap_and_tiny_when_too_hard(self):
        pool = make_pool("ladder")
        for orch in pool:
            self.assertEqual(expected_signal(orch, orch.cap), 0.0)
            self.assertEqual(expected_signal(orch, 1.0), 0.0)
        # Orchestration sâu nhất gần như không dạy được gì ở kỹ năng đầu.
        self.assertLess(expected_signal(pool[4], 0.05), 1e-4)
        self.assertGreater(expected_signal(pool[0], 0.05), 0.05)

    def test_signal_peak_near_half_success(self):
        # p(1-p) cực đại ở p=0.5; khi cap ở xa, đỉnh tín hiệu nằm gần
        # điểm p=0.5. Cap gần kéo đỉnh về p thấp hơn (khoảng trống dạy
        # được co lại khi kỹ năng tăng).
        from algo_playground.morl import Orchestration

        far = Orchestration("far-cap", 0.5, 14.0, 0.84, 5.0)
        grid = [i / 400 for i in range(400)]
        best_s = max(grid, key=lambda s: expected_signal(far, s))
        self.assertAlmostEqual(success_prob(far, best_s), 0.5, delta=0.05)
        near = make_pool("ladder")[2]
        best_s_near = max(grid, key=lambda s: expected_signal(near, s))
        self.assertLess(success_prob(near, best_s_near), 0.45)


class TestTrainingDynamics(unittest.TestCase):
    def test_single_orchestration_skill_capped(self):
        pool = make_pool("ladder")
        for arm in (0, 1):
            r = simulate(pool, make_allocator("single", arm=arm), rounds=200, seed=3)
            self.assertLessEqual(r.skill, pool[arm].cap + 1e-9)
            self.assertGreater(r.skill, pool[arm].cap - 0.02)

    def test_single_too_hard_learns_nothing(self):
        pool = make_pool("ladder")
        r = simulate(pool, make_allocator("single", arm=4), rounds=60, seed=3)
        self.assertLess(r.skill, 0.06)
        self.assertGreater(r.dead_frac, 0.99)

    def test_rollout_matched_across_allocators(self):
        pool = make_pool("ladder")
        for name in ("uniform", "greedy", "ucb", "ducb", "sig_ducb",
                     "softmax_sig", "oracle_signal"):
            r = simulate(pool, make_allocator(name), rounds=25, groups=16, seed=1)
            self.assertEqual(sum(sum(c) for c in r.alloc_hist), 25 * 16)
            self.assertAlmostEqual(sum(r.alloc_share), 1.0, places=9)

    def test_skill_monotone_and_bounded(self):
        pool = make_pool("ladder")
        r = simulate(pool, make_allocator("sig_ducb", c=0.15, gamma=0.88), seed=5)
        self.assertEqual(r.skill_path, sorted(r.skill_path))
        self.assertLessEqual(r.skill, 1.0)

    def test_greedy_reward_stuck_at_simple_cap(self):
        pool = make_pool("ladder")
        avg = run_average(pool, {"greedy": lambda: make_allocator("greedy")},
                          seeds=range(12))
        self.assertLess(avg["greedy"]["skill"], pool[0].cap + 0.01)
        self.assertGreater(avg["greedy"]["alloc_share"][0], 0.95)

    def test_ducb_revives_abandoned_orchestrations(self):
        pool = make_pool("ladder")
        avg = run_average(
            pool,
            {
                "ucb": lambda: make_allocator("ucb", c=0.5),
                "ducb": lambda: make_allocator("ducb", c=0.5, gamma=0.90),
            },
            seeds=range(16),
        )
        self.assertGreater(avg["ducb"]["skill"], avg["ucb"]["skill"] + 0.15)

    def test_signal_objective_beats_reward_objective(self):
        pool = make_pool("ladder")
        avg = run_average(
            pool,
            {
                "ducb": lambda: make_allocator("ducb", c=0.5, gamma=0.90),
                "sig_ducb": lambda: make_allocator("sig_ducb", c=0.15, gamma=0.88),
                "uniform": lambda: make_allocator("uniform"),
            },
            seeds=range(16),
        )
        self.assertGreater(avg["sig_ducb"]["skill"], avg["ducb"]["skill"] + 0.08)
        self.assertGreater(avg["sig_ducb"]["skill"], avg["uniform"]["skill"] + 0.04)
        self.assertLess(avg["sig_ducb"]["dead_frac"], avg["uniform"]["dead_frac"] / 4)

    def test_discounted_counts_decay_geometrically(self):
        alloc = BanditAllocator("reward", "ducb", c=0.5, gamma=0.9)
        alloc.reset(3)
        alloc.update([(0, 0.5, 10)])
        for _ in range(10):
            alloc.update([])
        self.assertAlmostEqual(alloc.counts[0], 10 * 0.9**10, places=9)
        # Ước lượng trung bình không đổi khi phai — chỉ bonus lớn lại.
        self.assertAlmostEqual(alloc.reward_sum[0] / alloc.counts[0], 0.5, places=9)

    def test_gap_pool_cannot_bridge(self):
        # Không cầu nối: cả oracle cũng kẹt quanh cap của orchestration
        # đơn giản vì orchestration sâu chết tín hiệu ở kỹ năng đó.
        gap = make_pool("gap")
        skill, _ = oracle_signal_expected(gap, rounds=60)
        self.assertLess(skill, gap[0].cap + 0.03)
        ladder_skill, _ = oracle_signal_expected(make_pool("ladder"), rounds=60)
        self.assertGreater(ladder_skill, 0.95)

    def test_oracle_dp_bounds_myopic_and_allocators(self):
        pool = make_pool("ladder")
        dp_skill, dp_path = oracle_dp(pool, rounds=60)
        myopic_skill, _ = oracle_signal_expected(pool, rounds=60)
        self.assertGreaterEqual(dp_skill, myopic_skill - 1e-9)
        # Lịch tối ưu leo bậc thang đơn điệu trên pool này.
        self.assertEqual(dp_path, sorted(dp_path))
        avg = run_average(
            pool,
            {"sig_ducb": lambda: make_allocator("sig_ducb", c=0.15, gamma=0.88)},
            seeds=range(12),
        )
        self.assertLess(avg["sig_ducb"]["skill"], dp_skill)

    def test_collapse_drift_hurts_and_ducb_adapts(self):
        pool = make_pool("ladder")

        def drift(t, k):
            return 0.05 if (k == 2 and 20 <= t < 40) else 1.0

        clean = run_average(
            pool, {"ducb": lambda: make_allocator("ducb", c=0.5, gamma=0.90)},
            seeds=range(12))
        hit = run_average(
            pool, {"ducb": lambda: make_allocator("ducb", c=0.5, gamma=0.90)},
            seeds=range(12), drift=drift)
        self.assertLess(hit["ducb"]["skill"], clean["ducb"]["skill"])

    def test_larger_groups_fewer_dead_at_matched_rollouts(self):
        pool = make_pool("ladder")
        small = run_average(
            pool, {"u": lambda: make_allocator("uniform")},
            seeds=range(8), groups=64, group_size=2)
        large = run_average(
            pool, {"u": lambda: make_allocator("uniform")},
            seeds=range(8), groups=8, group_size=16)
        self.assertGreater(small["u"]["dead_frac"], large["u"]["dead_frac"] + 0.1)

    def test_prompt_heterogeneity_keeps_signal_alive(self):
        # Prompt dễ bất thường cho orchestration sâu chút tín hiệu sớm:
        # nhóm chết ít hơn hẳn so với prompt đồng nhất ở cùng ngân sách.
        pool = make_pool("ladder")
        homo = run_average(
            pool, {"u": lambda: make_allocator("uniform")},
            seeds=range(8), prompt_sigma=0.0)
        hetero = run_average(
            pool, {"u": lambda: make_allocator("uniform")},
            seeds=range(8), prompt_sigma=0.15)
        self.assertLess(hetero["u"]["dead_frac"], homo["u"]["dead_frac"])


if __name__ == "__main__":
    unittest.main()
