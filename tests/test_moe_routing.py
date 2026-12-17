import math
import unittest

from algo_playground.moe_routing import (
    make_batch,
    route_bias_balanced,
    route_expert_choice,
    route_oracle,
    route_token_choice,
)


class TestMoERouting(unittest.TestCase):
    def test_batch_deterministic_and_shapes(self):
        a = make_batch(n=64, experts=8, topics=8, seed=3)
        b = make_batch(n=64, experts=8, topics=8, seed=3)
        self.assertEqual(a, b)
        self.assertEqual((a.n, a.experts), (64, 8))
        self.assertTrue(all(0.05 <= q <= 1.0 for row in a.qualities for q in row))
        with self.assertRaises(ValueError):
            make_batch(n=0)

    def test_oracle_is_ceiling(self):
        for kw in ({}, {"zipf": 1.0}, {"popularity": 0.6}, {"noise": 0.5}):
            batch = make_batch(n=512, seed=1, **kw)
            oracle = route_oracle(batch)
            self.assertAlmostEqual(oracle.quality, oracle.mean_best_quality)
            for r in (
                route_token_choice(batch),
                route_token_choice(batch, capacity_factor=math.inf),
                route_expert_choice(batch),
            ):
                self.assertLessEqual(r.quality, oracle.quality + 1e-12)

    def test_noiseless_router_reaches_oracle(self):
        batch = make_batch(n=512, seed=1, noise=0.0, zipf=1.0)
        r = route_token_choice(batch, capacity_factor=math.inf)
        self.assertAlmostEqual(r.quality, 1.0)
        self.assertEqual(r.dropped, 0.0)

    def test_token_choice_capacity_never_exceeded(self):
        batch = make_batch(n=1024, seed=1, zipf=1.0, popularity=0.6)
        for cf in (0.5, 1.0, 1.25, 2.0):
            r = route_token_choice(batch, k=2, capacity_factor=cf)
            cap = math.ceil(cf * batch.n * 2 / batch.experts)
            self.assertLessEqual(max(r.loads), cap)
            self.assertLessEqual(r.assignments, batch.n * 2)

    def test_capacity_monotone_quality_and_drops(self):
        batch = make_batch(n=1024, seed=1, zipf=1.0, popularity=0.6)
        prev_q, prev_drop = -1.0, 2.0
        for cf in (0.5, 1.0, 1.25, 1.5, 2.0, 4.0, math.inf):
            r = route_token_choice(batch, capacity_factor=cf)
            self.assertGreaterEqual(r.quality, prev_q - 1e-12)
            self.assertLessEqual(r.dropped, prev_drop + 1e-12)
            prev_q, prev_drop = r.quality, r.dropped
        self.assertEqual(prev_drop, 0.0)

    def test_skew_drops_tokens_at_tight_capacity(self):
        uniform = route_token_choice(make_batch(n=2048, seed=1), capacity_factor=1.0)
        skewed = route_token_choice(
            make_batch(n=2048, seed=1, zipf=1.0), capacity_factor=1.0
        )
        self.assertLess(uniform.dropped, 0.01)
        self.assertGreater(skewed.dropped, 0.05)
        self.assertLess(skewed.quality, uniform.quality)

    def test_expert_choice_exactly_balanced_same_budget(self):
        batch = make_batch(n=1024, experts=16, seed=1, zipf=1.0, popularity=0.6)
        r = route_expert_choice(batch, k=2)
        self.assertEqual(len(set(r.loads)), 1)  # mọi expert đúng n*k/E
        self.assertEqual(r.assignments, batch.n * 2)
        self.assertAlmostEqual(r.imbalance, 1.0)
        self.assertEqual(r.unused_experts, 0)

    def test_expert_choice_starves_and_duplicates(self):
        batch = make_batch(n=2048, seed=1, zipf=1.0)
        r = route_expert_choice(batch, k=2)
        self.assertGreater(r.dropped, 0.05)  # token không expert nào chọn
        self.assertGreater(max(r.per_token), 2)  # token được nhiều expert
        # cùng ngân sách: tổng lượt gán bằng token-choice không sức chứa
        tc = route_token_choice(batch, capacity_factor=math.inf)
        self.assertEqual(r.assignments, tc.assignments)
        self.assertEqual(tc.dropped, 0.0)

    def test_expert_choice_wins_at_k1_tight_capacity(self):
        # k=1 + sức chứa chặt: token-choice rớt nửa số token khi lệch,
        # expert-choice bỏ đói ít hơn hẳn.
        batch = make_batch(n=2048, seed=1, zipf=1.0, popularity=0.6)
        tc = route_token_choice(batch, k=1, capacity_factor=1.25)
        ec = route_expert_choice(batch, k=1)
        self.assertGreater(tc.dropped, 0.3)
        self.assertLess(ec.dropped, tc.dropped)
        self.assertGreater(ec.quality, tc.quality)

    def test_shared_expert_is_quality_floor(self):
        batch = make_batch(n=1024, seed=1, zipf=1.0, popularity=0.6)
        plain = route_token_choice(batch, capacity_factor=1.0)
        shared = route_token_choice(batch, capacity_factor=1.0, shared_quality=0.45)
        self.assertEqual(plain.loads, shared.loads)  # định tuyến không đổi
        self.assertGreaterEqual(shared.quality, 0.45)
        self.assertGreater(shared.quality, plain.quality)
        # sàn shared không cứu được mất cân bằng, chỉ cứu quality token rớt
        self.assertAlmostEqual(plain.imbalance, shared.imbalance)

    def test_bias_balancing_reduces_imbalance_without_drops(self):
        batches = [make_batch(n=1024, seed=100 + i, zipf=1.0, popularity=0.6)
                   for i in range(20)]
        run = route_bias_balanced(batches, lr=0.05)
        self.assertTrue(all(r.dropped == 0.0 for r in run.results))
        first = sum(r.imbalance for r in run.results[:3]) / 3
        last = sum(r.imbalance for r in run.results[-5:]) / 5
        self.assertLess(last, first)
        self.assertLess(last, 1.3)
        # cân bằng bằng giá: quality thấp hơn token-choice tự do
        free = route_token_choice(batches[-1], capacity_factor=math.inf)
        self.assertLess(run.results[-1].quality, free.quality + 0.02)

    def test_bias_lr_zero_freezes(self):
        batches = [make_batch(n=512, seed=100 + i, zipf=1.0) for i in range(3)]
        run = route_bias_balanced(batches, lr=0.0)
        self.assertTrue(all(b == 0.0 for b in run.final_bias))
        for batch, r in zip(batches, run.results):
            free = route_token_choice(batch, capacity_factor=math.inf)
            self.assertEqual(r.loads, free.loads)

    def test_bias_too_fast_oscillates(self):
        batches = [make_batch(n=1024, seed=100 + i, zipf=1.0) for i in range(20)]
        calm = route_bias_balanced(batches, lr=0.05)
        wild = route_bias_balanced(batches, lr=0.5)
        self.assertGreater(wild.mean_imbalance, calm.mean_imbalance)
        self.assertLess(wild.mean_quality, calm.mean_quality)

    def test_stale_bias_after_topic_shift(self):
        pre = [make_batch(n=1024, seed=200 + i, zipf=1.0) for i in range(20)]
        learned = route_bias_balanced(pre, lr=0.05).final_bias
        post = [make_batch(n=1024, seed=300 + i, zipf=1.0, topic_shift=8)
                for i in range(10)]
        frozen = route_bias_balanced(post, lr=0.0, initial_bias=learned)
        adapting = route_bias_balanced(post, lr=0.05, initial_bias=learned)
        self.assertGreater(frozen.mean_imbalance, 2.0)  # bias cũ thành thiên vị
        self.assertLess(adapting.results[-1].imbalance,
                        frozen.results[-1].imbalance)

    def test_router_noise_widens_oracle_gap(self):
        gaps = []
        for noise in (0.0, 0.3, 0.6):
            batch = make_batch(n=1024, seed=1, noise=noise)
            r = route_token_choice(batch, capacity_factor=math.inf)
            gaps.append(route_oracle(batch).quality - r.quality)
        self.assertAlmostEqual(gaps[0], 0.0)
        self.assertLess(gaps[1], gaps[2])

    def test_invalid_arguments(self):
        batch = make_batch(n=64, experts=8, topics=8, seed=0)
        with self.assertRaises(ValueError):
            route_token_choice(batch, k=9)
        with self.assertRaises(ValueError):
            route_token_choice(batch, capacity_factor=0)
        with self.assertRaises(ValueError):
            route_expert_choice(batch, k=0)
        with self.assertRaises(ValueError):
            route_bias_balanced([])


if __name__ == "__main__":
    unittest.main()
