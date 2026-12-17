"""Test cache expert MoE + prefetch: trần Belady, ghim tĩnh, loop, ô nhiễm."""

import unittest
from collections import Counter

from algo_playground.expert_cache import (
    batch_trace,
    make_locality_trace,
    make_loop_trace,
    make_popularity_trace,
    required_lookahead,
    simulate_cache,
    simulate_prefetch,
)


class TestTraces(unittest.TestCase):
    def test_trace_shape(self):
        for trace in (
            make_popularity_trace(steps=500, experts=32, k=3, seed=2),
            make_locality_trace(steps=500, experts=32, k=3, seed=2),
        ):
            self.assertEqual(len(trace), 500)
            for step in trace:
                self.assertEqual(len(step), 3)
                self.assertEqual(len(set(step)), 3)
                self.assertTrue(all(0 <= e < 32 for e in step))

    def test_loop_trace_exact(self):
        trace = make_loop_trace(steps=5, working_set=6, k=2)
        self.assertEqual(trace, ((0, 1), (2, 3), (4, 5), (0, 1), (2, 3)))

    def test_shift_rotates_popularity(self):
        trace = make_popularity_trace(
            steps=8000, experts=64, k=2, zipf=1.0, seed=1,
            shift_at=0.5, shift_rotate=32,
        )
        first = Counter(e for s in trace[:4000] for e in s)
        second = Counter(e for s in trace[4000:] for e in s)
        self.assertGreater(first[0], first[32] * 3)
        self.assertGreater(second[32], second[0] * 3)


class TestPolicies(unittest.TestCase):
    def test_belady_is_ceiling_for_demand_policies(self):
        for seed in (1, 2, 3):
            trace = make_popularity_trace(steps=4000, seed=seed)
            for capacity in (4, 8, 16):
                belady = simulate_cache(trace, capacity, "belady")
                for policy in ("lru", "fifo", "lfu", "lfu_aging"):
                    other = simulate_cache(trace, capacity, policy)
                    self.assertGreaterEqual(belady.hits, other.hits)

    def test_static_oracle_hits_equal_top_capacity_frequency(self):
        trace = make_popularity_trace(steps=4000, seed=1)
        counts = Counter(e for s in trace for e in s)
        expected = sum(c for _, c in counts.most_common(16))
        stats = simulate_cache(trace, 16, "static_oracle")
        self.assertEqual(stats.hits, expected)
        self.assertEqual(stats.evictions, 0)

    def test_static_bypass_beats_belady_on_loop(self):
        # Belady là trần của chính sách miss-bắt-buộc-chèn; từ chối nạp
        # (ghim tĩnh) vượt được trần đó trên chu trình đều.
        trace = make_loop_trace(steps=6000, working_set=24, k=2)
        static = simulate_cache(trace, 8, "static_oracle")
        belady = simulate_cache(trace, 8, "belady")
        self.assertAlmostEqual(static.hit_rate, 8 / 24, places=3)
        self.assertGreater(static.hits, belady.hits)

    def test_loop_lru_thrashes_until_capacity_covers_working_set(self):
        trace = make_loop_trace(steps=6000, working_set=24, k=2)
        self.assertEqual(simulate_cache(trace, 16, "lru").hits, 0)
        full = simulate_cache(trace, 24, "lru")
        self.assertEqual(full.misses, 24)  # chỉ nạp lạnh mỗi expert một lần

    def test_policy_ranking_flips_with_trace_shape(self):
        popularity = make_popularity_trace(steps=8000, seed=1)
        self.assertGreater(
            simulate_cache(popularity, 16, "lfu").hit_rate,
            simulate_cache(popularity, 16, "lru").hit_rate + 0.05,
        )
        locality = make_locality_trace(steps=8000, seed=1)
        self.assertGreater(
            simulate_cache(locality, 8, "lru").hit_rate,
            simulate_cache(locality, 8, "lfu").hit_rate + 0.2,
        )

    def test_phase_shift_punishes_static_and_plain_lfu(self):
        trace = make_popularity_trace(
            steps=12000, seed=1, shift_at=0.5, shift_rotate=32
        )
        profile = simulate_cache(trace, 16, "static_profile")
        oracle = simulate_cache(trace, 16, "static_oracle")
        self.assertLess(profile.hit_rate, oracle.hit_rate - 0.1)
        aging = simulate_cache(trace, 16, "lfu_aging")
        plain = simulate_cache(trace, 16, "lfu")
        self.assertGreater(aging.hit_rate, plain.hit_rate + 0.03)

    def test_capacity_covering_all_experts_misses_once_each(self):
        trace = make_popularity_trace(steps=2000, experts=16, seed=1)
        stats = simulate_cache(trace, 16, "lru")
        distinct = len({e for s in trace for e in s})
        self.assertEqual(stats.misses, distinct)

    def test_stall_accounting(self):
        trace = make_loop_trace(steps=100, working_set=24, k=2)
        stats = simulate_cache(trace, 8, "lru", load_ms=10.0, compute_ms_per_step=2.0)
        self.assertEqual(stats.stall_ms, stats.misses * 10.0)
        self.assertEqual(stats.total_ms, stats.stall_ms + 200.0)

    def test_invalid_arguments(self):
        trace = make_loop_trace(steps=10)
        with self.assertRaises(ValueError):
            simulate_cache(trace, 0, "lru")
        with self.assertRaises(ValueError):
            simulate_cache(trace, 4, "khong-co")
        with self.assertRaises(ValueError):
            simulate_prefetch(trace, 4, predictor="khong-co")
        with self.assertRaises(ValueError):
            batch_trace(trace, 0)


class TestBatching(unittest.TestCase):
    def test_batch_union_exact(self):
        trace = ((0, 1), (1, 2), (3, 4), (4, 5))
        self.assertEqual(batch_trace(trace, 2), ((0, 1, 2), (3, 4, 5)))
        self.assertEqual(batch_trace(trace, 1), trace)

    def test_intermediate_batch_thrashes_large_batch_amortizes(self):
        trace = make_popularity_trace(steps=12000, seed=1)
        loads_per_token = {}
        for batch in (1, 16, 64):
            stats = simulate_cache(batch_trace(trace, batch), 16, "lru")
            loads_per_token[batch] = stats.loads / len(trace)
        # Hợp 16 token chạm ~19 expert > capacity 16: nạp/token tệ hơn B=1.
        self.assertGreater(loads_per_token[16], loads_per_token[1])
        # B=64 hợp bão hòa gần toàn bộ expert: nạp/token giảm rõ.
        self.assertLess(loads_per_token[64], loads_per_token[1] * 0.85)


class TestPrefetch(unittest.TestCase):
    def test_required_lookahead(self):
        self.assertEqual(required_lookahead(10.0, 2.0), 5)
        self.assertEqual(required_lookahead(9.0, 2.0), 5)
        self.assertEqual(required_lookahead(2.0, 2.0), 1)
        self.assertEqual(required_lookahead(1.0, 2.0), 1)

    def test_oracle_prefetch_turns_loop_thrash_into_stream(self):
        trace = make_loop_trace(steps=6000, working_set=24, k=2)
        base = simulate_cache(trace, 8, "lru")
        self.assertEqual(base.stall_ms / len(trace), 20.0)
        stats = simulate_prefetch(
            trace, 8, predictor="oracle", budget=2, lookahead=5, buffer_size=16
        )
        self.assertLess(stats.stall_ms / len(trace), 0.1)
        self.assertEqual(stats.wasted_prefetches, 0)

    def test_lookahead_one_only_hides_one_compute_step(self):
        trace = make_loop_trace(steps=6000, working_set=24, k=2)
        stats = simulate_prefetch(
            trace, 8, predictor="oracle", budget=2, lookahead=1, buffer_size=8
        )
        # Mỗi expert nạp trước vẫn stall load-compute = 8 ms, 2 expert/bước.
        self.assertAlmostEqual(stats.stall_ms / len(trace), 16.0, delta=0.1)

    def test_buffer_must_hold_whole_lookahead_window(self):
        trace = make_loop_trace(steps=6000, working_set=24, k=2)
        small = simulate_prefetch(
            trace, 8, predictor="oracle", budget=2, lookahead=5, buffer_size=8
        )
        # Buffer 8 < budget*lookahead=10: expert bị đuổi trước khi tới lượt.
        self.assertGreater(small.wasted_prefetches, 10000)
        self.assertGreater(small.stall_ms / len(trace), 19.0)

    def test_markov_learns_deterministic_loop(self):
        trace = make_loop_trace(steps=6000, working_set=24, k=2)
        stats = simulate_prefetch(
            trace, 8, predictor="markov", budget=2, lookahead=5, buffer_size=16
        )
        self.assertLess(stats.stall_ms / len(trace), 0.1)

    def test_prefetch_moves_loads_not_reduces_them(self):
        trace = make_locality_trace(steps=8000, seed=1)
        base = simulate_cache(trace, 8, "lru")
        for predictor in ("oracle", "markov", "popularity"):
            stats = simulate_prefetch(
                trace, 8, predictor=predictor, budget=2,
                lookahead=5, buffer_size=16,
            )
            self.assertEqual(stats.loads, base.misses + stats.wasted_prefetches)
            self.assertLess(stats.stall_ms, base.stall_ms)

    def test_oracle_ceiling_far_above_online_predictors_on_zipf(self):
        trace = make_popularity_trace(steps=8000, seed=1)
        oracle = simulate_prefetch(
            trace, 16, predictor="oracle", budget=2, lookahead=5, buffer_size=16
        )
        markov = simulate_prefetch(
            trace, 16, predictor="markov", budget=2, lookahead=5, buffer_size=16
        )
        self.assertLess(oracle.stall_ms, markov.stall_ms / 4)

    def test_prefetch_into_cache_pollutes(self):
        trace = make_locality_trace(steps=8000, seed=1)
        base = simulate_cache(trace, 4, "lru")
        buffered = simulate_prefetch(
            trace, 4, predictor="popularity", budget=2,
            lookahead=5, buffer_size=16, into_cache=False,
        )
        into = simulate_prefetch(
            trace, 4, predictor="popularity", budget=2,
            lookahead=5, buffer_size=16, into_cache=True,
        )
        self.assertLess(buffered.stall_ms, base.stall_ms)
        self.assertGreater(into.stall_ms, base.stall_ms)
        self.assertGreater(into.loads, buffered.loads * 1.5)

    def test_predictor_none_equals_plain_lru(self):
        trace = make_locality_trace(steps=2000, seed=1)
        base = simulate_cache(trace, 8, "lru")
        stats = simulate_prefetch(trace, 8, predictor="none")
        self.assertEqual(stats.hits, base.hits)
        self.assertEqual(stats.misses, base.misses)
        self.assertEqual(stats.stall_ms, base.stall_ms)


if __name__ == "__main__":
    unittest.main()
