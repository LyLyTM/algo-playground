"""Test cache: đối chiếu oracle ngây thơ + tính tối ưu của Belady."""

import random
import unittest

from algo_playground.cache import (
    BeladyCache,
    ClockCache,
    FIFOCache,
    LFUCache,
    LRUCache,
    SieveCache,
    TieredCache,
    WindowTinyLFUCache,
    simulate,
)


def naive_hits(trace, capacity, policy):
    """Oracle viết kiểu danh sách thẳng tuột, chậm mà chắc."""
    cache = []  # LRU/FIFO: cũ -> mới ; LFU kèm freq riêng
    freq = {}
    hits = 0
    for key in trace:
        if key in cache:
            hits += 1
            if policy == "lru":
                cache.remove(key)
                cache.append(key)
            elif policy == "lfu":
                freq[key] += 1
                cache.remove(key)
                cache.append(key)
            continue
        if len(cache) >= capacity:
            if policy == "lfu":
                victim = min(cache, key=lambda k: freq[k])
                cache.remove(victim)
                del freq[victim]
            else:
                cache.pop(0)
        cache.append(key)
        if policy == "lfu":
            freq[key] = 1
    return hits


class TestOracle(unittest.TestCase):
    def test_random_traces_match_naive(self):
        rng = random.Random(20261217)
        for trial in range(300):
            capacity = rng.randint(1, 8)
            universe = rng.randint(1, 20)
            trace = [rng.randrange(universe) for _ in range(rng.randint(0, 200))]
            for cls, policy in [(FIFOCache, "fifo"), (LRUCache, "lru"), (LFUCache, "lfu")]:
                cache = cls(capacity)
                simulate(cache, trace)
                self.assertEqual(
                    cache.hits, naive_hits(trace, capacity, policy),
                    f"{cls.__name__} cap={capacity} trace={trace[:30]}...",
                )
                self.assertLessEqual(len(cache), capacity)

    def test_belady_is_upper_bound(self):
        rng = random.Random(7)
        for _ in range(200):
            capacity = rng.randint(1, 10)
            trace = [rng.randrange(rng.randint(2, 30)) for _ in range(300)]
            oracle = BeladyCache(capacity, trace)
            simulate(oracle, trace)
            for cls in (FIFOCache, LRUCache, LFUCache, ClockCache, SieveCache):
                cache = cls(capacity)
                simulate(cache, trace)
                self.assertGreaterEqual(oracle.hits, cache.hits, cls.__name__)

    def test_belady_rejects_out_of_order(self):
        oracle = BeladyCache(2, [1, 2, 3])
        with self.assertRaises(ValueError):
            oracle.access(2)

    def test_capacity_validation(self):
        for cls in (FIFOCache, LRUCache, LFUCache, ClockCache, SieveCache):
            with self.assertRaises(ValueError):
                cls(0)
        with self.assertRaises(ValueError):
            TieredCache(0, 4)


class TestHandExamples(unittest.TestCase):
    def test_lru_evicts_least_recent(self):
        c = LRUCache(2)
        self.assertEqual([c.access(k) for k in "abac"], [False, False, True, False])
        self.assertIn("a", c)
        self.assertNotIn("b", c)

    def test_fifo_ignores_hits(self):
        c = FIFOCache(2)
        for k in "aba":
            c.access(k)
        c.access("c")  # đẩy 'a' dù vừa hit
        self.assertNotIn("a", c)
        self.assertIn("b", c)

    def test_sieve_scan_resistance(self):
        # Nạp 3 key hot, hit lại, rồi scan 3 key dùng-một-lần:
        # SIEVE phải giữ được key hot tốt hơn LRU.
        trace = [1, 2, 3, 1, 2, 3, 10, 11, 1, 2, 3, 12, 13, 1, 2, 3]
        sieve, lru = SieveCache(4), LRUCache(4)
        simulate(sieve, trace)
        simulate(lru, trace)
        self.assertGreater(sieve.hits, lru.hits)

    def test_clock_second_chance(self):
        c = ClockCache(2)
        for k in "ab":
            c.access(k)
        c.access("a")  # bật bit tham chiếu cho a
        c.access("c")  # kim quét qua cả hai, đẩy a (bit đã bị xóa một vòng)
        self.assertEqual(len(c), 2)
        self.assertIn("c", c)


class TestTiered(unittest.TestCase):
    def test_exclusive_and_promotion(self):
        t = TieredCache(2, 2)
        self.assertEqual(t.access("a"), "miss")
        self.assertEqual(t.access("b"), "miss")
        self.assertEqual(t.access("c"), "miss")  # a giáng xuống L2
        self.assertEqual(t.access("a"), "l2")    # thăng a lên L1, b giáng
        self.assertEqual(t.access("a"), "l1")
        self.assertEqual(len(t), 3)              # a, c ở L1; b ở L2
        for key in "abc":
            self.assertIn(key, t)

    def test_cost_accounting(self):
        t = TieredCache(1, 1, cost_l1=1, cost_l2=10, cost_miss=100)
        for k in ["a", "a", "b", "a"]:  # miss, l1, miss, l2
            t.access(k)
        self.assertEqual((t.l1_hits, t.l2_hits, t.misses), (1, 1, 2))
        self.assertEqual(t.total_cost, 100 + 1 + 100 + 10)

    def test_random_invariants(self):
        rng = random.Random(99)
        t = TieredCache(4, 16)
        for _ in range(5000):
            t.access(rng.randrange(50))
            self.assertLessEqual(len(t._l1), 4)
            self.assertLessEqual(len(t._l2), 16)
            self.assertFalse(set(t._l1) & set(t._l2))  # loại trừ nhau


if __name__ == "__main__":
    unittest.main()


class TestCountMinSketch(unittest.TestCase):
    def test_estimate_never_below_true_without_aging(self):
        from algo_playground.cache import CountMinSketch

        sketch = CountMinSketch(width=512, depth=4, sample_size=10**9)
        truth = {}
        rng = random.Random(7)
        for _ in range(3000):
            key = rng.randrange(200)
            sketch.increment(key)
            truth[key] = truth.get(key, 0) + 1
        for key, count in truth.items():
            # Bão hòa 15 nên chỉ so với min(count, 15); va chạm chỉ làm tăng.
            self.assertGreaterEqual(sketch.estimate(key), min(count, 15))

    def test_aging_halves_counters(self):
        from algo_playground.cache import CountMinSketch

        sketch = CountMinSketch(width=256, depth=4, sample_size=100)
        for _ in range(15):
            sketch.increment("hot")
        self.assertEqual(sketch.estimate("hot"), 15)
        for i in range(200):  # đủ để kích hoạt aging ít nhất một lần
            sketch.increment(f"other-{i}")
        self.assertGreaterEqual(sketch.resets, 1)
        self.assertLess(sketch.estimate("hot"), 15)


class TestWindowTinyLFU(unittest.TestCase):
    def test_loop_blind_spot_fixed(self):
        from algo_playground.cache import WindowTinyLFUCache

        trace = [i % 160 for i in range(20_000)]
        cache = WindowTinyLFUCache(128)
        rate = simulate(cache, trace)
        self.assertGreater(rate, 0.70)  # LRU/FIFO/SIEVE đều 0% ở kịch bản này
        self.assertGreater(cache.rejections, 0)

    def test_scan_does_not_flush_hotset(self):
        from algo_playground.cache import WindowTinyLFUCache

        rng = random.Random(11)
        trace, scan = [], 1_000_000
        for _ in range(20_000):
            if rng.random() < 0.8:
                trace.append(rng.randrange(64))
            else:
                trace.append(scan)
                scan += 1
        self.assertGreater(simulate(WindowTinyLFUCache(128), trace), 0.75)

    def test_shifting_hotset_recovers(self):
        from algo_playground.cache import WindowTinyLFUCache

        rng = random.Random(13)
        trace = [rng.randrange(100) for _ in range(10_000)] + [
            100 + rng.randrange(100) for _ in range(10_000)
        ]
        self.assertGreater(simulate(WindowTinyLFUCache(128), trace), 0.95)

    def test_capacity_invariant_and_small_capacities(self):
        from algo_playground.cache import WindowTinyLFUCache

        rng = random.Random(17)
        for cap in (1, 2, 3, 5, 128):
            cache = WindowTinyLFUCache(cap)
            for _ in range(2000):
                cache.access(rng.randrange(50))
                self.assertLessEqual(len(cache), cap)


class TestAdaptiveWindowTinyLFU(unittest.TestCase):
    def _burst_trace(self, rng, n):
        trace, fresh = [], 10_000
        weights = [1.0 / (i + 1) for i in range(5_000)]
        while len(trace) < n:
            keys = list(range(fresh, fresh + 40))
            fresh += 40
            for _ in range(400):
                if rng.random() < 0.6:
                    trace.append(rng.choice(keys))
                else:
                    trace.append(rng.choices(range(5_000), weights=weights)[0])
        return trace[:n]

    def test_burst_expands_window_and_beats_fixed(self):
        from algo_playground.cache import AdaptiveWindowTinyLFUCache

        trace = self._burst_trace(random.Random(7), 60_000)
        adaptive = AdaptiveWindowTinyLFUCache(128)
        rate = simulate(adaptive, trace)
        fixed = simulate(WindowTinyLFUCache(128), trace)
        self.assertGreater(adaptive.window_capacity, 64)  # window tự mở rộng
        self.assertGreater(rate, fixed + 0.15)  # đo thật: ~66% vs ~39%

    def test_loop_keeps_window_small(self):
        from algo_playground.cache import AdaptiveWindowTinyLFUCache

        trace = [i % 160 for i in range(60_000)]
        adaptive = AdaptiveWindowTinyLFUCache(128)
        rate = simulate(adaptive, trace)
        self.assertLessEqual(adaptive.window_capacity, 8)
        self.assertGreater(rate, 0.75)  # không phá thành quả v0.3.0

    def test_phase_change_shrinks_back(self):
        from algo_playground.cache import AdaptiveWindowTinyLFUCache

        trace = self._burst_trace(random.Random(9), 40_000) + [
            i % 160 for i in range(40_000)
        ]
        adaptive = AdaptiveWindowTinyLFUCache(128)
        rate = simulate(adaptive, trace)
        fixed = simulate(WindowTinyLFUCache(128), trace)
        self.assertLessEqual(adaptive.window_capacity, 8)  # thu hẹp lại ở pha loop
        self.assertGreater(rate, fixed + 0.10)

    def test_invariants_small_capacities(self):
        from algo_playground.cache import AdaptiveWindowTinyLFUCache

        rng = random.Random(23)
        for cap in (1, 2, 3, 5, 16, 128):
            cache = AdaptiveWindowTinyLFUCache(cap)
            for _ in range(3000):
                cache.access(rng.randrange(50))
                self.assertLessEqual(len(cache), cap)
                self.assertGreaterEqual(cache.window_capacity, 1)
                self.assertLessEqual(
                    cache.window_capacity, max(1, int(cap * 0.9))
                )
                # Không key nào nằm ở hai đoạn cùng lúc.
                segments = [set(cache._window), set(cache._probation), set(cache._protected)]
                self.assertEqual(sum(len(s) for s in segments), len(set().union(*segments)))



class TestARC(unittest.TestCase):
    def test_invariants_small_capacities(self):
        from algo_playground.cache import ARCCache

        rng = random.Random(31)
        for cap in (1, 2, 3, 5, 16, 128):
            cache = ARCCache(cap)
            for _ in range(5000):
                cache.access(rng.randrange(300))
                self.assertLessEqual(len(cache), cap)
                self.assertGreaterEqual(cache.p, 0.0)
                self.assertLessEqual(cache.p, float(cap))
                # Bất biến bài báo gốc: |T1|+|B1| <= c, tổng <= 2c, rời nhau.
                self.assertLessEqual(len(cache._t1) + len(cache._b1), cap)
                lists = [cache._t1, cache._t2, cache._b1, cache._b2]
                self.assertLessEqual(sum(len(x) for x in lists), 2 * cap)
                sets = [set(x) for x in lists]
                self.assertEqual(
                    sum(len(s) for s in sets), len(set().union(*sets))
                )

    def test_hit_promotes_t1_to_t2(self):
        from algo_playground.cache import ARCCache

        cache = ARCCache(4)
        self.assertFalse(cache.access("a"))
        self.assertIn("a", cache._t1)
        self.assertTrue(cache.access("a"))
        self.assertIn("a", cache._t2)
        self.assertNotIn("a", cache._t1)

    def test_never_beats_belady(self):
        from algo_playground.cache import ARCCache

        rng = random.Random(37)
        for _ in range(50):
            trace = [rng.randrange(40) for _ in range(2000)]
            arc_rate = simulate(ARCCache(16), trace)
            belady_rate = simulate(BeladyCache(16, trace), trace)
            self.assertLessEqual(arc_rate, belady_rate + 1e-12)

    def test_loop_blind_spot_no_ghost_no_adaptation(self):
        # Working set > dung lượng, mọi key "thấy một lần" trong T1:
        # T1 chiếm hết cache, đẩy thẳng không qua ghost, p không bao
        # giờ dịch — ARC thoái hóa thành LRU và hit 0% ở loop, trong
        # khi W-TinyLFU (có admission) giữ được ~79%.
        from algo_playground.cache import ARCCache

        trace = [i % 160 for i in range(50_000)]
        arc = ARCCache(128)
        self.assertEqual(simulate(arc, trace), 0.0)
        self.assertEqual(arc.p, 0.0)
        self.assertEqual(arc.ghost_hits_b1 + arc.ghost_hits_b2, 0)
        self.assertEqual(arc.t2_size, 0)
        self.assertGreater(simulate(WindowTinyLFUCache(128), trace), 0.75)

    def test_scan_resistance_and_p_adapts(self):
        # Hotset 64 + scan 20%: ARC chạm trần như SIEVE/W-TinyLFU và
        # hơn LRU; trên Zipf, ghost hit thật sự dịch p khỏi 0.
        from algo_playground.cache import ARCCache

        rng = random.Random(41)
        trace, scan_key = [], 1_000_000
        for _ in range(60_000):
            if rng.random() < 0.8:
                trace.append(rng.randrange(64))
            else:
                trace.append(scan_key)
                scan_key += 1
        arc_rate = simulate(ARCCache(128), trace)
        self.assertGreater(arc_rate, simulate(LRUCache(128), trace))
        self.assertGreater(arc_rate, 0.79)

        weights = [1.0 / (i + 1) for i in range(5_000)]
        zipf = rng.choices(range(5_000), weights=weights, k=60_000)
        arc = ARCCache(128)
        simulate(arc, zipf)
        self.assertGreater(arc.ghost_hits_b1, 0)
        self.assertGreater(arc.ghost_hits_b2, 0)
        self.assertGreater(arc.p, 0.0)
        self.assertGreater(arc.t2_size, arc.t1_size)  # frequency thắng ở Zipf



class TestLIRS(unittest.TestCase):
    def test_invariants_random_traces(self):
        # Bất biến cấu trúc phải giữ sau MỌI lần truy cập, mọi dung lượng.
        from algo_playground.cache import LIRSCache

        rng = random.Random(20261217)
        for cap in (1, 2, 3, 4, 8, 16, 128):
            for ratio in (0.5, 0.9, 0.99):
                cache = LIRSCache(cap, lir_ratio=ratio)
                for _ in range(3_000):
                    cache.access(rng.randrange(cap * 3))
                    self.assertLessEqual(cache.lir_size, cache.lir_capacity)
                    self.assertLessEqual(cache.hir_size, cache.hir_capacity)
                    self.assertLessEqual(len(cache), cap)
                    if cache._s:
                        self.assertEqual(
                            next(iter(cache._s.values())), "LIR"
                        )  # đáy stack luôn là LIR (prune)
                    for key, state in cache._s.items():
                        if state == "LIR":
                            self.assertNotIn(key, cache._q)
                            self.assertIn(key, cache)
                        elif state == "GHOST":
                            self.assertNotIn(key, cache._q)
                            self.assertNotIn(key, cache)
                        else:  # HIR trong stack phải resident trong Q
                            self.assertIn(key, cache._q)
                    for key in cache._q:
                        self.assertIn(key, cache)
                        self.assertNotEqual(cache._s.get(key), "LIR")

    def test_invalid_ratio(self):
        from algo_playground.cache import LIRSCache

        for bad in (0.0, 1.0, -0.5, 1.5):
            with self.assertRaises(ValueError):
                LIRSCache(8, lir_ratio=bad)

    def test_capacity_one_is_lru(self):
        from algo_playground.cache import LIRSCache

        cache = LIRSCache(1)
        self.assertEqual(
            [cache.access(k) for k in (1, 1, 2, 1, 1)],
            [False, True, False, False, True],
        )

    def test_loop_blind_spot_fixed_without_admission(self):
        # Loop working-set 160 > cap 128: ARC 0% (v0.8.0), W-TinyLFU
        # 79,25% nhờ admission. LIRS không admission, không tự chỉnh:
        # 126 key LIR đầu tiên bị "ghim" vì IRR của chúng luôn ngắn hơn
        # độ sâu stack, HIR/ghost bị prune quên trước khi quay lại nên
        # không bao giờ thăng được — hit-rate ổn định ~126/160.
        from algo_playground.cache import ARCCache, LIRSCache

        trace = list(range(160)) * 625
        lirs = LIRSCache(128)
        rate = simulate(lirs, trace)
        self.assertGreater(rate, 0.75)
        self.assertLessEqual(rate, simulate(BeladyCache(128, trace), trace))
        self.assertEqual(simulate(ARCCache(128), trace), 0.0)
        self.assertEqual(lirs.promotions, 0)  # cơ chế ghim, không thăng
        self.assertGreater(lirs.pruned, 0)

    def test_never_beats_belady_and_promotion_happens(self):
        # Trace Zipf: key HIR quay lại trong stack phải thăng LIR thật
        # (promotions > 0) và không chính sách trực tuyến nào vượt Belady.
        from algo_playground.cache import LIRSCache

        rng = random.Random(7)
        weights = [1.0 / (i + 1) for i in range(2_000)]
        trace = rng.choices(range(2_000), weights=weights, k=50_000)
        lirs = LIRSCache(128)
        rate = simulate(lirs, trace)
        self.assertGreater(lirs.promotions, 0)
        self.assertGreater(lirs.demotions, 0)
        self.assertLessEqual(rate, simulate(BeladyCache(128, trace), trace))
        self.assertGreater(rate, simulate(LRUCache(128), trace))


class TestLIRSBoundedStack(unittest.TestCase):
    """v0.18.0: chặn độ sâu stack S để metadata là O(capacity)."""

    def test_invariants_capped_random_traces(self):
        from algo_playground.cache import LIRSCache

        rng = random.Random(20261217)
        for cap in (1, 2, 3, 4, 8, 16, 128):
            for limit in (1, 2, cap, cap * 2, cap * 4):
                cache = LIRSCache(cap, stack_limit=limit)
                for _ in range(2_000):
                    cache.access(rng.randrange(cap * 4))
                    self.assertLessEqual(cache.stack_size, limit)
                    self.assertLessEqual(
                        cache.metadata_size, limit + cache.lir_capacity
                    )
                    self.assertLessEqual(cache.lir_size, cache.lir_capacity)
                    self.assertLessEqual(cache.hir_size, cache.hir_capacity)
                    self.assertLessEqual(len(cache), cap)
                    # Ba nơi chứa key phải rời nhau và khớp __contains__.
                    self.assertTrue(
                        set(cache._orphan_lir).isdisjoint(cache._s)
                    )
                    self.assertTrue(
                        set(cache._orphan_lir).isdisjoint(cache._q)
                    )
                    for key in cache._orphan_lir:
                        self.assertIn(key, cache)
                    for key, state in cache._s.items():
                        if state == "LIR":
                            self.assertNotIn(key, cache._q)
                            self.assertIn(key, cache)
                        elif state == "GHOST":
                            self.assertNotIn(key, cache)
                        else:
                            self.assertIn(key, cache._q)
                    lir_in_stack = sum(
                        1 for st in cache._s.values() if st == "LIR"
                    )
                    self.assertEqual(
                        lir_in_stack + cache.orphan_lir_size,
                        cache.lir_size,
                    )

    def test_invalid_stack_limit(self):
        from algo_playground.cache import LIRSCache

        for bad in (0, -1, -128):
            with self.assertRaises(ValueError):
                LIRSCache(8, stack_limit=bad)

    def test_capacity_one_capped_is_lru(self):
        from algo_playground.cache import LIRSCache

        cache = LIRSCache(1, stack_limit=1)
        self.assertEqual(
            [cache.access(k) for k in (1, 1, 2, 1, 1)],
            [False, True, False, False, True],
        )

    def test_scan_metadata_bounded_same_hits(self):
        # Hotset 64 + scan dùng-một-lần: bản không chặn phình stack
        # theo số key scan (ghost không bao giờ bị prune vì LIR hotset
        # chặn đáy), bản chặn 4x giữ nguyên hit-rate mà metadata bị
        # chặn cứng. Đây là ca bệnh chính của v0.10.0.
        from algo_playground.cache import LIRSCache

        rng = random.Random(3)
        trace = []
        scan_key = 10_000
        for _ in range(50_000):
            if rng.random() < 0.2:
                trace.append(scan_key)
                scan_key += 1
            else:
                trace.append(rng.randrange(64))
        unbounded = LIRSCache(128)
        rate_unbounded = simulate(unbounded, trace)
        capped = LIRSCache(128, stack_limit=512)
        rate_capped = simulate(capped, trace)
        self.assertGreater(unbounded.metadata_size, 5_000)
        self.assertLessEqual(capped.metadata_size, 512 + 126)
        self.assertAlmostEqual(rate_capped, rate_unbounded, places=3)
        self.assertGreater(capped.capped_forgotten, 0)

    def test_never_capped_means_identical(self):
        # Giới hạn đủ lớn không bao giờ chạm tới -> hành vi giống hệt
        # bản không chặn, từng hit/miss một.
        from algo_playground.cache import LIRSCache

        rng = random.Random(11)
        trace = [rng.randrange(300) for _ in range(20_000)]
        plain = LIRSCache(64)
        capped = LIRSCache(64, stack_limit=100_000)
        self.assertEqual(
            [plain.access(k) for k in trace],
            [capped.access(k) for k in trace],
        )
        self.assertEqual(capped.capped_orphans, 0)
        self.assertEqual(capped.capped_forgotten, 0)

    def test_too_tight_limit_costs_hit_rate(self):
        # Chặn 1x capacity phá cơ chế IRR: lịch sử bị quên trước khi
        # key quay lại nên thăng/giáng dựa trên bằng chứng quá ngắn.
        # Burst -> loop là ca sụp nặng nhất trong benchmark.
        from algo_playground.cache import LIRSCache

        rng = random.Random(9)
        burst = []
        hot = list(range(200, 264))
        for i in range(25_000):
            burst.append(rng.choice(hot) if rng.random() < 0.9
                         else 1_000 + i)
        trace = burst + list(range(160)) * 156
        tight = simulate(LIRSCache(128, stack_limit=128), trace)
        roomy = simulate(LIRSCache(128, stack_limit=512), trace)
        self.assertLess(tight, roomy - 0.05)

    def test_orphan_lir_still_hits_and_rejoins(self):
        # LIR bị cắt khỏi stack vẫn resident: truy cập lại là hit và
        # nó vào lại stack (có thể đẩy LIR khác thành mồ côi).
        from algo_playground.cache import LIRSCache

        cache = LIRSCache(8, stack_limit=4)
        for key in range(8):
            cache.access(key)
        self.assertGreater(cache.orphan_lir_size, 0)
        orphan = next(iter(cache._orphan_lir))
        self.assertIn(orphan, cache)
        self.assertTrue(cache.access(orphan))
        self.assertNotIn(orphan, cache._orphan_lir)
