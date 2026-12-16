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
