"""Test sắp xếp đối chiếu oracle sorted() của Python."""

import random
import unittest

from algo_playground import SortStats, introsort, radix_sort_int, timsort_lite

ALL = [introsort, radix_sort_int, timsort_lite]


def distributions(n, rng):
    return {
        "random": [rng.randrange(10**9) for _ in range(n)],
        "sorted": list(range(n)),
        "reversed": list(range(n, 0, -1)),
        "nearly_sorted": _nearly_sorted(n, rng),
        "few_unique": [rng.randrange(5) for _ in range(n)],
        "all_equal": [7] * n,
        "organ_pipe": list(range(n // 2)) + list(range(n // 2, 0, -1)),
        "sawtooth": [i % 97 for i in range(n)],
        "negatives": [rng.randrange(-1000, 1000) for _ in range(n)],
    }


def _nearly_sorted(n, rng):
    data = list(range(n))
    for _ in range(max(1, n // 100)):
        i, j = rng.randrange(n), rng.randrange(n)
        data[i], data[j] = data[j], data[i]
    return data


class TestAgainstOracle(unittest.TestCase):
    def test_distributions(self):
        rng = random.Random(20261217)
        for name, data in distributions(2000, rng).items():
            expected = sorted(data)
            for fn in ALL:
                with self.subTest(dist=name, fn=fn.__name__):
                    self.assertEqual(fn(data), expected)
                    self.assertEqual(data, data)  # không sửa đầu vào (kiểm tra dưới)

    def test_input_not_mutated(self):
        rng = random.Random(1)
        data = [rng.randrange(100) for _ in range(500)]
        snapshot = list(data)
        for fn in ALL:
            fn(data)
            self.assertEqual(data, snapshot)

    def test_random_small_arrays(self):
        rng = random.Random(42)
        for _ in range(300):
            n = rng.randrange(0, 80)
            data = [rng.randrange(-50, 50) for _ in range(n)]
            for fn in ALL:
                self.assertEqual(fn(data), sorted(data))

    def test_empty_and_single(self):
        for fn in ALL:
            self.assertEqual(fn([]), [])
            self.assertEqual(fn([5]), [5])

    def test_key_support(self):
        words = ["banana", "kiwi", "fig", "strawberry", "pear"]
        self.assertEqual(
            introsort(words, key=len), sorted(words, key=len)
        )
        self.assertEqual(
            timsort_lite(words, key=len), sorted(words, key=len)
        )
        self.assertEqual(
            radix_sort_int(words, key=len), sorted(words, key=len)
        )


class TestIntrosort(unittest.TestCase):
    def test_all_equal_one_pass(self):
        # Phân hoạch 3 chiều: toàn bằng nhau xong trong ~1 lượt quét,
        # không đệ quy sâu, không cần heapsort cứu hộ.
        stats = SortStats()
        self.assertEqual(introsort([7] * 100_000, stats=stats), [7] * 100_000)
        self.assertLess(stats.comparisons, 110_000)
        self.assertEqual(stats.heapsort_fallbacks, 0)

    def test_heapsort_fallback_forced(self):
        rng = random.Random(7)
        data = [rng.randrange(10**6) for _ in range(5000)]
        stats = SortStats()
        self.assertEqual(
            introsort(data, stats=stats, depth_limit=0), sorted(data)
        )
        self.assertGreaterEqual(stats.heapsort_fallbacks, 1)

    def test_depth_bounded_on_adversarial(self):
        # Organ pipe là ca kinh điển làm median-of-3 chia lệch; giới hạn
        # độ sâu phải giữ ngăn xếp thấp và kết quả vẫn đúng.
        n = 20_000
        data = list(range(n // 2)) + list(range(n // 2, 0, -1))
        stats = SortStats()
        self.assertEqual(introsort(data, stats=stats), sorted(data))
        self.assertLessEqual(stats.max_depth, 40)


class TestRadix(unittest.TestCase):
    def test_big_and_negative_ints(self):
        data = [2**70, -(2**70), 0, 2**70 - 1, -1, 1, -(2**65)]
        self.assertEqual(radix_sort_int(data), sorted(data))

    def test_stable(self):
        pairs = [(i % 10, i) for i in range(1000)]
        result = radix_sort_int(pairs, key=lambda p: p[0])
        self.assertEqual(result, sorted(pairs, key=lambda p: p[0]))

    def test_passes_follow_value_span(self):
        stats = SortStats()
        radix_sort_int([0, 255, 17], stats=stats)  # khoảng 8 bit -> 1 lượt 11 bit
        self.assertEqual(stats.passes, 1)
        stats = SortStats()
        radix_sort_int([0, 2**32], stats=stats)  # 33 bit -> 3 lượt 11 bit
        self.assertEqual(stats.passes, 3)

    def test_rejects_non_int(self):
        with self.assertRaises(TypeError):
            radix_sort_int([1, 2.5, 3])
        with self.assertRaises(TypeError):
            radix_sort_int([True, False])


class TestTimsortLite(unittest.TestCase):
    def test_stable(self):
        pairs = [(i % 10, i) for i in range(5000)]
        self.assertEqual(
            timsort_lite(pairs, key=lambda p: p[0]),
            sorted(pairs, key=lambda p: p[0]),
        )

    def test_sorted_input_is_linear(self):
        n = 50_000
        stats = SortStats()
        self.assertEqual(timsort_lite(list(range(n)), stats=stats), list(range(n)))
        self.assertEqual(stats.runs, 1)
        self.assertEqual(stats.comparisons, n - 1)
        self.assertEqual(stats.merges, 0)

    def test_reversed_input_is_linear(self):
        n = 50_000
        stats = SortStats()
        data = list(range(n, 0, -1))
        self.assertEqual(timsort_lite(data, stats=stats), sorted(data))
        self.assertEqual(stats.runs, 1)
        self.assertEqual(stats.comparisons, n - 1)


if __name__ == "__main__":
    unittest.main()
