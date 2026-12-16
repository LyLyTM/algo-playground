"""Test cấu trúc xác suất đối chiếu oracle chính xác (set/Counter thật).

Vì hàm băm cố định (blake2b), mọi số liệu ở đây tái lập được; ngưỡng
chọn theo lý thuyết (ví dụ sai số HLL trong 3 sigma) chứ không khớp
số đo một lần chạy.
"""

import math
import random
import unittest
from collections import Counter

from algo_playground.probabilistic import BloomFilter, CountSketch, HyperLogLog


class TestBloomFilter(unittest.TestCase):
    def test_no_false_negatives(self):
        bf = BloomFilter(capacity=10_000, false_positive_rate=0.01)
        keys = [f"key-{i}" for i in range(10_000)]
        bf.update(keys)
        self.assertTrue(all(k in bf for k in keys))

    def test_fpr_near_target_at_capacity(self):
        bf = BloomFilter(capacity=10_000, false_positive_rate=0.01)
        bf.update(range(10_000))
        probes = range(10_000, 60_000)
        fpr = sum(k in bf for k in probes) / 50_000
        # Lý thuyết 1%; cho phép dao động lấy mẫu + xấp xỉ công thức.
        self.assertGreater(fpr, 0.004)
        self.assertLess(fpr, 0.02)

    def test_fpr_explodes_when_overfilled(self):
        bf = BloomFilter(capacity=1_000, false_positive_rate=0.01)
        bf.update(range(10_000))  # 10x capacity
        fpr = sum(k in bf for k in range(10_000, 20_000)) / 10_000
        self.assertGreater(fpr, 0.5)
        self.assertGreater(bf.estimated_fpr(), 0.5)

    def test_estimated_count_close(self):
        bf = BloomFilter(capacity=10_000, false_positive_rate=0.01)
        bf.update(range(5_000))
        self.assertAlmostEqual(bf.estimated_count(), 5_000, delta=250)

    def test_union_matches_adding_all(self):
        a, b = BloomFilter(1_000, 0.01), BloomFilter(1_000, 0.01)
        a.update(range(500))
        b.update(range(500, 1_000))
        merged = a.union(b)
        self.assertTrue(all(k in merged for k in range(1_000)))
        with self.assertRaises(ValueError):
            a.union(BloomFilter(2_000, 0.01))

    def test_sizing_formula(self):
        # 10 bit/phần tử ~ 0.8% FPR; kiểm tra bậc độ lớn của m và k.
        bf = BloomFilter(capacity=10_000, false_positive_rate=0.01)
        self.assertTrue(9_000 < bf.memory_bytes < 13_000)
        self.assertTrue(5 <= bf.num_hashes <= 9)

    def test_invalid_args(self):
        with self.assertRaises(ValueError):
            BloomFilter(0)
        with self.assertRaises(ValueError):
            BloomFilter(100, 1.0)
        with self.assertRaises(ValueError):
            BloomFilter.from_bits(4, 3)


class TestHyperLogLog(unittest.TestCase):
    def test_accuracy_across_scales(self):
        for n in (100, 1_000, 10_000, 100_000):
            hll = HyperLogLog(precision=14)
            hll.update(range(n))
            rel = abs(hll.estimate() - n) / n
            self.assertLess(rel, 3 * hll.standard_error, f"n={n} rel={rel:.4f}")

    def test_duplicates_do_not_inflate(self):
        hll = HyperLogLog(precision=12)
        for _ in range(50):
            hll.update(range(1_000))
        self.assertAlmostEqual(hll.estimate(), 1_000, delta=80)

    def test_small_cardinality_linear_counting(self):
        # Không hiệu chỉnh vùng nhỏ thì n=10 sẽ ước lượng ra hàng nghìn.
        hll = HyperLogLog(precision=14)
        hll.update(range(10))
        self.assertAlmostEqual(hll.estimate(), 10, delta=2)

    def test_merge_equals_union(self):
        a, b, both = (HyperLogLog(12) for _ in range(3))
        a.update(range(5_000))
        b.update(range(3_000, 9_000))
        both.update(range(9_000))
        self.assertEqual(a.merge(b).estimate(), both.estimate())
        with self.assertRaises(ValueError):
            a.merge(HyperLogLog(10))

    def test_higher_precision_lower_error_on_average(self):
        errors = {}
        for p in (8, 14):
            total = 0.0
            for seed in range(8):
                rng = random.Random(seed)
                keys = rng.sample(range(10_000_000), 50_000)
                hll = HyperLogLog(precision=p)
                hll.update(keys)
                total += abs(hll.estimate() - 50_000) / 50_000
            errors[p] = total / 8
        self.assertLess(errors[14], errors[8])

    def test_invalid_precision(self):
        with self.assertRaises(ValueError):
            HyperLogLog(3)
        with self.assertRaises(ValueError):
            HyperLogLog(19)


class TestCountSketch(unittest.TestCase):
    def _zipf_stream(self, n=200_000, universe=5_000, seed=42):
        rng = random.Random(seed)
        weights = [1.0 / (i + 1) for i in range(universe)]
        return rng.choices(range(universe), weights=weights, k=n)

    def test_heavy_hitters_accurate(self):
        stream = self._zipf_stream()
        truth = Counter(stream)
        sketch = CountSketch(width=4096, depth=5)
        for key in stream:
            sketch.add(key)
        for key, count in truth.most_common(20):
            est = sketch.estimate(key)
            self.assertAlmostEqual(est, count, delta=max(30, 0.05 * count))

    def test_unbiased_on_average(self):
        stream = self._zipf_stream()
        truth = Counter(stream)
        sketch = CountSketch(width=1024, depth=5)
        for key in stream:
            sketch.add(key)
        signed = [sketch.estimate(k) - c for k, c in truth.items()]
        mean_err = sum(signed) / len(signed)
        # Không thiên lệch: trung bình sai số ~0, khác Count-Min luôn >= 0.
        self.assertLess(abs(mean_err), 2.0)
        self.assertTrue(any(e < 0 for e in signed))

    def test_exact_when_no_collisions_pressure(self):
        sketch = CountSketch(width=1 << 16, depth=5)
        truth = Counter()
        rng = random.Random(7)
        for _ in range(5_000):
            key = rng.randrange(100)
            sketch.add(key)
            truth[key] += 1
        for key, count in truth.items():
            self.assertAlmostEqual(sketch.estimate(key), count, delta=3)

    def test_invalid_args(self):
        with self.assertRaises(ValueError):
            CountSketch(width=4)
        with self.assertRaises(ValueError):
            CountSketch(depth=0)


if __name__ == "__main__":
    unittest.main()
