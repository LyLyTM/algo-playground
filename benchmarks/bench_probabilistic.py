"""Benchmark cấu trúc xác suất so với oracle chính xác, seed cố định.

Chạy: python benchmarks/bench_probabilistic.py

Ba câu hỏi, ba bảng:
1. Bloom filter: FPR đo thật vs lý thuyết theo bit/phần tử, và bộ nhớ
   so với set Python thật chứa cùng số key.
2. HyperLogLog: sai số tương đối theo precision và theo n (kể cả vùng
   nhỏ nhờ linear counting), bộ nhớ cố định.
3. Count Sketch: sai số ước lượng tần suất trên stream Zipf, heavy
   hitter vs key hiếm; đối chiếu tính thiên lệch với Count-Min Sketch
   (bản TinyLFU trong cache.py bão hòa ở 15 nên chỉ so dấu sai số trên
   stream đếm nhỏ, ghi rõ trong output).
"""

import random
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from algo_playground.cache import CountMinSketch  # noqa: E402
from algo_playground.probabilistic import (  # noqa: E402
    BloomFilter,
    CountSketch,
    HyperLogLog,
)


def bench_bloom():
    print("== Bloom filter: n=100.000 key, dò 100.000 key lạ ==")
    print(f"{'bit/key':>8} {'k':>3} {'FPR đo':>9} {'FPR lý thuyết':>14} {'bộ nhớ':>10}")
    n = 100_000
    for bits_per_key in (4, 8, 10, 16, 24):
        num_bits = n * bits_per_key
        k = max(1, round(bits_per_key * 0.6931))
        bf = BloomFilter.from_bits(num_bits, k)
        bf.update(range(n))
        fpr = sum(key in bf for key in range(n, 2 * n)) / n
        print(
            f"{bits_per_key:>8} {k:>3} {fpr:>9.4%} {bf.estimated_fpr():>14.4%} "
            f"{bf.memory_bytes / 1024:>8.1f}KiB"
        )
    exact = set(range(n))
    print(f"set Python thật chứa {n} int: ~{sys.getsizeof(exact) / 1024:.0f} KiB "
          f"(chưa kể object int), Bloom 10 bit/key: {n * 10 // 8 / 1024:.0f} KiB")
    bf = BloomFilter(capacity=n, false_positive_rate=0.01)
    start = time.perf_counter()
    bf.update(range(n))
    add_ms = (time.perf_counter() - start) * 1000
    start = time.perf_counter()
    sum(key in bf for key in range(n, 2 * n))
    probe_ms = (time.perf_counter() - start) * 1000
    print(f"tốc độ (FPR 1%, k={bf.num_hashes}): add {add_ms:.0f} ms/100k, "
          f"dò {probe_ms:.0f} ms/100k")


def bench_hll():
    print("\n== HyperLogLog: sai số tương đối theo precision (n=100.000) ==")
    print(f"{'p':>3} {'thanh ghi':>10} {'bộ nhớ':>9} {'ước lượng':>12} {'sai số':>9} {'1 sigma LT':>11}")
    n = 100_000
    for p in (8, 10, 12, 14, 16):
        hll = HyperLogLog(precision=p)
        hll.update(range(n))
        est = hll.estimate()
        print(
            f"{p:>3} {hll.num_registers:>10,} {hll.memory_bytes / 1024:>7.1f}KiB "
            f"{est:>12,.0f} {(est - n) / n:>+9.2%} {hll.standard_error:>11.2%}"
        )
    print("\n-- theo n, p=14 (16 KiB cố định) --")
    for n in (10, 100, 1_000, 10_000, 100_000, 1_000_000):
        hll = HyperLogLog(precision=14)
        hll.update(range(n))
        est = hll.estimate()
        print(f"n={n:>9,}  ước lượng={est:>12,.1f}  sai số={(est - n) / n:>+7.2%}")


def bench_count_sketch():
    print("\n== Count Sketch: stream Zipf 200.000, 5.000 key ==")
    rng = random.Random(42)
    universe = 5_000
    weights = [1.0 / (i + 1) for i in range(universe)]
    stream = rng.choices(range(universe), weights=weights, k=200_000)
    truth = Counter(stream)
    for width in (256, 1024, 4096, 16384):
        sketch = CountSketch(width=width, depth=5)
        for key in stream:
            sketch.add(key)
        errors = [(sketch.estimate(k) - c, c) for k, c in truth.items()]
        mae = sum(abs(e) for e, _ in errors) / len(errors)
        heavy = truth.most_common(20)
        heavy_rel = sum(
            abs(sketch.estimate(k) - c) / c for k, c in heavy
        ) / len(heavy)
        rare = [k for k, c in truth.items() if c <= 5]
        rare_mae = sum(abs(sketch.estimate(k) - truth[k]) for k in rare) / len(rare)
        bias = sum(e for e, _ in errors) / len(errors)
        print(
            f"width={width:>6,} ({sketch.memory_bytes / 1024:>6.0f} KiB)  "
            f"MAE={mae:>7.2f}  heavy-hitter sai {heavy_rel:.2%}  "
            f"key hiếm (<=5) MAE={rare_mae:.2f}  thiên lệch TB={bias:+.3f}"
        )
    # Đối chiếu thiên lệch: Count-Min (bản TinyLFU, bão hòa 15) trên
    # stream đếm nhỏ để chưa chạm trần bão hòa.
    print("\n-- thiên lệch trên stream nhỏ (mỗi key <= ~14 lần) --")
    rng = random.Random(1)
    small = [rng.randrange(2_000) for _ in range(10_000)]
    small_truth = Counter(small)
    # Cùng tổng số bộ đếm (5.120): Count-Min bản TinyLFU dùng một mảng
    # chung width=5120, Count Sketch dùng 5 hàng x 1024.
    cms = CountMinSketch(width=5120, depth=4, sample_size=10**9)
    cs = CountSketch(width=1024, depth=5)
    for key in small:
        cms.increment(key)
        cs.add(key)
    cms_err = [cms.estimate(k) - c for k, c in small_truth.items()]
    cs_err = [cs.estimate(k) - c for k, c in small_truth.items()]
    print(f"Count-Min:    thiên lệch TB={sum(cms_err) / len(cms_err):+.3f}, "
          f"MAE={sum(abs(e) for e in cms_err) / len(cms_err):.3f}, "
          f"sai số nhỏ nhất={min(cms_err)} (không bao giờ âm)")
    print(f"Count Sketch: thiên lệch TB={sum(cs_err) / len(cs_err):+.3f}, "
          f"MAE={sum(abs(e) for e in cs_err) / len(cs_err):.3f} (hai phía, ~0 thiên lệch)")


if __name__ == "__main__":
    bench_bloom()
    bench_hll()
    bench_count_sketch()
