"""Benchmark sắp xếp theo phân phối dữ liệu (seed cố định, trung vị 5 lần).

Chạy: python benchmarks/bench_sorting.py
Cột ``sorted()`` là Timsort C của CPython — mốc tham chiếu, không phải
đối thủ công bằng cho Python thuần; đọc tỉ lệ giữa các bản tự viết và
số lần so sánh, đừng chỉ đọc mili-giây.
"""

import random
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from algo_playground import SortStats, introsort, radix_sort_int, timsort_lite

N = 50_000


def distributions(n, rng):
    nearly = list(range(n))
    for _ in range(n // 100):
        i, j = rng.randrange(n), rng.randrange(n)
        nearly[i], nearly[j] = nearly[j], nearly[i]
    return {
        "ngẫu nhiên 32-bit": [rng.randrange(2**32) for _ in range(n)],
        "đã sắp xếp": list(range(n)),
        "đảo ngược": list(range(n, 0, -1)),
        "gần sắp xếp (1% hoán đổi)": nearly,
        "ít giá trị phân biệt (5)": [rng.randrange(5) for _ in range(n)],
        "toàn bằng nhau": [7] * n,
        "organ pipe": list(range(n // 2)) + list(range(n // 2, 0, -1)),
        "sawtooth (chu kỳ 97)": [i % 97 for i in range(n)],
    }


def bench(fn, data, repeats=5):
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn(data)
        times.append((time.perf_counter() - start) * 1000)
    return statistics.median(times)


def main():
    rng = random.Random(20261217)
    print(f"n = {N:,}, trung vị 5 lần chạy\n")
    header = (
        f"{'phân phối':<28} {'introsort':>16} {'radix':>16} "
        f"{'timsort-lite':>16} {'sorted() C':>12}"
    )
    print(header)
    print("-" * len(header))
    for name, data in distributions(N, rng).items():
        cells = []
        for fn in (introsort, radix_sort_int, timsort_lite):
            stats = SortStats()
            fn(data, stats=stats)
            ms = bench(fn, data)
            cells.append(f"{ms:7.1f} ms/{stats.comparisons / 1000:5.0f}k cmp")
        ms_c = bench(sorted, data)
        print(f"{name:<28} {cells[0]:>16} {cells[1]:>16} {cells[2]:>16} {ms_c:9.1f} ms")

    # Radix theo độ rộng khoảng giá trị: số lượt quyết định chi phí.
    print("\nradix_sort_int theo khoảng giá trị (n = 50.000):")
    for label, hi in [("0..255", 256), ("0..2^16", 2**16), ("0..2^32", 2**32), ("0..2^64", 2**64)]:
        data = [rng.randrange(hi) for _ in range(N)]
        stats = SortStats()
        radix_sort_int(data, stats=stats)
        print(f"  {label:<10} {stats.passes} lượt, {bench(radix_sort_int, data):6.1f} ms")


if __name__ == "__main__":
    main()
