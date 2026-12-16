"""Benchmark range-query structures vs honest CPython baselines.

Run:  python benchmarks/bench_range.py
Median of 3 runs, fixed seeds.  Baselines: sum(a[l:r]) / min(a[l:r]) are C
loops over a slice copy; a static prefix-sum array answers range sum in
O(1) but cannot absorb updates.
"""

import itertools
import random
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from algo_playground.range_query import (
    FenwickTree,
    SegmentTree,
    SparseTable,
    SqrtDecomposition,
)

N = 100_000
Q = 10_000
rng = random.Random(42)
VALUES = [rng.randrange(1000) for _ in range(N)]


def ranges(length):
    out = []
    for _ in range(Q):
        l = rng.randrange(0, N - length + 1)
        out.append((l, l + length))
    return out


RANGES = {length: ranges(length) for length in (10, 1_000, 50_000)}
POINTS = [rng.randrange(N) for _ in range(Q)]


def median_ms(fn, runs=3):
    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        fn()
        times.append((time.perf_counter() - t0) * 1000)
    return statistics.median(times)


def main():
    print(f"n={N:,}, {Q:,} operations per cell, median of 3, ms")
    print()
    print("== Build ==")
    print(f"  FenwickTree       {median_ms(lambda: FenwickTree(VALUES)):8.1f}")
    print(f"  SegmentTree       {median_ms(lambda: SegmentTree(VALUES)):8.1f}")
    print(f"  SparseTable(min)  {median_ms(lambda: SparseTable(VALUES)):8.1f}")
    print(f"  SqrtDecomposition {median_ms(lambda: SqrtDecomposition(VALUES)):8.1f}")
    print(f"  prefix sums       {median_ms(lambda: list(itertools.accumulate(VALUES, initial=0))):8.1f}")

    fenwick = FenwickTree(VALUES)
    seg = SegmentTree(VALUES)
    sparse = SparseTable(VALUES)
    sqrt = SqrtDecomposition(VALUES)
    prefix = list(itertools.accumulate(VALUES, initial=0))
    a = list(VALUES)

    for length, rs in RANGES.items():
        print()
        print(f"== Range length {length:,} ==")
        print(f"  sum slice (C)     {median_ms(lambda: [sum(a[l:r]) for l, r in rs]):8.1f}")
        print(f"  prefix O(1)       {median_ms(lambda: [prefix[r] - prefix[l] for l, r in rs]):8.1f}")
        print(f"  Fenwick sum       {median_ms(lambda: [fenwick.range_sum(l, r) for l, r in rs]):8.1f}")
        print(f"  SegmentTree sum   {median_ms(lambda: [seg.range_sum(l, r) for l, r in rs]):8.1f}")
        print(f"  SqrtDecomp sum    {median_ms(lambda: [sqrt.range_sum(l, r) for l, r in rs]):8.1f}")
        print(f"  min slice (C)     {median_ms(lambda: [min(a[l:r]) for l, r in rs]):8.1f}")
        print(f"  SparseTable min   {median_ms(lambda: [sparse.query(l, r) for l, r in rs]):8.1f}")
        print(f"  SegmentTree min   {median_ms(lambda: [seg.range_min(l, r) for l, r in rs]):8.1f}")
        print(f"  SqrtDecomp min    {median_ms(lambda: [sqrt.range_min(l, r) for l, r in rs]):8.1f}")

    print()
    print("== Updates (fresh structure each run, build excluded by rebuild) ==")

    def fenwick_updates():
        ft = FenwickTree(VALUES)
        for i in POINTS:
            ft.add(i, 1)
            ft.range_sum(i, min(N, i + 1000))

    def naive_point():
        b = list(VALUES)
        for i in POINTS:
            b[i] += 1
            sum(b[i:min(N, i + 1000)])

    print(f"  point update + sum[1000]: Fenwick {median_ms(fenwick_updates):8.1f} (incl. build)")
    print(f"  point update + sum[1000]: naive   {median_ms(naive_point):8.1f} (incl. copy)")

    for length in (10, 1_000, 50_000):
        rs = RANGES[length][:2_000]

        def seg_add(rs=rs):
            s = SegmentTree(VALUES)
            for l, r in rs:
                s.range_add(l, r, 1)
                s.range_sum(l, r)

        def sqrt_add(rs=rs):
            s = SqrtDecomposition(VALUES)
            for l, r in rs:
                s.range_add(l, r, 1)
                s.range_sum(l, r)

        def naive_add(rs=rs):
            b = list(VALUES)
            for l, r in rs:
                b[l:r] = [x + 1 for x in b[l:r]]
                sum(b[l:r])

        print(f"  range_add+sum len={length:>6,}: seg {median_ms(seg_add):8.1f}  "
              f"sqrt {median_ms(sqrt_add):8.1f}  naive {median_ms(naive_add):8.1f}  (incl. build)")


if __name__ == "__main__":
    main()
