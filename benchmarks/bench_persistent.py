"""Benchmark persistent segment tree vs honest copy-based baselines.

Run:  python benchmarks/bench_persistent.py
Median of 3 runs, fixed seeds.  Baselines: ``list.copy()`` per version
(C-speed memmove, but O(n) memory per version), ``sum(slice)`` for
historical range sums, ``sorted(slice)[k-1]`` for k-th smallest, and a
full zip-scan for diffing two versions.
"""

import random
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from algo_playground.persistent import KthInSubarray, PersistentSegmentTree


def median_time(fn, repeats=3):
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        times.append((time.perf_counter() - start) * 1000)
    return statistics.median(times)


def bench_update():
    print("== Point update keeping every version (2,000 updates) ==")
    print(f"{'n':>8} {'PST ms':>9} {'copy ms':>9} {'nodes/upd':>10} "
          f"{'PST B/ver':>10} {'copy B/ver':>11}")
    rng = random.Random(1)
    for n in (1_000, 10_000, 100_000):
        base = [rng.randint(0, 99) for _ in range(n)]
        edits = [(rng.randrange(n), rng.randint(0, 99)) for _ in range(2_000)]

        tree = PersistentSegmentTree(n)
        root0 = tree.build(base)  # build excluded, like copy's base list

        def pst():
            roots = [root0]
            for pos, val in edits:
                roots.append(tree.update(roots[-1], pos, val))
            return roots

        def copy():
            # Copy cost is what we time; keeping all copies would need
            # 2,000 * n pointers (1.6 GB at n=100k), so discard old ones.
            current = base
            for pos, val in edits:
                current = current.copy()
                current[pos] = val
            return current

        probe = PersistentSegmentTree(n)
        root = probe.build(base)
        before = probe.node_count
        for pos, val in edits:
            root = probe.update(root, pos, val)
        nodes_per_update = (probe.node_count - before) / len(edits)
        # 3 parallel lists of pointers per node (ints are shared/small here).
        pst_bytes = nodes_per_update * 3 * 8
        print(f"{n:>8,} {median_time(pst):>9.1f} {median_time(copy):>9.1f} "
              f"{nodes_per_update:>10.1f} {pst_bytes:>10.0f} {n * 8:>11,}")
    print("copy keeps n pointers per version; PST keeps O(log n) nodes.\n")


def bench_historical_sum():
    print("== Historical range sum: 1,000 versions of n=20,000, 2,000 queries ==")
    rng = random.Random(2)
    n, versions_n = 20_000, 1_000
    base = [rng.randint(0, 99) for _ in range(n)]
    edits = [(rng.randrange(n), rng.randint(0, 99)) for _ in range(versions_n)]
    queries = []
    for _ in range(2_000):
        v = rng.randrange(versions_n)
        l = rng.randrange(n)
        r = rng.randrange(l, n + 1)
        queries.append((v, l, r))

    tree = PersistentSegmentTree(n)
    roots = [tree.build(base)]
    for pos, val in edits:
        roots.append(tree.update(roots[-1], pos, val))
    copies = [base]
    for pos, val in edits:
        new = copies[-1].copy()
        new[pos] = val
        copies.append(new)

    pst_ms = median_time(lambda: [tree.range_sum(roots[v], l, r)
                                  for v, l, r in queries])
    slice_ms = median_time(lambda: [sum(copies[v][l:r]) for v, l, r in queries])
    avg_len = statistics.mean(r - l for _, l, r in queries)
    print(f"avg range length {avg_len:,.0f}: PST {pst_ms:.1f} ms vs "
          f"sum(slice) {slice_ms:.1f} ms; PST nodes total {tree.node_count:,} "
          f"vs copies {versions_n * n * 8 / 1e6:.0f} MB of pointers\n")


def bench_kth():
    print("== k-th smallest in subarray: n=50,000, 2,000 random queries ==")
    rng = random.Random(3)
    n = 50_000
    values = [rng.randint(0, 1_000_000) for _ in range(n)]
    queries = []
    for _ in range(2_000):
        l = rng.randrange(n)
        r = rng.randrange(l + 1, n + 1)
        queries.append((l, r, rng.randrange(1, r - l + 1)))

    start = time.perf_counter()
    index = KthInSubarray(values)
    build_ms = (time.perf_counter() - start) * 1000
    chairman_ms = median_time(lambda: [index.kth(l, r, k) for l, r, k in queries])
    sorted_ms = median_time(lambda: [sorted(values[l:r])[k - 1]
                                     for l, r, k in queries])
    avg_len = statistics.mean(r - l for l, r, _ in queries)
    print(f"build {build_ms:.1f} ms, {index.node_count:,} nodes "
          f"({index.node_count / n:.1f}/element); avg window {avg_len:,.0f}: "
          f"chairman {chairman_ms:.1f} ms vs sorted(slice) {sorted_ms:.1f} ms\n")


def bench_diff():
    print("== Diff two versions of n=100,000 diverged by k updates ==")
    rng = random.Random(4)
    n = 100_000
    base = [rng.randint(0, 99) for _ in range(n)]
    tree = PersistentSegmentTree(n)
    root_a = tree.build(base)
    for k in (1, 10, 100, 1_000):
        root_b = root_a
        changed = base[:]
        for pos in rng.sample(range(n), k):
            root_b = tree.update(root_b, pos, base[pos] + 1)
            changed[pos] = base[pos] + 1
        pst_ms = median_time(lambda: tree.diff_positions(root_a, root_b))
        scan_ms = median_time(
            lambda: [i for i, (a, b) in enumerate(zip(base, changed)) if a != b])
        print(f"k={k:>5,}: PST diff {pst_ms:8.2f} ms vs zip-scan {scan_ms:8.2f} ms")


if __name__ == "__main__":
    bench_update()
    bench_historical_sum()
    bench_kth()
    bench_diff()
