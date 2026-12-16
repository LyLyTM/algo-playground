"""Benchmark SkipListMap vs TreapMap vs bisect-insort list vs dict.

Run:  python benchmarks/bench_ordered.py
Median of 3 runs, fixed seeds.  The bisect list is the honest baseline:
its inserts are O(n) memmoves, but the memmove runs in C.
"""

import bisect
import random
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from algo_playground.ordered import SkipListMap, TreapMap

N = 30_000
rng = random.Random(42)
RANDOM_KEYS = rng.sample(range(10 * N), N)
SORTED_KEYS = sorted(RANDOM_KEYS)
PROBES = [rng.randrange(10 * N) for _ in range(N)]


def median_ms(fn, runs=3):
    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        fn()
        times.append((time.perf_counter() - t0) * 1000)
    return statistics.median(times)


def build_skip(keys):
    m = SkipListMap(seed=1)
    for k in keys:
        m[k] = k
    return m


def build_treap(keys):
    m = TreapMap(seed=1)
    for k in keys:
        m[k] = k
    return m


def build_bisect(keys):
    lst = []
    for k in keys:
        bisect.insort(lst, k)
    return lst


def main():
    print(f"n = {N:,} keys, median of 3, ms (lower is better)\n")
    print(f"{'scenario':<38}{'skip list':>12}{'treap':>12}{'bisect list':>14}{'dict':>10}")
    print("-" * 86)

    def row(label, skip, treap, bis, dic=None):
        d = f"{dic:>10.1f}" if dic is not None else f"{'--':>10}"
        print(f"{label:<38}{skip:>12.1f}{treap:>12.1f}{bis:>14.1f}{d}")

    row("insert random order",
        median_ms(lambda: build_skip(RANDOM_KEYS)),
        median_ms(lambda: build_treap(RANDOM_KEYS)),
        median_ms(lambda: build_bisect(RANDOM_KEYS)),
        median_ms(lambda: {k: k for k in RANDOM_KEYS}))
    row("insert sorted order",
        median_ms(lambda: build_skip(SORTED_KEYS)),
        median_ms(lambda: build_treap(SORTED_KEYS)),
        median_ms(lambda: build_bisect(SORTED_KEYS)),
        median_ms(lambda: {k: k for k in SORTED_KEYS}))

    skip, treap, lst = build_skip(RANDOM_KEYS), build_treap(RANDOM_KEYS), SORTED_KEYS
    d = {k: k for k in RANDOM_KEYS}
    print(f"\nheights at n={N:,}: skip list {skip.height} levels, "
          f"treap {treap.height}; skip pointers/node "
          f"{skip.total_pointers / N:.3f} (theory 1.333 at p=0.25)\n")

    row("lookup 30k probes (half misses)",
        median_ms(lambda: [skip.get(p) for p in PROBES]),
        median_ms(lambda: [treap.get(p) for p in PROBES]),
        median_ms(lambda: [lst[bisect.bisect_left(lst, p)]
                           if bisect.bisect_left(lst, p) < N else None
                           for p in PROBES]),
        median_ms(lambda: [d.get(p) for p in PROBES]))
    row("rank(x) 30k probes",
        median_ms(lambda: [skip.rank(p) for p in PROBES]),
        median_ms(lambda: [treap.rank(p) for p in PROBES]),
        median_ms(lambda: [bisect.bisect_left(lst, p) for p in PROBES]))
    idx = [rng.randrange(N) for _ in range(N)]
    row("select(i) 30k probes",
        median_ms(lambda: [skip.select(i) for i in idx]),
        median_ms(lambda: [treap.select(i) for i in idx]),
        median_ms(lambda: [lst[i] for i in idx]))
    row("full ordered scan",
        median_ms(lambda: list(skip.items())),
        median_ms(lambda: list(treap.items())),
        median_ms(lambda: list(lst)),
        median_ms(lambda: sorted(d.items())))

    victims = RANDOM_KEYS[::2]

    def delete_only_ms(build, delete):
        """Median delete-phase time; a fresh structure is built per run
        outside the timed region so build cost never leaks in."""
        times = []
        for _ in range(3):
            struct = build()
            t0 = time.perf_counter()
            delete(struct)
            times.append((time.perf_counter() - t0) * 1000)
        return statistics.median(times)

    def del_keys(m):
        for k in victims:
            del m[k]

    def del_bisect(l):
        for k in victims:
            del l[bisect.bisect_left(l, k)]

    row("delete half the keys (delete only)",
        delete_only_ms(lambda: build_skip(RANDOM_KEYS), del_keys),
        delete_only_ms(lambda: build_treap(RANDOM_KEYS), del_keys),
        delete_only_ms(lambda: list(SORTED_KEYS), del_bisect))

    # Treap-only party trick: split + merge round trip.
    def split_merge():
        m = build_treap(RANDOM_KEYS)
        left, right = m.split(5 * N)
        left.merge(right)
        return len(left)

    print(f"\ntreap build + split at median + merge back: "
          f"{median_ms(split_merge):.1f} ms (split/merge themselves are "
          f"O(log n); almost all of this is the build)")


if __name__ == "__main__":
    main()
