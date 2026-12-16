"""Benchmark B-tree: fanout, node chạm (mô phỏng đọc trang), bulk-load.

Chạy: python benchmarks/bench_btree.py
Trung vị 3 lần, seed cố định, checksum đối chiếu giữa các cấu trúc.
"""

import bisect
import random
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from algo_playground.btree import BTreeMap
from algo_playground.ordered import TreapMap


def timed(fn, repeat=3):
    times, result = [], None
    for _ in range(repeat):
        start = time.perf_counter()
        result = fn()
        times.append((time.perf_counter() - start) * 1000)
    return statistics.median(times), result


def main() -> None:
    rng = random.Random(20261217)
    n = 200_000
    keys = list(range(n))
    shuffled = keys[:]
    rng.shuffle(shuffled)
    lookups = [rng.randrange(n) for _ in range(20_000)]

    print(f"n={n:,}, tra cứu 20.000 khóa ngẫu nhiên")
    print(f"{'cấu trúc':<28}{'chiều cao':>10}{'node chạm/lookup':>18}"
          f"{'lookup ms':>12}{'node tổng':>12}")
    for t in (2, 4, 16, 64, 256):
        tree = BTreeMap.bulk_load([(k, k) for k in keys], t)
        tree.reset_stats()
        ms, checksum = timed(lambda: sum(tree[k] for k in lookups))
        visits = tree.node_visits / (3 * len(lookups))
        print(f"{'B-tree t=' + str(t):<28}{tree.height():>10}{visits:>18.2f}"
              f"{ms:>12.1f}{tree.node_count():>12,}")
        assert checksum == sum(lookups)

    treap = TreapMap(seed=1)
    for k in shuffled:
        treap[k] = k
    ms, checksum = timed(lambda: sum(treap[k] for k in lookups))
    print(f"{'treap (v0.11)':<28}{treap.height:>10}{'—':>18}{ms:>12.1f}{'—':>12}")
    assert checksum == sum(lookups)

    sorted_keys = keys
    ms, checksum = timed(
        lambda: sum(sorted_keys[bisect.bisect_left(sorted_keys, k)] for k in lookups)
    )
    print(f"{'bisect list tĩnh':<28}{'—':>10}{'—':>18}{ms:>12.1f}{'—':>12}")
    assert checksum == sum(lookups)

    print()
    print("Chèn ngẫu nhiên 50.000 khóa / xóa 25.000 khóa, theo t:")
    insert_keys = shuffled[:50_000]
    delete_keys = insert_keys[::2]
    for t in (2, 4, 16, 64, 256):
        def build(t=t):
            tree = BTreeMap(t)
            for k in insert_keys:
                tree[k] = k
            return tree

        ms_ins, tree = timed(build)
        def delete(tree=tree):
            clone = BTreeMap.bulk_load(list(tree.items()), tree.t)
            for k in delete_keys:
                clone.discard(k)
            return len(clone)

        ms_del, remaining = timed(delete)
        assert remaining == 25_000
        print(f"  t={t:<4} chèn {ms_ins:7.1f} ms   xóa {ms_del:7.1f} ms   "
              f"node sau chèn {tree.node_count():,}   cao {tree.height()}")

    print()
    print("Bulk-load vs chèn từng khóa (đã sắp xếp, t=32, n=200.000):")
    ms_bulk, bulk = timed(lambda: BTreeMap.bulk_load([(k, k) for k in keys], 32))

    def incremental():
        tree = BTreeMap(32)
        for k in keys:
            tree[k] = k
        return tree

    ms_inc, inc = timed(incremental)
    print(f"  bulk-load {ms_bulk:.1f} ms, {bulk.node_count():,} node, cao {bulk.height()}")
    print(f"  chèn dần  {ms_inc:.1f} ms, {inc.node_count():,} node, cao {inc.height()}")
    assert list(bulk.keys()) == list(inc.keys()) == keys

    print()
    print("Rank/select 20.000 truy vấn (t=64 vs treap):")
    ranks = [rng.randrange(n) for _ in range(20_000)]
    tree64 = BTreeMap.bulk_load([(k, k) for k in keys], 64)
    ms, checksum = timed(lambda: sum(tree64.rank(k) for k in ranks))
    print(f"  B-tree rank   {ms:.1f} ms")
    assert checksum == sum(ranks)
    ms, checksum = timed(lambda: sum(tree64.select(i) for i in ranks))
    print(f"  B-tree select {ms:.1f} ms")
    assert checksum == sum(ranks)
    ms, checksum = timed(lambda: sum(treap.rank(k) for k in ranks))
    print(f"  treap rank    {ms:.1f} ms")
    assert checksum == sum(ranks)


if __name__ == "__main__":
    main()
