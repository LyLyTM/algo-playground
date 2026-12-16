"""Benchmark rank/select B-tree: Fenwick trong node (v0.19) vs quét tuyến tính (v0.16).

Chạy: python benchmarks/bench_btree_rank.py
Trung vị 3 lần, seed cố định, checksum đối chiếu giữa hai cách trên cùng một cây.

Bản quét tuyến tính được cài lại nguyên văn thuật toán v0.16.0 (sum count các
con đứng trước / trừ dần từng khe) chạy trên chính cây v0.19.0 — cùng dữ liệu,
cùng count, chỉ khác cách tính tổng tiền tố trong node. Phần cuối đo giá phía
ghi: chèn/xóa ngẫu nhiên phải cập nhật điểm Fenwick O(log t) mỗi tầng.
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


def scan_rank(tree: BTreeMap, key: int) -> int:
    """rank kiểu v0.16.0: quét tuyến tính count của các con ở mỗi tầng."""
    node, total = tree._root, 0
    while True:
        i = bisect.bisect_left(node.keys, key)
        if node.leaf:
            return total + i
        total += i + sum(node.children[j].count for j in range(i))
        if i < len(node.keys) and node.keys[i] == key:
            return total + node.children[i].count
        node = node.children[i]


def scan_select(tree: BTreeMap, index: int) -> int:
    """select kiểu v0.16.0: trừ dần count từng khe con ở mỗi tầng."""
    node = tree._root
    while True:
        if node.leaf:
            return node.keys[index]
        for i, child in enumerate(node.children):
            if index < child.count:
                node = child
                break
            index -= child.count
            if i < len(node.keys):
                if index == 0:
                    return node.keys[i]
                index -= 1


def main() -> None:
    rng = random.Random(20261217)
    n = 200_000
    keys = list(range(n))
    queries = [rng.randrange(n) for _ in range(20_000)]
    indices = [rng.randrange(n) for _ in range(20_000)]

    print(f"n={n:,}, rank/select 20.000 truy vấn ngẫu nhiên (bulk-load)")
    print(f"{'cấu trúc':<26}{'cao':>5}{'rank ms':>10}{'rank quét ms':>14}"
          f"{'select ms':>11}{'select quét ms':>16}")
    for t in (16, 64, 256, 1024):
        tree = BTreeMap.bulk_load([(k, k) for k in keys], t)
        tree.validate()
        rank_ms, c1 = timed(lambda: sum(tree.rank(q) for q in queries))
        scan_rank_ms, c2 = timed(lambda: sum(scan_rank(tree, q) for q in queries))
        select_ms, c3 = timed(lambda: sum(tree.select(i) for i in indices))
        scan_select_ms, c4 = timed(lambda: sum(scan_select(tree, i) for i in indices))
        assert c1 == c2 == sum(queries)  # khóa = chính thứ hạng của nó
        assert c3 == c4 == sum(indices)
        print(f"{'B-tree t=' + str(t):<26}{tree.height():>5}{rank_ms:>10.1f}"
              f"{scan_rank_ms:>14.1f}{select_ms:>11.1f}{scan_select_ms:>16.1f}")

    shuffled = keys[:]
    rng.shuffle(shuffled)
    treap = TreapMap(seed=1)
    for k in shuffled:
        treap[k] = k
    rank_ms, checksum = timed(lambda: sum(treap.rank(q) for q in queries))
    assert checksum == sum(queries)
    print(f"{'treap (v0.11)':<26}{treap.height:>5}{rank_ms:>10.1f}{'—':>14}"
          f"{'—':>11}{'—':>16}")

    print("\ngiá phía ghi: chèn 50.000 khóa ngẫu nhiên rồi xóa 25.000 (cây mới mỗi lần đo)")
    insert_keys = rng.sample(range(1_000_000), 50_000)
    delete_keys = insert_keys[:25_000]
    for t in (16, 64, 256, 1024):
        def churn(t=t):
            tree = BTreeMap(t)
            for k in insert_keys:
                tree[k] = k
            for k in delete_keys:
                tree.discard(k)
            return len(tree)

        ms, remaining = timed(churn)
        assert remaining == 25_000
        print(f"B-tree t={t:<6} chèn+xóa {ms:>8.1f} ms")

    print("\ntrộn ghi/đọc: 20.000 vòng (chèn 1 khóa mới + rank 1 khóa) trên cây bulk n=200.000")
    fresh = list(range(n, n + 20_000))
    for t in (64, 256):
        def mixed(t=t):
            tree = BTreeMap.bulk_load([(k, k) for k in keys], t)
            total = 0
            for k, q in zip(fresh, queries):
                tree[k] = k
                total += tree.rank(q)
            return total

        ms, checksum = timed(mixed)
        assert checksum == sum(queries)
        print(f"B-tree t={t:<6} trộn {ms:>8.1f} ms (gồm bulk-load)")


if __name__ == "__main__":
    main()
