"""Benchmark RootedLinkCutTree (subtree aggregate, virtual children).

Baseline trung thực:
1. DFS tính lại cây con mỗi truy vấn trên adjacency/children set
   (link/cut O(1), truy vấn O(kích thước cây con)).
2. Leo parent cho path gốc->x trên cây tĩnh.
3. Euler tour tĩnh + Fenwick: cây cố định thì cây con là đoạn liên tục,
   tổng đoạn O(log n) với hằng số nhỏ — LCT chỉ đáng khi link/cut thật.
4. Star hub: builtins sum/min/max trên slice (vòng lặp C) tính lại mỗi lần.

Mọi kịch bản kiểm checksum hai bên bằng nhau trước khi báo thời gian.
Chạy: python benchmarks/bench_subtree_lct.py
"""

import random
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from algo_playground.link_cut_tree import RootedLinkCutTree
from algo_playground.range_query import FenwickTree


def median_time(fn, reps=3):
    times = []
    result = None
    for _ in range(reps):
        t0 = time.perf_counter()
        result = fn()
        times.append(time.perf_counter() - t0)
    return statistics.median(times) * 1000, result


def build_balanced(n, values):
    tree = RootedLinkCutTree(n, values)
    children = [[] for _ in range(n)]
    for i in range(1, n):
        p = (i - 1) // 2
        assert tree.link(i, p)
        children[p].append(i)
    return tree, children


def dfs_agg(children, values, x):
    total = 0
    mn = mx = values[x]
    size = 0
    stack = [x]
    while stack:
        y = stack.pop()
        v = values[y]
        total += v
        if v < mn:
            mn = v
        if v > mx:
            mx = v
        size += 1
        stack.extend(children[y])
    return total, mn, mx, size


def main():
    rng = random.Random(20261217)

    # --- 1. Truy vấn cây con trên cây cân bằng ---------------------------
    n = 20_000
    values = [rng.randint(-100, 100) for _ in range(n)]
    tree, children = build_balanced(n, values)
    # Hỏi các node gần gốc: cây con lớn, đúng ca DFS đau.
    queries = [rng.randrange(1000) for _ in range(2000)]

    def lct_queries():
        return sum(tree.subtree_aggregate(q).total for q in queries)

    def dfs_queries():
        return sum(dfs_agg(children, values, q)[0] for q in queries)

    t_lct, c1 = median_time(lct_queries)
    t_dfs, c2 = median_time(dfs_queries)
    assert c1 == c2
    print(f"[cây cân bằng n={n}] 2000 truy vấn cây con (node < 1000): "
          f"LCT {t_lct:.1f} ms vs DFS tính lại {t_dfs:.1f} ms "
          f"({t_dfs / t_lct:.1f}x)")

    # Điểm giao nhau theo độ sâu: cây con càng nhỏ DFS càng rẻ, LCT phẳng.
    for depth in (0, 2, 4, 6, 8, 10):
        lo, hi = 2**depth - 1, min(2**(depth + 1) - 1, n)
        qs = [rng.randrange(lo, hi) for _ in range(2000)]
        t_l, c_l = median_time(
            lambda qs=qs: sum(tree.subtree_aggregate(q).total for q in qs))
        t_d, c_d = median_time(
            lambda qs=qs: sum(dfs_agg(children, values, q)[0] for q in qs),
            reps=1)
        assert c_l == c_d
        size = tree.subtree_aggregate(qs[0]).size
        print(f"[độ sâu {depth}] cây con ~{size} đỉnh, 2000 truy vấn: "
              f"LCT {t_l:.1f} ms vs DFS {t_d:.1f} ms")

    # --- 2. Cây tĩnh: Euler tour + Fenwick (chỉ tổng) ---------------------
    tin = [0] * n
    tout = [0] * n
    order = []
    # DFS lặp ghi khoảng [tin, tout) cho từng cây con.
    stack = [(0, 0)]
    timer = 0
    while stack:
        x, state = stack.pop()
        if state == 0:
            tin[x] = timer
            timer += 1
            order.append(x)
            stack.append((x, 1))
            for c in reversed(children[x]):
                stack.append((c, 0))
        else:
            tout[x] = timer
    fenwick = FenwickTree([values[node] for node in order])

    def fenwick_queries():
        return sum(fenwick.range_sum(tin[q], tout[q]) for q in queries)

    t_fw, c3 = median_time(fenwick_queries)
    assert c3 == c1
    print(f"[cây tĩnh] cùng 2000 truy vấn tổng cây con: "
          f"Fenwick/Euler {t_fw:.1f} ms vs LCT {t_lct:.1f} ms "
          f"(Fenwick nhanh hơn {t_lct / t_fw:.1f}x, nhưng không link/cut được)")

    # set_value lá + hỏi tổng gốc: Fenwick point update vs LCT access.
    leaves = [rng.randrange(n // 2, n) for _ in range(2000)]

    def lct_update_query():
        s = 0
        for i, leaf in enumerate(leaves):
            tree.set_value(leaf, i)
            s += tree.subtree_aggregate(0).total
        return s

    def fenwick_update_query():
        s = 0
        cur = {}
        for i, leaf in enumerate(leaves):
            old = cur.get(leaf, values[leaf])
            fenwick.add(tin[leaf], i - old)
            cur[leaf] = i
            s += fenwick.range_sum(0, n)
        return s

    t_lct_u, c4 = median_time(lct_update_query, reps=1)
    t_fw_u, c5 = median_time(fenwick_update_query, reps=1)
    assert c4 == c5  # cùng dãy sửa lá, tổng gốc phải khớp từng bước
    print(f"[cây tĩnh] 2000 lần sửa lá + hỏi tổng gốc: "
          f"LCT {t_lct_u:.1f} ms vs Fenwick {t_fw_u:.1f} ms")

    # --- 3. Chuỗi dài: cây con + đường gốc->x -----------------------------
    n = 50_000
    values = [rng.randint(-100, 100) for _ in range(n)]
    chain = RootedLinkCutTree(n, values)
    for i in range(1, n):
        assert chain.link(i, i - 1)
    chain_children = [[i + 1] if i + 1 < n else [] for i in range(n)]
    queries = [rng.randrange(n // 2) for _ in range(2000)]

    def lct_chain():
        return sum(chain.subtree_aggregate(q).total for q in queries)

    def dfs_chain():
        return sum(dfs_agg(chain_children, values, q)[0] for q in queries)

    t_lct, c1 = median_time(lct_chain)
    t_dfs, c2 = median_time(dfs_chain, reps=1)
    assert c1 == c2
    print(f"[chuỗi n={n}] 2000 truy vấn cây con (nửa đầu): "
          f"LCT {t_lct:.1f} ms vs DFS {t_dfs:.1f} ms ({t_dfs / t_lct:.0f}x)")

    def lct_path():
        return sum(chain.path_to_root_aggregate(q).total for q in queries)

    def climb_path():
        s = 0
        for q in queries:
            s += sum(values[: q + 1])  # leo parent = slice C trên chuỗi
        return s

    t_lct, c1 = median_time(lct_path)
    t_climb, c2 = median_time(climb_path, reps=1)
    assert c1 == c2
    print(f"[chuỗi n={n}] 2000 truy vấn đường gốc->x: "
          f"LCT {t_lct:.1f} ms vs slice C {t_climb:.1f} ms")

    # --- 4. Rewire: cắt cây con, gắn chỗ khác, hỏi gốc --------------------
    n = 20_000
    values = [rng.randint(-100, 100) for _ in range(n)]
    cycles = 1000
    # Node 3 và 4 là hai cây con lớn của gốc cây cân bằng; luân phiên
    # cắt 3 gắn dưới 4 rồi cắt 3 gắn lại dưới 1... đơn giản hơn: cắt 3,
    # hỏi gốc, gắn lại dưới 1, hỏi gốc — mỗi vòng cây con ~n/4 di chuyển.
    rewire_tree, rewire_children = build_balanced(n, values)

    def lct_rewire():
        tree = rewire_tree
        s = 0
        for _ in range(cycles):
            assert tree.cut(3)
            s += tree.subtree_aggregate(0).total
            assert tree.link(3, 1)
            s += tree.subtree_aggregate(0).total
        return s

    def dfs_rewire():
        children = rewire_children
        s = 0
        for _ in range(cycles):
            children[1].remove(3)
            s += dfs_agg(children, values, 0)[0]
            children[1].append(3)
            s += dfs_agg(children, values, 0)[0]
        return s

    t_lct, c1 = median_time(lct_rewire, reps=1)
    t_dfs, c2 = median_time(dfs_rewire, reps=1)
    assert c1 == c2
    print(f"[rewire n={n}] {cycles} vòng cắt/gắn cây con ~n/4 + hỏi gốc: "
          f"LCT {t_lct:.1f} ms vs DFS {t_dfs:.1f} ms ({t_dfs / t_lct:.1f}x) "
          f"(không tính dựng cây)")

    # --- 5. Star hub: churn lá + hỏi aggregate hub -------------------------
    n = 20_000
    values = [0] + [rng.randint(-1000, 1000) for _ in range(n - 1)]
    star = RootedLinkCutTree(n, values)
    for leaf in range(1, n):
        assert star.link(leaf, 0)
    churn = [rng.randrange(1, n) for _ in range(2000)]
    vir_before = star.virtual_updates

    def lct_star():
        s = 0
        for leaf in churn:
            assert star.cut(leaf)
            s += star.subtree_aggregate(0).maximum
            assert star.link(leaf, 0)
            s += star.subtree_aggregate(0).maximum
        return s

    def builtin_star():
        vals = list(values)
        s = 0
        for leaf in churn:
            removed = vals[leaf]
            vals[leaf] = -10**9  # mô phỏng lá rời hub
            s += max(vals)
            vals[leaf] = removed
            s += max(vals)
        return s

    t_lct, c1 = median_time(lct_star, reps=1)
    t_bi, c2 = median_time(builtin_star, reps=1)
    assert c1 == c2
    print(f"[star n={n}] 2000 vòng cắt/gắn lá + hỏi max hub: "
          f"LCT {t_lct:.1f} ms vs max() slice C {t_bi:.1f} ms "
          f"({t_bi / t_lct:.1f}x); virtual_updates churn="
          f"{star.virtual_updates - vir_before}")


if __name__ == "__main__":
    main()
