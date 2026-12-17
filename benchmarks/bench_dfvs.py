"""Benchmark DFVS (mô phỏng arXiv:2612.23251): rào giai thừa đo bằng nút đệ quy.

Chạy: python benchmarks/bench_dfvs.py
"""

import math
import random
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from algo_playground.dfvs import (
    bidir_grid,
    brute_force_dfvs,
    bst_dfvs,
    core_vertices,
    cycle_packing_lb,
    disjoint_cycles,
    dp_dfvs,
    eades_dfvs,
    exact_min_dfvs,
    exponent_new,
    exponent_old,
    greedy_dfvs,
    hill_climb_greedy_trap,
    log_star,
    planted_hubs,
    random_digraph,
    tournament,
)


def section(title):
    print(f"\n=== {title} ===")


def main():
    section("1. Vòng rời nhau: bất đối xứng khả thi / thiếu một ngân sách")
    print(f"{'L':>3} {'c=k':>4} {'nút k-1':>10} {'nút k':>7} {'nút k-1 +LB':>12} {'nút k-1 +SCC':>13}")
    for length in (3, 4, 5, 6):
        for count in (4, 6):
            n, arcs = disjoint_cycles(length, count)
            _, nodes_no = bst_dfvs(n, arcs, count - 1)
            _, nodes_yes = bst_dfvs(n, arcs, count)
            _, nodes_lb = bst_dfvs(n, arcs, count - 1, use_lb=True)
            _, nodes_comp = bst_dfvs(n, arcs, count - 1, use_components=True)
            print(f"{length:>3} {count:>4} {nodes_no:>10,} {nodes_yes:>7} "
                  f"{nodes_lb:>12} {nodes_comp:>13}")

    section("2. Lưới hai chiều (= vertex cover) và tournament: nút dạng đóng")
    print(f"{'họ':>16} {'n':>4} {'k':>4} {'nút k-1':>10} {'dạng đóng':>10} {'greedy':>7} {'packLB':>7}")
    for rows, cols in ((3, 4), (4, 4), (4, 5), (5, 6)):
        n, arcs = bidir_grid(rows, cols)
        k, _, _ = exact_min_dfvs(n, arcs)
        _, nodes = bst_dfvs(n, arcs, k - 1)
        print(f"{'grid ' + str(rows) + 'x' + str(cols):>16} {n:>4} {k:>4} {nodes:>10,} "
              f"{2 ** k - 1:>10,} {len(greedy_dfvs(n, arcs)):>7} {cycle_packing_lb(n, arcs):>7}")
    rng = random.Random(3)
    for n in (12, 14, 16, 18):
        nn, arcs = tournament(n, rng)
        k, _ = dp_dfvs(nn, arcs)
        _, nodes = bst_dfvs(nn, arcs, k - 1, node_cap=400_000)
        print(f"{'tournament':>16} {n:>4} {k:>4} {nodes:>10,} "
              f"{(3 ** k - 1) // 2:>10,} {len(greedy_dfvs(nn, arcs)):>7} {cycle_packing_lb(nn, arcs):>7}")

    section("3. Ngẫu nhiên: chọn chu trình rẽ nhánh quyết định cây đệ quy")
    rng = random.Random(7)
    print(f"{'n':>4} {'p':>5} {'k mean':>7} {'nút DFS mean/max':>20} {'nút short mean/max':>20} {'nút short+LB mean':>18} {'greedy/OPT':>11} {'eades/OPT':>10}")
    for n, p in ((16, 0.25), (18, 0.2), (20, 0.2), (22, 0.15)):
        ks, dfs_nodes, short_nodes, lb_nodes, gr, er = [], [], [], [], [], []
        for _ in range(6):
            nn, arcs = random_digraph(n, p, rng)
            k, _ = brute_force_dfvs(nn, arcs)
            ks.append(k)
            dfs_nodes.append(bst_dfvs(nn, arcs, k - 1, mode="dfs")[1])
            short_nodes.append(bst_dfvs(nn, arcs, k - 1)[1])
            lb_nodes.append(bst_dfvs(nn, arcs, k - 1, use_lb=True)[1])
            gr.append(len(greedy_dfvs(nn, arcs)) / k)
            er.append(len(eades_dfvs(nn, arcs)[0]) / k)
        print(f"{n:>4} {p:>5} {statistics.mean(ks):>7.2f} "
              f"{statistics.mean(dfs_nodes):>12,.0f}/{max(dfs_nodes):<7,} "
              f"{statistics.mean(short_nodes):>12,.0f}/{max(short_nodes):<7,} "
              f"{statistics.mean(lb_nodes):>18,.0f} {statistics.mean(gr):>11.3f} {statistics.mean(er):>10.3f}")

    section("4. Planted hub: k nhỏ nhưng lõi = gần như toàn bộ đồ thị")
    rng = random.Random(7)
    print(f"{'k hub':>6} {'n':>4} {'OPT':>4} {'lõi':>5} {'nút k-1':>9} {'2^k-1':>7} {'greedy':>7} {'packLB':>7}")
    for k in (3, 4, 5, 6, 7):
        n, arcs = planted_hubs(40, k, 0.1, rng)
        k_opt, _, _ = exact_min_dfvs(n, arcs)
        _, nodes = bst_dfvs(n, arcs, k_opt - 1)
        print(f"{k:>6} {n:>4} {k_opt:>4} {len(core_vertices(n, arcs)):>5} {nodes:>9,} "
              f"{2 ** k_opt - 1:>7} {len(greedy_dfvs(n, arcs)):>7} {cycle_packing_lb(n, arcs):>7}")

    section("5. DP 2^n so BST: nút ít hơn chưa chắc nhanh hơn")
    rng = random.Random(3)
    print(f"{'họ':>16} {'n':>4} {'k':>4} {'BST nút':>10} {'BST ms':>9} {'DP trạng thái':>14} {'DP ms':>9}")
    cases = []
    for n in (16, 18, 20):
        cases.append((f"tournament",) + tournament(n, rng))
    cases.append(("grid 4x5",) + bidir_grid(4, 5))
    for name, n, arcs in cases:
        k, _ = dp_dfvs(n, arcs)
        t0 = time.perf_counter()
        _, nodes = bst_dfvs(n, arcs, k - 1, node_cap=2_000_000)
        t_bst = (time.perf_counter() - t0) * 1000
        t0 = time.perf_counter()
        dp_dfvs(n, arcs)
        t_dp = (time.perf_counter() - t0) * 1000
        print(f"{name:>16} {n:>4} {k:>4} {nodes:>10,} {t_bst:>9.1f} {2 ** n:>14,} {t_dp:>9.1f}")

    section("6. Bẫy greedy hill-climbing và heuristic trên tournament")
    ratio, k, g, arcs = hill_climb_greedy_trap()
    print(f"hill-climb n=12: OPT={k} greedy={g} tỉ lệ={ratio:.2f} m={len(arcs)}")
    rng = random.Random(9)
    for n in (14, 16, 18):
        nn, arcs = tournament(n, rng)
        k, _ = dp_dfvs(nn, arcs)
        eades, backward = eades_dfvs(nn, arcs)
        print(f"tournament n={n}: OPT={k} greedy={len(greedy_dfvs(nn, arcs))} "
              f"eades={len(eades)} (cung ngược {backward}) packLB={cycle_packing_lb(nn, arcs)}")

    section("7. Số mũ: rào giai thừa 4^k k! so 2^{k(1+log* k)} (hằng số ẩn = 1)")
    print(f"{'k':>5} {'log* k':>7} {'log2(4^k k!)':>13} {'k(1+log* k)':>12} {'tỉ lệ số mũ':>13} {'(k+1)! đoán thứ tự':>20}")
    for k in (5, 10, 15, 20, 30, 50, 100, 200):
        print(f"{k:>5} {log_star(k):>7} {exponent_old(k):>13.1f} {exponent_new(k):>12} "
              f"{exponent_old(k) / exponent_new(k):>13.2f} {math.factorial(k + 1):>20,}")


if __name__ == "__main__":
    main()
