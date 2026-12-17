"""Benchmark graphic TSP subcubic / mốc 17/13 (mô phỏng arXiv:2612.25813).

Chạy: python benchmarks/bench_graphic_tsp.py
"""

import random
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from algo_playground.graphic_tsp import (  # noqa: E402
    RATIO_PAPER,
    binary_tree,
    bridges,
    christofides_metric,
    cube,
    cubic_cactus,
    cubic_with_bridge,
    dfs_tree_walk,
    distances,
    edges_of,
    generalized_petersen,
    hill_climb_worst,
    ladder,
    lower_bound_bridges,
    mobius_ladder,
    nn_2opt,
    oracle_dp,
    petersen,
    random_cubic,
    random_subcubic,
    random_tree_tjoin,
    spanning_tree,
    subdivided,
    tree_tjoin,
    utility_k33,
)


def fmt(vals):
    over = sum(v > RATIO_PAPER for v in vals) / len(vals)
    return (f"mean {statistics.mean(vals):.3f} max {max(vals):.3f} "
            f">17/13 {over:.2f}")


def part1_structured(rng):
    print("== 1. Họ cấu trúc: OPT và heuristic ==")
    fams = [
        ("Petersen", petersen()),
        ("GP(7,2)", generalized_petersen(7, 2)),
        ("GP(8,3)", generalized_petersen(8, 3)),
        ("GP(9,2)", generalized_petersen(9, 2)),
        ("cube Q3", cube()),
        ("K3,3", utility_k33()),
        ("Mobius ladder 20", mobius_ladder(10)),
        ("ladder 2x7", ladder(7)),
        ("cactus 5 tam giac", cubic_cactus(5)),
        ("cay nhi phan depth3", binary_tree(3)),
        ("2xPetersen noi cau", cubic_with_bridge(edges_of(petersen()), 10)),
        ("2xcube noi cau", cubic_with_bridge(edges_of(cube()), 8)),
        ("Petersen subdiv s=1", subdivided(petersen(), 1)),
    ]
    print(f"{'ho':24s} {'n':>3s} {'OPT':>4s} {'OPT/n':>6s} {'cau':>3s} "
          f"{'LB':>3s} {'DFSx2':>5s} {'treeDFS':>7s} {'treeBFS':>7s} "
          f"{'Christ':>6s} {'NN2opt':>6s} {'rand50':>6s}")
    for name, g in fams:
        n = len(g)
        opt, _ = oracle_dp(g)
        dist = distances(g)
        dfs = len(dfs_tree_walk(g)) - 1
        tdfs, _ = tree_tjoin(g, spanning_tree(g, "dfs"), dist)
        tbfs, _ = tree_tjoin(g, spanning_tree(g, "bfs"), dist)
        christ, _ = christofides_metric(g, dist)
        nn, _ = nn_2opt(g, dist)
        best, _, _ = random_tree_tjoin(g, 50, rng, dist)
        print(f"{name:24s} {n:3d} {opt:4d} {opt / n:6.3f} "
              f"{len(bridges(g)):3d} {lower_bound_bridges(g):3d} {dfs:5d} "
              f"{tdfs:7d} {tbfs:7d} {christ:6d} {nn:6d} {best:6d}")


def part2_random_cubic(rng):
    print("\n== 2. Cubic ngau nhien: ti le heuristic/OPT (60 instance/co) ==")
    for n in (10, 12, 14, 16):
        ratios = {k: [] for k in
                  ("dfs", "treeDFS", "treeBFS", "christ", "nn", "rand50")}
        ham = 0
        opt_max = 0
        for _ in range(60):
            g = random_cubic(n, rng)
            opt, _ = oracle_dp(g)
            ham += opt == n
            opt_max = max(opt_max, opt)
            dist = distances(g)
            ratios["dfs"].append((len(dfs_tree_walk(g)) - 1) / opt)
            ratios["treeDFS"].append(
                tree_tjoin(g, spanning_tree(g, "dfs"), dist)[0] / opt)
            ratios["treeBFS"].append(
                tree_tjoin(g, spanning_tree(g, "bfs"), dist)[0] / opt)
            ratios["christ"].append(christofides_metric(g, dist)[0] / opt)
            ratios["nn"].append(nn_2opt(g, dist)[0] / opt)
            ratios["rand50"].append(random_tree_tjoin(g, 50, rng, dist)[0] / opt)
        print(f"n={n} Hamiltonian {ham}/60 OPTmax={opt_max}")
        for k, vals in ratios.items():
            print(f"  {k:8s} {fmt(vals)}")


def part3_subcubic(rng):
    print("\n== 3. Subcubic ngau nhien n=14: OPT/n, khoang cach can cau ==")
    for extra in (0.0, 0.3, 1.0):
        opt_n, gaps = [], []
        ratios = {k: [] for k in ("dfs", "christ", "nn", "rand50")}
        for _ in range(40):
            g = random_subcubic(14, rng, extra_prob=extra)
            opt, _ = oracle_dp(g)
            dist = distances(g)
            opt_n.append(opt / 14)
            gaps.append(opt - lower_bound_bridges(g))
            ratios["dfs"].append((len(dfs_tree_walk(g)) - 1) / opt)
            ratios["christ"].append(christofides_metric(g, dist)[0] / opt)
            ratios["nn"].append(nn_2opt(g, dist)[0] / opt)
            ratios["rand50"].append(random_tree_tjoin(g, 50, rng, dist)[0] / opt)
        print(f"extra={extra}: OPT/n mean {statistics.mean(opt_n):.3f} "
              f"max {max(opt_n):.3f}; OPT-LB mean {statistics.mean(gaps):.2f} "
              f"max {max(gaps)}")
        for k, vals in ratios.items():
            print(f"  {k:8s} {fmt(vals)}")


def part4_tree_choice(rng):
    print("\n== 4. Chon cay khung cho tree+T-join ==")
    for method in ("dfs", "prim", "wilson"):
        vals = []
        for _ in range(30):
            g = random_cubic(16, rng)
            dist = distances(g)
            _, mean, _ = random_tree_tjoin(g, 20, rng, dist, method=method)
            vals.append(mean / 16)
        print(f"  cay don {method:7s} mean/n {statistics.mean(vals):.3f}")
    for n in (16, 20):
        for k in (1, 5, 20, 100, 500):
            vals = []
            for _ in range(20):
                g = random_cubic(n, rng)
                dist = distances(g)
                best, _, _ = random_tree_tjoin(g, k, rng, dist)
                vals.append(best / n)
            print(f"  best-of-{k:<4d} n={n} best/n mean "
                  f"{statistics.mean(vals):.3f} max {max(vals):.3f}")


def part5_traps():
    print("\n== 5. Hill-climbing san worst-case cubic bridgeless n=14 ==")
    for objective in ("opt", "nn", "christofides", "tree_dfs"):
        rows = []
        for seed in range(3):
            g, val, hist = hill_climb_worst(
                14, random.Random(50 + seed), iters=200, objective=objective)
            opt, _ = oracle_dp(g)
            rows.append(f"seed{seed}: {hist[0]}->{val} (OPT={opt}, "
                        f"ti le {val / opt:.3f})")
        print(f"  {objective:12s} " + "; ".join(rows))
    for n in (10, 12):
        best = 0
        for seed in range(3):
            _, opt, _ = hill_climb_worst(
                n, random.Random(100 + seed), iters=200)
            best = max(best, opt)
        print(f"  OPT lon nhat tim duoc n={n}: {best} (OPT/n={best / n:.3f})")


def part6_bridges_subdivision():
    print("\n== 6. Cau, cactus, subdivision: OPT/n tien toi dau ==")
    for t in (1, 2, 3, 4, 5, 6):
        g = cubic_cactus(t)
        opt, _ = oracle_dp(g)
        print(f"  cactus t={t} n={len(g)} OPT={opt} (=5t-2) "
              f"LB={lower_bound_bridges(g)} OPT/n={opt / len(g):.3f}")
    # Petersen subdivide s lan: walk toi uu goc dung 11 luot qua canh,
    # phai tham dinh subdivision tren 5 canh con lai bang detour di-ve.
    # Do dai construction = (s+1)*11 + 2s*5 = 11 + 21s, n = 10 + 15s;
    # oracle xac nhan chat tai s=1 (32). Ti le tien toi 21/15 = 1,4.
    for s in (0, 1, 2, 4, 8, 20):
        n = 10 + 15 * s
        length = 11 + 21 * s
        tag = " (oracle xac nhan)" if s <= 1 else " (construction)"
        print(f"  Petersen subdiv s={s:<2d} n={n:<4d} walk={length:<4d} "
              f"ti le={length / n:.3f}{tag}")


def part7_scaling(rng):
    print("\n== 7. Quy mo lon cubic ngau nhien (OPT=n gan nhu chac chan) ==")
    for n in (50, 100, 200, 400):
        g = random_cubic(n, rng)
        dist = distances(g)
        t0 = time.time()
        christ, _ = christofides_metric(g, dist)
        t1 = time.time()
        nn, _ = nn_2opt(g, dist, starts=[0])
        t2 = time.time()
        tdfs, _ = tree_tjoin(g, spanning_tree(g, "dfs"), dist)
        t3 = time.time()
        best, _, _ = random_tree_tjoin(g, 20, rng, dist)
        t4 = time.time()
        print(f"  n={n:<4d} Christ {christ} ({christ / n:.3f}, {t1 - t0:.2f}s) "
              f"NN1start {nn} ({nn / n:.3f}, {t2 - t1:.2f}s) "
              f"treeDFS {tdfs} ({tdfs / n:.3f}, {t3 - t2:.2f}s) "
              f"rand20 {best} ({best / n:.3f}, {t4 - t3:.2f}s)")


def main():
    rng = random.Random(20261218)
    t0 = time.time()
    part1_structured(rng)
    part2_random_cubic(rng)
    part3_subcubic(rng)
    part4_tree_choice(rng)
    part5_traps()
    part6_bridges_subdivision()
    part7_scaling(rng)
    print(f"\nTong thoi gian: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
