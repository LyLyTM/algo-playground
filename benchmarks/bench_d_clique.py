"""Benchmark d-clique unit disk / ball floor(d/2) (mô phỏng arXiv:2612.23285).

Chạy: python benchmarks/bench_d_clique.py
"""

import math
import random
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from algo_playground.d_clique import (  # noqa: E402
    PAPER_EVEN,
    PAPER_ODD,
    adjacency_from_points,
    all_pairs_dist,
    best_ball,
    ceil_ball_prune,
    coloring_upper_bound,
    exact_max_d_clique,
    greedy_from_each,
    hill_climb_ratio,
    planted_d_clique,
    points_clusters,
    points_grid,
    points_line,
    points_ring,
    points_uniform,
    projective_plane_graph,
    two_ball,
    two_cluster_bridge,
)


def dist_of(points):
    return all_pairs_dist(adjacency_from_points(points))


def sizes(dist, d):
    opt, _ = exact_max_d_clique(dist, d)
    b, _ = best_ball(dist, d)
    tb, _ = two_ball(dist, d)
    g = greedy_from_each(dist, d)
    cp = ceil_ball_prune(dist, d)
    return len(opt), len(b), len(tb), len(g), len(cp)


def main():
    print("== 1. Bẫy hai cụm: chẵn tỉ lệ 1, lẻ tiến tới 2 ==")
    for d in range(2, 8):
        row = []
        for k in (5, 20, 60):
            dist = dist_of(two_cluster_bridge(random.Random(k), k, d))
            o, b, tb, g, cp = sizes(dist, d)
            row.append(f"k={k}: OPT={o} ball={b} r={o / b:.3f} "
                       f"two={tb} greedy={g} ceil={cp}")
        print(f"d={d} " + " | ".join(row))

    print("\n== 2. Ngẫu nhiên đều n=40: tỉ lệ theo mật độ và d (12 lần) ==")
    for side in (2.0, 3.0, 4.5, 7.0):
        for d in (2, 3, 4, 5):
            rb, rt, rg, rc, cert = [], [], [], [], []
            for t in range(12):
                dist = dist_of(points_uniform(random.Random(1000 + t), 40, side))
                o, b, tb, g, cp = sizes(dist, d)
                rb.append(o / b)
                rt.append(o / tb)
                rg.append(o / g)
                rc.append(o / cp)
                cert.append(coloring_upper_bound(dist, d) / b)
            print(f"side={side} d={d} ball mean={statistics.mean(rb):.3f} "
                   f"max={max(rb):.3f} two={statistics.mean(rt):.3f}/"
                   f"{max(rt):.3f} greedy={statistics.mean(rg):.3f}/"
                   f"{max(rg):.3f} ceil={statistics.mean(rc):.3f}/"
                   f"{max(rc):.3f} certUB/ball={statistics.mean(cert):.3f}")

    print("\n== 3. Họ cấu trúc: vòng/lưới/đường/cụm/trồng ==")
    rng = random.Random(7)
    fams = [
        ("ring r=0.8 n=36", points_ring(rng, 36, 0.8)),
        ("ring r=1.0 n=60", points_ring(rng, 60, 1.0)),
        ("ring r=1.5 n=60", points_ring(rng, 60, 1.5)),
        ("grid 7x7 sp=0.9", points_grid(rng, 7, 0.9)),
        ("grid 7x7 sp=0.6", points_grid(rng, 7, 0.6)),
        ("line n=40", points_line(40)),
        ("clusters4", points_clusters(random.Random(3), 48,
                                      [(0, 0), (3, 0), (0, 3), (3, 3)], 0.35)),
        ("planted k=18 noise=25", planted_d_clique(random.Random(5), 18, 25, 5.0)),
    ]
    for name, pts in fams:
        dist = dist_of(pts)
        for d in (2, 3, 4):
            o, b, tb, g, cp = sizes(dist, d)
            ub = coloring_upper_bound(dist, d)
            print(f"{name} d={d} OPT={o} ball={b} r={o / b:.3f} two={tb} "
                   f"greedy={g} ceil={cp} UB={ub}")

    print("\n== 4. Săn đối kháng hill-climbing tọa độ (n=24, 2 hạt, 200 bước) ==")
    for d in (2, 3, 4, 5):
        best = 0.0
        for s in range(2):
            found, _, _ = hill_climb_ratio(random.Random(50 + s), 24, d, 2.5, 200)
            best = max(best, found)
        paper = PAPER_EVEN if d % 2 == 0 else PAPER_ODD
        print(f"d={d} tỉ lệ xấu nhất tìm được={best:.3f} (mốc paper {paper})")

    print("\n== 5. Cụm trên vòng: ball thua ở đâu, greedy gỡ ==")
    for K in (4, 5, 6, 8):
        for R in (0.7, 1.0, 1.4):
            centers = [(R * math.cos(2 * math.pi * i / K),
                        R * math.sin(2 * math.pi * i / K)) for i in range(K)]
            dist = dist_of(points_clusters(random.Random(2), K * 10, centers, 0.05))
            row = []
            for d in (2, 3, 4):
                o, b, tb, g, cp = sizes(dist, d)
                row.append(f"d{d}: ball r={o / b:.2f} two r={o / tb:.2f} "
                           f"greedy r={o / g:.2f}")
            print(f"K={K} R={R} " + " | ".join(row))

    print("\n== 6. Đồ thị tổng quát: mặt phẳng xạ ảnh, tỉ lệ ~ sqrt(n) ==")
    for q in (2, 3, 5, 7, 11):
        adj, m = projective_plane_graph(q)
        dist = all_pairs_dist(adj)
        o, b, tb, g, cp = sizes(dist, 2)
        ub = coloring_upper_bound(dist, 2)
        print(f"q={q} n={2 * m} OPT={o} ball={b} r={o / b:.3f} "
               f"sqrt(n)={math.sqrt(2 * m):.2f} greedy={g} ceil={cp} UB={ub}")

    print("\n== 7. Scaling: ball/two-ball rẻ, greedy-from-each đắt ==")
    for n, side in ((200, 6.0), (800, 12.0), (3200, 24.0)):
        pts = points_uniform(random.Random(9), n, side)
        t0 = time.time()
        adj = adjacency_from_points(pts)
        t_adj = time.time() - t0
        t0 = time.time()
        dist = all_pairs_dist(adj)
        t_dist = time.time() - t0
        for d in (3, 4):
            t0 = time.time()
            b, _ = best_ball(dist, d)
            t_ball = time.time() - t0
            t0 = time.time()
            tb, pairs = two_ball(dist, d)
            t_two = time.time() - t0
            if n <= 800:
                t0 = time.time()
                g = greedy_from_each(dist, d)
                t_g = time.time() - t0
                gtxt = f"greedy={len(g)} {t_g:.2f}s"
            else:
                gtxt = "greedy bỏ qua (quá đắt ở n này)"
            print(f"n={n} d={d} adj={t_adj:.2f}s dist={t_dist:.2f}s "
                   f"ball={len(b)} {t_ball * 1000:.0f}ms two={len(tb)} "
                   f"pairs={pairs} {t_two * 1000:.0f}ms {gtxt}")


if __name__ == "__main__":
    main()
