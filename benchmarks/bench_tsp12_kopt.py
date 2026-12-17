"""Benchmark (1,2)-TSP k-Opt (mô phỏng arXiv:2612.22863).

Chạy: python benchmarks/bench_tsp12_kopt.py
"""

import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from algo_playground.tsp12_kopt import (  # noqa: E402
    band_graph,
    candidate_count,
    cheapest_insertion,
    complete_bipartite,
    cycle_graph,
    disjoint_cliques,
    escalate,
    greedy_edges,
    grid_graph,
    held_karp,
    hill_climb_trap,
    iterated_local_search,
    k_opt,
    lower_bounds,
    nearest_neighbor,
    or_opt,
    random_graph,
    random_tour,
    tour_cost,
)


def mean(xs):
    return sum(xs) / len(xs)


def part1_random_vs_oracle():
    print("== 1. G(12,p) ngẫu nhiên: k-Opt từ tour ngẫu nhiên vs Held-Karp ==")
    rng = random.Random(101)
    for p in (0.1, 0.2, 0.3, 0.5):
        cells = []
        for k in (2, 3, 4):
            ratios, evs = [], []
            for _ in range(24):
                adj = random_graph(12, p, rng)
                opt, _ = held_karp(adj)
                r = k_opt(adj, random_tour(12, rng), k)
                ratios.append(r.cost / opt)
                evs.append(r.evaluations)
            cells.append(f"k={k}: mean {mean(ratios):.4f} "
                         f"max {max(ratios):.4f} ev {mean(evs):,.0f}")
        print(f"  p={p}: " + " | ".join(cells))


def part2_planted_scaling():
    print("== 2. Chu trình trồng (OPT=n): cạnh 2 thừa t theo n, p ==")
    rng = random.Random(202)
    for n in (20, 30, 50):
        for p in (0.02, 0.05, 0.1):
            cells = []
            for k in (2, 3):
                if k == 3 and n == 50:
                    continue
                ts, evs = [], []
                trials = 30 if k == 2 else 15
                for _ in range(trials):
                    adj = random_graph(n, p, rng, planted_cycle=True)
                    r = k_opt(adj, random_tour(n, rng), k)
                    ts.append(r.cost - n)
                    evs.append(r.evaluations)
                cells.append(f"k={k}: t mean {mean(ts):.2f} max {max(ts)} "
                             f"tỉ lệ {1 + mean(ts) / n:.4f} "
                             f"ev {mean(evs):,.0f}")
            print(f"  n={n} p={p}: " + " | ".join(cells))


def part3_structured():
    print("== 3. Họ cấu trúc (n=20, 15 tour khởi đầu ngẫu nhiên) ==")
    rng = random.Random(303)
    fams = [("cycle", cycle_graph(20)), ("band w=2", band_graph(20, 2)),
            ("band w=3", band_graph(20, 3)), ("grid 4x5", grid_graph(4, 5)),
            ("K5,15", complete_bipartite(5, 15)),
            ("K10,10", complete_bipartite(10, 10)),
            ("cliques 7+7+6", disjoint_cliques([7, 7, 6]))]
    for name, adj in fams:
        lb = 20 + max(v for v in lower_bounds(adj).values() if v is not None)
        cells = []
        for k in (2, 3):
            cs = [k_opt(adj, random_tour(20, rng), k).cost
                  for _ in range(15)]
            cells.append(f"k={k} mean {mean(cs):.2f} max {max(cs)}")
        nn = [tour_cost(adj, nearest_neighbor(adj, rng.randrange(20), rng))
              for _ in range(15)]
        ge = [tour_cost(adj, greedy_edges(adj, rng)) for _ in range(15)]
        print(f"  {name}: cận dưới {lb} | " + " | ".join(cells)
              + f" | NN {mean(nn):.2f} greedy-cạnh {mean(ge):.2f}")


def part4_trap_hunt():
    print("== 4. Săn bẫy đối kháng (OPT=n cố định, hill-climbing) ==")
    for n, k, iters, restarts in [(10, 2, 300, 5), (12, 2, 300, 5),
                                  (15, 2, 250, 4), (20, 2, 200, 3),
                                  (12, 3, 150, 4), (15, 3, 120, 3),
                                  (12, 4, 50, 3)]:
        rng = random.Random(42 + n * 10 + k)
        best = None
        for _ in range(restarts):
            adj, start, res = hill_climb_trap(n, k, rng, iterations=iters)
            if best is None or res.cost > best.cost:
                best = res
        print(f"  n={n} k={k}: bẫy tệ nhất cost {best.cost} "
              f"tỉ lệ {best.cost / n:.4f} (t thừa {best.cost - n})")


def part5_neighborhood_cost():
    print("== 5. Giá lân cận: candidate/lượt, prune, first vs best ==")
    for n in (10, 20, 30, 50):
        print(f"  n={n}: candidate/lượt " + ", ".join(
            f"k={k}: {candidate_count(n, k):,}" for k in (2, 3, 4, 5)))
    rng = random.Random(505)
    for n, p, k in [(30, 0.05, 2), (30, 0.05, 3), (30, 0.3, 3),
                    (50, 0.05, 2), (20, 0.05, 4)]:
        fracs, evs = [], []
        for _ in range(8):
            adj = random_graph(n, p, rng, planted_cycle=True)
            r = k_opt(adj, random_tour(n, rng), k)
            fracs.append(r.evaluations / (r.passes * candidate_count(n, k)))
            evs.append(r.evaluations)
        print(f"  prune n={n} p={p} k={k}: xét {mean(fracs):.3f} "
              f"candidate/lượt, tổng ev {mean(evs):,.0f}")
    for n in (20, 30):
        stats = {}
        for _ in range(25):
            adj = random_graph(n, 0.05, rng, planted_cycle=True)
            t = random_tour(n, rng)
            runs = [("2opt-best", k_opt(adj, t, 2)),
                    ("2opt-first", k_opt(adj, t, 2, first_improvement=True)),
                    ("3opt-direct", k_opt(adj, t, 3)),
                    ("escalate2->3", escalate(adj, t, (2, 3))),
                    ("or-opt", or_opt(adj, t))]
            r2 = runs[0][1]
            combo = or_opt(adj, r2.tour)
            runs.append(("2opt+or-opt", type(combo)(
                combo.tour, combo.cost, combo.moves + r2.moves,
                combo.evaluations + r2.evaluations, 0)))
            for name, r in runs:
                stats.setdefault(name, []).append((r.cost - n,
                                                   r.evaluations))
        print(f"  n={n} p=0.05 trồng: " + " | ".join(
            f"{name} t={mean([x[0] for x in v]):.2f} "
            f"ev={mean([x[1] for x in v]):,.0f}"
            for name, v in stats.items()))


def part6_restarts_ils():
    print("== 6. Restart / ILS / escalate (n=30, p=0.05 trồng, OPT=30) ==")
    rng = random.Random(606)

    def restarts(adj, t):
        total_ev, best = 0, None
        for _ in range(10):
            r = k_opt(adj, random_tour(30, rng), 2, first_improvement=True)
            total_ev += r.evaluations
            if best is None or r.cost < best.cost:
                best = r
        return best.cost, total_ev

    methods = [
        ("2opt x1", lambda adj, t: (lambda r: (r.cost, r.evaluations))(
            k_opt(adj, t, 2))),
        ("2opt-first x10 restart", restarts),
        ("ILS double-bridge 30 vòng",
         lambda adj, t: (lambda r: (r.cost, r.evaluations))(
             iterated_local_search(adj, t, rng, rounds=30, k=2))),
        ("escalate 2->3", lambda adj, t: (lambda r: (r.cost, r.evaluations))(
            escalate(adj, t, (2, 3)))),
        ("3opt direct", lambda adj, t: (lambda r: (r.cost, r.evaluations))(
            k_opt(adj, t, 3))),
    ]
    for name, fn in methods:
        ts, evs = [], []
        for _ in range(20):
            adj = random_graph(30, 0.05, rng, planted_cycle=True)
            cost, ev = fn(adj, random_tour(30, rng))
            ts.append(cost - 30)
            evs.append(ev)
        print(f"  {name}: t mean {mean(ts):.2f} max {max(ts)} "
              f"ev {mean(evs):,.0f}")


def part7_heuristics_bounds():
    print("== 7. Heuristic dựng tour + cận dưới (n=14, vs Held-Karp) ==")
    rng = random.Random(707)
    for p in (0.05, 0.1, 0.2, 0.4):
        agg, gaps = {}, []
        for _ in range(50):
            adj = random_graph(14, p, rng)
            opt, _ = held_karp(adj)
            lb = 14 + max(v for v in lower_bounds(adj).values()
                          if v is not None)
            gaps.append(opt - lb)
            starts = {"NN": nearest_neighbor(adj, 0, rng),
                      "insert": cheapest_insertion(adj, rng),
                      "greedy-cạnh": greedy_edges(adj, rng),
                      "ngẫu nhiên": random_tour(14, rng)}
            for name, t in starts.items():
                agg.setdefault(name, []).append(tour_cost(adj, t) / opt)
                agg.setdefault(name + "+2opt", []).append(
                    k_opt(adj, t, 2).cost / opt)
        print(f"  p={p}: khoảng cận dưới mean {mean(gaps):.2f} "
              f"max {max(gaps)} | " + " ".join(
                  f"{name} {mean(v):.3f}" for name, v in agg.items()))


if __name__ == "__main__":
    t0 = time.time()
    part1_random_vs_oracle()
    part2_planted_scaling()
    part3_structured()
    part4_trap_hunt()
    part5_neighborhood_cost()
    part6_restarts_ils()
    part7_heuristics_bounds()
    print(f"(tổng {time.time() - t0:.1f} giây)")
