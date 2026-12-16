"""Benchmark MST: Kruskal vs Prim vs Borůvka theo mật độ đồ thị.

Chạy: python benchmarks/bench_mst.py
Trung vị 5 lần, seed cố định. Số tuyệt đối tùy máy — đọc tỉ lệ.
"""

import random
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from algo_playground.mst import MSTStats, boruvka, kruskal, prim

ALGOS = [("Kruskal", kruskal), ("Prim", prim), ("Borůvka", boruvka)]


def gen_sparse(n, m, rng):
    edges = [(i, i + 1, rng.randint(1, 1000)) for i in range(n - 1)]
    while len(edges) < m:
        u, v = rng.randrange(n), rng.randrange(n)
        if u != v:
            edges.append((u, v, rng.randint(1, 1000)))
    return edges


def gen_dense(n, rng):
    return [(i, j, rng.randint(1, 1000))
            for i in range(n) for j in range(i + 1, n)]


def gen_euclidean(n, rng):
    pts = [(rng.random(), rng.random()) for _ in range(n)]
    return [(i, j, ((pts[i][0] - pts[j][0]) ** 2 +
                    (pts[i][1] - pts[j][1]) ** 2) ** 0.5)
            for i in range(n) for j in range(i + 1, n)]


def bench(label, n, edges):
    print(f"\n{label}: n={n}, E={len(edges)}")
    totals = set()
    for name, algo in ALGOS:
        times = []
        stats = MSTStats()
        for _ in range(5):
            stats = MSTStats()
            t0 = time.perf_counter()
            result = algo(n, edges, stats=stats)
            times.append((time.perf_counter() - t0) * 1000)
        totals.add(round(result.total_weight, 6))
        extra = (f"phases={stats.phases}" if name == "Borůvka"
                 else f"pushes={stats.heap_pushes}" if name == "Prim"
                 else f"examined={stats.edges_examined}")
        print(f"  {name:8s} {statistics.median(times):8.1f} ms  "
              f"total={result.total_weight:.1f}  {extra}")
    assert len(totals) == 1, f"ba thuật toán lệch tổng: {totals}"


def main():
    rng = random.Random(2026)
    bench("Thưa (E=4n)", 5000, gen_sparse(5000, 20000, rng))
    bench("Vừa (E=40n)", 2000, gen_sparse(2000, 80000, rng))
    bench("Dày đầy đủ", 700, gen_dense(700, rng))
    bench("Euclid đầy đủ", 700, gen_euclidean(700, rng))
    # Cạnh rẻ nối sẵn cây + núi cạnh nặng: Kruskal dừng sớm.
    n = 2000
    edges = [(i, i + 1, 1) for i in range(n - 1)]
    edges += [(rng.randrange(n), rng.randrange(n), 10000)
              for _ in range(200000)]
    bench("Cây rẻ + 200k cạnh nặng", n, edges)


if __name__ == "__main__":
    main()
