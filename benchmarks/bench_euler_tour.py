"""Benchmark Euler Tour Tree vs BFS-mỗi-truy-vấn (adjacency).

Chạy: python benchmarks/bench_euler_tour.py
"""

import random
import statistics
import sys
import time
from collections import deque
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from algo_playground.euler_tour_tree import EulerTourTree


def median_ms(fn, repeats=3):
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        times.append((time.perf_counter() - start) * 1000)
    return statistics.median(times)


def random_tree_edges(n, rng):
    return [(v, rng.randrange(v)) for v in range(1, n)]


def bfs_component(adj, values, start):
    seen = {start}
    queue = deque([start])
    total = 0.0
    while queue:
        x = queue.popleft()
        total += values[x]
        for y in adj[x]:
            if y not in seen:
                seen.add(y)
                queue.append(y)
    return seen, total


def make_rewire_ops(n, cycles, rng):
    """Sinh trước chuỗi (cạnh cắt, cạnh nối mới) giữ nguyên cây khung."""
    adj = [set() for _ in range(n)]
    edges = random_tree_edges(n, rng)
    for u, v in edges:
        adj[u].add(v)
        adj[v].add(u)
    values = [1.0] * n
    ops = []
    edge_list = list(edges)
    for _ in range(cycles):
        i = rng.randrange(len(edge_list))
        u, v = edge_list[i]
        adj[u].discard(v)
        adj[v].discard(u)
        side_u, _ = bfs_component(adj, values, u)
        a = rng.choice(tuple(side_u))
        b = rng.randrange(n)
        while b in side_u:
            b = rng.randrange(n)
        adj[a].add(b)
        adj[b].add(a)
        edge_list[i] = (a, b)
        ops.append(((u, v), (a, b)))
    return edges, ops


def bench_rewire(n=5000, cycles=1000):
    rng = random.Random(42)
    edges, ops = make_rewire_ops(n, cycles, rng)
    values = [float(i % 97) for i in range(n)]

    def run_ett():
        ett = EulerTourTree(n, values, seed=1)
        for u, v in edges:
            ett.link(u, v)
        total = 0.0
        for (cu, cv), (lu, lv) in ops:
            total += ett.component(cu).total
            ett.cut(cu, cv)
            total += ett.component(cu).total
            ett.link(lu, lv)
        return total

    def run_bfs():
        adj = [set() for _ in range(n)]
        for u, v in edges:
            adj[u].add(v)
            adj[v].add(u)
        total = 0.0
        for (cu, cv), (lu, lv) in ops:
            total += bfs_component(adj, values, cu)[1]
            adj[cu].discard(cv)
            adj[cv].discard(cu)
            total += bfs_component(adj, values, cu)[1]
            adj[lu].add(lv)
            adj[lv].add(lu)
        return total

    assert run_ett() == run_bfs()
    ett_ms = median_ms(run_ett)
    bfs_ms = median_ms(run_bfs)
    print(f"rewire cây khung n={n}, {cycles} chu kỳ (hỏi tổng + cut + hỏi + link):")
    print(f"  Euler Tour Tree {ett_ms:9.1f} ms | BFS mỗi truy vấn {bfs_ms:9.1f} ms "
          f"| nhanh hơn {bfs_ms / ett_ms:.1f}x")


def bench_chain_query():
    print("truy vấn tổng thành phần trên chuỗi, 2.000 lần:")
    for n in (1000, 10000, 50000):
        values = [1.0] * n
        ett = EulerTourTree(n, values, seed=1)
        adj = [set() for _ in range(n)]
        for i in range(n - 1):
            ett.link(i, i + 1)
            adj[i].add(i + 1)
            adj[i + 1].add(i)
        rng = random.Random(0)
        queries = [rng.randrange(n) for _ in range(2000)]
        ett_ms = median_ms(lambda: sum(ett.component(q).total for q in queries))
        bfs_ms = median_ms(
            lambda: sum(bfs_component(adj, values, q)[1] for q in queries), repeats=1
        )
        print(f"  n={n:6d}: ETT {ett_ms:8.1f} ms | BFS {bfs_ms:9.1f} ms "
              f"| nhanh hơn {bfs_ms / ett_ms:.0f}x")


def bench_small_components(n=5000, comp=10, cycles=2000):
    """Nhiều thành phần nhỏ: BFS rẻ, hằng số treap có thể thua."""
    rng = random.Random(3)
    values = [1.0] * n
    edges = []
    for base in range(0, n, comp):
        for v in range(base + 1, min(base + comp, n)):
            edges.append((v, rng.randrange(base, v)))
    queries = [rng.randrange(n) for _ in range(cycles)]

    ett = EulerTourTree(n, values, seed=1)
    adj = [set() for _ in range(n)]
    for u, v in edges:
        ett.link(u, v)
        adj[u].add(v)
        adj[v].add(u)
    ett_ms = median_ms(lambda: sum(ett.component(q).total for q in queries))
    bfs_ms = median_ms(lambda: sum(bfs_component(adj, values, q)[1] for q in queries))
    print(f"thành phần nhỏ (~{comp} đỉnh), {cycles} truy vấn tổng:")
    print(f"  Euler Tour Tree {ett_ms:9.1f} ms | BFS {bfs_ms:9.1f} ms")


def bench_build(n=20000):
    rng = random.Random(5)
    edges = random_tree_edges(n, rng)
    ett_ms = median_ms(lambda: _build(n, edges))
    print(f"dựng cây khung n={n} bằng link: ETT {ett_ms:.1f} ms "
          f"({ett_ms * 1000 / n:.1f} us/link)")


def _build(n, edges):
    ett = EulerTourTree(n, seed=1)
    for u, v in edges:
        ett.link(u, v)
    return ett


if __name__ == "__main__":
    bench_rewire()
    bench_chain_query()
    bench_small_components()
    bench_build()
