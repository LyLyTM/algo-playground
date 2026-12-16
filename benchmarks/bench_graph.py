"""Benchmark đường ngắn nhất: số đỉnh mở (phần việc thật) + thời gian.

Chạy: python benchmarks/bench_graph.py
Seed cố định; thời gian là trung vị các lần chạy ghi trong từng mục.
"""

import random
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from algo_playground import (
    a_star,
    bellman_ford,
    bidirectional_dijkstra,
    dijkstra,
    zero_one_bfs,
)


def timed(fn, repeats=5):
    times = []
    result = None
    for _ in range(repeats):
        start = time.perf_counter()
        result = fn()
        times.append((time.perf_counter() - start) * 1000)
    return result, statistics.median(times)


def grid(rows, cols, walls=(), weight=None):
    walls = set(walls)
    graph = {}
    for r in range(rows):
        for c in range(cols):
            if (r, c) in walls:
                continue
            edges = []
            for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                nb = (r + dr, c + dc)
                if 0 <= nb[0] < rows and 0 <= nb[1] < cols and nb not in walls:
                    edges.append((nb, weight(r, c, nb) if weight else 1))
            graph[(r, c)] = edges
    return graph


def manhattan(target):
    return lambda n: abs(n[0] - target[0]) + abs(n[1] - target[1])


def report_grid(label, graph, source, target):
    dij, t_dij = timed(lambda: dijkstra(graph, source, target=target))
    ast, t_ast = timed(lambda: a_star(graph, source, target, manhattan(target)))
    bid, t_bid = timed(lambda: bidirectional_dijkstra(graph, source, target))
    assert dij.distances[target] == ast.cost == bid.cost
    print(f"\n{label} (chi phí tối ưu {ast.cost:g})")
    print(f"  Dijkstra dừng sớm : mở {dij.expanded:>7,} đỉnh, {t_dij:7.1f} ms")
    print(f"  A* Manhattan      : mở {ast.expanded:>7,} đỉnh, {t_ast:7.1f} ms")
    print(f"  Dijkstra hai chiều: mở {bid.expanded:>7,} đỉnh, {t_bid:7.1f} ms")


def main():
    # 1) Lưới mở 200x200, góc tới góc: heuristic hoàn hảo.
    report_grid("Lưới mở 200x200, (0,0) -> (199,199)",
                grid(200, 200), (0, 0), (199, 199))

    # 2) Tường chắn có khe ở xa: heuristic bị đánh lừa, phải đi vòng.
    walls = {(r, 100) for r in range(190)}
    report_grid("Lưới 200x200, tường cột 100 (khe ở hàng 190+), (0,0) -> (0,199)",
                grid(200, 200, walls), (0, 0), (0, 199))

    # 3) Đồ thị thưa ngẫu nhiên, một cặp nguồn-đích xa nhau.
    rng = random.Random(20261217)
    n, graph = 20_000, {i: [] for i in range(20_000)}
    for u in range(n - 1):  # xương sống để chắc chắn liên thông
        w = rng.randint(1, 10)
        graph[u].append((u + 1, w))
        graph[u + 1].append((u, w))
    for _ in range(60_000):
        u, v = rng.randrange(n), rng.randrange(n)
        if u != v:
            w = rng.randint(1, 10)
            graph[u].append((v, w))
            graph[v].append((u, w))
    dij, t_dij = timed(lambda: dijkstra(graph, 0, target=n - 1), repeats=3)
    bid, t_bid = timed(lambda: bidirectional_dijkstra(graph, 0, n - 1), repeats=3)
    assert dij.distances[n - 1] == bid.cost
    print(f"\nĐồ thị thưa ngẫu nhiên n=20.000, ~{sum(len(e) for e in graph.values()):,} cạnh có hướng, 0 -> {n - 1} (chi phí {bid.cost:g})")
    print(f"  Dijkstra dừng sớm : mở {dij.expanded:>7,} đỉnh, {t_dij:7.1f} ms")
    print(f"  Dijkstra hai chiều: mở {bid.expanded:>7,} đỉnh, {t_bid:7.1f} ms")

    # 4) Trọng số 0/1 trên lưới 300x300: deque vs heap.
    rng = random.Random(42)
    w01 = {(r, c): rng.randint(0, 1) for r in range(300) for c in range(300)}
    g01 = grid(300, 300, weight=lambda r, c, nb: w01[nb])
    zo, t_zo = timed(lambda: zero_one_bfs(g01, (0, 0)), repeats=3)
    dj, t_dj = timed(lambda: dijkstra(g01, (0, 0)), repeats=3)
    assert zo.distances == dj.distances
    print("\nLưới 300x300 trọng số 0/1, một nguồn tới mọi đỉnh")
    print(f"  0-1 BFS (deque): {t_zo:7.1f} ms")
    print(f"  Dijkstra (heap): {t_dj:7.1f} ms")

    # 5) Bellman-Ford vs Dijkstra: giá của việc nhận trọng số âm.
    rng = random.Random(5)
    n = 400
    dense = {i: [] for i in range(n)}
    for u in range(n):
        for v in range(n):
            if u != v and rng.random() < 0.05:
                dense[u].append((v, rng.randint(0, 20)))
    _, t_bf = timed(lambda: bellman_ford(dense, 0), repeats=3)
    _, t_dj2 = timed(lambda: dijkstra(dense, 0), repeats=3)
    print(f"\nĐồ thị n=400, mật độ 5% (~{sum(len(e) for e in dense.values()):,} cạnh), một nguồn")
    print(f"  Bellman-Ford: {t_bf:7.1f} ms")
    print(f"  Dijkstra    : {t_dj2:7.1f} ms")


if __name__ == "__main__":
    main()
