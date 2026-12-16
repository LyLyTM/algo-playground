"""Benchmark Link-Cut Tree vs hai baseline trung thực.

1. Adjacency + BFS mỗi truy vấn: động thật (link/cut O(1) trên set kề)
   nhưng connected/path phải BFS O(n).
2. Leo parent trên cây tĩnh có gốc: không link/cut/reroot được, nhưng
   vòng lặp đơn giản — trên cây cân bằng nó có thể thắng LCT.

Mọi kịch bản kiểm checksum hai bên bằng nhau trước khi báo thời gian.
Chạy: python benchmarks/bench_link_cut.py
"""

import random
import statistics
import sys
import time
from collections import deque
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from algo_playground.link_cut_tree import LinkCutTree


def median_time(fn, reps=3):
    times = []
    result = None
    for _ in range(reps):
        t0 = time.perf_counter()
        result = fn()
        times.append(time.perf_counter() - t0)
    return statistics.median(times) * 1000, result


class NaiveForest:
    """Adjacency set + BFS: baseline động naive."""

    def __init__(self, n, values):
        self.adj = [set() for _ in range(n)]
        self.values = values
        self.edges = set()

    def _path(self, u, v):
        prev = {u: -1}
        dq = deque([u])
        while dq:
            x = dq.popleft()
            if x == v:
                break
            for y in self.adj[x]:
                if y not in prev:
                    prev[y] = x
                    dq.append(y)
        if v not in prev:
            return None
        out, x = [], v
        while x != -1:
            out.append(x)
            x = prev[x]
        return out

    def connected(self, u, v):
        return u == v or self._path(u, v) is not None

    def link(self, u, v):
        if u == v or self.connected(u, v):
            return False
        self.adj[u].add(v)
        self.adj[v].add(u)
        self.edges.add((min(u, v), max(u, v)))
        return True

    def cut(self, u, v):
        key = (min(u, v), max(u, v))
        if key not in self.edges:
            return False
        self.adj[u].discard(v)
        self.adj[v].discard(u)
        self.edges.discard(key)
        return True

    def path_total(self, u, v):
        path = self._path(u, v)
        return None if path is None else sum(self.values[x] for x in path)


def climb_total(parent, depth, values, u, v):
    """Tổng đường đi bằng leo parent (cây tĩnh, gốc cố định)."""
    total = 0
    while depth[u] > depth[v]:
        total += values[u]
        u = parent[u]
    while depth[v] > depth[u]:
        total += values[v]
        v = parent[v]
    while u != v:
        total += values[u] + values[v]
        u, v = parent[u], parent[v]
    return total + values[u]


def bench_chain():
    print("== Chuỗi (path graph): truy vấn đường ngẫu nhiên ==")
    rng = random.Random(1)
    n, q = 20_000, 500
    values = [rng.randint(0, 100) for _ in range(n)]
    queries = [(rng.randrange(n), rng.randrange(n)) for _ in range(q)]
    parent = [-1] + list(range(n - 1))
    depth = list(range(n))

    def build_lct():
        lct = LinkCutTree(n, values)
        for i in range(n - 1):
            lct.link(i, i + 1)
        return lct

    t_build, lct = median_time(build_lct)
    sum(lct.path_aggregate(u, v).total for u, v in queries)  # warmup splay
    rot0, sw0 = lct.rotations, lct.path_switches
    t_lct, chk_lct = median_time(
        lambda: sum(lct.path_aggregate(u, v).total for u, v in queries))
    rot = (lct.rotations - rot0) / (3 * q)
    sw = (lct.path_switches - sw0) / (3 * q)
    t_climb, chk_climb = median_time(
        lambda: sum(climb_total(parent, depth, values, u, v)
                    for u, v in queries))
    assert chk_lct == chk_climb
    print(f"n={n}, {q} truy vấn, độ dài đường TB ~{n // 3}")
    print(f"  dựng chuỗi bằng link:        {t_build:9.1f} ms")
    print(f"  LCT path_aggregate:           {t_lct:9.1f} ms"
          f"  ({rot:.1f} rotation, {sw:.1f} path-switch / truy vấn)")
    print(f"  leo parent (tĩnh):            {t_climb:9.1f} ms"
          f"  -> LCT nhanh hơn {t_climb / t_lct:.1f}x")
    print("  (chuỗi tĩnh còn có prefix-sum O(1); LCT thắng ở chỗ link/cut được)")


def bench_balanced():
    print("\n== Cây nhị phân cân bằng: nơi leo parent mạnh nhất ==")
    rng = random.Random(2)
    n, q = 32_767, 5_000
    values = [rng.randint(0, 100) for _ in range(n)]
    parent = [-1] + [(i - 1) // 2 for i in range(1, n)]
    depth = [0] * n
    for i in range(1, n):
        depth[i] = depth[parent[i]] + 1
    queries = [(rng.randrange(n), rng.randrange(n)) for _ in range(q)]

    lct = LinkCutTree(n, values)
    for i in range(1, n):
        lct.link(i, parent[i])
    t_lct, chk_lct = median_time(
        lambda: sum(lct.path_aggregate(u, v).total for u, v in queries))
    t_climb, chk_climb = median_time(
        lambda: sum(climb_total(parent, depth, values, u, v)
                    for u, v in queries))
    assert chk_lct == chk_climb
    print(f"n={n}, {q} truy vấn, đường dài ~{2 * depth[-1]} đỉnh")
    print(f"  LCT path_aggregate:           {t_lct:9.1f} ms")
    print(f"  leo parent (tĩnh):            {t_climb:9.1f} ms"
          f"  -> leo parent nhanh hơn {t_lct / t_climb:.1f}x"
          " (đường ngắn, hằng số splay thua vòng lặp đơn giản)")


def bench_dynamic_mix():
    print("\n== Rừng động online: trộn link/cut/connected/path ==")
    rng = random.Random(3)
    n, ops_count = 5_000, 20_000
    values = [rng.randint(0, 100) for _ in range(n)]
    # Sinh chuỗi thao tác hợp lệ bằng oracle, rồi phát lại cho cả hai bên.
    oracle = NaiveForest(n, values)
    ops = []
    for _ in range(ops_count):
        r = rng.random()
        u, v = rng.randrange(n), rng.randrange(n)
        if r < 0.35:
            ops.append(("link", u, v))
            oracle.link(u, v)
        elif r < 0.55 and oracle.edges:
            u, v = rng.choice(sorted(oracle.edges))
            ops.append(("cut", u, v))
            oracle.cut(u, v)
        elif r < 0.75:
            ops.append(("connected", u, v))
        else:
            ops.append(("path", u, v))

    def run_lct():
        lct = LinkCutTree(n, values)
        chk = 0
        for op, u, v in ops:
            if op == "link":
                chk += lct.link(u, v)
            elif op == "cut":
                chk += lct.cut(u, v)
            elif op == "connected":
                chk += lct.connected(u, v)
            elif lct.connected(u, v):
                chk += lct.path_aggregate(u, v).total
        return chk

    def run_naive():
        forest = NaiveForest(n, values)
        chk = 0
        for op, u, v in ops:
            if op == "link":
                chk += forest.link(u, v)
            elif op == "cut":
                chk += forest.cut(u, v)
            elif op == "connected":
                chk += forest.connected(u, v)
            else:
                total = forest.path_total(u, v)
                if total is not None:
                    chk += total
        return chk

    t_lct, chk_lct = median_time(run_lct)
    t_naive, chk_naive = median_time(run_naive, reps=1)
    assert chk_lct == chk_naive, (chk_lct, chk_naive)
    kinds = {k: sum(1 for op in ops if op[0] == k)
             for k in ("link", "cut", "connected", "path")}
    print(f"n={n}, {ops_count} thao tác {kinds}")
    print(f"  LCT:                          {t_lct:9.1f} ms")
    print(f"  adjacency + BFS mỗi truy vấn: {t_naive:9.1f} ms"
          f"  -> BFS nhanh hơn {t_lct / t_naive:.1f}x"
          " (rừng thưa, thành phần nhỏ: BFS rẻ, hằng số splay đắt)")


def bench_endpoint_scaling():
    print("\n== Chuỗi, truy vấn cặp ngẫu nhiên theo n (khấu hao) ==")
    print(f"{'n':>8} {'LCT ms/truy vấn':>16} {'rotation/truy vấn':>18}"
          f" {'leo parent ms/truy vấn':>24}")
    rng = random.Random(5)
    for n in (1_000, 10_000, 50_000):
        values = [rng.randint(0, 100) for _ in range(n)]
        lct = LinkCutTree(n, values)
        for i in range(n - 1):
            lct.link(i, i + 1)
        q = 500
        queries = [(rng.randrange(n), rng.randrange(n)) for _ in range(q)]

        def run_lct():
            return sum(lct.path_aggregate(u, v).total for u, v in queries)

        run_lct()  # warmup: lần access đầu splay cây thoái hóa, không tính
        rot0 = lct.rotations
        t_lct, chk = median_time(run_lct)
        rot = (lct.rotations - rot0) / (3 * q)
        parent = [-1] + list(range(n - 1))
        depth = list(range(n))
        t_climb, chk2 = median_time(
            lambda: sum(climb_total(parent, depth, values, u, v)
                        for u, v in queries), reps=1)
        assert chk == chk2
        print(f"{n:>8} {t_lct / q:>16.3f} {rot:>18.1f} {t_climb / q:>24.3f}")


def bench_rewire_spanning_tree():
    print("\n== Rewire cây khung lớn: cut cạnh + link lại + hỏi đường ==")
    print("   (một cây duy nhất n đỉnh luôn được duy trì — sân nhà của LCT)")
    rng = random.Random(4)
    n, cycles = 5_000, 1_000
    values = [rng.randint(0, 100) for _ in range(n)]
    # Sinh thao tác bằng oracle (không tính giờ): mỗi chu kỳ hỏi đường,
    # cắt một cạnh ngẫu nhiên, nối lại hai thành phần ở hai đỉnh ngẫu nhiên.
    oracle = NaiveForest(n, values)
    init_edges = []
    for x in range(1, n):
        p = rng.randrange(x)
        oracle.link(x, p)
        init_edges.append((x, p))
    ops = []
    for _ in range(cycles):
        u, v = rng.randrange(n), rng.randrange(n)
        ops.append(("path", u, v))
        a, b = rng.choice(sorted(oracle.edges))
        ops.append(("cut", a, b))
        oracle.cut(a, b)
        comp = []
        seen = {a}
        dq = deque([a])
        while dq:
            x = dq.popleft()
            comp.append(x)
            for y in oracle.adj[x]:
                if y not in seen:
                    seen.add(y)
                    dq.append(y)
        u = rng.choice(comp)
        v = rng.randrange(n)
        while v in seen:
            v = rng.randrange(n)
        ops.append(("link", u, v))
        oracle.link(u, v)

    def run_lct():
        lct = LinkCutTree(n, values)
        for x, p in init_edges:
            lct.link(x, p)
        chk = 0
        for op, u, v in ops:
            if op == "path":
                chk += lct.path_aggregate(u, v).total
            elif op == "cut":
                chk += lct.cut(u, v)
            else:
                chk += lct.link(u, v)
        return chk

    def run_naive():
        forest = NaiveForest(n, values)
        for x, p in init_edges:
            forest.adj[x].add(p)
            forest.adj[p].add(x)
            forest.edges.add((min(x, p), max(x, p)))
        chk = 0
        for op, u, v in ops:
            if op == "path":
                chk += forest.path_total(u, v)
            elif op == "cut":
                chk += forest.cut(u, v)
            else:
                chk += forest.link(u, v)  # gồm BFS kiểm tra cùng cây
        return chk

    t_lct, chk_lct = median_time(run_lct)
    t_naive, chk_naive = median_time(run_naive, reps=1)
    assert chk_lct == chk_naive, (chk_lct, chk_naive)
    print(f"n={n}, {cycles} chu kỳ (path + cut + link), gồm cả dựng cây ban đầu")
    print(f"  LCT:                          {t_lct:9.1f} ms")
    print(f"  adjacency + BFS mỗi truy vấn: {t_naive:9.1f} ms"
          f"  -> LCT nhanh hơn {t_naive / t_lct:.1f}x")


if __name__ == "__main__":
    bench_chain()
    bench_balanced()
    bench_dynamic_mix()
    bench_rewire_spanning_tree()
    bench_endpoint_scaling()
