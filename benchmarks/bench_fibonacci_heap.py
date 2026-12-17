"""Benchmark Fibonacci heap đối đầu heapq (C, lazy deletion) và indexed
binary heap Python thuần (decrease-key thật bằng sift-up).

Câu hỏi: lợi thế tiệm cận O(1) khấu hao cho decrease_key có thắng được
hằng số Python của danh sách vòng/con trỏ không?
"""

import heapq
import random
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from algo_playground.fibonacci_heap import FibonacciHeap


class IndexedBinaryHeap:
    """Heap nhị phân Python thuần, pos[] để decrease_key sift-up O(log n)."""

    def __init__(self):
        self.keys = []
        self.vals = []
        self.pos = {}

    def __len__(self):
        return len(self.keys)

    def _swap(self, i, j):
        self.keys[i], self.keys[j] = self.keys[j], self.keys[i]
        self.vals[i], self.vals[j] = self.vals[j], self.vals[i]
        self.pos[self.vals[i]] = i
        self.pos[self.vals[j]] = j

    def _sift_up(self, i):
        while i > 0:
            p = (i - 1) // 2
            if self.keys[i] < self.keys[p]:
                self._swap(i, p)
                i = p
            else:
                break

    def push(self, key, val):
        self.pos[val] = len(self.keys)
        self.keys.append(key)
        self.vals.append(val)
        self._sift_up(len(self.keys) - 1)

    def decrease_key(self, val, key):
        i = self.pos[val]
        self.keys[i] = key
        self._sift_up(i)

    def pop_min(self):
        top = (self.keys[0], self.vals[0])
        last_k, last_v = self.keys.pop(), self.vals.pop()
        del self.pos[top[1]]
        if self.keys:
            self.keys[0], self.vals[0] = last_k, last_v
            self.pos[last_v] = 0
            i, n = 0, len(self.keys)
            while True:
                l, r, m = 2 * i + 1, 2 * i + 2, i
                if l < n and self.keys[l] < self.keys[m]:
                    m = l
                if r < n and self.keys[r] < self.keys[m]:
                    m = r
                if m == i:
                    break
                self._swap(i, m)
                i = m
        return top


def bench(fn, reps=5):
    times = []
    result = None
    for _ in range(reps):
        t0 = time.perf_counter()
        result = fn()
        times.append((time.perf_counter() - t0) * 1000)
    return statistics.median(times), result


def fmt(x):
    return f"{x:,.1f}".replace(",", "X").replace(".", ",").replace("X", ".")


def push_pop(keys):
    def fib():
        h = FibonacciHeap()
        for i, k in enumerate(keys):
            h.push(k, i)
        s = 0
        while h:
            s += h.pop_min()[0]
        return s

    def hq():
        h = []
        for i, k in enumerate(keys):
            heapq.heappush(h, (k, i))
        s = 0
        while h:
            s += heapq.heappop(h)[0]
        return s

    def ibh():
        h = IndexedBinaryHeap()
        for i, k in enumerate(keys):
            h.push(k, i)
        s = 0
        while h:
            s += h.pop_min()[0]
        return s

    return fib, hq, ibh


def decrease_heavy(n, rounds, rng):
    """Mỗi node bị decrease ``rounds`` lần trước khi pop hết (kiểu Dijkstra
    đồ thị dày: nhiều lần thư giãn trên cùng một đỉnh)."""
    # Lịch decrease cố định dùng chung cho cả ba cách.
    schedule = []
    current = [10 ** 9] * n
    for _ in range(rounds):
        for v in range(n):
            current[v] -= rng.randrange(1, 1000)
            schedule.append((v, current[v]))
    final = list(current)

    def fib():
        h = FibonacciHeap()
        handles = [h.push(10 ** 9, i) for i in range(n)]
        for v, k in schedule:
            h.decrease_key(handles[v], k)
        out = [h.pop_min()[0] for _ in range(n)]
        return out, h.stats

    def hq():
        h = [(10 ** 9, i) for i in range(n)]
        heapq.heapify(h)
        cur = [10 ** 9] * n
        pushes = n
        for v, k in schedule:
            cur[v] = k
            heapq.heappush(h, (k, v))
            pushes += 1
        out, seen = [], [False] * n
        while len(out) < n:
            k, v = heapq.heappop(h)
            if not seen[v] and k == cur[v]:
                seen[v] = True
                out.append(k)
        return out, pushes

    def ibh():
        h = IndexedBinaryHeap()
        for i in range(n):
            h.push(10 ** 9, i)
        for v, k in schedule:
            h.decrease_key(v, k)
        return [h.pop_min()[0] for _ in range(n)], None

    return (fib, hq, ibh), sorted(final)


def decrease_interleaved(n, rounds, rng):
    """Pop 1 lần trước (ép consolidate thành cây thật), rồi mới decrease
    mỗi node còn lại ``rounds`` lần: decrease-key giờ phải cắt thật,
    không còn là sửa khóa trên root list như decrease_heavy."""
    schedule = []
    current = [10 ** 9] * n
    for _ in range(rounds):
        for v in range(1, n):
            current[v] -= rng.randrange(1, 1000)
            schedule.append((v, current[v]))
    expect = sorted(current[1:])

    def fib():
        h = FibonacciHeap()
        handles = [h.push(0 if i == 0 else 10 ** 9, i) for i in range(n)]
        h.pop_min()  # consolidate
        for v, k in schedule:
            h.decrease_key(handles[v], k)
        return [h.pop_min()[0] for _ in range(n - 1)], h.stats

    def hq():
        h = [(0, 0)] + [(10 ** 9, i) for i in range(1, n)]
        heapq.heapify(h)
        heapq.heappop(h)
        cur = [10 ** 9] * n
        for v, k in schedule:
            cur[v] = k
            heapq.heappush(h, (k, v))
        out, seen = [], [False] * n
        while len(out) < n - 1:
            k, v = heapq.heappop(h)
            if not seen[v] and k == cur[v]:
                seen[v] = True
                out.append(k)
        return out, None

    def ibh():
        h = IndexedBinaryHeap()
        for i in range(n):
            h.push(0 if i == 0 else 10 ** 9, i)
        h.pop_min()
        for v, k in schedule:
            h.decrease_key(v, k)
        return [h.pop_min()[0] for _ in range(n - 1)], None

    return (fib, hq, ibh), expect


def dijkstra(adj, n):
    def fib():
        dist = [float("inf")] * n
        dist[0] = 0
        h = FibonacciHeap()
        handles = [h.push(dist[i], i) for i in range(n)]
        done = [False] * n
        relax = 0
        while h:
            d, u = h.pop_min()
            if done[u]:
                continue
            done[u] = True
            for v, w in adj[u]:
                if not done[v] and d + w < dist[v]:
                    dist[v] = d + w
                    relax += 1
                    h.decrease_key(handles[v], dist[v])
        return dist, relax, h.stats

    def hq():
        dist = [float("inf")] * n
        dist[0] = 0
        h = [(0, 0)]
        pushes = 1
        while h:
            d, u = heapq.heappop(h)
            if d > dist[u]:
                continue
            for v, w in adj[u]:
                if d + w < dist[v]:
                    dist[v] = d + w
                    pushes += 1
                    heapq.heappush(h, (dist[v], v))
        return dist, pushes, None

    def ibh():
        dist = [float("inf")] * n
        dist[0] = 0
        h = IndexedBinaryHeap()
        for i in range(n):
            h.push(dist[i], i)
        done = [False] * n
        relax = 0
        while h:
            d, u = h.pop_min()
            if done[u]:
                continue
            done[u] = True
            for v, w in adj[u]:
                if not done[v] and d + w < dist[v]:
                    dist[v] = d + w
                    relax += 1
                    h.decrease_key(v, dist[v])
        return dist, relax, None

    return fib, hq, ibh


def main():
    rng = random.Random(20261217)

    print("== 1. push + pop hết, n=100.000 khóa ngẫu nhiên ==")
    keys = [rng.randrange(10 ** 9) for _ in range(100_000)]
    fib, hq, ibh = push_pop(keys)
    for name, fn in [("Fibonacci", fib), ("heapq (C)", hq),
                     ("indexed binary (Python)", ibh)]:
        ms, s = bench(fn)
        assert s == sum(keys)
        print(f"  {name:26s} {fmt(ms):>10s} ms")

    print("\n== 2. decrease-key nặng: n=20.000, mỗi node decrease R lần, rồi pop hết ==")
    for rounds in (1, 5, 20, 100):
        (fib, hq, ibh), expect = decrease_heavy(20_000, rounds, rng)
        row = []
        for name, fn in [("Fibonacci", fib), ("heapq lazy", hq),
                         ("indexed binary", ibh)]:
            ms, (out, extra) = bench(fn, reps=3)
            assert out == expect, name
            row.append((name, ms, extra))
        print(f"  R={rounds:3d} ({20_000 * rounds:,} decrease): " +
              " | ".join(f"{n} {fmt(ms)} ms" for n, ms, _ in row))
        stats = row[0][2]
        print(f"        Fib stats: cuts={stats.cuts:,} "
              f"cascading={stats.cascading_cuts:,} links={stats.links:,} | "
              f"heapq pushes={row[1][2]:,}")


    print("\n== 2b. decrease sau consolidate (cắt thật): n=20.000 ==")
    for rounds in (5, 20):
        (fib, hq, ibh), expect = decrease_interleaved(20_000, rounds, rng)
        row = []
        for name, fn in [("Fibonacci", fib), ("heapq lazy", hq),
                         ("indexed binary", ibh)]:
            ms, (out, extra) = bench(fn, reps=3)
            assert out == expect, name
            row.append((name, ms, extra))
        print(f"  R={rounds:3d}: " +
              " | ".join(f"{n} {fmt(ms)} ms" for n, ms, _ in row))
        stats = row[0][2]
        print(f"        Fib stats: cuts={stats.cuts:,} "
              f"cascading={stats.cascading_cuts:,} links={stats.links:,}")

    print("\n== 3. Dijkstra: thưa (n=20.000, bậc ~4) vs dày (n=2.000, bậc ~100) ==")
    for label, n, deg in [("thưa", 20_000, 4), ("dày", 2_000, 100)]:
        adj = [[(rng.randrange(n), rng.randrange(1, 100))
                for _ in range(deg)] for _ in range(n)]
        fib, hq, ibh = dijkstra(adj, n)
        row = []
        ref = None
        for name, fn in [("Fibonacci", fib), ("heapq lazy", hq),
                         ("indexed binary", ibh)]:
            ms, (dist, extra, stats) = bench(fn, reps=3)
            if ref is None:
                ref = dist
            assert dist == ref, name
            row.append((name, ms, extra, stats))
        print(f"  {label} (E={n * deg:,}): " +
              " | ".join(f"{nm} {fmt(ms)} ms" for nm, ms, _, _ in row))
        print(f"        decrease_key thật={row[0][2]:,} "
              f"(cuts={row[0][3].cuts:,}, cascading={row[0][3].cascading_cuts:,}, "
              f"links={row[0][3].links:,}) | heapq pushes={row[1][2]:,}")

    print("\n== 4. meld 100 heap x 1.000 phần tử, rồi pop hết ==")
    chunks = [[rng.randrange(10 ** 9) for _ in range(1000)]
              for _ in range(100)]

    def fib_meld():
        big = FibonacciHeap()
        for c in chunks:
            h = FibonacciHeap()
            for i, k in enumerate(c):
                h.push(k, i)
            big.meld(h)
        return [big.pop_min()[0] for _ in range(len(big))]

    def hq_merge():
        lists = [sorted(c) for c in chunks]
        return list(heapq.merge(*lists))

    def hq_heapify():
        h = [k for c in chunks for k in c]
        heapq.heapify(h)
        return [heapq.heappop(h) for _ in range(len(h))]

    for name, fn in [("Fibonacci meld", fib_meld), ("heapq.merge (đã sort sẵn)", hq_merge),
                     ("extend + heapify + pop", hq_heapify)]:
        ms, out = bench(fn, reps=3)
        assert out == sorted(out) and len(out) == 100_000
        print(f"  {name:30s} {fmt(ms):>10s} ms")
    print("  (meld riêng lẻ là O(1): chi phí nằm ở pop/consolidate sau đó)")


if __name__ == "__main__":
    main()
