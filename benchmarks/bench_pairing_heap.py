"""Benchmark pairing heap (two-pass/multipass) đối đầu Fibonacci heap
(v0.24.0), heapq (C, lazy deletion) và indexed binary heap Python thuần.

Câu hỏi: pairing heap bỏ hết máy móc của Fibonacci heap (bậc, marked,
consolidate theo bậc) và chỉ giữ một phép link — hằng số nhỏ hơn bao
nhiêu trong CPython, và decrease-key ngập lụt (nơi lý thuyết của
pairing heap yếu nhất) có lật ngược kết quả không?
"""

import heapq
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from algo_playground.fibonacci_heap import FibonacciHeap
from algo_playground.pairing_heap import PairingHeap
from bench_fibonacci_heap import IndexedBinaryHeap, bench, fmt

HANDLE_HEAPS = [
    ("pairing two-pass", lambda: PairingHeap("two-pass")),
    ("pairing multipass", lambda: PairingHeap("multipass")),
    ("Fibonacci", FibonacciHeap),
]


def push_pop(keys):
    fns = []
    for name, make in HANDLE_HEAPS:
        def run(make=make):
            h = make()
            for i, k in enumerate(keys):
                h.push(k, i)
            return [h.pop_min()[0] for _ in range(len(h))], h.stats
        fns.append((name, run))

    def hq():
        h = []
        for i, k in enumerate(keys):
            heapq.heappush(h, (k, i))
        return [heapq.heappop(h)[0] for _ in range(len(keys))], None

    def ibh():
        h = IndexedBinaryHeap()
        for i, k in enumerate(keys):
            h.push(k, i)
        return [h.pop_min()[0] for _ in range(len(keys))], None

    return fns + [("heapq (C)", hq), ("indexed binary", ibh)]


def decrease_flood(n, rounds, rng, pop_first=False):
    """Mỗi node decrease ``rounds`` lần theo lịch cố định dùng chung.

    pop_first=True: pop một node trước để ép cấu trúc thành cây thật
    (Fibonacci consolidate / pairing ghép cặp), decrease sau đó phải
    cắt thật thay vì sửa khóa trên gốc.
    """
    start = 1 if pop_first else 0
    schedule = []
    current = [10 ** 9] * n
    for _ in range(rounds):
        for v in range(start, n):
            current[v] -= rng.randrange(1, 1000)
            schedule.append((v, current[v]))
    expect = sorted(current[start:])

    fns = []
    for name, make in HANDLE_HEAPS:
        def run(make=make):
            h = make()
            handles = [h.push(0 if (pop_first and i == 0) else 10 ** 9, i)
                       for i in range(n)]
            if pop_first:
                h.pop_min()
            for v, k in schedule:
                h.decrease_key(handles[v], k)
            return [h.pop_min()[0] for _ in range(n - start)], h.stats
        fns.append((name, run))

    def hq():
        h = [(0 if (pop_first and i == 0) else 10 ** 9, i)
             for i in range(n)]
        heapq.heapify(h)
        if pop_first:
            heapq.heappop(h)
        cur = [10 ** 9] * n
        for v, k in schedule:
            cur[v] = k
            heapq.heappush(h, (k, v))
        out, seen = [], [False] * n
        while len(out) < n - start:
            k, v = heapq.heappop(h)
            if not seen[v] and k == cur[v]:
                seen[v] = True
                out.append(k)
        return out, None

    def ibh():
        h = IndexedBinaryHeap()
        for i in range(n):
            h.push(0 if (pop_first and i == 0) else 10 ** 9, i)
        if pop_first:
            h.pop_min()
        for v, k in schedule:
            h.decrease_key(v, k)
        return [h.pop_min()[0] for _ in range(n - start)], None

    return fns + [("heapq lazy", hq), ("indexed binary", ibh)], expect


def dijkstra(adj, n):
    fns = []
    for name, make in HANDLE_HEAPS:
        def run(make=make):
            dist = [float("inf")] * n
            dist[0] = 0
            h = make()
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
            return dist, (relax, h.stats)
        fns.append((name, run))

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
        return dist, (pushes, None)

    return fns + [("heapq lazy", hq)]


def run_row(fns, expect, reps=3):
    row = []
    for name, fn in fns:
        ms, (out, extra) = bench(fn, reps=reps)
        assert out == expect, name
        row.append((name, ms, extra))
    print(" | ".join(f"{name} {fmt(ms)} ms" for name, ms, _ in row))
    return row


def main():
    rng = random.Random(20261217)

    print("== 1. push + pop hết, n=100.000 ==")
    keys = [rng.randrange(10 ** 9) for _ in range(100_000)]
    for label, ks in [("ngẫu nhiên", keys),
                      ("tăng dần (sao pairing)", list(range(100_000))),
                      ("giảm dần (chuỗi pairing)", list(range(100_000, 0, -1)))]:
        print(f"  {label}: ", end="")
        row = run_row(push_pop(ks), sorted(ks))
        for name, _ms, stats in row[:3]:
            if stats is not None:
                extra = (f"max_children={stats.max_children:,}"
                         if hasattr(stats, "max_children")
                         else f"links={stats.links:,}")
                print(f"        {name}: links={stats.links:,} {extra}")

    print("\n== 2. decrease-key ngập lụt: n=20.000, mỗi node R lần, pop hết ==")
    for rounds in (5, 20, 100):
        fns, expect = decrease_flood(20_000, rounds, rng)
        print(f"  R={rounds:3d}: ", end="")
        row = run_row(fns, expect)
        for name, _ms, stats in row[:3]:
            print(f"        {name}: cuts={stats.cuts:,} links={stats.links:,}")

    print("\n== 2b. decrease sau pop đầu (cắt thật): n=20.000, R=20 ==")
    fns, expect = decrease_flood(20_000, 20, rng, pop_first=True)
    print("  ", end="")
    row = run_row(fns, expect)
    for name, _ms, stats in row[:3]:
        print(f"        {name}: cuts={stats.cuts:,} links={stats.links:,}")

    print("\n== 3. Dijkstra: thưa (n=20.000, bậc ~4) vs dày (n=2.000, bậc ~100) ==")
    for label, n, deg in [("thưa", 20_000, 4), ("dày", 2_000, 100)]:
        adj = [[(rng.randrange(n), rng.randrange(1, 100))
                for _ in range(deg)] for _ in range(n)]
        fns = dijkstra(adj, n)
        ref = None
        parts = []
        extras = []
        for name, fn in fns:
            ms, (dist, extra) = bench(fn, reps=3)
            if ref is None:
                ref = dist
            assert dist == ref, name
            parts.append(f"{name} {fmt(ms)} ms")
            extras.append((name, extra))
        print(f"  {label} (E={n * deg:,}): " + " | ".join(parts))
        for name, (count, stats) in extras:
            if stats is not None:
                print(f"        {name}: decrease thật={count:,} "
                      f"cuts={stats.cuts:,} links={stats.links:,}")

    print("\n== 4. meld 100 heap x 1.000, rồi pop hết ==")
    chunks = [[rng.randrange(10 ** 9) for _ in range(1000)]
              for _ in range(100)]
    expect = sorted(k for c in chunks for k in c)
    fns = []
    for name, make in HANDLE_HEAPS:
        def run(make=make):
            big = make()
            for c in chunks:
                h = make()
                for i, k in enumerate(c):
                    h.push(k, i)
                big.meld(h)
            return [big.pop_min()[0] for _ in range(len(big))], big.stats
        fns.append((name + " meld", run))

    def heapify():
        h = [k for c in chunks for k in c]
        heapq.heapify(h)
        return [heapq.heappop(h) for _ in range(len(h))], None

    print("  ", end="")
    run_row(fns + [("extend+heapify", heapify)], expect)

    print("\n== 5. delete ngẫu nhiên nửa số node (n=50.000), rồi pop hết ==")
    keys = [rng.randrange(10 ** 9) for _ in range(50_000)]
    victims = rng.sample(range(50_000), 25_000)
    victim_set = set(victims)
    expect = sorted(k for i, k in enumerate(keys) if i not in victim_set)
    fns = []
    for name, make in HANDLE_HEAPS:
        def run(make=make):
            h = make()
            handles = [h.push(k, i) for i, k in enumerate(keys)]
            for v in victims:
                h.delete(handles[v])
            return [h.pop_min()[0] for _ in range(len(h))], h.stats
        fns.append((name, run))
    print("  ", end="")
    row = run_row(fns, expect)
    for name, _ms, stats in row:
        print(f"        {name}: cuts={stats.cuts:,} links={stats.links:,}")


if __name__ == "__main__":
    main()
