"""Benchmark offline dynamic connectivity vs naive rebuild-per-query.

Run:  python benchmarks/bench_dynamic.py
Median of 3 runs, fixed seeds.  Baselines are honest: rebuild a fresh
path-compression DSU from all live edges at every query, and BFS on the
live adjacency per query.  Also measures the price of giving up path
compression (rollback DSU find vs compressed DSU find).
"""

import heapq
import random
import statistics
import sys
import time
from collections import Counter, deque
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from algo_playground.dynamic_connectivity import RollbackDSU, solve_offline
from algo_playground.mst import UnionFind


def make_events(rng, n, total, lifespan):
    """Mixed add/remove/query stream; edges die after ~lifespan events."""
    events = []
    live = []  # (death_time, u, v)
    live_set = Counter()
    for t in range(total):
        # retire expired edges first
        while live and live[0][0] <= t:
            _, u, v = heapq.heappop(live)
            if live_set[(u, v)] > 0:
                live_set[(u, v)] -= 1
                events.append(("remove", u, v))
        r = rng.random()
        if r < 0.45:
            u, v = rng.randrange(n), rng.randrange(n)
            key = (min(u, v), max(u, v))
            live_set[key] += 1
            death = t + max(1, int(rng.expovariate(1.0 / lifespan)))
            heapq.heappush(live, (death, key[0], key[1]))
            events.append(("add", u, v))
        elif r < 0.9:
            events.append(("query", rng.randrange(n), rng.randrange(n)))
        else:
            events.append(("components",))
    return events


def naive_rebuild(n, events):
    live = Counter()
    answers = []
    for ev in events:
        if ev[0] == "add":
            live[(min(ev[1], ev[2]), max(ev[1], ev[2]))] += 1
        elif ev[0] == "remove":
            live[(min(ev[1], ev[2]), max(ev[1], ev[2]))] -= 1
        else:
            dsu = UnionFind(n)
            for (u, v), c in live.items():
                if c:
                    dsu.union(u, v)
            if ev[0] == "query":
                answers.append(dsu.find(ev[1]) == dsu.find(ev[2]))
            else:
                answers.append(dsu.count)
    return answers


def naive_bfs(n, events):
    live = Counter()
    answers = []
    for ev in events:
        if ev[0] == "add":
            live[(min(ev[1], ev[2]), max(ev[1], ev[2]))] += 1
        elif ev[0] == "remove":
            live[(min(ev[1], ev[2]), max(ev[1], ev[2]))] -= 1
        else:
            adj = [[] for _ in range(n)]
            for (u, v), c in live.items():
                if c:
                    adj[u].append(v)
                    adj[v].append(u)
            if ev[0] == "query":
                seen = {ev[1]}
                dq = deque([ev[1]])
                while dq:
                    x = dq.popleft()
                    for y in adj[x]:
                        if y not in seen:
                            seen.add(y)
                            dq.append(y)
                answers.append(ev[2] in seen)
            else:
                seen = [False] * n
                comp = 0
                for s in range(n):
                    if not seen[s]:
                        comp += 1
                        dq = deque([s])
                        seen[s] = True
                        while dq:
                            x = dq.popleft()
                            for y in adj[x]:
                                if not seen[y]:
                                    seen[y] = True
                                    dq.append(y)
                answers.append(comp)
    return answers


def timed(fn, *args):
    times = []
    result = None
    for _ in range(3):
        t0 = time.perf_counter()
        result = fn(*args)
        times.append((time.perf_counter() - t0) * 1000)
    return statistics.median(times), result


def main():
    print("== Offline (segment tree + rollback) vs naive ==")
    for n, total, lifespan in [
        (500, 5_000, 50),
        (500, 5_000, 2_000),
        (2_000, 20_000, 200),
        (2_000, 20_000, 10_000),
    ]:
        rng = random.Random(42)
        events = make_events(rng, n, total, lifespan)
        queries = sum(1 for e in events if e[0] in ("query", "components"))
        t_off, ans_off = timed(solve_offline, n, events)
        # Naive rebuild is so slow at scale that one run is enough there.
        if total <= 5_000:
            t_reb, ans_reb = timed(naive_rebuild, n, events)
        else:
            t0 = time.perf_counter()
            ans_reb = naive_rebuild(n, events)
            t_reb = (time.perf_counter() - t0) * 1000
        assert ans_off == ans_reb
        line = (f"n={n:>5} T={len(events):>6} lifespan~{lifespan:>6} "
                f"queries={queries:>6} | offline {t_off:8.1f} ms | "
                f"rebuild {t_reb:9.1f} ms | speedup {t_reb / t_off:6.1f}x")
        if total <= 5_000:
            t_bfs, ans_bfs = timed(naive_bfs, n, events)
            assert ans_off == ans_bfs
            line += f" | BFS {t_bfs:8.1f} ms"
        print(line, flush=True)

    # Offline-only scale row: naive would take minutes here.
    rng = random.Random(42)
    events = make_events(rng, 5_000, 200_000, 20_000)
    queries = sum(1 for e in events if e[0] in ("query", "components"))
    t_off, _ = timed(solve_offline, 5_000, events)
    print(f"n= 5000 T={len(events):>6} lifespan~ 20000 queries={queries:>6} "
          f"| offline {t_off:8.1f} ms | rebuild (not run)", flush=True)

    print("\n== Price of no path compression (find-heavy) ==")
    n = 100_000
    rng = random.Random(1)
    edges = [(rng.randrange(n), rng.randrange(n)) for _ in range(n)]
    probes = [rng.randrange(n) for _ in range(200_000)]

    def compressed():
        dsu = UnionFind(n)
        for u, v in edges:
            dsu.union(u, v)
        return sum(dsu.find(x) for x in probes)

    def rollback():
        dsu = RollbackDSU(n)
        for u, v in edges:
            dsu.union(u, v)
        return sum(dsu.find(x)[0] for x in probes)

    t_c, _ = timed(compressed)
    t_r, _ = timed(rollback)
    print(f"n={n}, {len(edges)} unions + {len(probes)} finds: "
          f"compressed {t_c:.1f} ms | rollback {t_r:.1f} ms "
          f"| ratio {t_r / t_c:.2f}x")


if __name__ == "__main__":
    main()
