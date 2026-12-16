import random
import unittest
from collections import Counter, deque

from algo_playground.dynamic_connectivity import RollbackDSU, solve_offline


def oracle(n, events):
    """Oracle ngây thơ: giữ multiset cạnh sống, mỗi truy vấn dựng lại từ đầu."""
    live = Counter()
    answers = []

    def adjacency():
        adj = [[] for _ in range(n)]
        for (u, v), c in live.items():
            if c:
                adj[u].append(v)
                adj[v].append(u)
        return adj

    for ev in events:
        if ev[0] == "add":
            live[(min(ev[1], ev[2]), max(ev[1], ev[2]))] += 1
        elif ev[0] == "remove":
            live[(min(ev[1], ev[2]), max(ev[1], ev[2]))] -= 1
        elif ev[0] == "query":
            adj = adjacency()
            seen = {ev[1]}
            dq = deque([ev[1]])
            while dq:
                x = dq.popleft()
                for y in adj[x]:
                    if y not in seen:
                        seen.add(y)
                        dq.append(y)
            answers.append(ev[2] in seen)
        elif ev[0] == "components":
            adj = adjacency()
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
        elif ev[0] == "bipartite":
            adj = adjacency()
            color = [-1] * n
            ok = True
            for s in range(n):
                if color[s] != -1:
                    continue
                color[s] = 0
                dq = deque([s])
                while dq and ok:
                    x = dq.popleft()
                    for y in adj[x]:
                        if y == x:
                            ok = False
                        elif color[y] == -1:
                            color[y] = color[x] ^ 1
                            dq.append(y)
                        elif color[y] == color[x]:
                            ok = False
            answers.append(ok)
    return answers


def random_events(rng, n, total):
    events = []
    live = Counter()
    for _ in range(total):
        r = rng.random()
        u, v = rng.randrange(n), rng.randrange(n)
        key = (min(u, v), max(u, v))
        if r < 0.35:
            events.append(("add", u, v))
            live[key] += 1
        elif r < 0.55 and any(live.values()):
            keys = [k for k, c in live.items() if c > 0]
            k = rng.choice(keys)
            events.append(("remove", k[0], k[1]))
            live[k] -= 1
        elif r < 0.8:
            events.append(("query", u, v))
        elif r < 0.9:
            events.append(("components",))
        else:
            events.append(("bipartite",))
    return events


class TestRollbackDSU(unittest.TestCase):
    def test_rollback_restores_exact_state(self):
        rng = random.Random(7)
        dsu = RollbackDSU(50)
        for _ in range(30):
            dsu.union(rng.randrange(50), rng.randrange(50), rng.randrange(2))
        snap = dsu.snapshot()
        state = (list(dsu.parent), list(dsu.size), list(dsu.parity),
                 dsu.components, dsu.conflicts)
        for _ in range(200):
            dsu.union(rng.randrange(50), rng.randrange(50), rng.randrange(2))
        dsu.rollback(snap)
        self.assertEqual(
            (list(dsu.parent), list(dsu.size), list(dsu.parity),
             dsu.components, dsu.conflicts), state)

    def test_nested_snapshots(self):
        dsu = RollbackDSU(4)
        dsu.union(0, 1, 1)
        s1 = dsu.snapshot()
        dsu.union(1, 2, 1)
        s2 = dsu.snapshot()
        dsu.union(2, 0, 1)  # tam giác lẻ -> mâu thuẫn
        self.assertEqual(dsu.conflicts, 1)
        self.assertFalse(dsu.is_bipartite)
        dsu.rollback(s2)
        self.assertTrue(dsu.is_bipartite)
        self.assertTrue(dsu.connected(0, 2))
        dsu.rollback(s1)
        self.assertFalse(dsu.connected(0, 2))
        self.assertEqual(dsu.components, 3)

    def test_parity_constraints(self):
        dsu = RollbackDSU(3)
        dsu.union(0, 1, 1)
        dsu.union(1, 2, 1)
        # parity[0] == parity[2] bị ép; ép khác đi là mâu thuẫn
        self.assertFalse(dsu.union(0, 2, 1))
        self.assertEqual(dsu.conflicts, 1)
        dsu.rollback(dsu.snapshot() - 1)
        self.assertTrue(dsu.union(0, 2, 0) is False)  # cùng cây, không mâu thuẫn
        self.assertEqual(dsu.conflicts, 0)

    def test_self_loop_is_conflict(self):
        dsu = RollbackDSU(2)
        self.assertFalse(dsu.union(0, 0, 1))
        self.assertEqual(dsu.conflicts, 1)
        self.assertFalse(dsu.is_bipartite)

    def test_height_bounded_by_log(self):
        # Union-by-size không nén đường: cây chuỗi union 0-1,1-2,... vẫn thấp.
        n = 4096
        dsu = RollbackDSU(n)
        for i in range(n - 1):
            dsu.union(i, i + 1)
        depth = 0
        for x in range(n):
            d, y = 0, x
            while dsu.parent[y] != y:
                y = dsu.parent[y]
                d += 1
            depth = max(depth, d)
        self.assertLessEqual(depth, 12)  # log2(4096)

    def test_bad_snapshot(self):
        dsu = RollbackDSU(2)
        with self.assertRaises(ValueError):
            dsu.rollback(1)
        with self.assertRaises(ValueError):
            dsu.rollback(-1)


class TestOffline(unittest.TestCase):
    def test_basic_add_remove(self):
        events = [
            ("query", 0, 1), ("add", 0, 1), ("query", 0, 1),
            ("add", 1, 2), ("query", 0, 2), ("remove", 0, 1),
            ("query", 0, 2), ("query", 1, 2), ("components",),
        ]
        self.assertEqual(solve_offline(3, events),
                         [False, True, True, False, True, 2])

    def test_multiedge_needs_all_removed(self):
        events = [
            ("add", 0, 1), ("add", 0, 1), ("remove", 0, 1),
            ("query", 0, 1), ("remove", 1, 0), ("query", 0, 1),
        ]
        self.assertEqual(solve_offline(2, events), [True, False])

    def test_bipartite_appears_and_heals(self):
        events = [
            ("add", 0, 1), ("add", 1, 2), ("bipartite",),
            ("add", 2, 0), ("bipartite",),
            ("remove", 2, 0), ("bipartite",),
            ("add", 0, 0), ("bipartite",), ("remove", 0, 0), ("bipartite",),
        ]
        self.assertEqual(solve_offline(3, events),
                         [True, False, True, False, True])

    def test_remove_nonexistent_raises(self):
        with self.assertRaises(ValueError):
            solve_offline(2, [("remove", 0, 1)])
        with self.assertRaises(ValueError):
            solve_offline(2, [("add", 0, 1), ("remove", 0, 1),
                              ("remove", 0, 1)])

    def test_empty_and_no_queries(self):
        self.assertEqual(solve_offline(5, []), [])
        self.assertEqual(solve_offline(5, [("add", 0, 1)]), [])
        self.assertEqual(solve_offline(0, []), [])

    def test_out_of_range(self):
        with self.assertRaises(ValueError):
            solve_offline(2, [("add", 0, 2)])

    def test_random_vs_oracle(self):
        for seed in range(60):
            rng = random.Random(seed)
            n = rng.choice([1, 2, 5, 12, 30])
            events = random_events(rng, n, rng.choice([1, 10, 80, 300]))
            self.assertEqual(solve_offline(n, events), oracle(n, events),
                             f"seed={seed} n={n}")

    def test_long_lived_vs_churn(self):
        # Cạnh sống suốt dòng + cạnh chớp tắt: khoảng lồng nhau sâu.
        rng = random.Random(99)
        n = 40
        events = [("add", i, i + 1) for i in range(n - 1)]
        events += random_events(rng, n, 500)
        # random_events tự cân bằng add/remove của nó; cạnh chuỗi vẫn sống.
        self.assertEqual(solve_offline(n, events), oracle(n, events))


if __name__ == "__main__":
    unittest.main()
