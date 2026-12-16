"""Test Link-Cut Tree đối chiếu oracle adjacency + BFS dựng lại từ đầu."""

import random
import unittest
from collections import deque

from algo_playground.link_cut_tree import LinkCutTree


class OracleForest:
    """Rừng naive: adjacency set, mọi truy vấn BFS/DFS từ đầu."""

    def __init__(self, n, values):
        self.n = n
        self.values = list(values)
        self.adj = [set() for _ in range(n)]
        self.edges = set()

    def path(self, u, v):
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
        out = []
        x = v
        while x != -1:
            out.append(x)
            x = prev[x]
        return out

    def connected(self, u, v):
        return self.path(u, v) is not None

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


class TestLinkCutTree(unittest.TestCase):
    def test_basic_chain(self):
        lct = LinkCutTree(5, [10, 20, 30, 40, 50])
        for i in range(4):
            self.assertTrue(lct.link(i, i + 1))
        agg = lct.path_aggregate(0, 4)
        self.assertEqual((agg.total, agg.minimum, agg.maximum, agg.length),
                         (150, 10, 50, 5))
        agg = lct.path_aggregate(3, 1)
        self.assertEqual((agg.total, agg.length), (90, 3))
        self.assertFalse(lct.link(0, 4))       # đã cùng cây
        self.assertFalse(lct.link(2, 2))       # tự vòng
        self.assertTrue(lct.cut(1, 2))
        self.assertFalse(lct.connected(0, 4))
        self.assertTrue(lct.connected(0, 1))
        self.assertFalse(lct.cut(1, 2))        # cắt lại cạnh không còn
        with self.assertRaises(ValueError):
            lct.path_aggregate(0, 4)
        self.assertTrue(lct.link(1, 4))        # nối lại kiểu khác
        self.assertEqual(lct.path_aggregate(0, 2).total, 10 + 20 + 50 + 40 + 30)

    def test_set_value_and_reroot(self):
        lct = LinkCutTree(4, [1, 2, 3, 4])
        for i in range(3):
            lct.link(i, i + 1)
        lct.set_value(2, 100)
        self.assertEqual(lct.value(2), 100)
        self.assertEqual(lct.path_aggregate(0, 3).maximum, 100)
        lct.make_root(3)
        self.assertEqual(lct.find_root(0), 3)
        self.assertEqual(lct.path_aggregate(0, 3).total, 107)
        lct.make_root(1)
        self.assertEqual(lct.find_root(3), 1)

    def test_random_operations_vs_oracle(self):
        rng = random.Random(20261217)
        for trial in range(30):
            n = rng.randint(1, 40)
            values = [rng.randint(-50, 50) for _ in range(n)]
            lct = LinkCutTree(n, values)
            oracle = OracleForest(n, values)
            for _ in range(400):
                op = rng.random()
                u, v = rng.randrange(n), rng.randrange(n)
                if op < 0.35:
                    self.assertEqual(lct.link(u, v), oracle.link(u, v))
                elif op < 0.55:
                    # nửa số lần cắt cạnh thật, nửa cắt bừa
                    if oracle.edges and rng.random() < 0.5:
                        u, v = rng.choice(sorted(oracle.edges))
                    self.assertEqual(lct.cut(u, v), oracle.cut(u, v))
                elif op < 0.65:
                    val = rng.randint(-50, 50)
                    lct.set_value(u, val)
                    oracle.values[u] = val
                elif op < 0.75:
                    lct.make_root(u)
                else:
                    self.assertEqual(lct.connected(u, v),
                                     oracle.connected(u, v))
                    path = oracle.path(u, v)
                    if path is None:
                        with self.assertRaises(ValueError):
                            lct.path_aggregate(u, v)
                    else:
                        agg = lct.path_aggregate(u, v)
                        vals = [oracle.values[x] for x in path]
                        self.assertEqual(agg.total, sum(vals))
                        self.assertEqual(agg.minimum, min(vals))
                        self.assertEqual(agg.maximum, max(vals))
                        self.assertEqual(agg.length, len(path))
                self.assertEqual(lct.edge_count, len(oracle.edges))

    def test_lca_fixed_root(self):
        # Dựng cây gốc 0 bằng link(child, parent); không evert giữa chừng.
        rng = random.Random(7)
        n = 200
        parent = [-1] * n
        depth = [0] * n
        lct = LinkCutTree(n)
        for x in range(1, n):
            p = rng.randrange(x)
            parent[x] = p
            depth[x] = depth[p] + 1
            self.assertTrue(lct.link(x, p))

        def oracle_lca(u, v):
            while depth[u] > depth[v]:
                u = parent[u]
            while depth[v] > depth[u]:
                v = parent[v]
            while u != v:
                u, v = parent[u], parent[v]
            return u

        for _ in range(500):
            u, v = rng.randrange(n), rng.randrange(n)
            self.assertEqual(lct.lca(u, v), oracle_lca(u, v))
        self.assertEqual(lct.find_root(123), 0)

    def test_long_chain_no_recursion(self):
        n = 5000
        lct = LinkCutTree(n, list(range(n)))
        for i in range(n - 1):
            lct.link(i, i + 1)
        agg = lct.path_aggregate(0, n - 1)
        self.assertEqual(agg.total, n * (n - 1) // 2)
        self.assertEqual(agg.length, n)
        # Cắt giữa, nối chéo hai đầu còn lại, đường đi phải đúng.
        self.assertTrue(lct.cut(n // 2 - 1, n // 2))
        self.assertFalse(lct.connected(0, n - 1))
        self.assertTrue(lct.link(0, n - 1))
        agg = lct.path_aggregate(n // 2 - 1, n // 2)
        self.assertEqual(agg.length, n)  # đi vòng qua đầu nối mới: mọi đỉnh

    def test_star_and_errors(self):
        lct = LinkCutTree(6, [5, 1, 2, 3, 4, 6])
        for i in range(1, 6):
            lct.link(0, i)
        self.assertEqual(lct.path_aggregate(1, 5).total, 1 + 5 + 6)
        self.assertFalse(lct.cut(1, 5))  # cùng cây nhưng không phải cạnh
        self.assertTrue(lct.connected(1, 5))  # cắt hụt không phá cây
        with self.assertRaises(IndexError):
            lct.link(0, 6)
        with self.assertRaises(ValueError):
            LinkCutTree(3, [1, 2])
        empty = LinkCutTree(0)
        self.assertEqual(len(empty), 0)

    def test_counters_grow(self):
        lct = LinkCutTree(100)
        for i in range(99):
            lct.link(i, i + 1)
        before = (lct.rotations, lct.access_calls, lct.path_switches)
        for _ in range(50):
            lct.path_aggregate(0, 99)
            lct.path_aggregate(99, 0)
        self.assertGreater(lct.rotations, before[0])
        self.assertGreater(lct.access_calls, before[1])
        self.assertGreater(lct.path_switches, before[2])


if __name__ == "__main__":
    unittest.main()
