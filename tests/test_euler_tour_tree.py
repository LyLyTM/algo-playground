import random
from collections import deque

import unittest

from algo_playground.euler_tour_tree import EulerTourTree


class Oracle:
    """Rừng bằng adjacency + BFS — chậm nhưng hiển nhiên đúng."""

    def __init__(self, n, values):
        self.adj = [set() for _ in range(n)]
        self.values = list(values)

    def component(self, v):
        seen = {v}
        queue = deque([v])
        while queue:
            x = queue.popleft()
            for y in self.adj[x]:
                if y not in seen:
                    seen.add(y)
                    queue.append(y)
        return seen

    def connected(self, u, v):
        return v in self.component(u)



class TestEulerTourTree(unittest.TestCase):
    def test_random_operations_against_oracle(self):
        rng = random.Random(20261217)
        for trial in range(30):
            n = rng.choice([1, 2, 5, 17, 60])
            values = [rng.randint(-50, 50) for _ in range(n)]
            ett = EulerTourTree(n, values, seed=trial)
            oracle = Oracle(n, values)
            edges = []
            for step in range(400):
                op = rng.random()
                u, v = rng.randrange(n), rng.randrange(n)
                if op < 0.35 and u != v and not oracle.connected(u, v):
                    ett.link(u, v)
                    oracle.adj[u].add(v)
                    oracle.adj[v].add(u)
                    edges.append((u, v))
                elif op < 0.55 and edges:
                    u, v = edges.pop(rng.randrange(len(edges)))
                    ett.cut(u, v)
                    oracle.adj[u].discard(v)
                    oracle.adj[v].discard(u)
                elif op < 0.65:
                    ett.make_root(u)
                elif op < 0.75:
                    values[u] = rng.randint(-50, 50)
                    ett.set_value(u, values[u])
                    oracle.values[u] = values[u]
                # kiểm chứng sau mỗi thao tác
                assert ett.connected(u, v) == oracle.connected(u, v)
                comp = oracle.component(u)
                agg = ett.component(u)
                assert agg.size == len(comp)
                assert agg.total == sum(oracle.values[x] for x in comp)
                if step % 50 == 0:
                    ett.validate()
            ett.validate()


    def test_invalid_operations(self):
        ett = EulerTourTree(4, [1, 2, 3, 4])
        ett.link(0, 1)
        ett.link(1, 2)
        with self.assertRaises(ValueError):
            ett.link(0, 2)  # đã cùng cây
        with self.assertRaises(ValueError):
            ett.link(3, 3)
        with self.assertRaises(ValueError):
            ett.cut(0, 2)  # cùng cây nhưng không có cạnh trực tiếp
        with self.assertRaises(ValueError):
            ett.cut(0, 3)
        with self.assertRaises(IndexError):
            ett.link(0, 4)
        with self.assertRaises(ValueError):
            EulerTourTree(0)
        with self.assertRaises(ValueError):
            EulerTourTree(3, [1, 2])
        ett.validate()


    def test_cut_then_relink_different_shape(self):
        ett = EulerTourTree(5, [10, 20, 30, 40, 50])
        for u, v in [(0, 1), (1, 2), (2, 3), (3, 4)]:
            ett.link(u, v)
        assert ett.component(0).total == 150
        ett.cut(2, 3)
        assert ett.component(0).size == 3 and ett.component(0).total == 60
        assert ett.component(4).size == 2 and ett.component(4).total == 90
        ett.link(0, 4)  # nối lại theo hình khác
        assert ett.component(2).total == 150
        assert ett.has_edge(0, 4) and not ett.has_edge(2, 3)
        ett.validate()


    def test_make_root_preserves_component_and_tour(self):
        ett = EulerTourTree(6, list(range(6)))
        for u, v in [(0, 1), (1, 2), (1, 3), (3, 4), (3, 5)]:
            ett.link(u, v)
        for r in range(6):
            ett.make_root(r)
            assert ett.tour(r)[0] == (r, r)  # mục đầu là đỉnh gốc mới
            assert ett.component(r).total == 15
            ett.validate()


    def test_long_chain_cut_and_relink(self):
        n = 5000
        ett = EulerTourTree(n, [1] * n)
        for i in range(n - 1):
            ett.link(i, i + 1)
        assert ett.component(0).size == n
        ett.cut(n // 2 - 1, n // 2)
        assert ett.component(0).size == n // 2
        assert ett.component(n - 1).size == n - n // 2
        ett.link(0, n - 1)  # nối hai đầu thành chuỗi vòng quanh
        assert ett.component(123).size == n
        ett.validate()


    def test_single_vertex(self):
        ett = EulerTourTree(1, [42])
        assert ett.connected(0, 0)
        assert ett.component(0).size == 1 and ett.component(0).total == 42
        assert ett.tour(0) == [(0, 0)]
        ett.set_value(0, -1)
        assert ett.component(0).total == -1
        ett.validate()


    def test_tour_is_closed_walk(self):
        rng = random.Random(7)
        n = 200
        ett = EulerTourTree(n, seed=3)
        for v in range(1, n):  # cây ngẫu nhiên qua Prüfer-like link
            ett.link(v, rng.randrange(v))
        tour = ett.tour(0)
        assert len(tour) == 3 * n - 2
        for (_, h1), (t2, _) in zip(tour, tour[1:] + tour[:1]):
            assert h1 == t2
        ett.validate()


if __name__ == "__main__":
    unittest.main()
