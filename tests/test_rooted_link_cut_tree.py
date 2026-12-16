"""Test RootedLinkCutTree (subtree aggregate bằng virtual children).

Oracle: rừng có gốc naive (parent + children set), mọi aggregate tính
lại bằng DFS/leo parent từ đầu sau từng thao tác.
"""

import random
import unittest

from algo_playground.link_cut_tree import RootedLinkCutTree


class OracleRootedForest:
    def __init__(self, n, values):
        self.values = list(values)
        self.parent = [-1] * n
        self.children = [set() for _ in range(n)]

    def root(self, x):
        while self.parent[x] != -1:
            x = self.parent[x]
        return x

    def subtree_nodes(self, x):
        out, stack = [], [x]
        while stack:
            y = stack.pop()
            out.append(y)
            stack.extend(self.children[y])
        return out

    def agg(self, nodes):
        vs = [self.values[i] for i in nodes]
        return (sum(vs), min(vs), max(vs), len(vs))

    def subtree_agg(self, x):
        return self.agg(self.subtree_nodes(x))

    def path_agg(self, x):
        nodes = []
        while x != -1:
            nodes.append(x)
            x = self.parent[x]
        return self.agg(nodes)

    def lca(self, u, v):
        anc = set()
        while u != -1:
            anc.add(u)
            u = self.parent[u]
        while v not in anc:
            v = self.parent[v]
            if v == -1:
                return None
        return v


class TestRootedLinkCutTree(unittest.TestCase):
    def test_random_forests_against_oracle(self):
        for seed in range(30):
            rng = random.Random(seed)
            n = 40
            values = [rng.randint(-20, 20) for _ in range(n)]
            tree = RootedLinkCutTree(n, values)
            oracle = OracleRootedForest(n, values)
            for step in range(400):
                a, b = rng.randrange(n), rng.randrange(n)
                roll = rng.random()
                if roll < 0.30:
                    expected = (
                        oracle.parent[a] == -1
                        and a != b
                        and oracle.root(b) != a
                    )
                    self.assertEqual(tree.link(a, b), expected,
                                     (seed, step, "link", a, b))
                    if expected:
                        oracle.parent[a] = b
                        oracle.children[b].add(a)
                elif roll < 0.50:
                    expected = oracle.parent[a] != -1
                    self.assertEqual(tree.cut(a), expected,
                                     (seed, step, "cut", a))
                    if expected:
                        oracle.children[oracle.parent[a]].discard(a)
                        oracle.parent[a] = -1
                elif roll < 0.60:
                    oracle.values[a] = rng.randint(-20, 20)
                    tree.set_value(a, oracle.values[a])
                # Kiểm một mẫu đỉnh sau mỗi thao tác, toàn bộ định kỳ.
                probe = range(n) if step % 25 == 0 else [a, b, rng.randrange(n)]
                for x in probe:
                    self.assertEqual(tuple(tree.subtree_aggregate(x)),
                                     oracle.subtree_agg(x),
                                     (seed, step, "subtree", x))
                    self.assertEqual(tuple(tree.path_to_root_aggregate(x)),
                                     oracle.path_agg(x),
                                     (seed, step, "path", x))
                    self.assertEqual(tree.parent(x), oracle.parent[x])
                    self.assertEqual(tree.find_root(x), oracle.root(x))
                if step % 25 == 0:
                    u, v = rng.randrange(n), rng.randrange(n)
                    expected_lca = oracle.lca(u, v)
                    if expected_lca is None:
                        with self.assertRaises(ValueError):
                            tree.lca(u, v)
                    else:
                        self.assertEqual(tree.lca(u, v), expected_lca)

    def test_link_rejections(self):
        tree = RootedLinkCutTree(4, [1, 2, 3, 4])
        self.assertFalse(tree.link(0, 0))       # tự vòng
        self.assertTrue(tree.link(1, 0))
        self.assertFalse(tree.link(1, 2))       # 1 không còn là gốc
        self.assertFalse(tree.link(0, 1))       # 1 trong cây của 0: chu trình
        self.assertTrue(tree.link(2, 1))
        self.assertFalse(tree.link(0, 2))       # hậu duệ của chính nó
        self.assertEqual(tree.subtree_aggregate(0).total, 1 + 2 + 3)
        self.assertFalse(tree.cut(0))           # gốc không có cha để cắt
        self.assertTrue(tree.cut(1))
        self.assertEqual(tree.subtree_aggregate(0).size, 1)
        self.assertEqual(tree.subtree_aggregate(1).total, 2 + 3)

    def test_star_virtual_min_max_churn(self):
        # Hub có nhiều con ảo: xóa con giữ min/max phải lộ min/max kế tiếp
        # (đây là chỗ multiset heap lười dễ sai nhất).
        n = 201
        values = [0] + list(range(1, n))
        tree = RootedLinkCutTree(n, values)
        for leaf in range(1, n):
            self.assertTrue(tree.link(leaf, 0))
        agg = tree.subtree_aggregate(0)
        self.assertEqual((agg.minimum, agg.maximum, agg.size), (0, 200, 201))
        # Truy cập từng lá (đổi con ưu tiên của hub liên tục) rồi cắt dần
        # từ hai đầu giá trị.
        for leaf in range(1, n):
            tree.subtree_aggregate(leaf)
        self.assertEqual(tree.subtree_aggregate(0).maximum, 200)
        for leaf in list(range(200, 150, -1)) + list(range(1, 51)):
            self.assertTrue(tree.cut(leaf))
        agg = tree.subtree_aggregate(0)
        self.assertEqual((agg.minimum, agg.maximum, agg.size), (0, 150, 101))
        self.assertEqual(agg.total, sum(range(51, 151)))

    def test_chain_and_relink_subtree(self):
        n = 1000
        tree = RootedLinkCutTree(n, [1] * n)
        for i in range(1, n):
            self.assertTrue(tree.link(i, i - 1))
        self.assertEqual(tree.subtree_aggregate(0).size, n)
        self.assertEqual(tree.path_to_root_aggregate(n - 1).length, n)
        self.assertTrue(tree.cut(500))
        self.assertEqual(tree.subtree_aggregate(0).size, 500)
        self.assertEqual(tree.subtree_aggregate(500).size, 500)
        # Gắn lại cả nửa cây dưới một lá của nửa còn lại.
        self.assertTrue(tree.link(500, 499))
        self.assertEqual(tree.subtree_aggregate(0).size, n)
        tree.set_value(999, 1001)
        self.assertEqual(tree.subtree_aggregate(0).total, n + 1000)
        self.assertEqual(tree.subtree_aggregate(500).maximum, 1001)
        self.assertEqual(tree.lca(999, 123), 123)

    def test_empty_and_bounds(self):
        tree = RootedLinkCutTree(0)
        self.assertEqual(len(tree), 0)
        with self.assertRaises(IndexError):
            tree.subtree_aggregate(0)
        with self.assertRaises(ValueError):
            RootedLinkCutTree(3, [1, 2])
        with self.assertRaises(ValueError):
            RootedLinkCutTree(-1)


if __name__ == "__main__":
    unittest.main()
