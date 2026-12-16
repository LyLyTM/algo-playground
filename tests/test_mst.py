import itertools
import random
import unittest

from algo_playground.mst import MSTStats, UnionFind, boruvka, kruskal, prim

ALGOS = [kruskal, prim, boruvka]


def brute_force_total(n, edges):
    """Oracle: duyệt mọi tập con cạnh, lấy rừng khung rẻ nhất phủ đúng
    các thành phần liên thông của đồ thị gốc."""
    clean = [(min(u, v), max(u, v), w) for u, v, w in edges if u != v]
    # thành phần của đồ thị gốc
    uf = UnionFind(n)
    for u, v, _ in clean:
        uf.union(u, v)
    need = n - uf.count
    best = None
    for combo in itertools.combinations(clean, need):
        uf2 = UnionFind(n)
        ok = True
        for u, v, _ in combo:
            if not uf2.union(u, v):
                ok = False
                break
        if ok:
            total = sum(w for _, _, w in combo)
            if best is None or total < best:
                best = total
    return 0 if best is None else best


def check_forest(test, n, edges, result):
    uf = UnionFind(n)
    edge_set = {(min(u, v), max(u, v), w) for u, v, w in edges if u != v}
    for u, v, w in result.edges:
        test.assertIn((u, v, w), edge_set)
        test.assertTrue(uf.union(u, v), "kết quả chứa chu trình")
    test.assertEqual(len(result.edges), n - result.components)
    test.assertEqual(result.total_weight, sum(w for _, _, w in result.edges))


class TestUnionFind(unittest.TestCase):
    def test_basic(self):
        uf = UnionFind(5)
        self.assertEqual(uf.count, 5)
        self.assertTrue(uf.union(0, 1))
        self.assertTrue(uf.union(1, 2))
        self.assertFalse(uf.union(0, 2))
        self.assertTrue(uf.connected(0, 2))
        self.assertFalse(uf.connected(0, 3))
        self.assertEqual(uf.count, 3)

    def test_random_vs_naive(self):
        rng = random.Random(7)
        for _ in range(50):
            n = rng.randint(1, 30)
            uf = UnionFind(n)
            groups = [{i} for i in range(n)]
            for _ in range(60):
                a, b = rng.randrange(n), rng.randrange(n)
                ga = next(g for g in groups if a in g)
                gb = next(g for g in groups if b in g)
                expected = ga is not gb
                self.assertEqual(uf.union(a, b), expected)
                if expected:
                    ga |= gb
                    groups.remove(gb)
                self.assertEqual(uf.count, len(groups))


class TestMST(unittest.TestCase):
    def test_known_graph(self):
        edges = [(0, 1, 4), (0, 2, 1), (1, 2, 2), (1, 3, 5), (2, 3, 8), (2, 4, 10), (3, 4, 2)]
        for algo in ALGOS:
            result = algo(5, edges)
            self.assertEqual(result.total_weight, 10)
            self.assertEqual(result.components, 1)
            check_forest(self, 5, edges, result)

    def test_disconnected_forest(self):
        edges = [(0, 1, 1), (2, 3, 5)]
        for algo in ALGOS:
            result = algo(5, edges)
            self.assertEqual(result.total_weight, 6)
            self.assertEqual(result.components, 3)
            check_forest(self, 5, edges, result)

    def test_negative_weights_and_self_loops(self):
        edges = [(0, 0, -100), (0, 1, -5), (1, 2, -1), (0, 2, 3)]
        for algo in ALGOS:
            result = algo(3, edges)
            self.assertEqual(result.total_weight, -6)

    def test_all_equal_weights(self):
        # Trọng số hòa toàn bộ: Borůvka phải phá hòa đúng, không chu trình.
        n = 8
        edges = [(i, j, 1) for i in range(n) for j in range(i + 1, n)]
        for algo in ALGOS:
            result = algo(n, edges)
            self.assertEqual(result.total_weight, n - 1)
            check_forest(self, n, edges, result)

    def test_empty_and_single(self):
        for algo in ALGOS:
            self.assertEqual(algo(0, []).total_weight, 0)
            r = algo(1, [(0, 0, 5)])
            self.assertEqual((r.total_weight, r.components), (0, 1))

    def test_out_of_range(self):
        for algo in ALGOS:
            with self.assertRaises(ValueError):
                algo(3, [(0, 3, 1)])

    def test_vs_brute_force_oracle(self):
        rng = random.Random(42)
        for trial in range(300):
            n = rng.randint(1, 8)
            pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
            rng.shuffle(pairs)
            m = rng.randint(0, min(len(pairs), 12))
            edges = [(u, v, rng.randint(-3, 9)) for u, v in pairs[:m]]
            expected = brute_force_total(n, edges)
            for algo in ALGOS:
                result = algo(n, edges)
                self.assertEqual(result.total_weight, expected,
                                 f"{algo.__name__} trial={trial} n={n} edges={edges}")
                check_forest(self, n, edges, result)

    def test_three_algos_agree_large(self):
        rng = random.Random(123)
        for n, m in [(200, 800), (500, 20000), (1000, 999)]:
            edges = []
            for _ in range(m):
                u, v = rng.randrange(n), rng.randrange(n)
                if u != v:
                    edges.append((u, v, rng.randint(1, 1000)))
            totals = [algo(n, edges).total_weight for algo in ALGOS]
            self.assertEqual(totals[0], totals[1])
            self.assertEqual(totals[0], totals[2])

    def test_stats(self):
        n = 64
        rng = random.Random(9)
        edges = [(i, i + 1, 1) for i in range(n - 1)] + \
                [(rng.randrange(n), rng.randrange(n), 100) for _ in range(500)]
        ks, ps, bs = MSTStats(), MSTStats(), MSTStats()
        kruskal(n, edges, stats=ks)
        prim(n, edges, stats=ps)
        boruvka(n, edges, stats=bs)
        # Kruskal dừng sớm: cạnh trọng số 1 đủ cây, không xét cạnh 100.
        self.assertEqual(ks.edges_examined, n - 1)
        self.assertGreater(ps.heap_pushes, n)
        # Borůvka: pha <= log2(n)+1 vì thành phần giảm >= một nửa.
        self.assertLessEqual(bs.phases, 7)
        self.assertEqual(bs.edges_examined, bs.phases * len(
            [(u, v, w) for u, v, w in edges if u != v]))


if __name__ == "__main__":
    unittest.main()
