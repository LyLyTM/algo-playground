import random
import unittest

from algo_playground.btree import BTreeMap


class TestBTreeMap(unittest.TestCase):
    def test_random_ops_vs_oracle(self):
        for t in (2, 3, 4, 16):
            for trial in range(20):
                rng = random.Random(t * 1000 + trial)
                tree, oracle = BTreeMap(t), {}
                for step in range(600):
                    k = rng.randrange(300)
                    if rng.random() < 0.55:
                        tree[k] = k * 10
                        oracle[k] = k * 10
                    else:
                        self.assertEqual(tree.discard(k), k in oracle)
                        oracle.pop(k, None)
                    if step % 50 == 0:
                        tree.validate()
                        self.assertEqual(list(tree.items()), sorted(oracle.items()))
                        self.assertEqual(len(tree), len(oracle))
                tree.validate()
                self.assertEqual(list(tree.items()), sorted(oracle.items()))

    def test_rank_select_floor_ceiling_range(self):
        rng = random.Random(7)
        keys = rng.sample(range(5000), 800)
        tree = BTreeMap(4)
        for k in keys:
            tree[k] = -k
        ks = sorted(keys)
        for i, k in enumerate(ks):
            self.assertEqual(tree.select(i), k)
            self.assertEqual(tree.rank(k), i)
        for k in range(-10, 5010, 137):
            self.assertEqual(tree.rank(k), sum(1 for x in ks if x < k))
            fl = [x for x in ks if x <= k]
            ce = [x for x in ks if x >= k]
            self.assertEqual(tree.floor_key(k), fl[-1] if fl else None)
            self.assertEqual(tree.ceiling_key(k), ce[0] if ce else None)
        self.assertEqual(
            tree.range_items(1000, 2000),
            [(k, -k) for k in ks if 1000 <= k <= 2000],
        )
        with self.assertRaises(IndexError):
            tree.select(len(ks))
        with self.assertRaises(IndexError):
            tree.select(-1)

    def test_sorted_and_reverse_insert_delete_all(self):
        for t in (2, 8, 32):
            for order in (range(2000), range(1999, -1, -1)):
                tree = BTreeMap(t)
                for k in order:
                    tree[k] = k
                tree.validate()
                self.assertEqual(list(tree.keys()), list(range(2000)))
                for k in range(0, 2000, 2):
                    self.assertTrue(tree.discard(k))
                tree.validate()
                self.assertEqual(list(tree.keys()), list(range(1, 2000, 2)))
                for k in range(1, 2000, 2):
                    self.assertTrue(tree.discard(k))
                tree.validate()
                self.assertEqual(len(tree), 0)
                self.assertEqual(tree.height(), 1)

    def test_update_existing_and_errors(self):
        tree = BTreeMap(3)
        for k in range(100):
            tree[k] = k
        tree[50] = "năm mươi"
        self.assertEqual(len(tree), 100)
        self.assertEqual(tree[50], "năm mươi")
        tree.validate()
        with self.assertRaises(KeyError):
            tree[10_000]
        with self.assertRaises(KeyError):
            del tree[10_000]
        with self.assertRaises(ValueError):
            BTreeMap(1)
        self.assertIn(42, tree)
        self.assertNotIn(10_000, tree)

    def test_bulk_load_all_sizes(self):
        for t in (2, 3, 5, 16, 64):
            for n in list(range(0, 300)) + [1000, 4095, 4096, 10000]:
                tree = BTreeMap.bulk_load([(i, i * i) for i in range(n)], t)
                tree.validate()
                self.assertEqual(list(tree.keys()), list(range(n)), (t, n))
                for i in range(0, n, 2):
                    self.assertTrue(tree.discard(i))
                tree.validate()
                self.assertEqual(list(tree.keys()), list(range(1, n, 2)), (t, n))

    def test_bulk_load_rejects_unsorted(self):
        with self.assertRaises(ValueError):
            BTreeMap.bulk_load([(2, 0), (1, 0)])
        with self.assertRaises(ValueError):
            BTreeMap.bulk_load([(1, 0), (1, 0)])

    def test_bulk_load_denser_than_incremental(self):
        n = 50_000
        bulk = BTreeMap.bulk_load([(i, i) for i in range(n)], 32)
        inc = BTreeMap(32)
        for i in range(n):
            inc[i] = i
        bulk.validate()
        inc.validate()
        self.assertLess(bulk.node_count(), inc.node_count())
        self.assertLessEqual(bulk.height(), inc.height())

    def test_height_grows_logarithmically(self):
        # t=64: mỗi node tối đa 127 khóa/128 con -> 1 triệu khóa chỉ cần ~3 tầng
        tree = BTreeMap.bulk_load([(i, i) for i in range(200_000)], 64)
        self.assertLessEqual(tree.height(), 3)
        tree.reset_stats()
        for k in range(0, 200_000, 997):
            self.assertEqual(tree[k], k)
        visits_per_lookup = tree.node_visits / len(range(0, 200_000, 997))
        self.assertLessEqual(visits_per_lookup, 3)


if __name__ == "__main__":
    unittest.main()
