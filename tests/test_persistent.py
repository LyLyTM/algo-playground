import math
import random
import unittest

from algo_playground.persistent import KthInSubarray, PersistentSegmentTree


class TestPersistentSegmentTree(unittest.TestCase):
    def test_branching_versions_match_oracle(self):
        rng = random.Random(42)
        for n in (1, 2, 3, 16, 100):
            tree = PersistentSegmentTree(n)
            roots = [tree.build([rng.randint(-5, 5) for _ in range(n)])]
            oracle = [tree.to_list(roots[0])]
            for _ in range(200):
                parent = rng.randrange(len(roots))  # branch off any version
                pos, val = rng.randrange(n), rng.randint(-9, 9)
                roots.append(tree.update(roots[parent], pos, val))
                new = oracle[parent][:]
                new[pos] = val
                oracle.append(new)
            for root, expected in zip(roots, oracle):
                self.assertEqual(tree.to_list(root), expected)
                for _ in range(10):
                    l = rng.randrange(n + 1)
                    r = rng.randrange(l, n + 1)
                    self.assertEqual(tree.range_sum(root, l, r), sum(expected[l:r]))

    def test_old_versions_unchanged_and_add(self):
        tree = PersistentSegmentTree(4)
        r0 = tree.build([1, 2, 3, 4])
        r1 = tree.add(r0, 2, 100)
        r2 = tree.add(r1, 2, -100)
        self.assertEqual(tree.to_list(r0), [1, 2, 3, 4])
        self.assertEqual(tree.to_list(r1), [1, 2, 103, 4])
        self.assertEqual(tree.to_list(r2), [1, 2, 3, 4])
        self.assertEqual(tree.add(r0, 0, 0), r0)  # no-op keeps the root

    def test_update_creates_log_nodes(self):
        for n in (16, 1024, 100_000):
            tree = PersistentSegmentTree(n)
            root = tree.build([1] * n)
            before = tree.node_count
            tree.update(root, n // 3, 7)
            created = tree.node_count - before
            self.assertLessEqual(created, math.ceil(math.log2(n)) + 1)
            self.assertGreaterEqual(created, 1)

    def test_sparse_build_shares_null_subtrees(self):
        tree = PersistentSegmentTree(100_000)
        values = [0] * 100_000
        values[12345] = 5
        values[99999] = -2
        root = tree.build(values)
        self.assertEqual(tree.range_sum(root, 0, 100_000), 3)
        # Two non-zero leaves: O(log n) nodes each, not O(n).
        self.assertLess(tree.node_count, 4 * 17)
        self.assertEqual(tree.build([0] * 100_000), tree.empty_root)

    def test_merge_and_diff(self):
        rng = random.Random(7)
        n = 64
        tree = PersistentSegmentTree(n)
        base = [rng.randint(0, 9) for _ in range(n)]
        r_base = tree.build(base)
        delta = [0] * n
        r_delta = tree.empty_root
        for pos in rng.sample(range(n), 5):
            delta[pos] = rng.randint(1, 9)
            r_delta = tree.add(r_delta, pos, delta[pos])
        merged = tree.merge(r_base, r_delta)
        self.assertEqual(tree.to_list(merged),
                         [b + d for b, d in zip(base, delta)])
        self.assertEqual(tree.to_list(tree.merge(r_base, tree.empty_root)), base)
        self.assertEqual(tree.diff_positions(r_base, merged),
                         sorted(i for i, d in enumerate(delta) if d))
        self.assertEqual(tree.diff_positions(r_base, r_base), [])
        # Independently built identical versions share no nodes but diff = [].
        twin = tree.build(base)
        self.assertEqual(tree.diff_positions(r_base, twin), [])

    def test_errors(self):
        with self.assertRaises(ValueError):
            PersistentSegmentTree(0)
        tree = PersistentSegmentTree(4)
        with self.assertRaises(ValueError):
            tree.build([1, 2])
        root = tree.build([1, 2, 3, 4])
        with self.assertRaises(IndexError):
            tree.update(root, 4, 0)
        with self.assertRaises(IndexError):
            tree.range_sum(root, 3, 2)
        with self.assertRaises(IndexError):
            tree.range_sum(root, 0, 5)


class TestKthInSubarray(unittest.TestCase):
    def test_kth_and_counts_match_oracle(self):
        rng = random.Random(123)
        for n in (1, 2, 17, 200):
            values = [rng.randint(-10, 10) for _ in range(n)]  # many duplicates
            index = KthInSubarray(values)
            for _ in range(300):
                l = rng.randrange(n)
                r = rng.randrange(l + 1, n + 1)
                window = sorted(values[l:r])
                k = rng.randrange(1, r - l + 1)
                self.assertEqual(index.kth(l, r, k), window[k - 1])
                x = rng.randint(-12, 12)
                self.assertEqual(index.count_leq(l, r, x),
                                 sum(1 for v in values[l:r] if v <= x))
                lo, hi = sorted((rng.randint(-12, 12), rng.randint(-12, 12)))
                self.assertEqual(index.count_between(l, r, lo, hi),
                                 sum(1 for v in values[l:r] if lo <= v <= hi))

    def test_node_growth_is_n_log_sigma(self):
        rng = random.Random(5)
        n = 4096
        values = [rng.randrange(1_000_000) for _ in range(n)]
        index = KthInSubarray(values)
        # Each prefix adds at most ceil(log2(sigma)) + 1 nodes.
        self.assertLessEqual(index.node_count, n * (math.ceil(math.log2(n)) + 1))

    def test_errors(self):
        index = KthInSubarray([3, 1, 2])
        with self.assertRaises(ValueError):
            index.kth(0, 3, 0)
        with self.assertRaises(ValueError):
            index.kth(0, 3, 4)
        with self.assertRaises(IndexError):
            index.kth(2, 1, 1)
        self.assertEqual(index.count_between(0, 3, 5, 1), 0)


if __name__ == "__main__":
    unittest.main()
