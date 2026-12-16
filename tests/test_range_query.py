"""Oracle tests for range-query structures against a plain list."""

import math
import random
import unittest

from algo_playground.range_query import (
    FenwickTree,
    SegmentTree,
    SparseTable,
    SqrtDecomposition,
)


def random_range(rng, n, allow_empty=True):
    l = rng.randrange(n + 1)
    r = rng.randrange(n + 1)
    if l > r:
        l, r = r, l
    if not allow_empty and l == r:
        if r < n:
            r += 1
        else:
            l -= 1
    return l, r


class TestFenwick(unittest.TestCase):
    def test_oracle_random_ops(self):
        rng = random.Random(7)
        for n in (1, 2, 3, 17, 128, 1000):
            vals = [rng.randrange(-50, 50) for _ in range(n)]
            ft = FenwickTree(vals)
            oracle = list(vals)
            for _ in range(600):
                if rng.random() < 0.4:
                    i = rng.randrange(n)
                    d = rng.randrange(-20, 21)
                    ft.add(i, d)
                    oracle[i] += d
                else:
                    l, r = random_range(rng, n)
                    self.assertEqual(ft.range_sum(l, r), sum(oracle[l:r]))
                    self.assertEqual(ft.prefix_sum(r), sum(oracle[:r]))
            self.assertEqual(ft.total(), sum(oracle))
            self.assertEqual(len(ft), n)

    def test_find_kth_binary_and_weighted(self):
        rng = random.Random(11)
        for n in (1, 5, 64, 257):
            vals = [rng.choice([0, 0, 1, 1, 3]) for _ in range(n)]
            if sum(vals) == 0:
                vals[0] = 1
            ft = FenwickTree(vals)
            prefix = []
            s = 0
            for v in vals:
                s += v
                prefix.append(s)
            for k in range(sum(vals)):
                expected = next(i for i, p in enumerate(prefix) if p > k)
                self.assertEqual(ft.find_kth(k), expected)
            with self.assertRaises(ValueError):
                ft.find_kth(sum(vals))
            with self.assertRaises(ValueError):
                ft.find_kth(-1)

    def test_empty_and_bounds(self):
        ft = FenwickTree()
        self.assertEqual(len(ft), 0)
        self.assertEqual(ft.total(), 0)
        self.assertEqual(ft.range_sum(0, 0), 0)
        with self.assertRaises(IndexError):
            ft.add(0, 1)
        ft = FenwickTree([1, 2])
        with self.assertRaises(IndexError):
            ft.range_sum(1, 3)
        with self.assertRaises(IndexError):
            ft.range_sum(2, 1)


class TestSegmentTree(unittest.TestCase):
    def test_oracle_random_ops(self):
        rng = random.Random(13)
        for n in (1, 2, 3, 16, 100, 511):
            vals = [rng.randrange(-100, 100) for _ in range(n)]
            st = SegmentTree(vals)
            oracle = list(vals)
            for _ in range(800):
                l, r = random_range(rng, n)
                roll = rng.random()
                if roll < 0.35:
                    d = rng.randrange(-30, 31)
                    st.range_add(l, r, d)
                    for i in range(l, r):
                        oracle[i] += d
                elif roll < 0.6:
                    self.assertEqual(st.range_sum(l, r), sum(oracle[l:r]))
                elif l < r:
                    self.assertEqual(st.range_min(l, r), min(oracle[l:r]))
                    self.assertEqual(st.range_max(l, r), max(oracle[l:r]))
            for i in range(n):
                self.assertEqual(st.point_query(i), oracle[i])

    def test_lazy_stacking_and_empty(self):
        st = SegmentTree([5, 1, 4])
        st.range_add(0, 3, 10)
        st.range_add(1, 2, -100)
        st.range_add(0, 3, 1)
        self.assertEqual(st.range_sum(0, 3), 5 + 10 + 1 + (1 + 10 - 100 + 1) + (4 + 10 + 1))
        self.assertEqual(st.range_min(0, 3), -88)
        self.assertEqual(st.range_max(0, 3), 16)
        self.assertEqual(st.range_sum(2, 2), 0)
        with self.assertRaises(ValueError):
            st.range_min(1, 1)
        with self.assertRaises(IndexError):
            st.range_add(0, 4, 1)
        empty = SegmentTree([])
        self.assertEqual(empty.range_sum(0, 0), 0)


class TestSparseTable(unittest.TestCase):
    def test_min_max_gcd_oracle(self):
        rng = random.Random(17)
        for n in (1, 2, 7, 64, 1000):
            vals = [rng.randrange(1, 500) for _ in range(n)]
            st_min = SparseTable(vals, op=min)
            st_max = SparseTable(vals, op=max)
            st_gcd = SparseTable(vals, op=math.gcd)
            for _ in range(500):
                l, r = random_range(rng, n, allow_empty=False)
                self.assertEqual(st_min.query(l, r), min(vals[l:r]))
                self.assertEqual(st_max.query(l, r), max(vals[l:r]))
                g = 0
                for v in vals[l:r]:
                    g = math.gcd(g, v)
                self.assertEqual(st_gcd.query(l, r), g)
            self.assertEqual(st_min.levels, n.bit_length())

    def test_power_of_two_and_empty(self):
        st = SparseTable([3, 1, 4, 1, 5, 9, 2, 6])
        self.assertEqual(st.query(0, 8), 1)
        self.assertEqual(st.query(4, 8), 2)
        self.assertEqual(st.query(5, 6), 9)
        with self.assertRaises(ValueError):
            st.query(3, 3)


class TestSqrtDecomposition(unittest.TestCase):
    def test_oracle_random_ops(self):
        rng = random.Random(19)
        for n in (1, 2, 10, 100, 999):
            vals = [rng.randrange(-100, 100) for _ in range(n)]
            sd = SqrtDecomposition(vals)
            oracle = list(vals)
            for _ in range(800):
                l, r = random_range(rng, n)
                roll = rng.random()
                if roll < 0.4:
                    d = rng.randrange(-30, 31)
                    sd.range_add(l, r, d)
                    for i in range(l, r):
                        oracle[i] += d
                elif roll < 0.7:
                    self.assertEqual(sd.range_sum(l, r), sum(oracle[l:r]))
                elif l < r:
                    self.assertEqual(sd.range_min(l, r), min(oracle[l:r]))
            for i in range(n):
                self.assertEqual(sd.point_query(i), oracle[i])
            self.assertEqual(sd.block_size, max(1, math.isqrt(n)))

    def test_lazy_then_partial_overlap(self):
        # Whole-block lazy tag, then partial updates inside tagged blocks:
        # the classic place sqrt decomposition bookkeeping goes wrong.
        sd = SqrtDecomposition(list(range(100)))
        sd.range_add(0, 100, 1000)
        sd.range_add(5, 15, -500)
        sd.range_add(90, 100, 7)
        oracle = [i + 1000 for i in range(100)]
        for i in range(5, 15):
            oracle[i] -= 500
        for i in range(90, 100):
            oracle[i] += 7
        self.assertEqual(sd.range_sum(0, 100), sum(oracle))
        self.assertEqual(sd.range_min(0, 100), min(oracle))
        self.assertEqual(sd.range_sum(3, 97), sum(oracle[3:97]))
        with self.assertRaises(ValueError):
            sd.range_min(4, 4)


class TestCrossStructure(unittest.TestCase):
    def test_same_workload_agrees(self):
        rng = random.Random(23)
        n = 300
        vals = [rng.randrange(0, 100) for _ in range(n)]
        seg = SegmentTree(vals)
        sqrt = SqrtDecomposition(vals)
        oracle = list(vals)
        for _ in range(500):
            l, r = random_range(rng, n)
            if rng.random() < 0.5:
                d = rng.randrange(-10, 11)
                seg.range_add(l, r, d)
                sqrt.range_add(l, r, d)
                for i in range(l, r):
                    oracle[i] += d
            else:
                self.assertEqual(seg.range_sum(l, r), sqrt.range_sum(l, r))
                self.assertEqual(seg.range_sum(l, r), sum(oracle[l:r]))
                if l < r:
                    self.assertEqual(seg.range_min(l, r), sqrt.range_min(l, r))


if __name__ == "__main__":
    unittest.main()
