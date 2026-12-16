"""Oracle tests for SkipListMap / TreapMap against dict + sorted keys."""

import bisect
import random
import unittest

from algo_playground.ordered import SkipListMap, TreapMap

FACTORIES = [("skip", lambda seed=0: SkipListMap(seed=seed)),
             ("treap", lambda seed=0: TreapMap(seed=seed))]


class OrderedMapOracle:
    """Reference model: plain dict, sorted() whenever order is needed."""

    def __init__(self):
        self.d = {}

    def keys(self):
        return sorted(self.d)

    def rank(self, x):
        return bisect.bisect_left(self.keys(), x)

    def floor(self, x):
        ks = self.keys()
        i = bisect.bisect_right(ks, x) - 1
        return ks[i] if i >= 0 else None

    def ceiling(self, x):
        ks = self.keys()
        i = bisect.bisect_left(ks, x)
        return ks[i] if i < len(ks) else None


class TestOrderedMaps(unittest.TestCase):
    def check_against_oracle(self, m, oracle, probes):
        self.assertEqual(len(m), len(oracle.d))
        self.assertEqual(list(m.items()), [(k, oracle.d[k]) for k in oracle.keys()])
        for x in probes:
            self.assertEqual(m.rank(x), oracle.rank(x), f"rank({x})")
            self.assertEqual(m.floor_key(x), oracle.floor(x), f"floor({x})")
            self.assertEqual(m.ceiling_key(x), oracle.ceiling(x), f"ceil({x})")
            self.assertEqual(x in m, x in oracle.d)
            if x in oracle.d:
                self.assertEqual(m[x], oracle.d[x])
        for i, k in enumerate(oracle.keys()):
            self.assertEqual(m.select(i), k, f"select({i})")

    def test_random_operations_match_oracle(self):
        for name, make in FACTORIES:
            with self.subTest(structure=name):
                rng = random.Random(1234)
                m, oracle = make(seed=7), OrderedMapOracle()
                for step in range(3000):
                    op = rng.random()
                    key = rng.randrange(400)
                    if op < 0.55:
                        m[key] = step
                        oracle.d[key] = step
                    elif op < 0.8:
                        if key in oracle.d:
                            del m[key]
                            del oracle.d[key]
                        else:
                            with self.assertRaises(KeyError):
                                del m[key]
                    else:
                        self.assertEqual(m.get(key), oracle.d.get(key))
                    if step % 500 == 499:
                        self.check_against_oracle(
                            m, oracle, [rng.randrange(-5, 405) for _ in range(30)])
                self.check_against_oracle(m, oracle, list(range(-2, 403, 17)))

    def test_empty_and_boundaries(self):
        for name, make in FACTORIES:
            with self.subTest(structure=name):
                m = make()
                self.assertEqual(len(m), 0)
                self.assertEqual(list(m.items()), [])
                self.assertIsNone(m.floor_key(10))
                self.assertIsNone(m.ceiling_key(10))
                self.assertEqual(m.rank(10), 0)
                self.assertEqual(m.range_items(0, 100), [])
                with self.assertRaises(IndexError):
                    m.select(0)
                with self.assertRaises(KeyError):
                    m[1]
                m[5] = "five"
                m[5] = "FIVE"  # overwrite, not duplicate
                self.assertEqual(len(m), 1)
                self.assertEqual(m[5], "FIVE")
                self.assertEqual(m.floor_key(4), None)
                self.assertEqual(m.ceiling_key(6), None)
                self.assertEqual(m.range_items(10, 1), [])  # hi < lo
                del m[5]
                self.assertEqual(len(m), 0)

    def test_sorted_and_reverse_insertion_stay_balanced(self):
        # The input order that degenerates a plain BST into a linked list.
        n = 5000
        for name, make in FACTORIES:
            for order in (range(n), range(n - 1, -1, -1)):
                with self.subTest(structure=name, order=order.start):
                    m = make(seed=3)
                    for k in order:
                        m[k] = k * 2
                    self.assertEqual(list(m.keys()), list(range(n)))
                    # Expected height is ~log_{1/p}(n) / ~4.3*ln(n);
                    # 64 is a generous ceiling that a degenerate
                    # structure (height n) could never meet.
                    self.assertLessEqual(m.height, 64)
                    self.assertEqual(m.select(0), 0)
                    self.assertEqual(m.select(n - 1), n - 1)
                    self.assertEqual(m.rank(n // 2), n // 2)

    def test_range_items(self):
        for name, make in FACTORIES:
            with self.subTest(structure=name):
                m = make(seed=1)
                for k in range(0, 200, 3):
                    m[k] = str(k)
                got = m.range_items(10, 50)
                want = [(k, str(k)) for k in range(0, 200, 3) if 10 <= k <= 50]
                self.assertEqual(got, want)
                self.assertEqual(m.range_items(500, 600), [])
                self.assertEqual(m.range_items(-100, -1), [])

    def test_string_keys(self):
        for name, make in FACTORIES:
            with self.subTest(structure=name):
                m = make(seed=2)
                for w in ["pear", "apple", "kiwi", "banana", "apple"]:
                    m[w] = len(w)
                self.assertEqual(list(m.keys()),
                                 ["apple", "banana", "kiwi", "pear"])
                self.assertEqual(m.floor_key("mango"), "kiwi")
                self.assertEqual(m.ceiling_key("mango"), "pear")
                self.assertEqual(m.rank("kiwi"), 2)

    def test_skip_list_pointer_overhead(self):
        # p=0.25 => expected pointers per node = 1/(1-p) = 1.333...
        m = SkipListMap(p=0.25, seed=11)
        n = 20000
        for k in range(n):
            m[k] = k
        ratio = m.total_pointers / n
        self.assertGreater(ratio, 1.25)
        self.assertLess(ratio, 1.45)

    def test_skip_list_rejects_bad_p(self):
        with self.assertRaises(ValueError):
            SkipListMap(p=0.0)
        with self.assertRaises(ValueError):
            SkipListMap(p=1.0)

    def test_treap_split_merge_roundtrip(self):
        rng = random.Random(99)
        keys = rng.sample(range(10000), 2000)
        m = TreapMap(seed=5)
        for k in keys:
            m[k] = k + 1
        for cut in (-1, 0, 2500, 5000, 9999, 10000):
            left, right = m.split(cut)
            self.assertEqual(len(m), 0)  # split consumes the original
            self.assertTrue(all(k < cut for k in left.keys()))
            self.assertTrue(all(k >= cut for k in right.keys()))
            self.assertEqual(len(left) + len(right), 2000)
            left.merge(right)
            self.assertEqual(list(left.items()),
                             [(k, k + 1) for k in sorted(keys)])
            self.assertEqual(len(right), 0)  # merge consumes other
            m = left

    def test_treap_merge_rejects_overlap(self):
        a, b = TreapMap(seed=1), TreapMap(seed=2)
        for k in (1, 5, 9):
            a[k] = k
        for k in (7, 12):
            b[k] = k
        with self.assertRaises(ValueError):
            a.merge(b)
        # Failed merge must not corrupt either side.
        self.assertEqual(list(a.keys()), [1, 5, 9])
        self.assertEqual(list(b.keys()), [7, 12])


if __name__ == "__main__":
    unittest.main()
