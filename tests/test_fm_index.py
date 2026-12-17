import random
import unittest

from algo_playground.fm_index import FMIndex, bwt_inverse, bwt_transform


def brute_positions(text, pattern):
    return [i for i in range(len(text) - len(pattern) + 1)
            if text[i:i + len(pattern)] == pattern]


class TestBWT(unittest.TestCase):
    def test_banana(self):
        self.assertEqual(bwt_transform("banana"), "annb$aa")
        self.assertEqual(bwt_inverse("annb$aa"), "banana")

    def test_roundtrip_random(self):
        rng = random.Random(20261217)
        for _ in range(200):
            alphabet = "abcd"[:rng.randint(1, 4)]
            text = "".join(rng.choice(alphabet)
                           for _ in range(rng.randint(0, 60)))
            self.assertEqual(bwt_inverse(bwt_transform(text)), text)

    def test_sentinel_validation(self):
        with self.assertRaises(ValueError):
            bwt_transform("a$b")
        with self.assertRaises(ValueError):
            bwt_inverse("annbaa")          # no sentinel
        with self.assertRaises(ValueError):
            bwt_inverse("a$$b")            # two sentinels
        self.assertEqual(bwt_transform(""), "$")
        self.assertEqual(bwt_inverse("$"), "")


class TestFMIndex(unittest.TestCase):
    def test_banana(self):
        idx = FMIndex("banana")
        self.assertEqual(idx.count_occurrences("ana"), 2)
        self.assertEqual(idx.find_occurrences("ana"), [1, 3])
        self.assertEqual(idx.find_occurrences("a"), [1, 3, 5])
        self.assertEqual(idx.count_occurrences("xyz"), 0)
        self.assertIn("nan", idx)
        self.assertNotIn("nab", idx)
        self.assertEqual(idx.reconstruct(), "banana")
        self.assertEqual(idx.extract(1, 3), "ana")

    def test_against_brute_force(self):
        rng = random.Random(42)
        for trial in range(300):
            alphabet = "abcd"[:rng.randint(1, 4)]
            n = rng.randint(0, 80)
            text = "".join(rng.choice(alphabet) for _ in range(n))
            idx = FMIndex(text,
                          occ_step=rng.choice([1, 2, 3, 7, 128]),
                          sa_step=rng.choice([1, 2, 5, 32]))
            self.assertEqual(idx.reconstruct(), text)
            self.assertEqual(len(idx), n)
            patterns = set()
            for _ in range(12):
                if n:
                    i = rng.randrange(n)
                    patterns.add(text[i:i + rng.randint(1, 6)])
                patterns.add("".join(rng.choice(alphabet + "z")
                                     for _ in range(rng.randint(1, 5))))
            for pattern in patterns:
                expected = brute_positions(text, pattern)
                self.assertEqual(idx.count_occurrences(pattern),
                                 len(expected), (text, pattern))
                self.assertEqual(idx.find_occurrences(pattern),
                                 expected, (text, pattern))
                self.assertLessEqual(idx.last_locate_steps,
                                     idx._sa_step)
            if n:
                for _ in range(4):
                    start = rng.randrange(n)
                    length = rng.randint(0, n - start)
                    self.assertEqual(idx.extract(start, length),
                                     text[start:start + length])

    def test_bytes_and_large_alphabet(self):
        data = bytes(range(256)) * 3
        idx = FMIndex(data)
        self.assertEqual(idx.reconstruct(), data)
        self.assertEqual(idx.find_occurrences(bytes([250, 251, 252])),
                         [250, 506, 762])
        # Alphabet > 255 symbols exercises the non-bytes rank path.
        text = "".join(chr(0x100 + i) for i in range(400)) * 2
        idx = FMIndex(text, occ_step=16, sa_step=8)
        self.assertEqual(idx.reconstruct(), text)
        self.assertEqual(idx.count_occurrences(text[10:20]), 2)
        self.assertEqual(idx.find_occurrences(text[10:20]), [10, 410])

    def test_repetitive_runs_collapse(self):
        idx = FMIndex("ab" * 5000)
        self.assertLess(idx.bwt_runs, 10)
        rng = random.Random(7)
        noisy = "".join(rng.choice("abcd") for _ in range(10000))
        self.assertGreater(FMIndex(noisy).bwt_runs, 5000)

    def test_size_shrinks_with_steps(self):
        rng = random.Random(3)
        text = "".join(rng.choice("abcdefgh") for _ in range(20000))
        small = FMIndex(text, occ_step=512, sa_step=128)
        big = FMIndex(text, occ_step=16, sa_step=4)
        self.assertLess(small.index_size_bytes(), big.index_size_bytes())

    def test_validation(self):
        idx = FMIndex("banana")
        with self.assertRaises(ValueError):
            idx.count_occurrences("")
        with self.assertRaises(TypeError):
            idx.count_occurrences(b"ana")
        with self.assertRaises(ValueError):
            idx.extract(4, 3)
        with self.assertRaises(ValueError):
            FMIndex("banana", occ_step=0)
        empty = FMIndex("")
        self.assertEqual(empty.count_occurrences("a"), 0)
        self.assertEqual(empty.find_occurrences("a"), [])
        self.assertEqual(empty.reconstruct(), "")


if __name__ == "__main__":
    unittest.main()
