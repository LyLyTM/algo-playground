import random
import unittest

from algo_playground.fm_index import FMIndex
from algo_playground.r_index import RIndex


def brute(text, pattern):
    return [i for i in range(len(text) - len(pattern) + 1)
            if text[i:i + len(pattern)] == pattern]


class TestRIndex(unittest.TestCase):
    def test_banana(self):
        idx = RIndex("banana")
        self.assertEqual(idx.count_occurrences("ana"), 2)
        self.assertEqual(idx.find_occurrences("ana"), [1, 3])
        self.assertEqual(idx.find_occurrences("a"), [1, 3, 5])
        self.assertEqual(idx.find_occurrences("banana"), [0])
        self.assertEqual(idx.find_occurrences("xyz"), [])
        self.assertIn("nan", idx)
        self.assertNotIn("nab", idx)
        self.assertEqual(idx.reconstruct(), "banana")
        self.assertEqual(len(idx), 6)

    def test_empty_and_single(self):
        idx = RIndex("")
        self.assertEqual(idx.count_occurrences("a"), 0)
        self.assertEqual(idx.find_occurrences("a"), [])
        self.assertEqual(idx.reconstruct(), "")
        self.assertEqual(idx.bwt_runs, 1)
        idx = RIndex("a")
        self.assertEqual(idx.find_occurrences("a"), [0])
        self.assertEqual(idx.find_occurrences("aa"), [])
        self.assertEqual(idx.reconstruct(), "a")

    def test_all_same_char_locate_is_phi_not_lf_walk(self):
        # BWT of a^n$ has 2 runs; an LF-walk-to-sample locate would
        # take O(n) steps from middle rows, phi takes occ - 1.
        idx = RIndex("a" * 500)
        self.assertEqual(idx.bwt_runs, 2)
        self.assertEqual(idx.find_occurrences("aaa"), list(range(498)))
        self.assertEqual(idx.last_locate_steps, 497)
        self.assertEqual(idx.count_occurrences("a" * 500), 1)

    def test_bytes(self):
        idx = RIndex(b"mississippi")
        self.assertEqual(idx.find_occurrences(b"issi"), [1, 4])
        self.assertEqual(idx.reconstruct(), b"mississippi")
        with self.assertRaises(TypeError):
            idx.count_occurrences("issi")

    def test_errors(self):
        with self.assertRaises(TypeError):
            RIndex(123)
        idx = RIndex("abc")
        with self.assertRaises(ValueError):
            idx.count_occurrences("")
        with self.assertRaises(TypeError):
            idx.find_occurrences(b"a")

    def test_random_texts_vs_brute_force(self):
        rng = random.Random(20261217)
        for trial in range(300):
            alpha = rng.choice(["a", "ab", "abc", "abcd", "abcdef"])
            n = rng.randrange(0, 150)
            text = "".join(rng.choice(alpha) for _ in range(n))
            if trial % 3 == 0 and n > 10:      # repetitive shapes
                period = text[:rng.randrange(1, 10)]
                text = (period * (n // len(period) + 1))[:n]
            idx = RIndex(text)
            self.assertEqual(idx.reconstruct(), text)
            self.assertEqual(idx.bwt_runs, FMIndex(text).bwt_runs)
            for _ in range(25):
                if n and rng.random() < 0.7:
                    i = rng.randrange(n)
                    pattern = text[i:i + rng.randrange(1, 9)] or "a"
                else:
                    pattern = "".join(rng.choice(alpha + "z")
                                      for _ in range(rng.randrange(1, 7)))
                expected = brute(text, pattern)
                self.assertEqual(idx.find_occurrences(pattern), expected,
                                 (text, pattern))
                self.assertEqual(idx.count_occurrences(pattern),
                                 len(expected))
                self.assertEqual(pattern in idx, bool(expected))
                if expected:
                    self.assertEqual(idx.last_locate_steps,
                                     len(expected) - 1)

    def test_every_substring_small_alphabet(self):
        # Exhaustive: every substring of a repetitive text, plus
        # near-miss mutations, must locate exactly.
        text = "abcababcabxabcab"
        idx = RIndex(text)
        for i in range(len(text)):
            for j in range(i + 1, len(text) + 1):
                pattern = text[i:j]
                self.assertEqual(idx.find_occurrences(pattern),
                                 brute(text, pattern), pattern)

    def test_large_alphabet(self):
        text = "".join(chr(0x100 + i) for i in range(400)) * 3
        idx = RIndex(text)
        self.assertEqual(idx.alphabet_size, 400)
        self.assertEqual(idx.find_occurrences(text[10:20]), [10, 410, 810])
        self.assertEqual(idx.reconstruct(), text)

    def test_size_follows_runs_not_n(self):
        # Same n, wildly different r: the repetitive index must be
        # far smaller than the random one, and far smaller than the
        # FM-index on the same repetitive text.
        rng = random.Random(1)
        repetitive = ("the quick brown fox " * 2500)[:50_000]
        random_dna = "".join(rng.choice("acgt") for _ in range(50_000))
        r_rep = RIndex(repetitive)
        r_dna = RIndex(random_dna)
        fm_rep = FMIndex(repetitive)
        self.assertLess(r_rep.bwt_runs, 2_000)
        self.assertGreater(r_dna.bwt_runs, 30_000)
        self.assertLess(r_rep.index_size_bytes(),
                        r_dna.index_size_bytes() / 5)
        self.assertLess(r_rep.index_size_bytes(),
                        fm_rep.index_size_bytes() / 3)


if __name__ == "__main__":
    unittest.main()
