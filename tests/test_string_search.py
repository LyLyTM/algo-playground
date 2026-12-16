"""Test đối chiếu mọi thuật toán với oracle naive + trường hợp biên.

Chạy: python -m unittest discover -s tests -v   (hoặc pytest)
"""

import random
import unittest

from algo_playground import (
    AhoCorasick,
    horspool_search,
    kmp_search,
    naive_search,
    rabin_karp_search,
)

SINGLE = [naive_search, kmp_search, horspool_search, rabin_karp_search]


class TestSinglePattern(unittest.TestCase):
    def test_basic_and_overlapping(self):
        for fn in SINGLE:
            with self.subTest(fn=fn.__name__):
                self.assertEqual(fn("aaaa", "aa"), [0, 1, 2])
                self.assertEqual(fn("ababab", "abab"), [0, 2])
                self.assertEqual(fn("hello world", "o"), [4, 7])
                self.assertEqual(fn("abc", "abc"), [0])
                self.assertEqual(fn("abc", "d"), [])

    def test_edges(self):
        for fn in SINGLE:
            with self.subTest(fn=fn.__name__):
                self.assertEqual(fn("", "a"), [])
                self.assertEqual(fn("ab", "abc"), [])
                with self.assertRaises(ValueError):
                    fn("abc", "")

    def test_bytes_and_unicode(self):
        for fn in SINGLE:
            with self.subTest(fn=fn.__name__):
                self.assertEqual(fn(b"\x00\x01\x00\x01", b"\x00\x01"), [0, 2])
                self.assertEqual(fn("tiếng Việt tiếng", "tiếng"), [0, 11])

    def test_adversarial_self_repeating(self):
        text = "a" * 5000 + "b"
        pattern = "a" * 50 + "b"
        for fn in SINGLE:
            with self.subTest(fn=fn.__name__):
                self.assertEqual(fn(text, pattern), [4950])

    def test_random_against_oracle(self):
        rng = random.Random(20261217)
        for alphabet in ("ab", "acgt", "abcdefghij"):
            for _ in range(300):
                text = "".join(rng.choice(alphabet) for _ in range(rng.randrange(0, 120)))
                pattern = "".join(
                    rng.choice(alphabet) for _ in range(rng.randrange(1, 12))
                )
                expected = naive_search(text, pattern)
                for fn in SINGLE[1:]:
                    self.assertEqual(
                        fn(text, pattern),
                        expected,
                        f"{fn.__name__} text={text!r} pattern={pattern!r}",
                    )


class TestAhoCorasick(unittest.TestCase):
    def test_classic_example(self):
        ac = AhoCorasick(["he", "she", "his", "hers"])
        got = sorted(ac.search("ushers"))
        # she@1, he@2, hers@2
        self.assertEqual(got, [(1, 1), (2, 0), (2, 3)])

    def test_overlapping_and_suffix_patterns(self):
        ac = AhoCorasick(["a", "aa", "aaa"])
        got = sorted(ac.search("aaa"))
        self.assertEqual(
            got, [(0, 0), (0, 1), (0, 2), (1, 0), (1, 1), (2, 0)]
        )

    def test_duplicate_patterns_merged_and_empty_rejected(self):
        ac = AhoCorasick(["ab", "ab"])
        self.assertEqual(ac.search("abab"), [(0, 0), (2, 0)])
        with self.assertRaises(ValueError):
            AhoCorasick(["ok", ""])

    def test_random_against_oracle(self):
        rng = random.Random(42)
        for _ in range(200):
            patterns = list(
                {
                    "".join(rng.choice("abc") for _ in range(rng.randrange(1, 6)))
                    for _ in range(rng.randrange(1, 8))
                }
            )
            text = "".join(rng.choice("abc") for _ in range(rng.randrange(0, 80)))
            ac = AhoCorasick(patterns)
            expected = sorted(
                (pos, pid)
                for pid, pat in enumerate(ac.patterns)
                for pos in naive_search(text, pat)
            )
            self.assertEqual(sorted(ac.search(text)), expected)


if __name__ == "__main__":
    unittest.main()
