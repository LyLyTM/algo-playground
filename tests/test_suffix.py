"""Oracle tests for suffix automaton / suffix array.

Brute-force oracles on small strings over tiny alphabets (where
repetition, clones and overlapping occurrences actually happen):
every substring enumerated into a set / Counter, suffixes sorted
directly, longest common substring by DP-free enumeration.
"""

import random
import unittest
from collections import Counter

from algo_playground.suffix import SuffixArray, SuffixAutomaton


def all_substrings(text):
    return [text[i:j] for i in range(len(text))
            for j in range(i + 1, len(text) + 1)]


def brute_count(text, pattern):
    return sum(1 for i in range(len(text) - len(pattern) + 1)
               if text[i:i + len(pattern)] == pattern)


def brute_lcs(a, b):
    subs_b = set(all_substrings(b))
    best = ""
    for s in all_substrings(a):
        if s in subs_b and len(s) > len(best):
            best = s
    return len(best)


def random_texts(rng, count):
    for _ in range(count):
        alphabet = rng.choice(["a", "ab", "abc", "abcd"])
        n = rng.randrange(0, 40)
        yield "".join(rng.choice(alphabet) for _ in range(n))


class TestSuffixAutomaton(unittest.TestCase):
    def test_known_example(self):
        sam = SuffixAutomaton("ababa")
        self.assertEqual(sam.count_occurrences("aba"), 2)
        self.assertEqual(sam.count_occurrences("a"), 3)
        self.assertEqual(sam.count_occurrences("bab"), 1)
        self.assertEqual(sam.count_occurrences("abc"), 0)
        self.assertIn("bab", sam)
        self.assertNotIn("bb", sam)
        # substrings of ababa: a b ab ba aba bab baba abab ababa
        self.assertEqual(sam.distinct_substrings(), 9)
        length, witness = sam.longest_repeated_substring()
        self.assertEqual((length, witness), (3, "aba"))
        self.assertEqual(sam.kth_substring(1), "a")
        self.assertEqual(sam.kth_substring(9), "baba")

    def test_against_brute_force(self):
        rng = random.Random(20261217)
        for text in random_texts(rng, 300):
            sam = SuffixAutomaton(text)
            n = len(text)
            if n >= 2:
                self.assertLessEqual(sam.state_count, 2 * n - 1)
                self.assertLessEqual(sam.transition_count, 3 * n - 4 + 3)
            subs = all_substrings(text)
            distinct = sorted(set(subs))
            self.assertEqual(sam.distinct_substrings(), len(distinct))
            counts = Counter(subs)
            for pat, expected in counts.items():
                self.assertEqual(sam.count_occurrences(pat), expected)
                self.assertIn(pat, sam)
            for k, expected in enumerate(distinct, start=1):
                self.assertEqual(sam.kth_substring(k), expected)
            # longest repeated
            repeated = [s for s, c in counts.items() if c >= 2]
            exp_len = max((len(s) for s in repeated), default=0)
            length, witness = sam.longest_repeated_substring()
            self.assertEqual(length, exp_len)
            if exp_len:
                self.assertEqual(counts[witness], counts[witness])
                self.assertGreaterEqual(counts[witness], 2)
                self.assertEqual(len(witness), exp_len)
            # absent patterns
            for _ in range(5):
                pat = "".join(rng.choice("abcde")
                              for _ in range(rng.randrange(1, 6)))
                self.assertEqual(sam.count_occurrences(pat),
                                 brute_count(text, pat))

    def test_longest_common_substring(self):
        rng = random.Random(7)
        for _ in range(200):
            a = "".join(rng.choice("abc") for _ in range(rng.randrange(25)))
            b = "".join(rng.choice("abc") for _ in range(rng.randrange(25)))
            length, witness = SuffixAutomaton(a).longest_common_substring(b)
            self.assertEqual(length, brute_lcs(a, b))
            self.assertEqual(len(witness), length)
            if length:
                self.assertIn(witness, a)
                self.assertIn(witness, b)

    def test_bytes_and_errors(self):
        sam = SuffixAutomaton(b"banana")
        self.assertEqual(sam.count_occurrences(b"ana"), 2)
        self.assertEqual(sam.kth_substring(1), b"a")
        with self.assertRaises(ValueError):
            sam.count_occurrences(b"")
        with self.assertRaises(TypeError):
            sam.count_occurrences("ana")
        with self.assertRaises(ValueError):
            sam.kth_substring(0)
        with self.assertRaises(ValueError):
            sam.kth_substring(sam.distinct_substrings() + 1)
        empty = SuffixAutomaton("")
        self.assertEqual(empty.distinct_substrings(), 0)
        self.assertEqual(empty.longest_repeated_substring(), (0, ""))
        self.assertEqual(empty.longest_common_substring("abc"), (0, ""))


class TestSuffixArray(unittest.TestCase):
    def test_known_example(self):
        sa = SuffixArray("banana")
        self.assertEqual(sa.sa, [5, 3, 1, 0, 4, 2])
        self.assertEqual(sa.lcp, [0, 1, 3, 0, 0, 2])
        self.assertEqual(sa.find_occurrences("ana"), [1, 3])
        self.assertEqual(sa.count_occurrences("a"), 3)
        self.assertEqual(sa.longest_repeated_substring(), (3, "ana"))
        self.assertEqual(sa.distinct_substrings(),
                         SuffixAutomaton("banana").distinct_substrings())

    def test_against_brute_force(self):
        rng = random.Random(99)
        for text in random_texts(rng, 300):
            sa = SuffixArray(text)
            expected_sa = sorted(range(len(text)),
                                 key=lambda i: text[i:])
            self.assertEqual(sa.sa, expected_sa)
            for i in range(len(text)):
                self.assertEqual(sa.rank[sa.sa[i]], i)
                if i:
                    a, b = text[sa.sa[i]:], text[sa.sa[i - 1]:]
                    exp = 0
                    while (exp < min(len(a), len(b))
                           and a[exp] == b[exp]):
                        exp += 1
                    self.assertEqual(sa.lcp[i], exp)
            self.assertEqual(sa.distinct_substrings(),
                             len(set(all_substrings(text))))
            self.assertEqual(
                sa.longest_repeated_substring()[0],
                SuffixAutomaton(text).longest_repeated_substring()[0])
            for _ in range(8):
                pat = "".join(rng.choice("abcde")
                              for _ in range(rng.randrange(1, 6)))
                positions = [i for i in range(len(text) - len(pat) + 1)
                             if text[i:i + len(pat)] == pat]
                self.assertEqual(sa.find_occurrences(pat), positions)
                self.assertEqual(sa.count_occurrences(pat),
                                 len(positions))
                self.assertEqual(pat in sa, bool(positions))

    def test_repetitive_and_bytes(self):
        sa = SuffixArray("a" * 500)
        self.assertEqual(sa.sa, list(range(499, -1, -1)))
        self.assertEqual(sa.distinct_substrings(), 500)
        self.assertEqual(sa.count_occurrences("aaa"), 498)
        sab = SuffixArray(b"mississippi")
        self.assertEqual(sab.find_occurrences(b"issi"), [1, 4])
        with self.assertRaises(ValueError):
            sab.count_occurrences(b"")
        self.assertEqual(SuffixArray("").distinct_substrings(), 0)
        self.assertEqual(SuffixArray("").longest_repeated_substring(),
                         (0, ""))


if __name__ == "__main__":
    unittest.main()
