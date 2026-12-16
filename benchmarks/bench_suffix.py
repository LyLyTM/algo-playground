"""Benchmark: suffix automaton vs suffix array vs naive/C baselines.

Questions: how big are the indexes on different text shapes, who
answers occurrence-count queries fastest, and what do the "free"
answers (distinct substrings, longest common substring) cost the
naive way?  Checksums must agree across implementations.
"""

import difflib
import random
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from algo_playground.suffix import SuffixArray, SuffixAutomaton


def timed(fn, repeats=3):
    times = []
    result = None
    for _ in range(repeats):
        t0 = time.perf_counter()
        result = fn()
        times.append((time.perf_counter() - t0) * 1000)
    return statistics.median(times), result


def make_texts(n, rng):
    words = ["".join(rng.choice("abcdefghijklmnopqrstuvwxyz")
                     for _ in range(rng.randrange(2, 9)))
             for _ in range(2000)]
    weights = [1.0 / (i + 1) for i in range(len(words))]
    text_words = []
    total = 0
    while total < n:
        w = rng.choices(words, weights)[0]
        text_words.append(w)
        total += len(w) + 1
    dna = "".join(rng.choice("acgt") for _ in range(n))
    period = "the quick brown fox jumps over the lazy dog. "
    repetitive = list((period * (n // len(period) + 1))[:n])
    for i in range(0, n, 97):            # ~1% mutation
        repetitive[i] = rng.choice("abcdefghijklmnopqrstuvwxyz")
    fib_a, fib_b = "a", "ab"
    while len(fib_b) < n:
        fib_a, fib_b = fib_b, fib_b + fib_a
    return {
        "văn bản (từ Zipf)": " ".join(text_words)[:n],
        "DNA ngẫu nhiên (4)": dna,
        "lặp chu kỳ + nhiễu 1%": "".join(repetitive),
        "Fibonacci word": fib_b[:n],
        "'a' * n": "a" * n,
    }


def main():
    rng = random.Random(20261217)
    n = 50_000
    texts = make_texts(n, rng)

    print(f"== Dựng index, n={n:,} ==")
    print(f"{'văn bản':<24}{'SAM ms':>9}{'states':>9}{'trans':>9}"
          f"{'SA ms':>9}{'distinct substrings':>22}")
    indexes = {}
    for name, text in texts.items():
        sam_ms, sam = timed(lambda: SuffixAutomaton(text))
        sa_ms, sa = timed(lambda: SuffixArray(text))
        assert sam.distinct_substrings() == sa.distinct_substrings()
        indexes[name] = (text, sam, sa)
        print(f"{name:<24}{sam_ms:>9.1f}{sam.state_count:>9,}"
              f"{sam.transition_count:>9,}{sa_ms:>9.1f}"
              f"{sam.distinct_substrings():>22,}")

    print("\n== Đếm lần xuất hiện: 5.000 pattern (nửa có thật, nửa ngẫu nhiên) ==")
    for name in ("văn bản (từ Zipf)", "DNA ngẫu nhiên (4)"):
        text, sam, sa = indexes[name]
        for m in (8, 20):
            patterns = []
            for _ in range(2500):
                i = rng.randrange(n - m)
                patterns.append(text[i:i + m])
            alphabet = sorted(set(text))
            for _ in range(2500):
                patterns.append("".join(rng.choice(alphabet)
                                        for _ in range(m)))
            sam_ms, sam_total = timed(
                lambda: sum(sam.count_occurrences(p) for p in patterns))
            sa_ms, sa_total = timed(
                lambda: sum(sa.count_occurrences(p) for p in patterns))
            c_ms, c_total = timed(
                lambda: sum(1 for p in patterns if p in text))
            assert sam_total == sa_total
            print(f"{name}, |pattern|={m}: SAM {sam_ms:.1f} ms, "
                  f"SA {sa_ms:.1f} ms, 'in' C (chỉ chứa/không) "
                  f"{c_ms:.1f} ms; tổng occurrence={sam_total:,}")

    print("\n== Số chuỗi con phân biệt: liệt kê set vs công thức SAM ==")
    text = texts["DNA ngẫu nhiên (4)"]
    for m in (500, 1000, 2000):
        sub = text[:m]
        enum_ms, enum = timed(
            lambda: len({sub[i:j] for i in range(m)
                         for j in range(i + 1, m + 1)}), repeats=1)
        sam_ms, via_sam = timed(
            lambda: SuffixAutomaton(sub).distinct_substrings())
        assert enum == via_sam
        print(f"n={m:,}: liệt kê {enum_ms:.1f} ms, "
              f"dựng SAM + công thức {sam_ms:.2f} ms, "
              f"distinct={enum:,}")

    print("\n== Chuỗi con chung dài nhất (2 văn bản, đoạn chung cấy sẵn) ==")
    for m, planted in ((5_000, 300), (50_000, 2_000)):
        a = list(texts["văn bản (từ Zipf)"][:m])
        b_rng = random.Random(1)
        b = list("".join(b_rng.choice("abcdefghijklmnopqrstuvwxyz ")
                         for _ in range(m)))
        segment = "".join(a[m // 3:m // 3 + planted])
        b[m // 2:m // 2 + planted] = segment
        a, b = "".join(a), "".join(b)
        sam = SuffixAutomaton(a)
        sam_ms, (length, witness) = timed(
            lambda: sam.longest_common_substring(b))
        assert witness in a and witness in b
        line = (f"n={m:,}, đoạn cấy {planted}: SAM {sam_ms:.1f} ms "
                f"(dài nhất {length})")
        if m <= 5_000:
            dl_ms, match = timed(
                lambda: difflib.SequenceMatcher(
                    None, a, b, autojunk=False).find_longest_match(),
                repeats=1)
            line += f", difflib {dl_ms:.1f} ms (dài {match.size})"
        print(line)

    print("\n== Chuỗi con lặp dài nhất / kth substring ==")
    for name, (text, sam, sa) in indexes.items():
        length, _ = sam.longest_repeated_substring()
        assert length == sa.longest_repeated_substring()[0]
        kth_ms, kth = timed(
            lambda: sam.kth_substring(sam.distinct_substrings() // 2))
        print(f"{name:<24} lặp dài nhất={length:>7,}  "
              f"kth(giữa) {kth_ms:.1f} ms -> {kth[:24]!r}")


if __name__ == "__main__":
    main()
