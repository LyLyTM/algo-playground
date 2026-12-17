"""Benchmark: r-index vs FM-index -- size follows runs, not n.

Questions: on the same five text shapes as bench_fm_index.py, how
small is an O(r) index next to the Theta(n) FM-index, what does the
log-r rank cost in count time, and does phi enumeration locate
faster than LF-walking to sampled rows (especially when occurrences
are many)?  Checksums must agree across implementations.
"""

import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from algo_playground.fm_index import FMIndex
from algo_playground.r_index import RIndex
from bench_suffix import make_texts, timed


def main():
    rng = random.Random(20261217)
    n = 50_000
    texts = make_texts(n, rng)

    print(f"== Dựng + kích thước, n={n:,} (FM mặc định occ=128, sa=32) ==")
    print(f"{'văn bản':<24}{'r ms':>9}{'r KiB':>9}{'runs':>9}"
          f"{'FM KiB':>9}{'FM/r':>7}{'byte/run':>10}")
    indexes = {}
    for name, text in texts.items():
        r_ms, ridx = timed(lambda: RIndex(text))
        fm = FMIndex(text)
        assert ridx.reconstruct() == text
        assert ridx.bwt_runs == fm.bwt_runs
        indexes[name] = (text, ridx, fm)
        print(f"{name:<24}{r_ms:>9.1f}{ridx.index_size_bytes()/1024:>9.1f}"
              f"{ridx.bwt_runs:>9,}{fm.index_size_bytes()/1024:>9.1f}"
              f"{fm.index_size_bytes()/ridx.index_size_bytes():>7.1f}x"
              f"{ridx.index_size_bytes()/ridx.bwt_runs:>10.0f}")

    print("\n== Đếm occurrence, 5.000 pattern (nửa cắt từ text, nửa ngẫu nhiên) ==")
    for name in ("văn bản (từ Zipf)", "DNA ngẫu nhiên (4)",
                 "lặp chu kỳ + nhiễu 1%"):
        text, ridx, fm = indexes[name]
        plen = 8 if "văn" in name else 20
        patterns = []
        for i in range(5000):
            if i % 2 == 0:
                j = rng.randrange(n - plen)
                patterns.append(text[j:j + plen])
            else:
                patterns.append("".join(rng.choice(text)
                                        for _ in range(plen)))
        r_ms, r_total = timed(
            lambda: sum(ridx.count_occurrences(p) for p in patterns))
        fm_ms, fm_total = timed(
            lambda: sum(fm.count_occurrences(p) for p in patterns))
        assert r_total == fm_total
        print(f"{name:<24} r {r_ms:>7.1f} ms   FM {fm_ms:>7.1f} ms"
              f"   (tổng occurrence {r_total:,})")

    print("\n== Locate: pattern ngắn nhiều occurrence (phi vs LF-walk) ==")
    for name, plen, count in (("văn bản (từ Zipf)", 6, 200),
                              ("lặp chu kỳ + nhiễu 1%", 8, 200),
                              ("Fibonacci word", 10, 200)):
        text, ridx, fm = indexes[name]
        patterns = []
        for _ in range(count):
            j = rng.randrange(n - plen)
            patterns.append(text[j:j + plen])
        r_ms, r_pos = timed(
            lambda: [ridx.find_occurrences(p) for p in patterns])
        fm_ms, fm_pos = timed(
            lambda: [fm.find_occurrences(p) for p in patterns])
        assert r_pos == fm_pos
        occ = sum(len(x) for x in r_pos)
        print(f"{name:<24} |p|={plen} occ={occ:>7,}  "
              f"r {r_ms:>7.1f} ms   FM {fm_ms:>7.1f} ms")

    print("\n== Locate cực đoan: 'aaa' trong 'a'*50.000 (49.998 occurrence) ==")
    text = "a" * n
    ridx = RIndex(text)
    fm = FMIndex(text)
    r_ms, r_pos = timed(lambda: ridx.find_occurrences("aaa"))
    fm_ms, fm_pos = timed(lambda: fm.find_occurrences("aaa"))
    assert r_pos == fm_pos == list(range(n - 2))
    print(f"r {r_ms:.1f} ms (index {ridx.index_size_bytes()} byte, "
          f"{ridx.bwt_runs} run)   FM {fm_ms:.1f} ms "
          f"(index {fm.index_size_bytes()/1024:.1f} KiB)")


if __name__ == "__main__":
    main()
