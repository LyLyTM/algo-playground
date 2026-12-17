"""Benchmark: FM-index vs suffix array vs suffix automaton vs C `in`.

Questions: what does dropping the text and most of the suffix array
cost in query time, how do occ_step/sa_step trade size against
speed, and how compressible is the BWT itself (run count) on
different text shapes?  Checksums must agree across implementations.
"""

import random
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from algo_playground.fm_index import FMIndex
from algo_playground.suffix import SuffixArray, SuffixAutomaton
from bench_suffix import make_texts, timed


def main():
    rng = random.Random(20261217)
    n = 50_000
    texts = make_texts(n, rng)

    print(f"== Dựng + kích thước, n={n:,} (FM mặc định occ=128, sa=32) ==")
    print(f"{'văn bản':<24}{'FM ms':>9}{'FM KiB':>9}{'BWT runs':>10}"
          f"{'SA+text KiB':>13}{'SAM KiB~':>10}")
    indexes = {}
    for name, text in texts.items():
        fm_ms, fm = timed(lambda: FMIndex(text))
        sa = SuffixArray(text)
        sam = SuffixAutomaton(text)
        sa_kib = (sys.getsizeof(sa.sa) + sys.getsizeof(sa.lcp)
                  + sys.getsizeof(text)) / 1024
        # SAM estimate: parallel lists + transition dicts.
        sam_kib = (sum(sys.getsizeof(x) for x in
                       (sam.length, sam.link, sam.occ, sam.first_pos))
                   + sum(sys.getsizeof(d) for d in sam.next)) / 1024
        indexes[name] = (text, fm, sa, sam)
        assert fm.reconstruct() == text
        print(f"{name:<24}{fm_ms:>9.1f}{fm.index_size_bytes()/1024:>9.1f}"
              f"{fm.bwt_runs:>10,}{sa_kib:>13.1f}{sam_kib:>10.1f}")

    print("\n== Đếm occurrence, 5.000 pattern (nửa cắt từ text, nửa ngẫu nhiên) ==")
    for name in ("văn bản (từ Zipf)", "DNA ngẫu nhiên (4)",
                 "lặp chu kỳ + nhiễu 1%"):
        text, fm, sa, sam = indexes[name]
        plen = 8 if "văn" in name else 20
        patterns = []
        for i in range(5000):
            if i % 2 == 0:
                j = rng.randrange(n - plen)
                patterns.append(text[j:j + plen])
            else:
                patterns.append("".join(rng.choice(text)
                                        for _ in range(plen)))
        results = {}
        for label, fn in (
            ("FM occ=32", FMIndex(text, occ_step=32).count_occurrences),
            ("FM occ=128", fm.count_occurrences),
            ("FM occ=512", FMIndex(text, occ_step=512).count_occurrences),
            ("SA", sa.count_occurrences),
            ("SAM", sam.count_occurrences),
        ):
            ms, total = timed(lambda fn=fn: sum(fn(p) for p in patterns))
            results[label] = (ms, total)
        ms_in, hits = timed(lambda: sum(p in text for p in patterns))
        totals = {v[1] for v in results.values()}
        assert len(totals) == 1, results
        line = "  ".join(f"{k} {v[0]:.1f} ms" for k, v in results.items())
        print(f"{name} |p|={plen}: {line}  |  `in` C {ms_in:.1f} ms "
              f"(chỉ chứa/không, {hits} hit)")

    print("\n== Locate: 200 pattern cắt từ text, quét sa_step ==")
    text, fm, sa, sam = indexes["văn bản (từ Zipf)"]
    patterns = [text[j:j + 12]
                for j in (rng.randrange(n - 12) for _ in range(200))]
    for sa_step in (4, 32, 128, 512):
        idx = FMIndex(text, sa_step=sa_step)
        ms, total = timed(lambda: sum(len(idx.find_occurrences(p))
                                      for p in patterns))
        print(f"sa_step={sa_step:<5} {ms:>7.1f} ms  index "
              f"{idx.index_size_bytes()/1024:>7.1f} KiB  "
              f"LF steps tối đa {idx.last_locate_steps}")
    ms, total_sa = timed(lambda: sum(len(sa.find_occurrences(p))
                                     for p in patterns))
    assert total == total_sa
    print(f"SA đầy đủ   {ms:>7.1f} ms  (đọc thẳng slice sa)")

    print("\n== Extract 100 ký tự không giữ text (FM occ=128) ==")
    for start in (0, n // 2, n - 100):
        ms, piece = timed(lambda: fm.extract(start, 100))
        assert piece == text[start:start + 100]
        print(f"start={start:<7,} {ms:>7.2f} ms")
    ms, whole = timed(lambda: fm.reconstruct())
    assert whole == text
    print(f"reconstruct toàn bộ {ms:.1f} ms")


if __name__ == "__main__":
    main()
