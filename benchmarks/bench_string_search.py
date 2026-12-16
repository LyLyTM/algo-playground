"""Benchmark tìm chuỗi: naive vs KMP vs Horspool vs Rabin-Karp vs Aho-Corasick.

Chạy:  python benchmarks/bench_string_search.py
Mọi dữ liệu sinh bằng seed cố định để tái lập được. Thời gian là trung vị
của nhiều lần chạy (timeit). Kết quả tuyệt đối phụ thuộc máy; tỉ lệ giữa
các thuật toán mới là thứ đáng đọc.
"""

from __future__ import annotations

import random
import statistics
import sys
import timeit
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from algo_playground import (  # noqa: E402
    AhoCorasick,
    horspool_search,
    kmp_search,
    naive_search,
    rabin_karp_search,
)

SINGLE = {
    "naive": naive_search,
    "kmp": kmp_search,
    "horspool": horspool_search,
    "rabin-karp": rabin_karp_search,
}


def bench(fn, repeat: int = 5) -> float:
    """Trung vị thời gian một lần chạy (giây)."""
    return statistics.median(timeit.repeat(fn, number=1, repeat=repeat))


def scenario(name: str, text: str, pattern: str) -> None:
    print(f"\n## {name}")
    print(f"   text={len(text):,} ký tự, pattern={pattern!r} ({len(pattern)} ký tự)")
    expected = naive_search(text, pattern)
    print(f"   số lần xuất hiện: {len(expected)}")
    for label, fn in SINGLE.items():
        assert fn(text, pattern) == expected, label
        t = bench(lambda fn=fn: fn(text, pattern))
        print(f"   {label:<12} {t * 1000:9.2f} ms")


def main() -> None:
    rng = random.Random(20261217)

    # 1) Văn bản "tự nhiên" giả lập: bảng chữ cái lớn, pattern hiếm.
    alphabet = "abcdefghijklmnopqrstuvwxyz "
    text = "".join(rng.choice(alphabet) for _ in range(200_000))
    scenario("Văn bản ngẫu nhiên, pattern hiếm", text, "playground")

    # 2) DNA: bảng chữ cái nhỏ (4 ký tự) — Horspool nhảy kém hơn.
    dna = "".join(rng.choice("acgt") for _ in range(200_000))
    scenario("DNA ngẫu nhiên", dna, "acgtacgtac")

    # 3) Đối kháng: pattern tự lặp — naive suy biến O(n·m), KMP giữ tuyến tính.
    scenario("Đối kháng tự lặp (a...ab)", "a" * 100_000, "a" * 99 + "b")

    # 4) Nhiều pattern: Aho-Corasick một lượt vs chạy KMP từng pattern.
    patterns = [
        "".join(rng.choice(alphabet) for _ in range(rng.randrange(4, 10)))
        for _ in range(200)
    ]
    ac = AhoCorasick(patterns)
    print("\n## Nhiều pattern (200 pattern, text 200k)")
    t_ac = bench(lambda: ac.search(text))
    t_kmp = bench(lambda: [kmp_search(text, p) for p in patterns])
    print(f"   aho-corasick {t_ac * 1000:9.2f} ms  (kết quả: {len(ac.search(text))})")
    print(f"   kmp x200     {t_kmp * 1000:9.2f} ms")
    print(f"   -> Aho-Corasick nhanh hơn {t_kmp / t_ac:.1f}x")


if __name__ == "__main__":
    main()
