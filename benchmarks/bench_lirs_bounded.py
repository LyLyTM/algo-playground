"""Benchmark LIRS chặn stack (v0.18.0): metadata O(capacity) giá bao nhiêu?

Chạy: python benchmarks/bench_lirs_bounded.py
Cùng trace/dung lượng/seed với bench_lirs.py (v0.10.0). Bản LIRS gốc
để stack lịch sử S phình không giới hạn: trên trace scan ở capacity
128 nó đạt 20.266 mục — metadata lớn hơn cache 158 lần. Bản v0.18.0
thêm ``stack_limit``: |S| vượt giới hạn thì cắt từ đáy (HIR/ghost bị
quên, LIR ở đáy thành "mồ côi" vẫn resident nhưng rời stack tới lần
dùng kế), nên metadata <= stack_limit + lir_capacity.

Câu hỏi: chặn ở mấy lần capacity thì hit-rate bắt đầu trả giá?
"""

import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from bench_adaptive import burst_trace  # noqa: E402
from bench_cache import loop_trace, scan_trace, shifting_trace, zipf_trace  # noqa: E402

from algo_playground.cache import LIRSCache, simulate  # noqa: E402

N = 100_000
CAP = 128
MULTIPLES = (1, 2, 4, 8, 16, None)  # None = không chặn (bản v0.10.0)


def main():
    rng = random.Random(20261217)
    scenarios = {
        "Zipf alpha=1.0": zipf_trace(rng),
        "Hotset 64 + scan 20%": scan_trace(rng),
        "Loop working-set 160": loop_trace(),
        "Hotset dịch chuyển": shifting_trace(rng),
        "Burst key mới + nền Zipf": burst_trace(random.Random(7)),
        "Đổi pha: loop -> burst": loop_trace(N // 2)
        + burst_trace(random.Random(8), N // 2),
        "Đổi pha: burst -> loop": burst_trace(random.Random(9), N // 2)
        + loop_trace(N // 2),
    }
    header = "".join(
        f" {'không chặn':>11s}" if m is None else f" {str(m) + 'x cap':>11s}"
        for m in MULTIPLES
    )
    print(f"Hit-rate theo giới hạn stack (capacity={CAP}):")
    print(f"{'Kịch bản':28s}{header}")
    details = {}
    for name, trace in scenarios.items():
        cells = []
        for mult in MULTIPLES:
            limit = None if mult is None else CAP * mult
            cache = LIRSCache(CAP, stack_limit=limit)
            rate = simulate(cache, trace)
            cells.append(f" {rate * 100:10.2f}%")
            details[(name, mult)] = cache
        print(f"{name:28s}{''.join(cells)}")

    print("\nMetadata cuối trace (stack S + LIR mồ côi) theo giới hạn:")
    print(f"{'Kịch bản':28s}{header}")
    for name in scenarios:
        cells = [
            f" {details[(name, m)].metadata_size:11,d}" for m in MULTIPLES
        ]
        print(f"{name:28s}{''.join(cells)}")

    print("\nChi tiết cơ chế chặn (mồ côi hóa / quên HIR-ghost):")
    for name in scenarios:
        parts = []
        for mult in MULTIPLES[:-1]:
            c = details[(name, mult)]
            parts.append(f"{mult}x: {c.capped_orphans:,}/{c.capped_forgotten:,}")
        print(f"{name:28s} " + "  ".join(parts))

    # Thời gian trên trace scan — nơi stack không chặn phình nhất.
    trace = scenarios["Hotset 64 + scan 20%"]
    print("\nThời gian chạy trace scan (trung vị 3 lần):")
    for mult in (2, 4, None):
        limit = None if mult is None else CAP * mult
        times = []
        for _ in range(3):
            cache = LIRSCache(CAP, stack_limit=limit)
            start = time.perf_counter()
            simulate(cache, trace)
            times.append((time.perf_counter() - start) * 1000)
        label = "không chặn" if mult is None else f"{mult}x cap"
        print(f"  {label:12s} {sorted(times)[1]:7.1f} ms")


if __name__ == "__main__":
    main()
