"""Benchmark LIRS (v0.10.0) đối đầu ARC/W-TinyLFU trên cùng trace.

Chạy: python benchmarks/bench_lirs.py
Mỗi kịch bản 100.000 truy cập, dung lượng 128, seed cố định (dùng lại
trace của bench_cache/bench_adaptive/bench_arc để số liệu so được với
v0.2.0-v0.8.0). Câu hỏi: đo khoảng cách giữa hai lần dùng (IRR) bằng
stack lịch sử + ghost, tỉ lệ LIR/HIR cố định 99/1, không admission,
không tự chỉnh — đứng ở đâu so với ARC (tự chỉnh p, mù loop) và
W-TinyLFU (admission đấu tần suất)? Kèm quét lir_ratio trên vài trace
để thấy 99/1 có phải lựa chọn mong manh không.
"""

import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from bench_adaptive import burst_trace  # noqa: E402
from bench_cache import loop_trace, scan_trace, shifting_trace, zipf_trace  # noqa: E402

from algo_playground.cache import (  # noqa: E402
    ARCCache,
    AdaptiveWindowTinyLFUCache,
    BeladyCache,
    LIRSCache,
    LRUCache,
    SieveCache,
    WindowTinyLFUCache,
    simulate,
)

N = 100_000
CAP = 128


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
    print(f"{'Kịch bản':28s} {'LRU':>8s} {'SIEVE':>8s} {'ARC':>8s} "
          f"{'W-TinyLFU':>10s} {'adaptive':>9s} {'LIRS':>8s} {'Belady':>8s}  "
          "LIRS: thăng/giáng/ghost-hit/prune/stack")
    for name, trace in scenarios.items():
        lru = simulate(LRUCache(CAP), trace)
        sieve = simulate(SieveCache(CAP), trace)
        arc = simulate(ARCCache(CAP), trace)
        wtlfu = simulate(WindowTinyLFUCache(CAP), trace)
        adaptive = simulate(AdaptiveWindowTinyLFUCache(CAP), trace)
        lirs = LIRSCache(CAP)
        lirs_rate = simulate(lirs, trace)
        belady = simulate(BeladyCache(CAP, trace), trace)
        print(f"{name:28s} {lru * 100:7.2f}% {sieve * 100:7.2f}% "
              f"{arc * 100:7.2f}% {wtlfu * 100:9.2f}% "
              f"{adaptive * 100:8.2f}% {lirs_rate * 100:7.2f}% "
              f"{belady * 100:7.2f}%  "
              f"{lirs.promotions}/{lirs.demotions}/{lirs.ghost_hits}/"
              f"{lirs.pruned}/{lirs.stack_size}")

    print("\nQuét lir_ratio (LIR chiếm bao nhiêu % dung lượng):")
    print(f"{'Kịch bản':28s}" + "".join(
        f" {r:>7.0%}" for r in (0.5, 0.8, 0.9, 0.95, 0.99)))
    for name in ("Zipf alpha=1.0", "Loop working-set 160",
                 "Burst key mới + nền Zipf", "Hotset dịch chuyển"):
        trace = scenarios[name]
        rates = [
            simulate(LIRSCache(CAP, lir_ratio=r), trace)
            for r in (0.5, 0.8, 0.9, 0.95, 0.99)
        ]
        print(f"{name:28s}" + "".join(f" {r * 100:6.2f}%" for r in rates))


if __name__ == "__main__":
    main()
