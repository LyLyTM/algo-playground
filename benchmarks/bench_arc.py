"""Benchmark ARC (v0.8.0) đối đầu W-TinyLFU trên cùng trace, seed cố định.

Chạy: python benchmarks/bench_arc.py
Mỗi kịch bản 100.000 truy cập, dung lượng 128. Câu hỏi: triết lý
"không admission, chỉ tự chỉnh tỉ lệ recency/frequency bằng ghost
list" (ARC, FAST'03) đứng ở đâu so với "admission đấu tần suất"
(W-TinyLFU cố định 1%) và bản tự chỉnh window (v0.7.0)? Kèm p cuối,
kích thước T1/T2 và ghost hit của ARC để thấy cơ chế thích ứng.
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
          f"{'W-TinyLFU':>10s} {'adaptive':>9s} {'Belady':>8s}  ARC: p/T1/T2/ghost B1/B2")
    for name, trace in scenarios.items():
        lru = simulate(LRUCache(CAP), trace)
        sieve = simulate(SieveCache(CAP), trace)
        arc = ARCCache(CAP)
        arc_rate = simulate(arc, trace)
        wtlfu = simulate(WindowTinyLFUCache(CAP), trace)
        adaptive = simulate(AdaptiveWindowTinyLFUCache(CAP), trace)
        belady = simulate(BeladyCache(CAP, trace), trace)
        print(f"{name:28s} {lru * 100:7.2f}% {sieve * 100:7.2f}% "
              f"{arc_rate * 100:7.2f}% {wtlfu * 100:9.2f}% "
              f"{adaptive * 100:8.2f}% {belady * 100:7.2f}%  "
              f"p={arc.p:.0f} T1={arc.t1_size} T2={arc.t2_size} "
              f"ghost={arc.ghost_hits_b1}/{arc.ghost_hits_b2}")


if __name__ == "__main__":
    main()
