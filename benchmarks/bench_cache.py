"""Benchmark chính sách cache trên các trace tổng hợp, seed cố định.

Chạy: python benchmarks/bench_cache.py
Mỗi kịch bản: 100.000 truy cập, dung lượng cache 128, Belady là trần tối ưu.
Kèm mô phỏng hai tầng (L1=32 chi phí 1, L2=512 chi phí 10, miss 100)
so với cache một tầng 128 (hit 1, miss 100) trên trace Zipf.
"""

import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from algo_playground.cache import (  # noqa: E402
    BeladyCache,
    ClockCache,
    FIFOCache,
    LFUCache,
    LRUCache,
    SieveCache,
    TieredCache,
    WindowTinyLFUCache,
    simulate,
)

N = 100_000
CAP = 128


def zipf_trace(rng, n=N, universe=5_000, alpha=1.0):
    weights = [1.0 / (i + 1) ** alpha for i in range(universe)]
    return rng.choices(range(universe), weights=weights, k=n)


def scan_trace(rng, n=N):
    """80% truy cập vào hotset 64 key, 20% quét tuần tự key dùng-một-lần."""
    trace, scan_key = [], 1_000_000
    for _ in range(n):
        if rng.random() < 0.8:
            trace.append(rng.randrange(64))
        else:
            trace.append(scan_key)
            scan_key += 1
    return trace


def loop_trace(n=N, working_set=160):
    """Lặp vòng qua working set lớn hơn cache một chút — ác mộng của LRU/FIFO."""
    return [i % working_set for i in range(n)]


def shifting_trace(rng, n=N):
    """Hotset 100 key dịch sang vùng mới ở giữa trace — ác mộng của LFU."""
    half = n // 2
    return [rng.randrange(100) for _ in range(half)] + [
        100 + rng.randrange(100) for _ in range(n - half)
    ]


def main():
    rng = random.Random(20261217)
    scenarios = {
        "Zipf alpha=1.0 (5k key)": zipf_trace(rng),
        "Hotset 64 + scan 20%": scan_trace(rng),
        "Loop working-set 160 > cap 128": loop_trace(),
        "Hotset dịch chuyển giữa chừng": shifting_trace(rng),
    }
    policies = [FIFOCache, LRUCache, LFUCache, ClockCache, SieveCache, WindowTinyLFUCache]
    header = f"{'Kịch bản':34s}" + "".join(f"{c.__name__.replace('WindowTinyLFUCache','W-TinyLFU').replace('Cache',''):>10s}" for c in policies) + f"{'Belady':>10s}"
    print(header)
    print("-" * len(header))
    for name, trace in scenarios.items():
        row = f"{name:34s}"
        for cls in policies:
            cache = cls(CAP)
            row += f"{simulate(cache, trace) * 100:9.2f}%"
        oracle = BeladyCache(CAP, trace)
        row += f"{simulate(oracle, trace) * 100:9.2f}%"
        print(row)

    print()
    trace = scenarios["Zipf alpha=1.0 (5k key)"]
    tiered = TieredCache(32, 512, cost_l1=1, cost_l2=10, cost_miss=100)
    for key in trace:
        tiered.access(key)
    flat = LRUCache(CAP)
    simulate(flat, trace)
    flat_cost = (flat.hits * 1 + flat.misses * 100) / len(trace)
    print("Chi phí trung bình/truy cập trên trace Zipf (hit nhanh=1, miss=100):")
    print(f"  Một tầng LRU cap=128          : {flat_cost:6.2f}  (hit-rate {flat.hit_rate:.2%})")
    print(
        f"  Hai tầng L1=32/L2=512        : {tiered.mean_cost:6.2f}  "
        f"(L1 {tiered.l1_hits / len(trace):.2%}, L2 {tiered.l2_hits / len(trace):.2%}, "
        f"miss {tiered.misses / len(trace):.2%})"
    )


if __name__ == "__main__":
    main()
