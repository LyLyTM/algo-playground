"""Benchmark W-TinyLFU tự chỉnh window (v0.7.0), seed cố định.

Chạy: python benchmarks/bench_adaptive.py
Mỗi kịch bản 100.000 truy cập, dung lượng 128. So sánh: window cố định
1% (mặc định v0.3.0), window cố định tốt nhất cho từng trace (quét
1%..90%, biết trước trace — mốc không đạt được trong thực tế), và bản
adaptive tự chỉnh bằng ghost-list regret + hill-climbing.
Kèm kịch bản đổi pha: nửa đầu loop, nửa sau burst (và ngược lại) —
nơi mọi tỉ lệ cố định đều thua một nửa trace.
"""

import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from bench_cache import loop_trace, scan_trace, shifting_trace, zipf_trace  # noqa: E402

from algo_playground.cache import (  # noqa: E402
    AdaptiveWindowTinyLFUCache,
    WindowTinyLFUCache,
    simulate,
)

N = 100_000
CAP = 128
RATIOS = [0.01, 0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.70, 0.90]


def burst_trace(rng, n=N):
    """Burst: mỗi đợt 40 key mới lặp dồn dập (60%) trên nền Zipf (40%).

    Key burst sống ngắn: tần suất tích lũy không kịp cao để thắng
    admission, nhưng lặp lại đủ dày trong đợt để window lớn giữ được.
    """
    trace, fresh = [], 10_000
    weights = [1.0 / (i + 1) for i in range(5_000)]
    while len(trace) < n:
        keys = list(range(fresh, fresh + 40))
        fresh += 40
        for _ in range(400):
            if rng.random() < 0.6:
                trace.append(rng.choice(keys))
            else:
                trace.append(rng.choices(range(5_000), weights=weights)[0])
    return trace[:n]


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
    print(f"{'Kịch bản':28s} {'cố định 1%':>11s} {'cố định tốt nhất':>18s} "
          f"{'adaptive':>10s} {'window cuối':>12s} {'lần chỉnh':>10s}")
    for name, trace in scenarios.items():
        fixed1 = simulate(WindowTinyLFUCache(CAP), trace)
        best_ratio, best_rate = max(
            ((r, simulate(WindowTinyLFUCache(CAP, window_ratio=r), trace)) for r in RATIOS),
            key=lambda pair: pair[1],
        )
        adaptive = AdaptiveWindowTinyLFUCache(CAP)
        rate = simulate(adaptive, trace)
        print(f"{name:28s} {fixed1 * 100:10.2f}% "
              f"{best_rate * 100:12.2f}% (@{best_ratio:.0%}) "
              f"{rate * 100:9.2f}% {adaptive.window_ratio_now:11.0%} "
              f"{adaptive.adaptations:10d}")
        print(f"{'':28s} lịch sử window: "
              + " -> ".join(str(w) for _, w in adaptive.window_history))


if __name__ == "__main__":
    main()
