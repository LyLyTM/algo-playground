"""Benchmark heavy-hitter streaming attention (mô phỏng Tally).

Chạy: python benchmarks/bench_tally.py
Dòng 20.000 lần nhắc fact Zipf trên 2.000 fact, trung bình 4 seed.
Recall đo bằng trọng số decay đánh giá cố định (eval_decay=0,9995) trừ
phần quét decay, nơi thước đo thay đổi có chủ đích.
"""

import math
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from algo_playground.tally import (  # noqa: E402
    WeightedMG,
    guaranteed_horizon,
    make_fact_stream,
    simulate_slots,
)

SEEDS = range(4)
POLICIES = ("lru", "top_salience", "tally", "oracle")


def mean_recall(streams, policy, **kw):
    return statistics.mean(
        simulate_slots(s, policy, **kw).weighted_recall for s in streams
    )


def main():
    print("== 1. Weighted recall theo số slot (dòng đứng yên, decay 0,9995) ==")
    streams = [make_fact_stream(seed=s) for s in SEEDS]
    print(f"{'slots':>6} " + " ".join(f"{p:>13}" for p in POLICIES))
    for slots in (8, 16, 32, 64, 128, 256):
        row = [mean_recall(streams, p, slots=slots, decay=0.9995) for p in POLICIES]
        print(f"{slots:>6} " + " ".join(f"{v:>13.3f}" for v in row))

    print("\n== 2. Đổi pha giữa dòng (hoán vị độ phổ biến ở 50%) ==")
    shifted = [make_fact_stream(seed=s, phase_shift_at=0.5) for s in SEEDS]
    for name, data in (("đứng yên", streams), ("đổi pha", shifted)):
        row = [mean_recall(data, p, slots=64, decay=0.9995) for p in POLICIES]
        print(f"{name:>9} " + " ".join(f"{p}={v:.3f}" for p, v in zip(POLICIES, row)))

    print("\n== 3. Decay policy vs horizon đánh giá (đổi pha, 64 slot) ==")
    print("eval_decay càng nhỏ = câu hỏi càng thiên về fact gần đây")
    decays = (1.0, 0.9999, 0.9995, 0.999, 0.998, 0.995)
    print(f"{'eval':>8} " + " ".join(f"{d:>8}" for d in decays))
    for eval_decay in (0.9999, 0.9995, 0.999, 0.998):
        row = [
            mean_recall(shifted, "tally", slots=64, decay=d, eval_decay=eval_decay)
            for d in decays
        ]
        print(f"{eval_decay:>8} " + " ".join(f"{v:>8.3f}" for v in row))

    print("\n== 4. Fact cập nhật giá trị (update_frac=0,02, 64 slot) ==")
    upd = [make_fact_stream(seed=s, update_frac=0.02) for s in SEEDS]
    for policy in ("lru", "top_salience", "tally", "tally_avg", "oracle"):
        reports = [simulate_slots(s, policy, slots=64, decay=0.9995) for s in upd]
        print(
            f"{policy:>13} recall={statistics.mean(r.weighted_recall for r in reports):.3f} "
            f"updated_acc={statistics.mean(r.updated_accuracy for r in reports):.3f} "
            f"stale={statistics.mean(r.stale_rate for r in reports):.3f}"
        )

    print("\n== 5. Refresh khi đọc (đọc mỗi 50 bước theo trọng số thật) ==")
    for boost in (0.0, 1.0, 5.0, 20.0):
        val = mean_recall(
            streams, "tally", slots=64, decay=0.9995,
            refresh_boost=boost, read_every=50,
        )
        print(f"boost={boost:>5.1f} recall={val:.3f}")

    print("\n== 6. Horizon bảo đảm vs bị đẩy ra thật (đối thủ phân biệt rate=1) ==")
    for w0, decay, slots in ((50.0, 0.9995, 64), (50.0, 1.0, 64),
                             (20.0, 0.9995, 16), (100.0, 0.999, 16)):
        mg = WeightedMG(slots, decay)
        mg.offer(0, w0)
        evicted = None
        for t in range(1, 500000):
            mg.advance_to(t)
            mg.offer(t, 1.0)
            if 0 not in mg:
                evicted = t
                break
        horizon = guaranteed_horizon(w0, 1.0, decay, slots, total0=w0)
        ratio = evicted / horizon if horizon and math.isfinite(horizon) else float("nan")
        print(
            f"w0={w0:>6.0f} decay={decay} slots={slots:>3} "
            f"bảo đảm>={horizon:>9.0f} bước, bị đẩy ở {evicted}, tỉ lệ {ratio:.2f}x"
        )


if __name__ == "__main__":
    main()
