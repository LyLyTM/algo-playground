"""Benchmark bộ nhớ nguyên tắc chưng cất (mô phỏng DiME, arXiv:2612.24873).

Chạy: python benchmarks/bench_dime_memory.py
Cấu hình chính: 1.600 episode họ đã thấy + 800 episode họ mới, 40 họ/pha,
gợi ý đúng 85%, epsilon 0,05, trung bình 4 seed (1-4). Mọi chính sách cùng
dòng nhiệm vụ và cùng số ngẫu nhiên theo episode (common random numbers).
"""

import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from algo_playground.dime_memory import (  # noqa: E402
    DistilledMemory,
    GlobalBandit,
    OraclePolicy,
    RawLogMemory,
    generate_stream,
    run_stream,
)

SEEDS = range(1, 5)


def avg(make, drift_at=None, **kw):
    reps = [
        run_stream(make(), generate_stream(seed=s, **kw), seed=s, drift_at=drift_at)
        for s in SEEDS
    ]
    return {
        "p1": st.mean(r.success_by_phase[1] for r in reps),
        "p2": st.mean(r.success_by_phase[2] for r in reps),
        "mem": st.mean(r.memory_size for r in reps),
        "wrong": st.mean(r.wrong_principles for r in reps),
        "adopted": st.mean(r.adopted_principles for r in reps),
        "dist": st.mean(r.distance_evals for r in reps),
    }


POLICIES = [
    ("toàn cục (không ngữ cảnh)", GlobalBandit),
    ("log thô kNN k=25", RawLogMemory),
    ("chưng cất", lambda: DistilledMemory()),
    ("chưng cất decay 0,995", lambda: DistilledMemory(decay=0.995)),
    ("chưng cất có cổng", lambda: DistilledMemory(gated=True)),
    ("chưng cất cổng+fallback toàn cục",
     lambda: DistilledMemory(gated=True, gated_fallback="global")),
    ("oracle", OraclePolicy),
]


def main_table():
    print("== Chính: thành công pha 1 (họ đã thấy) / pha 2 (họ mới) ==")
    print(f"{'chính sách':<36} {'pha1':>6} {'pha2':>6} {'bộ nhớ':>8} "
          f"{'nguyên tắc nhận/sai':>20} {'lần tính k/c':>13}")
    for name, make in POLICIES:
        r = avg(make)
        print(f"{name:<36} {r['p1']:>6.3f} {r['p2']:>6.3f} {r['mem']:>8.0f} "
              f"{r['adopted']:>13.2f}/{r['wrong']:<6.2f} {r['dist']:>13,.0f}")


def poison_table():
    print("\n== Đầu độc hệ thống: pha 2 (nguyên tắc sai đã nhận) ==")
    print(f"{'poison':>7} {'log thô':>9} {'chưng cất':>16} {'có cổng':>16}")
    for p in (0.0, 0.1, 0.2, 0.3, 0.45):
        raw = avg(RawLogMemory, poison_rate=p)
        dist = avg(lambda: DistilledMemory(), poison_rate=p)
        gated = avg(lambda: DistilledMemory(gated=True), poison_rate=p)
        print(f"{p:>7.2f} {raw['p2']:>9.3f} "
              f"{dist['p2']:>9.3f} ({dist['wrong']:.2f}) "
              f"{gated['p2']:>9.3f} ({gated['wrong']:.2f})")


def drift_table():
    print("\n== Trôi nguyên tắc ở episode 1.200 (ánh xạ chế độ->phương pháp quay) ==")
    for name, make in [
        ("toàn cục", GlobalBandit),
        ("log thô", RawLogMemory),
        ("chưng cất decay 1", lambda: DistilledMemory()),
        ("chưng cất decay 0,999", lambda: DistilledMemory(decay=0.999)),
        ("chưng cất decay 0,995", lambda: DistilledMemory(decay=0.995)),
        ("có cổng + decay 0,995", lambda: DistilledMemory(decay=0.995, gated=True)),
        ("oracle", OraclePolicy),
    ]:
        r = avg(make, drift_at=1200)
        print(f"{name:<26} pha1 {r['p1']:.3f}  pha2 {r['p2']:.3f}  "
              f"nguyên tắc nhận/sai {r['adopted']:.2f}/{r['wrong']:.2f}")


def cue_table():
    print("\n== Độ chính xác gợi ý: pha 2 log thô / chưng cất ==")
    for c in (0.5, 0.7, 0.85, 1.0):
        raw = avg(RawLogMemory, cue_accuracy=c)
        dist = avg(lambda: DistilledMemory(), cue_accuracy=c)
        print(f"cue {c:.2f}: {raw['p2']:.3f} / {dist['p2']:.3f}")


def surface_table():
    print("\n== Bề mặt họ nhiệm vụ át tín hiệu gợi ý: pha 2 log thô / chưng cất ==")
    for ss in (0.0, 0.5, 1.0, 2.0, 4.0):
        raw = avg(RawLogMemory, surface_scale=ss)
        dist = avg(lambda: DistilledMemory(), surface_scale=ss)
        print(f"surface_scale {ss:.1f}: {raw['p2']:.3f} / {dist['p2']:.3f}")


def epsilon_table():
    print("\n== Khám phá epsilon (chưng cất): pha 1 / pha 2 ==")
    for e in (0.0, 0.05, 0.15):
        r = avg(lambda e=e: DistilledMemory(epsilon=e))
        print(f"epsilon {e:.2f}: {r['p1']:.3f} / {r['p2']:.3f}")


if __name__ == "__main__":
    main_table()
    poison_table()
    drift_table()
    cue_table()
    surface_table()
    epsilon_table()
