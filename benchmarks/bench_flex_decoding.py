"""Benchmark ngoại suy logits thất bại (FLEx, mô phỏng arXiv:2612.21487).

Chạy: python benchmarks/bench_flex_decoding.py
Mọi solve@k là giá trị chính xác bằng DP bitmask (trừ phần giữ m thất
bại gần nhất, dùng Monte Carlo có seed), trung bình trên 48 bài toán
đồ chơi: 1 cách đúng, họ bẫy 3 cách hấp dẫn, 4 cách trung tính.
alpha = 0 independent, alpha = 1 sequential, alpha âm ngoại suy ngược
hướng tuần tự, alpha > 1 khuếch đại hướng tuần tự.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from algo_playground.flex_decoding import (
    average_metrics,
    best_alpha,
    make_problems,
    simulate_retained,
    temperature_for_unique,
)

PROBLEMS = make_problems(48)
ALPHAS = [x / 4 for x in range(-12, 17)]


def fmt(m):
    return (
        f"solve@8={m['solve']:.4f} unique={m['unique']:.2f} "
        f"repeats={m['repeats']:.2f} trap={m['trap_attempts']:.2f}"
    )


def main():
    print("== 1. Quét alpha có dấu (avoid=1,0 anchor=0,5) ==")
    for alpha in (-2.0, -1.5, -1.0, -0.75, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 3.0):
        print(f"  alpha={alpha:+.2f}  {fmt(average_metrics(PROBLEMS, alpha))}")

    print("\n== 2. Dấu tối ưu lật theo tỉ lệ avoid/anchor ==")
    for avoid, anchor in (
        (3.0, 0.6),
        (2.0, 0.9),
        (2.0, 0.0),
        (1.0, 0.5),
        (0.5, 0.5),
        (1.0, 1.0),
        (0.0, 0.5),
    ):
        ind = average_metrics(PROBLEMS, 0.0, avoid=avoid, anchor=anchor)
        seq = average_metrics(PROBLEMS, 1.0, avoid=avoid, anchor=anchor)
        ba, bm = best_alpha(PROBLEMS, ALPHAS, avoid=avoid, anchor=anchor)
        print(
            f"  avoid={avoid} anchor={anchor}: ind={ind['solve']:.4f} "
            f"seq={seq['solve']:.4f} best alpha={ba:+.2f} "
            f"solve={bm['solve']:.4f}"
        )

    print("\n== 3. Đối chứng đa dạng bằng nhiệt độ + trần cấm-thử-lại ==")
    flex = average_metrics(PROBLEMS, -0.75)
    temp = temperature_for_unique(PROBLEMS, flex["unique"])
    control = average_metrics(PROBLEMS, 0.0, temperature=temp)
    print(f"  FLEx alpha=-0,75      {fmt(flex)}")
    print(f"  independent T={temp:.3f} (khớp unique) {fmt(control)}")
    print(f"  independent T=1       {fmt(average_metrics(PROBLEMS, 0.0))}")
    ban4 = average_metrics(PROBLEMS, 0.0, budget=4, ban_tried=True)
    print(
        f"  cấm thử lại (budget=4) solve={ban4['solve']:.4f} "
        f"unique={ban4['unique']:.2f} repeats={ban4['repeats']:.2f}"
    )
    for alpha in (-0.75, 0.0, 1.0):
        m = average_metrics(PROBLEMS, alpha, budget=4)
        print(f"    alpha={alpha:+.2f} budget=4 solve={m['solve']:.4f}")

    print("\n== 4. Ngân sách mẫu ==")
    for budget in (1, 2, 4, 8, 16, 32):
        row = [
            average_metrics(PROBLEMS, a, budget=budget)["solve"]
            for a in (-0.75, 0.0, 0.5, 1.0)
        ]
        print(
            f"  budget={budget:2d}  flex-={row[0]:.4f} ind={row[1]:.4f} "
            f"interp={row[2]:.4f} seq={row[3]:.4f}  "
            f"(flex-ind={row[0] - row[1]:+.4f})"
        )

    print("\n== 5. Giữ m thất bại gần nhất (Monte Carlo, 300 lượt/bài) ==")
    for retained in (0, 1, 2, 4, 8):
        flex_m = simulate_retained(
            PROBLEMS, -0.75, retained=retained, trials_per_problem=300
        )
        seq_m = simulate_retained(
            PROBLEMS, 1.0, retained=retained, trials_per_problem=300
        )
        print(
            f"  m={retained}  flex- solve={flex_m['solve']:.4f} "
            f"unique={flex_m['unique']:.2f} | seq solve={seq_m['solve']:.4f} "
            f"unique={seq_m['unique']:.2f}"
        )

    print("\n== 6. Họ bẫy: kích thước / độ hấp dẫn / độ khó ==")
    for label, kwargs in (
        ("bẫy 1 thành viên", dict(trap_size=1, neutral_size=6)),
        ("bẫy 3 (mặc định)", dict()),
        ("bẫy 5", dict(trap_size=5, neutral_size=2)),
        ("bẫy yếu mu=0,2", dict(mu_trap=0.2)),
        ("bẫy mạnh mu=2,2", dict(mu_trap=2.2)),
        ("bài dễ mu_correct=1", dict(mu_correct=1.0)),
        ("bài khó mu_correct=-1", dict(mu_correct=-1.0)),
    ):
        problems = make_problems(48, **kwargs)
        ind = average_metrics(problems, 0.0)["solve"]
        seq = average_metrics(problems, 1.0)["solve"]
        ba, bm = best_alpha(problems, ALPHAS)
        print(
            f"  {label:22s} ind={ind:.4f} seq={seq:.4f} "
            f"best alpha={ba:+.2f} solve={bm['solve']:.4f}"
        )

    print("\n== 7. Bão hòa neo họ (anchor_cap) ==")
    for cap in (1, 2, 3, 99):
        seq = average_metrics(PROBLEMS, 1.0, anchor_cap=cap)["solve"]
        ba, bm = best_alpha(PROBLEMS, ALPHAS, anchor_cap=cap)
        print(
            f"  cap={cap:2d}  seq={seq:.4f} best alpha={ba:+.2f} "
            f"solve={bm['solve']:.4f}"
        )


if __name__ == "__main__":
    main()
