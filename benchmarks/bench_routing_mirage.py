"""Benchmark routing mirage (arXiv:2612.26120): ba rào cản, oracle chính xác.

Chạy: python benchmarks/bench_routing_mirage.py
"""

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from algo_playground.routing_mirage import (  # noqa: E402
    apparent_vs_true,
    best_split,
    evals_needed,
    expected_max_score,
    mirage_asymptotic,
    mirage_gain,
    mirage_gain_exact_half,
    pair_regret,
    recoverable_gain,
    selection_value,
    simulate_tasks,
    wrong_pick_prob,
)


def part1_headline() -> None:
    print("== 1. Con số của paper: hai mô hình giống hệt p=0,5, r=10 ==")
    g = mirage_gain(0.5, 10, 2)
    print(f"  mirage float  = {g:.6f} ({g * 100:.2f} điểm %)")
    print(f"  mirage exact  = {mirage_gain_exact_half(10, 2)} "
          f"= {float(mirage_gain_exact_half(10, 2)):.6f}")
    print("  lợi ích thật  = 0 theo cấu trúc (mô hình giống hệt)")


def part2_scaling() -> None:
    print("\n== 2. Ảo ảnh theo r, M, p ==")
    print("  r:      " + " ".join(f"{r:>8}" for r in (1, 2, 5, 10, 40, 100, 400)))
    print("  mirage: " + " ".join(f"{mirage_gain(0.5, r, 2):8.4f}"
                                     for r in (1, 2, 5, 10, 40, 100, 400)))
    print("  gain*sqrt(r) -> sqrt(1/(4pi)) = "
          f"{math.sqrt(1 / (4 * math.pi)):.5f}; "
          f"r=400: {mirage_gain(0.5, 400, 2) * 20:.5f}, "
          f"tiệm cận r=10: {mirage_asymptotic(0.5, 10):.4f}")
    print("  M (r=10): " + " ".join(
        f"M={m}:{mirage_gain(0.5, 10, m):.4f}" for m in (2, 4, 8, 16, 64, 256)))
    print("  p (r=10,M=2): " + " ".join(
        f"p={p}:{mirage_gain(p, 10, 2):.4f}"
        for p in (0.05, 0.1, 0.3, 0.5, 0.7, 0.9)))
    print("  ngân sách tổng 80, mô hình giống hệt p=0,5:")
    for m in (2, 4, 8, 16, 40, 80):
        r = max(1, 80 // m)
        print(f"    M={m:>2} r={r:>2} apparent gain={mirage_gain(0.5, r, m):.4f}")


def part3_pool_hurts() -> None:
    print("\n== 3. Thêm mô hình tệ hơn: biểu kiến tăng, thật giảm ==")
    print("  pool: 1 mô hình p=0,60 + (M-1) clone p=0,55, r=10/mô hình")
    for m in (1, 2, 3, 5, 10, 20, 50):
        ps = [0.6] + [0.55] * (m - 1)
        print(f"    M={m:>2} apparent={expected_max_score(ps, 10):.4f} "
              f"true={selection_value(ps, 10):.4f}")
    print("  cùng ngân sách tổng 80 lần đánh giá:")
    for m in (1, 2, 4, 8, 16, 40, 80):
        r = max(1, 80 // m)
        ps = [0.6] + [0.55] * (m - 1)
        print(f"    M={m:>2} r={r:>2} apparent={expected_max_score(ps, r):.4f} "
              f"true={selection_value(ps, r):.4f}")


def part4_specialization() -> None:
    print("\n== 4. Chuyên biệt hóa thật d (task đối xứng, static=0,5, r=10) ==")
    print("    d     apparent_gain  true_gain  inflation  oracle_gain")
    for d in (0.0, 0.05, 0.1, 0.2, 0.3):
        a = apparent_vs_true([0.5 + d, 0.5 - d], 10)
        print(f"    {d:.2f}  {a['apparent_score'] - 0.5:13.4f}  "
              f"{a['true_value'] - 0.5 + 0.0:9.4f}  {a['inflation']:9.4f}  {d:11.2f}")


def part5_estimators() -> None:
    print("\n== 5. Bốn ước lượng lợi ích (mô phỏng 8.000 task, r=10) ==")
    print("    d     apparent  fresh   split   corrected  oracle")
    for d in (0.0, 0.05, 0.1, 0.2):
        out = simulate_tasks(d, 10, 8000, seed=7)
        print(f"    {d:.2f}  {out['apparent']:8.4f}  {out['fresh']:.4f}  "
              f"{out['split']:.4f}  {out['corrected']:9.4f}  {d:.2f}")


def part6_identification() -> None:
    print("\n== 6. Nhận diện: regret hình bướu, phân bổ, cỡ mẫu ==")
    print("  delta  P(chọn sai) r=10   regret")
    for d in (0.0, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4):
        print(f"  {d:.2f}   {wrong_pick_prob(0.5 + d, 0.5, 10, 10):14.4f}   "
              f"{pair_regret(0.5 + d, 0.5, 10, 10):.5f}")
    for p1, p2 in ((0.6, 0.5), (0.9, 0.8), (0.99, 0.9)):
        r1, reg = best_split(p1, p2, 20)
        uni = pair_regret(p1, p2, 10, 10)
        print(f"  cặp ({p1},{p2}) ngân sách 20: đều regret={uni:.5f}, "
              f"tối ưu r1={r1} regret={reg:.5f} (hơn {(1 - reg / uni) * 100:.1f}%)")
    for d in (0.02, 0.05, 0.1, 0.2):
        n = evals_needed(0.5 + d, 0.5)
        print(f"  delta={d}: cần r={n}/mô hình cho P(chọn sai)<=0,05 "
              f"(r*delta^2={n * d * d:.2f})")


def part7_learnability() -> None:
    print("\n== 7. Học được: nhận diện loại task đúng xác suất q, d=0,1 ==")
    for q in (0.5, 0.6, 0.75, 0.9, 1.0):
        print(f"  q={q:.2f}  lợi ích thu về={recoverable_gain(0.1, q):+.4f} "
              f"({recoverable_gain(0.1, q) / 0.1 * 100:.0f}% oracle)")
    print("  q<0,5 (router nhận diện ngược) tệ hơn cả lựa chọn tĩnh.")


if __name__ == "__main__":
    part1_headline()
    part2_scaling()
    part3_pool_hurts()
    part4_specialization()
    part5_estimators()
    part6_identification()
    part7_learnability()
