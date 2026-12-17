"""Benchmark lightRF (mô phỏng arXiv:2612.10101).

Chạy: python benchmarks/bench_light_rf.py
Tỉ số gain = gain cứng tại ngưỡng GD / gain exhaustive tối ưu, cùng dữ liệu.
Chi phí đếm bằng point evaluation (exhaustive: candidate O(1) sau sort;
GD: mỗi lượt quét tốn cỡ dữ liệu phép sigmoid).
"""

import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from algo_playground.light_rf import (  # noqa: E402
    binned_gd_split,
    exhaustive_split,
    gain_ratio,
    gd_split,
    gd_split_multistart,
    gen_bump,
    gen_null,
    gen_slope,
    gen_step,
    gen_variance_change,
    hard_gain,
    pick_feature,
    subsample_gd_split,
)


def mean(vals):
    return sum(vals) / len(vals)


print("== 1. Tỉ số gain theo n (bậc thang tau=0,4, jump=1, sigma=1, h=0,02) ==")
for n in (200, 2000, 8000):
    ratios, errs, evals, cands = [], [], [], []
    rng = random.Random(1)
    for _ in range(30):
        xs, ys = gen_step(n, rng=rng)
        _, _, cand = exhaustive_split(xs, ys)
        t, ev = gd_split(xs, ys)
        ratios.append(gain_ratio(xs, ys, t))
        errs.append(abs(t - 0.4))
        evals.append(ev)
        cands.append(cand)
    print(
        f"n={n:>5}: tỉ số {mean(ratios):.4f} (min {min(ratios):.4f}), "
        f"|t-tau| {mean(errs):.4f}, GD {mean(evals):,.0f} point-eval "
        f"so exhaustive {mean(cands):,.0f} candidate"
    )

print("\n== 2. Bandwidth h của soft-split (n=2000) ==")
for h in (0.001, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5):
    ratios, errs = [], []
    rng = random.Random(2)
    for _ in range(20):
        xs, ys = gen_step(2000, rng=rng)
        t, _ = gd_split(xs, ys, h=h)
        ratios.append(gain_ratio(xs, ys, t))
        errs.append(abs(t - 0.4))
    print(f"h={h:<6}: tỉ số {mean(ratios):.4f} (min {min(ratios):.4f}), |t-tau| {mean(errs):.4f}")

print("\n== 3. Hình dạng mu: bump hai change-point / dốc / đổi phương sai ==")
xs, ys = gen_bump(4000, rng=random.Random(3))
t_star, g_star, _ = exhaustive_split(xs, ys)
print(f"bump [0,3;0,6) jump=1,5: exhaustive t={t_star:.3f} gain={g_star:.1f}")
for t0 in (0.05, 0.15, 0.3, 0.45, 0.6, 0.75, 0.9):
    t, _ = gd_split(xs, ys, t0=t0)
    print(f"  GD start {t0:<5} -> t={t:.3f}, tỉ số {gain_ratio(xs, ys, t):.3f}")
t_multi, _, ev_multi = gd_split_multistart(xs, ys, [0.1, 0.3, 0.5, 0.7, 0.9])
print(f"  multi-start 5 điểm -> t={t_multi:.3f}, tỉ số {gain_ratio(xs, ys, t_multi):.3f}, {ev_multi:,} point-eval")
xs, ys = gen_slope(4000, rng=random.Random(6))
t, _ = gd_split(xs, ys)
print(f"dốc 2x sigma=0,5: GD t={t:.3f}, tỉ số {gain_ratio(xs, ys, t):.3f} (không có change-point vẫn ổn)")
xs, ys = gen_variance_change(4000, rng=random.Random(6))
for ml in (1, 50):
    t_star, g_star, _ = exhaustive_split(xs, ys, min_leaf=ml)
    print(f"đổi phương sai x3, min_leaf={ml}: exhaustive t={t_star:.3f} gain={g_star:.2f} (thang nhiễu, không thấy tau=0,4)")

print("\n== 4. Độ mạnh tín hiệu và null (n=2000) ==")
for jump, sigma in ((2, 1), (1, 1), (0.5, 1), (0.25, 1), (0.1, 1)):
    ratios, errs = [], []
    rng = random.Random(5)
    for _ in range(30):
        xs, ys = gen_step(2000, jump=jump, sigma=sigma, rng=rng)
        t, _ = gd_split(xs, ys)
        ratios.append(gain_ratio(xs, ys, t))
        errs.append(abs(t - 0.4))
    print(f"jump={jump:<5} sigma={sigma}: tỉ số {mean(ratios):.4f} (min {min(ratios):.3f}), |t-tau| {mean(errs):.4f}")
for n in (200, 2000, 8000):
    gains = []
    rng = random.Random(4)
    for _ in range(30):
        xs, ys = gen_null(n, rng=rng)
        _, gain, _ = exhaustive_split(xs, ys)
        gains.append(gain)
    print(f"null n={n:>5}: gain exhaustive tối ưu TB {mean(gains):.3f} (chuẩn hóa {mean(gains)/n:.5f}/điểm)")

print("\n== 5. Rẻ hóa GD: subsample m / binning B (n=8000) ==")
for m in (100, 250, 500, 1000, 2000):
    ratios, evals = [], []
    rng = random.Random(7)
    for _ in range(30):
        xs, ys = gen_step(8000, rng=rng)
        t, ev = subsample_gd_split(xs, ys, m, rng)
        ratios.append(gain_ratio(xs, ys, t))
        evals.append(ev)
    print(f"subsample m={m:>5}: tỉ số {mean(ratios):.4f} (min {min(ratios):.4f}), {mean(evals):,.0f} point-eval")
for bins in (16, 32, 64, 128, 256):
    ratios, evals = [], []
    rng = random.Random(7)
    for _ in range(30):
        xs, ys = gen_step(8000, rng=rng)
        t, ev = binned_gd_split(xs, ys, bins)
        ratios.append(gain_ratio(xs, ys, t))
        evals.append(ev)
    print(f"binning   B={bins:>5}: tỉ số {mean(ratios):.4f} (min {min(ratios):.4f}), {mean(evals):,.0f} point-eval")

print("\n== 6. Chọn feature: 1 thật + (d-1) nhiễu, n=2000 ==")
for d, jump in ((5, 1.0), (20, 1.0), (50, 1.0), (20, 0.5), (20, 0.25)):
    picks = {"exhaustive": 0, "gd": 0, "subsample": 0}
    evals = {"exhaustive": [], "gd": [], "subsample": []}
    trials = 10
    rng = random.Random(11)
    for _ in range(trials):
        xs_true = [rng.random() for _ in range(2000)]
        ys = [(jump if x >= 0.4 else 0.0) + rng.gauss(0, 1) for x in xs_true]
        feats = [xs_true] + [[rng.random() for _ in range(2000)] for _ in range(d - 1)]
        for method in picks:
            if method == "gd" and d > 20:
                continue  # GD toàn dữ liệu x 50 feature quá đắt, xem cột eval ở d=20
            j, _, ev = pick_feature(feats, ys, method=method, rng=rng, m=250)
            picks[method] += j == 0
            evals[method].append(ev)
    gd_part = (
        f"GD {picks['gd']}/{trials} ({mean(evals['gd']):,.0f}), "
        if evals["gd"]
        else "GD bỏ qua (quá đắt), "
    )
    print(
        f"d={d:>2} jump={jump:<5}: đúng exhaustive {picks['exhaustive']}/{trials} "
        f"({mean(evals['exhaustive']):,.0f} eval), {gd_part}"
        f"subsample250 {picks['subsample']}/{trials} "
        f"({mean(evals['subsample']):,.0f})"
    )

print("\n== 7. min_leaf: outlier biên và bậc thang thật (n=4000) ==")
rng = random.Random(6)
xs, ys = gen_variance_change(4000, rng=rng)
for ml in (1, 5, 20, 100):
    t_star, g_star, _ = exhaustive_split(xs, ys, min_leaf=ml)
    print(f"đổi phương sai min_leaf={ml:>4}: t={t_star:.3f} gain={g_star:.2f}")
ratios = []
rng = random.Random(1)
for _ in range(20):
    xs, ys = gen_step(4000, rng=rng)
    gains = [exhaustive_split(xs, ys, min_leaf=ml)[1] for ml in (1, 100)]
    ratios.append(gains[1] / gains[0])
print(f"bậc thang thật: gain min_leaf=100 / min_leaf=1 = {mean(ratios):.4f} (min_leaf gần như miễn phí khi tín hiệu thật)")
