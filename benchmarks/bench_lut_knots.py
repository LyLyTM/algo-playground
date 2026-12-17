"""Benchmark đặt knot LUT thích ứng + UWE (mô phỏng AKQ+UWE,
arXiv:2612.26217). Chạy: python benchmarks/bench_lut_knots.py"""

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from algo_playground.lut_knots import (
    SegmentCosts,
    allocate_axes,
    axis_error_curve,
    evaluate_knots,
    floored_weights,
    knots_density,
    knots_dp,
    knots_greedy,
    knots_uniform,
    lut_function,
    make_grid,
    storage_bytes,
    uniform_storage_bytes,
    usage_weights,
)

xs = make_grid(257)
fs = lut_function(xs)
w = usage_weights(xs)
cw = SegmentCosts(xs, fs, w)
cp = SegmentCosts(xs, fs, [1.0 / 257] * 257)


def row(name, kn, weights=w, func=fs):
    e = evaluate_knots(xs, func, weights, kn)
    print(f"  {name:22s} UWE={e.weighted_mse:.3e}  plain={e.plain_mse:.3e}  "
          f"max={e.max_err:.4f}")
    return e


print("== 1. Chính sách đặt knot theo ngân sách k (lưới 257, truy vấn tập trung x~0,30, bump cong x~0,72) ==")
for k in (9, 17, 33, 65):
    print(f"k={k}:")
    row("uniform (ShiftLUT)", knots_uniform(257, k))
    row("density alpha=1/5", knots_density(xs, fs, w, k))
    row("density không usage", knots_density(xs, fs, w, k, use_usage=False))
    row("greedy chèn dần", knots_greedy(cw, k))
    row("DP-UWE (trần UWE)", knots_dp(cw, k))
    row("DP-plain (trần plain)", knots_dp(cp, k))
    row("DP-minimax (trần max)", knots_dp(cw, k, "minimax"))

print("\n== 2. Mũ mật độ alpha (lý thuyết tối ưu L2: alpha=1/5=0,2), k=17 ==")
for a in (0.0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5, 0.8, 1.2):
    e = evaluate_knots(xs, fs, w, knots_density(xs, fs, w, 17, alpha=a))
    print(f"  alpha={a:4.2f}  UWE={e.weighted_mse:.3e}  plain={e.plain_mse:.3e}  max={e.max_err:.4f}")

print("\n== 3. Độ tập trung độ cong (bề rộng bump), k=17: uniform vs DP-UWE ==")
for bw in (0.20, 0.10, 0.05, 0.03, 0.015, 0.008):
    f2 = lut_function(xs, bump_width=bw)
    eu = evaluate_knots(xs, f2, w, knots_uniform(257, 17)).weighted_mse
    ed = evaluate_knots(xs, f2, w,
                        knots_dp(SegmentCosts(xs, f2, w), 17)).weighted_mse
    print(f"  bump_width={bw:5.3f}  uniform={eu:.3e}  DP-UWE={ed:.3e}  tỉ lệ={eu / ed:.1f}x")

print("\n== 4. UWE mua được gì theo độ tập trung truy vấn (k=17, DP-UWE vs DP-plain đo bằng UWE) ==")
kn_plain = knots_dp(cp, 17)
for width in (0.5, 0.2, 0.1, 0.05, 0.02):
    wu = usage_weights(xs, width=width)
    e_w = evaluate_knots(xs, fs, wu,
                         knots_dp(SegmentCosts(xs, fs, wu), 17)).weighted_mse
    e_p = evaluate_knots(xs, fs, wu, kn_plain).weighted_mse
    print(f"  usage_width={width:4.2f}  DP-UWE={e_w:.3e}  DP-plain={e_p:.3e}  lợi UWE={e_p / e_w:.2f}x")

print("\n== 5. Lệch phân phối truy vấn: nén theo usage x~0,30, đo khi usage dời sang bump x~0,72 (k=17) ==")
w_test = usage_weights(xs, center=0.72)
for beta in (0.0, 0.05, 0.1, 0.2, 0.4, 1.0):
    kn = knots_dp(SegmentCosts(xs, fs, floored_weights(w, beta)), 17)
    home = evaluate_knots(xs, fs, w, kn)
    away = evaluate_knots(xs, fs, w_test, kn)
    print(f"  beta sàn={beta:4.2f}  UWE nhà={home.weighted_mse:.3e}  "
          f"UWE lệch={away.weighted_mse:.3e}  plain={home.plain_mse:.3e}  max={home.max_err:.4f}")
e_uni = evaluate_knots(xs, fs, w_test, knots_uniform(257, 17))
print(f"  uniform          UWE lệch={e_uni.weighted_mse:.3e}  max={e_uni.max_err:.4f}")

print("\n== 6. Dung sai lỗi lớn nhất kiểu EAS: số knot tối thiểu đạt max_err <= tol ==")
for tol in (0.05, 0.02, 0.01):
    res = {}
    for name, fn in [("uniform", lambda k: knots_uniform(257, k)),
                     ("density", lambda k: knots_density(xs, fs, w, k)),
                     ("DP-UWE", lambda k: knots_dp(cw, k)),
                     ("DP-minimax", lambda k: knots_dp(cw, k, "minimax"))]:
        for k in range(2, 258):
            if evaluate_knots(xs, fs, w, fn(k)).max_err <= tol:
                res[name] = k
                break
    print(f"  tol={tol}: {res}")

print("\n== 7. Lưu trữ: DP-UWE k=17 đạt UWE mà uniform cần k=?; knot thích ứng phải lưu chỉ số ==")
target = evaluate_knots(xs, fs, w, knots_dp(cw, 17)).weighted_mse
k_uni = next(k for k in range(17, 258)
             if evaluate_knots(xs, fs, w, knots_uniform(257, k)).weighted_mse <= target)
print(f"  UWE đích={target:.3e}, uniform cần k={k_uni} (bảng đầy 257)")
for vb in (1, 2, 4, 8):
    print(f"  value={vb}B: thích ứng 17 knot={storage_bytes(17, vb)}B  "
          f"uniform {k_uni} knot={uniform_storage_bytes(k_uni, vb)}B")

print("\n== 8. Điểm gãy (kink): plain MSE theo k, uniform vs DP-plain ==")
fk = lut_function(xs, kink=2.0)
ck = SegmentCosts(xs, fk, [1.0 / 257] * 257)
for k in (9, 17, 33, 65, 129):
    eu = evaluate_knots(xs, fk, w, knots_uniform(257, k)).plain_mse
    ed = evaluate_knots(xs, fk, w, knots_dp(ck, k)).plain_mse
    print(f"  k={k:3d}  uniform={eu:.3e}  DP={ed:.3e}  tỉ lệ={eu / ed:.1f}x")

print("\n== 9. Hai trục tách được f=g(x)+h(y): phân bổ knot dưới ngân sách ô ==")
xs2 = make_grid(129)
g = lut_function(xs2)
h = [0.5 * math.sin(math.pi * x) for x in xs2]
curves = [axis_error_curve(xs2, g, usage_weights(xs2), 49),
          axis_error_curve(xs2, h, [1.0 / 129] * 129, 49)]
for budget in (256, 1024, 4096):
    kg = allocate_axes(curves, budget, "greedy")
    ke = allocate_axes(curves, budget, "equal")
    eg = curves[0][kg[0] - 2] + curves[1][kg[1] - 2]
    ee = curves[0][ke[0] - 2] + curves[1][ke[1] - 2]
    print(f"  ngân sách {budget} ô: greedy {kg} lỗi={eg:.3e} | "
          f"chia đều {ke} lỗi={ee:.3e} | tỉ lệ={ee / eg:.1f}x")
