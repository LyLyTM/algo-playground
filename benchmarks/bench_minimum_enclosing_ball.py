"""Benchmark minimum enclosing ball (mô phỏng arXiv:2612.12054).

Chạy: python benchmarks/bench_minimum_enclosing_ball.py
Ngưỡng streaming tối ưu của paper: 2/sqrt(e) ~= 1,213061 (bộ nhớ O(d)).
Các bản tóm tắt cổ điển ở đây được đo so với mốc đó và oracle chính xác.
"""

import math
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from algo_playground.minimum_enclosing_ball import (
    OLD_LOWER_BOUND,
    STREAMING_THRESHOLD,
    badoiu_clarkson,
    bc_iterations_to,
    circle_points,
    cross_polytope_points,
    exact_meb,
    farthest_point_sample,
    gaussian_points,
    jung_ratio,
    mergeable_balls,
    moment_radius_estimate,
    online_threshold_sample,
    radius_of,
    reservoir_sample,
    simplex_points,
    sliding_window_blocks,
    sphere_points,
    stream_bc_outside,
    stream_expand,
    stream_fixed_step,
    stream_mean,
)


def part1_bc_offline():
    print("== 1. Badoiu-Clarkson offline: tỉ lệ theo số vòng ==")
    rng = random.Random(2)
    gauss = gaussian_points(200, 2, rng)
    gauss_r = badoiu_clarkson(gauss, 20000)[1]
    families = [
        ("circle65 (le)", circle_points(65), 1.0),
        ("simplex20", simplex_points(20), math.sqrt(20 / 21)),
        ("gauss2 n=200", gauss, gauss_r),
    ]
    for name, pts, r_opt in families:
        ratios = [badoiu_clarkson(pts, t)[1] / r_opt for t in (10, 100, 1000)]
        iters = [bc_iterations_to(pts, r_opt, e) for e in (0.1, 0.01, 0.001)]
        print(f"  {name:16s} ratio t=10/100/1000: "
              + " ".join(f"{r:.6f}" for r in ratios)
              + f" | vong toi eps=0.1/0.01/0.001: {iters}")
    print("  circle64 (chan): 1 vong la dung tam (diem doi cuc); "
          "simplex8: 8 vong dung tam (tham du support mot luot)")


def part2_streaming_order():
    print("== 2. Streaming O(d): thu tu den quyet dinh ti le (R_opt=1) ==")
    print(f"  moc paper 2/sqrt(e)={STREAMING_THRESHOLD:.6f}, "
          f"can duoi cu (1+sqrt2)/2={OLD_LOWER_BOUND:.6f}")
    for n in (16, 64, 256, 1024):
        r = stream_expand(circle_points(n))[1]
        print(f"  expand circle angular n={n:5d}: {r:.6f}")
    for order in ("angular", "even-odd", "shuffled"):
        pts = circle_points(64, order)
        print(f"  expand circle64 {order:9s}: {stream_expand(pts)[1]:.4f}")
    rng = random.Random(7)
    for d in (2, 5, 20):
        pts = sphere_points(2000, d, rng, "random")
        r_rand = stream_expand(pts)[1]
        pts_sorted = sorted(pts, key=lambda p: p[0])
        r_sorted = stream_expand(pts_sorted)[1]
        print(f"  expand sphere d={d:2d} n=2000: ngau nhien {r_rand:.4f}, "
              f"sap theo x {r_sorted:.4f}")
    pts = circle_points(64)
    print(f"  circle64: mean {radius_of(stream_mean(pts), pts):.4f}, "
          f"bc-outside {radius_of(stream_bc_outside(pts), pts):.4f}, "
          f"fixed eta=0.01 {radius_of(stream_fixed_step(pts, 0.01), pts):.4f}, "
          f"eta=0.1 {radius_of(stream_fixed_step(pts, 0.1), pts):.4f}")
    for alpha in (0.1, 0.25, 0.4, 0.5, 0.6, 0.9):
        r = stream_expand(circle_points(512), alpha=alpha)[1]
        print(f"  expand alpha={alpha:.2f} circle512: {r:.4f}")


def part3_mergeable():
    print("== 3. Tom tat mergeable (binary counter, hop qua cau) ==")
    for n in (64, 256, 1024):
        pts = circle_points(n)
        for block in (1, 16):
            _, radius, peak = mergeable_balls(pts, block=block)
            print(f"  circle n={n:5d} block={block:2d}: R={radius:.4f} "
                  f"(peak {peak} qua cau)")
    rng = random.Random(3)
    gauss = gaussian_points(512, 2, rng)
    r_bc = badoiu_clarkson(gauss, 3000)[1]
    for block in (1, 4, 16, 64):
        _, radius, peak = mergeable_balls(gauss, block=block)
        print(f"  gauss512 block={block:2d}: R/R_bc={radius / r_bc:.4f} "
              f"(peak {peak})")
    print(f"  gauss512 expand mot luot: {stream_expand(gauss)[1] / r_bc:.4f}, "
          f"mean: {radius_of(stream_mean(gauss), gauss) / r_bc:.4f}")


def part4_coreset():
    print("== 4. Coreset: FPS vs mau ngau nhien vs online theo nguong ==")
    rng = random.Random(11)
    datasets = [("circle512", circle_points(512), 1.0)]
    gauss = gaussian_points(500, 2, rng)
    datasets.append(("gauss2", gauss, badoiu_clarkson(gauss, 3000)[1]))
    for d in (5, 20):
        datasets.append((f"sphere{d}", sphere_points(500, d, rng), 1.0))
    for name, pts, r_opt in datasets:
        line = f"  {name:10s} FPS k=3/5/10/20/50:"
        for k in (3, 5, 10, 20, 50):
            center, _ = badoiu_clarkson(farthest_point_sample(pts, k), 1200)
            line += f" {radius_of(center, pts) / r_opt:.4f}"
        print(line)
        for k in (10, 50):
            ratios = []
            for trial in range(20):
                sample = reservoir_sample(pts, k, random.Random(trial))
                center, _ = badoiu_clarkson(sample, 800)
                ratios.append(radius_of(center, pts) / r_opt)
            print(f"  {name:10s} reservoir k={k:2d}: mean "
                  f"{sum(ratios) / len(ratios):.4f} max {max(ratios):.4f}")
        for tau in (0.5, 0.25):
            kept = online_threshold_sample(pts, tau)
            center, _ = badoiu_clarkson(kept, 1200)
            print(f"  {name:10s} online tau={tau}: giu {len(kept):3d} diem, "
                  f"ti le {radius_of(center, pts) / r_opt:.4f}")


def part5_radius_estimation():
    print("== 5. Chi uoc luong ban kinh: moment va reservoir bo sot cuc tri ==")
    pts = [(1.0, 0.0), (-1.0, 0.0)] + [(0.0, 0.0)] * 998
    print(f"  hai cuc tri + 998 trung lap goc: moment/R_opt = "
          f"{moment_radius_estimate(pts):.4f} (R_opt=1)")
    print(f"  circle64: moment/R_opt = "
          f"{moment_radius_estimate(circle_points(64)):.4f}")
    stream = [(0.0, 0.0)] * 990 + [(1.0, 0.0), (-1.0, 0.0)] * 5
    random.Random(1).shuffle(stream)
    for k in (10, 50, 100):
        misses = 0
        true_ratios = []
        for trial in range(200):
            sample = reservoir_sample(stream, k, random.Random(trial))
            if all(p == (0.0, 0.0) for p in sample):
                misses += 1
            center, _ = stream_expand(sample)
            true_ratios.append(radius_of(center, stream))
        print(f"  reservoir k={k:3d}: bo sot moi cuc tri "
              f"{misses / 200:.3f} so lan, ban kinh that trung binh "
              f"{sum(true_ratios) / len(true_ratios):.3f}")


def part6_sliding_and_deletions():
    print("== 6. Sliding window troi va xoa diem support ==")
    pts = [(t * 0.1 + (0.5 if t % 2 else -0.5), 0.0) for t in range(200)]
    print(f"  cum troi 200 buoc, cua so 20: expand khong co lai "
          f"R={stream_expand(pts)[1]:.2f}")
    for block in (1, 5, 10, 20):
        _, radius, n_balls = sliding_window_blocks(pts, window=20, block=block)
        print(f"    theo khoi block={block:2d}: R={radius:.3f}, {n_balls} qua cau")
    rng = random.Random(4)
    pts = gaussian_points(14, 2, rng)
    center, radius, support = exact_meb(pts)
    print(f"  gauss14: R_opt={radius:.4f}, support={support}")
    for i in range(len(pts)):
        rest = [p for j, p in enumerate(pts) if j != i]
        _, r2, _ = exact_meb(rest)
        if i in support:
            print(f"    xoa support {i}: R_opt moi/R_opt cu={r2 / radius:.4f}, "
                  f"tam cu luoi bieng {radius_of(center, rest) / r2:.4f}")


def part7_dimension_and_speed():
    print("== 7. Chieu cao: Jung, simplex, diem giua duong kinh, toc do ==")
    for d in (1, 2, 3, 5, 8, 20):
        pts = simplex_points(d)
        r_opt = math.sqrt(d / (d + 1))
        mid = [(pts[0][j] + pts[1][j]) / 2 for j in range(d + 1)]
        print(f"  simplex d={d:2d}: R_opt/D={r_opt / math.sqrt(2):.4f} "
              f"(Jung {jung_ratio(d):.4f}), expand {stream_expand(pts)[1] / r_opt:.4f}, "
              f"tam diem giua canh {radius_of(mid, pts) / r_opt:.4f}")
    for d in (2, 8, 32):
        pts = cross_polytope_points(d)
        print(f"  cross-polytope d={d:2d}: expand dung {stream_expand(pts)[1]:.4f} "
              f"(R_opt=1)")
    rng = random.Random(0)
    for n, d in ((2000, 2), (2000, 20), (20000, 20)):
        pts = gaussian_points(n, d, rng)
        t0 = time.perf_counter()
        stream_expand(pts)
        t_expand = time.perf_counter() - t0
        t0 = time.perf_counter()
        badoiu_clarkson(pts, 100)
        t_bc = time.perf_counter() - t0
        print(f"  n={n:6d} d={d:2d}: expand {t_expand * 1000:.1f} ms, "
              f"BC 100 vong {t_bc * 1000:.1f} ms")


if __name__ == "__main__":
    part1_bc_offline()
    part2_streaming_order()
    part3_mergeable()
    part4_coreset()
    part5_radius_estimation()
    part6_sliding_and_deletions()
    part7_dimension_and_speed()
