"""Benchmark Draft the Gap (arXiv:2612.26392): nghe draw của sampler.

Chạy: python benchmarks/bench_draft_gap.py
"""

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from algo_playground.draft_gap import (
    MODES,
    Scene,
    break_even_trajectories,
    conditional_energy,
    energy_distance,
    evaluate,
    exact_draft_coeffs,
    fit_ridge,
    generate,
    indep_draw_mse_closed,
    mse,
    no_draw_mse_closed,
    predict,
    reuse_mse_closed,
    scale_to_match_variance,
    stochastic_draft,
    variance,
)

GAUSS = Scene(mean_sep=0.0, comp_sd=1.0, sigma_prev=1.0, sigma_next=0.7)
MIX = Scene()


def section1_gaussian_oracle():
    print("== 1. Gaussian đơn: oracle dạng đóng ==")
    print(f"  hệ số draft chính xác: {[round(c, 4) for c in exact_draft_coeffs(GAUSS)]}")
    print(
        f"  MSE dạng đóng reuse/no_draw/indep: "
        f"{reuse_mse_closed(GAUSS):.4f} / {no_draw_mse_closed(GAUSS):.4f} / "
        f"{indep_draw_mse_closed(GAUSS):.4f} (indep = đúng 2x no_draw)"
    )
    for mode in ("reuse", "no_draw", "draft"):
        e = evaluate(GAUSS, mode)
        print(
            f"  {mode:8s} MSE={e.mse:.5f} var_ratio={e.var_ratio:.3f} "
            f"energy={e.energy:.5f} condE={e.cond_energy:.5f}"
        )
    e = evaluate(GAUSS, "draft", indep_draw=True)
    print(f"  draft+indep MSE={e.mse:.5f} energy={e.energy:.5f} condE={e.cond_energy:.5f}")


def section2_mixture_modes():
    print("\n== 2. Hỗn hợp hai mode: sáu bộ dự đoán ==")
    for mode in MODES:
        e = evaluate(MIX, mode)
        print(
            f"  {mode:12s} MSE={e.mse:.5f} var_ratio={e.var_ratio:.3f} "
            f"energy={e.energy:.5f} condE={e.cond_energy:.5f} "
            f"coef={[round(c, 3) for c in e.coeffs]}"
        )
    e = evaluate(MIX, "draft", indep_draw=True)
    print(
        f"  {'draft+indep':12s} MSE={e.mse:.5f} var_ratio={e.var_ratio:.3f} "
        f"energy={e.energy:.5f} condE={e.cond_energy:.5f}"
    )


def section3_gap_size():
    print("\n== 3. Kích thước gap sigma_next (hỗn hợp) ==")
    for sn in (0.1, 0.3, 0.7, 1.2, 2.0):
        scene = Scene(1.5, 0.5, 1.0, sn)
        r = evaluate(scene, "reuse")
        nd = evaluate(scene, "no_draw")
        d = evaluate(scene, "draft")
        print(
            f"  sigma_next={sn:.1f} MSE reuse={r.mse:.4f} no_draw={nd.mse:.4f} "
            f"draft={d.mse:.4f} (draft/no_draw={d.mse / nd.mse:.3f}) "
            f"condE no_draw={nd.cond_energy:.4f} draft={d.cond_energy:.4f}"
        )


def section4_separation():
    print("\n== 4. Độ tách mode mean_sep ==")
    for msep, s0 in ((0.0, 1.0), (0.5, 0.5), (1.0, 0.5), (1.5, 0.5), (2.5, 0.5)):
        scene = Scene(msep, s0, 1.0, 0.7)
        vals = {mode: evaluate(scene, mode).mse for mode in ("reuse", "no_draw", "draft", "draft_tanh")}
        print(
            f"  m={msep:.1f} " + " ".join(f"{k}={v:.4f}" for k, v in vals.items())
        )


def section5_distribution_fixes():
    print("\n== 5. Sửa phân phối: phóng thang / cộng nhiễu dư ==")
    # Gaussian no_draw: dư Gaussian đồng nhất -> stochastic khôi phục phân phối
    samples = generate(4000, GAUSS, seed=1000)
    coeffs = fit_ridge(generate(4000, GAUSS, seed=0), "no_draw")
    pred = predict(samples, "no_draw", coeffs)
    ys = [s.y for s in samples]
    stoch = stochastic_draft(pred, math.sqrt(mse(pred, ys)), seed=7)
    print(
        f"  Gaussian no_draw: MSE={mse(pred, ys):.4f} energy={energy_distance(pred, ys):.5f}"
        f" -> stochastic MSE={mse(stoch, ys):.4f} energy={energy_distance(stoch, ys):.5f}"
    )
    # Hỗn hợp draft: hình dạng đã quá khuếch tán -> cộng nhiễu hại cả hai
    samples = generate(4000, MIX, seed=1000)
    coeffs = fit_ridge(generate(4000, MIX, seed=0), "draft")
    pred = predict(samples, "draft", coeffs)
    ys = [s.y for s in samples]
    scaled = scale_to_match_variance(pred, variance(ys))
    stoch = stochastic_draft(pred, math.sqrt(mse(pred, ys)), seed=7)
    for name, q in (("draft", pred), ("scaled", scaled), ("stochastic", stoch)):
        print(
            f"  mixture {name:11s} MSE={mse(q, ys):.4f} "
            f"var_ratio={variance(q) / variance(ys):.3f} "
            f"energy={energy_distance(q, ys):.5f} "
            f"condE={conditional_energy(q, samples):.5f}"
        )


def section6_conditioning():
    print("\n== 6. Độ mịn điều kiện: bin của h ==")
    samples = generate(4000, MIX, seed=1000)
    preds = {}
    for mode in ("reuse", "no_draw", "draft"):
        coeffs = fit_ridge(generate(4000, MIX, seed=0), mode)
        preds[mode] = predict(samples, mode, coeffs)
    for bins in (2, 4, 8, 16):
        vals = {
            mode: conditional_energy(preds[mode], samples, bins=bins)
            for mode in preds
        }
        print(
            f"  bins={bins:2d} " + " ".join(f"{k}={v:.4f}" for k, v in vals.items())
        )


def section7_training_cost():
    print("\n== 7. Chi phí huấn luyện và khấu hao ==")
    for n in (20, 50, 200, 1000, 4000, 20000):
        d = evaluate(MIX, "draft", n_train=n)
        print(f"  n_train={n:6d} draft MSE={d.mse:.5f}")
    for gaps in (1, 4, 10):
        print(
            f"  huấn luyện 4000 lần gọi, {gaps} gap/quỹ đạo -> "
            f"hòa vốn sau {break_even_trajectories(4000, gaps):.0f} quỹ đạo"
        )


if __name__ == "__main__":
    section1_gaussian_oracle()
    section2_mixture_modes()
    section3_gap_size()
    section4_separation()
    section5_distribution_fixes()
    section6_conditioning()
    section7_training_cost()
