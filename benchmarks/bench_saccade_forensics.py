"""Benchmark micro-saccadic forensics (arXiv:2612.26024): probing vs tĩnh.

Chạy: python benchmarks/bench_saccade_forensics.py
"""

import math
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from algo_playground.saccade_forensics import (  # noqa: E402
    BOX_KERNEL,
    DEFAULT_TEX,
    GAUSS_KERNEL,
    IDENTITY_KERNEL,
    SOBEL_X_KERNEL,
    apply_edit,
    auc,
    best_f1,
    collect_scores,
    disagreement_from_field,
    f1_at,
    feature_field,
    make_texture,
    natural_reference,
    second_difference,
    sinusoid,
    window_stats,
)

KINDS = ("blur", "noise", "resample", "pixelate", "blocky", "quantize")


def collect_all(ref, kinds=KINDS, nimg=16, **kw):
    return {k: collect_scores(k, ref, nimg=nimg, patch=32, margin=7, **kw)
            for k in kinds}


def part1_identity() -> None:
    print("== 1. Đẳng thức: đáp ứng căn chỉnh = -(1/2) hiệu bậc hai ==")
    img = make_texture(seed=1)
    g = feature_field(img)
    _, Ds = disagreement_from_field(g)
    err = max(abs(Ds[d][y][x] - second_difference(g, [(0, 1), (1, 0)][d])[y][x])
              for d in range(2) for y in range(32) for x in range(32))
    print(f"  sai số đẳng thức tối đa: {err:.2e}")
    for shift in range(5):
        _, D = disagreement_from_field(g, shift=shift)
        print(f"  shift={shift} stride=2: max|D| = "
              f"{max(abs(v) for row in D[0] for v in row):.4f}")
    _, D = disagreement_from_field(g, stride=1)
    print(f"  shift=1 stride=1: max|D| = "
          f"{max(abs(v) for row in D[0] for v in row):.2e} (căn chỉnh nguyên ô)")
    # sinusoid: hệ số 1-cos k; checkerboard Nyquist
    for k in (0.2, 0.5, 1.0, 2.0, math.pi):
        print(f"  sóng k={k:.2f}: hệ số đáp ứng 1-cos k = {1 - math.cos(k):.4f}")
    img = [[math.cos(math.pi * x) for x in range(64)] for _ in range(64)]
    f0, Ds = disagreement_from_field(feature_field(img))
    print(f"  checkerboard cos(pi x): khung tĩnh hằng số "
          f"(biên độ {max(f0[0]) - min(f0[0]):.1e}), max|D| = "
          f"{max(abs(v) for row in Ds[0] for v in row):.3f}")


def part2_edit_zoo(ref) -> dict:
    print("\n== 2. AUC theo loại chỉnh sửa (16 ảnh/loại, patch 32, xói biên) ==")
    data = collect_all(ref)
    print(f"  {'loại':<10} {'E':>6} {'R2':>6} {'STATIC':>7} {'R':>6} "
          f"{'AL':>6} {'Rg':>6} {'PROBE':>6} {'COMB':>6}  F1probe F1static")
    for kind, (S, lab) in data.items():
        a = {k: auc(S[k], lab) for k in
             ("E", "R2", "STATIC", "R", "AL", "Rg", "PROBE", "COMBINED")}
        print(f"  {kind:<10} {a['E']:6.3f} {a['R2']:6.3f} {a['STATIC']:7.3f} "
              f"{a['R']:6.3f} {a['AL']:6.3f} {a['Rg']:6.3f} {a['PROBE']:6.3f} "
              f"{a['COMBINED']:6.3f}  {best_f1(S['PROBE'], lab)[0]:.3f}   "
              f"{best_f1(S['STATIC'], lab)[0]:.3f}")
    return data


def part3_transfer(data) -> None:
    print("\n== 3. Chuyển giao ngưỡng: hiệu chuẩn một loại, kiểm loại chưa thấy ==")
    for name in ("STATIC", "PROBE", "COMBINED"):
        for calib in ("blur", "noise"):
            S, lab = data[calib]
            f_cal, thr = best_f1(S[name], lab)
            row = " ".join(f"{k}={f1_at(S2[name], lab2, thr):.3f}"
                           for k, (S2, lab2) in data.items())
            print(f"  {name:<8} calib {calib:<5} (F1 {f_cal:.3f}, thr {thr:.2f}): {row}")


def part4_wiring() -> None:
    print("\n== 4. Wiring encoder: kernel và kích hoạt (AUC PROBE, 12 ảnh) ==")
    rng = random.Random(7)
    rand_k = [[rng.gauss(0, 1) for _ in range(3)] for _ in range(3)]
    norm = math.sqrt(sum(v * v for r in rand_k for v in r))
    rand_k = [[v / norm for v in r] for r in rand_k]
    kernels = [("identity", IDENTITY_KERNEL), ("random", rand_k),
               ("box", BOX_KERNEL), ("gauss", GAUSS_KERNEL),
               ("sobel_x", SOBEL_X_KERNEL)]
    for name, kernel in kernels:
        ref = natural_reference(kernel=kernel)
        aucs = []
        for kind in ("blur", "noise", "quantize"):
            S, lab = collect_scores(kind, ref, nimg=12, patch=32, margin=7,
                                    kernel=kernel)
            aucs.append(auc(S["PROBE"], lab))
        print(f"  kernel {name:<9} blur/noise/quantize = "
              f"{aucs[0]:.3f}/{aucs[1]:.3f}/{aucs[2]:.3f}  "
              f"TB {sum(aucs) / 3:.3f}")
    acts = [("none", None), ("tanh0.5", lambda v: math.tanh(0.5 * v) / 0.5),
            ("tanh1", math.tanh), ("tanh2", lambda v: math.tanh(2 * v) / 2),
            ("relu", lambda v: max(v, 0.0))]
    for name, act in acts:
        ref = natural_reference(activation=act)
        aucs = []
        for kind in ("blur", "noise", "quantize"):
            S, lab = collect_scores(kind, ref, nimg=12, patch=32, margin=7,
                                    activation=act)
            aucs.append(auc(S["PROBE"], lab))
        print(f"  act {name:<9} blur/noise/quantize = "
              f"{aucs[0]:.3f}/{aucs[1]:.3f}/{aucs[2]:.3f}  "
              f"TB {sum(aucs) / 3:.3f}")


def part5_directions_stride() -> None:
    print("\n== 5. Hướng probing, stride, shift (AUC PROBE TB blur/noise/quantize) ==")

    def mean_auc(ref, **kw):
        vals = []
        for kind in ("blur", "noise", "quantize"):
            S, lab = collect_scores(kind, ref, nimg=12, patch=32, margin=7, **kw)
            vals.append(auc(S["PROBE"], lab))
        return vals

    for name, dirs in [("x", ((0, 1),)), ("y", ((1, 0),)),
                       ("xy", ((0, 1), (1, 0))),
                       ("xy+diag", ((0, 1), (1, 0), (1, 1), (1, -1)))]:
        ref = natural_reference(directions=dirs)
        v = mean_auc(ref, directions=dirs)
        print(f"  hướng {name:<8} đẳng hướng: {v[0]:.3f}/{v[1]:.3f}/{v[2]:.3f} "
              f"TB {sum(v) / 3:.3f}")
    tex = dict(DEFAULT_TEX, aniso_sd=0.15)
    for name, dirs in [("x", ((0, 1),)), ("y", ((1, 0),)),
                       ("xy", ((0, 1), (1, 0)))]:
        ref = natural_reference(tex_kw=tex, directions=dirs)
        vals = []
        for kind in ("blur", "noise", "quantize"):
            S, lab = collect_scores(kind, ref, nimg=12, patch=32, margin=7,
                                    tex_kw=tex, directions=dirs)
            vals.append(auc(S["PROBE"], lab))
        print(f"  hướng {name:<8} dị hướng (sọc dọc): {vals[0]:.3f}/"
              f"{vals[1]:.3f}/{vals[2]:.3f} TB {sum(vals) / 3:.3f}")
    for stride in (1, 2, 4):
        ref = natural_reference(stride=stride)
        v = mean_auc(ref, stride=stride)
        print(f"  stride={stride}: {v[0]:.3f}/{v[1]:.3f}/{v[2]:.3f} "
              f"TB {sum(v) / 3:.3f}")
    for shift in (1, 2, 3):
        ref = natural_reference(shift=shift)
        v = mean_auc(ref, shift=shift)
        print(f"  shift={shift} stride=2: {v[0]:.3f}/{v[1]:.3f}/{v[2]:.3f} "
              f"TB {sum(v) / 3:.3f}")


def part6_blind_spots(ref) -> None:
    print("\n== 6. Điểm mù: sửa giữ nguyên độ cong và cường độ yếu ==")
    for kind in ("contrast", "phase", "swap"):
        S, lab = collect_scores(kind, ref, nimg=12, patch=32, margin=7)
        print(f"  {kind:<9} AUC PROBE {auc(S['PROBE'], lab):.3f}  "
              f"STATIC {auc(S['STATIC'], lab):.3f}  "
              f"COMBINED {auc(S['COMBINED'], lab):.3f}")
    for sigma in (0.5, 1.0, 1.5, 2.5):
        S, lab = collect_scores("blur", ref, nimg=12, patch=32, margin=7,
                                edit_kw={"sigma": sigma})
        print(f"  blur sigma={sigma}: PROBE {auc(S['PROBE'], lab):.3f}  "
              f"STATIC {auc(S['STATIC'], lab):.3f}")
    for sigma in (0.1, 0.2, 0.35, 0.6):
        S, lab = collect_scores("noise", ref, nimg=12, patch=32, margin=7,
                                edit_kw={"sigma": sigma})
        print(f"  noise sigma={sigma}: PROBE {auc(S['PROBE'], lab):.3f}  "
              f"STATIC {auc(S['STATIC'], lab):.3f}")
    # vì sao AUC < 0,5 ở cường độ yếu: sửa nhẹ làm thống kê đều hơn tự nhiên
    img = make_texture(seed=100)
    rect = (16, 16, 48, 48)
    for kind, kw in (("noise", {"sigma": 0.1}), ("blur", {"sigma": 0.5})):
        st = window_stats(apply_edit(img, kind, rect, seed=100, **kw))
        inside = [math.log(st["R"][y][x]) for y in range(12, 21)
                  for x in range(12, 21)]
        outside = [math.log(st["R"][y][x]) for y in range(0, 6)
                   for x in range(0, 32)]
        def sd(v):
            m = sum(v) / len(v)
            return math.sqrt(sum((t - m) ** 2 for t in v) / len(v))
        print(f"  {kind} yếu: sd(log R) trong {sd(inside):.3f} vs ngoài "
              f"{sd(outside):.3f} (một ảnh mẫu)")


def part7_hifreq() -> None:
    print("\n== 7. Phổ cao k=1,6-2,8: độ cong tự nhiên đã giống nhiễu ==")
    tex = dict(DEFAULT_TEX, kmin=1.6, kmax=2.8)
    ref = natural_reference(tex_kw=tex)
    print(f"  tâm log R tự nhiên: phổ thường "
          f"{natural_reference()['R'][0]:.3f} vs phổ cao {ref['R'][0]:.3f} "
          f"(nhiễu trắng {0.5 * math.log(3):.3f})")
    for kind in ("blur", "noise", "quantize", "resample"):
        S, lab = collect_scores(kind, ref, nimg=12, patch=32, margin=7,
                                tex_kw=tex)
        print(f"  {kind:<9} STATIC {auc(S['STATIC'], lab):.3f}  "
              f"PROBE {auc(S['PROBE'], lab):.3f}  "
              f"COMBINED {auc(S['COMBINED'], lab):.3f}")


def main() -> None:
    part1_identity()
    ref = natural_reference()
    data = part2_edit_zoo(ref)
    part3_transfer(data)
    part4_wiring()
    part5_directions_stride()
    part6_blind_spots(ref)
    part7_hifreq()


if __name__ == "__main__":
    main()
