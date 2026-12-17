"""Benchmark chứng nhận sparse attention bằng shadow key (mô phỏng Penumbra).

Chạy: python benchmarks/bench_penumbra.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from algo_playground.penumbra import (
    interval_stats,
    make_scene,
    quantize_keys,
    run_average,
    select_oracle,
    select_penumbra,
    select_shadow_topk,
    select_tile,
    shadow_intervals,
    storage_bits_per_key,
    true_scores,
)


def show(avg: dict, title: str) -> None:
    print(title)
    print(f"  {'method':12s} {'frac_exact':>10s} {'retained':>9s} "
          f"{'min_ret':>8s} {'out_err':>8s} {'cert':>5s}")
    for name, v in avg.items():
        print(f"  {name:12s} {v['frac_exact']:10.3f} {v['retained']:9.3f} "
              f"{v['min_retained']:8.3f} {v['output_error']:8.4f} "
              f"{v['certified_rate']:5.2f}")


def base_selectors(tau=0.90):
    return {
        "oracle": lambda s, q: select_oracle(s, q, tau),
        "penumbra2": lambda s, q: select_penumbra(s, q, 2, tau),
        "penumbra4": lambda s, q: select_penumbra(s, q, 4, tau),
        "penumbra8": lambda s, q: select_penumbra(s, q, 8, tau),
        "tile": lambda s, q: select_tile(s, q, tau),
        "shadow_topk": lambda s, q: select_shadow_topk(s, q, 4, tau),
    }


def main() -> None:
    print("== 1. tau=0,90, cụm ngữ nghĩa (512 key, dim 32, 16 query) ==")
    scene = make_scene(seed=1)
    show(run_average(scene, base_selectors()), "spread=0,35")
    st = interval_stats(scene, scene.queries[0], 4)
    print(f"  khoảng 4-bit: bề rộng TB {st['mean_width']:.3f}, "
          f"độ lỏng Cauchy-Schwarz trung vị {st['median_slack']:.1f}x, "
          f"chứa mọi điểm thật: {st['contains_all']}")
    print(f"  lưu trữ/key: {storage_bits_per_key(32, 4)} bit "
          f"(shadow gồm norm sai số + scale fp16)")

    print("\n== 2. Độ tản cụm: bound chunk sụp, shadow không ==")
    for spread in (0.15, 0.35, 0.7):
        sc = make_scene(spread=spread, seed=1)
        avg = run_average(sc, {
            "penumbra4": lambda s, q: select_penumbra(s, q, 4, 0.90),
            "tile": lambda s, q: select_tile(s, q, 0.90),
            "oracle": lambda s, q: select_oracle(s, q, 0.90),
        })
        print(f"  spread={spread:.2f} " + "  ".join(
            f"{k}={v['frac_exact']:.3f}" for k, v in avg.items()))

    print("\n== 3. Quét tau ==")
    for tau in (0.5, 0.9, 0.99, 0.999):
        avg = run_average(scene, {
            "oracle": lambda s, q, t=tau: select_oracle(s, q, t),
            "penumbra4": lambda s, q, t=tau: select_penumbra(s, q, 4, t),
            "tile": lambda s, q, t=tau: select_tile(s, q, t),
            "shadow_topk": lambda s, q, t=tau: select_shadow_topk(s, q, 4, t),
        })
        print(f"  tau={tau:<6} " + "  ".join(
            f"{k}={v['frac_exact']:.3f}" for k, v in avg.items())
            + f"  topk min_ret={avg['shadow_topk']['min_retained']:.3f}")

    print("\n== 4. Số bit shadow ==")
    for bits in (2, 3, 4, 6, 8):
        avg = run_average(scene, {
            "p": lambda s, q, b=bits: select_penumbra(s, q, b, 0.90)})
        st = interval_stats(scene, scene.queries[0], bits)
        print(f"  bits={bits} frac_exact={avg['p']['frac_exact']:.3f} "
              f"bề rộng khoảng={st['mean_width']:.3f} "
              f"lưu={storage_bits_per_key(32, bits)['shadow']} bit/key")

    print("\n== 5. Chiều dim: bound Cauchy-Schwarz lỏng theo sqrt(dim) ==")
    for dim in (8, 32, 128):
        sc = make_scene(dim=dim, seed=1)
        st = interval_stats(sc, sc.queries[0], 4)
        avg = run_average(sc, {
            "oracle": lambda s, q: select_oracle(s, q, 0.90),
            "penumbra4": lambda s, q: select_penumbra(s, q, 4, 0.90),
        })
        print(f"  dim={dim:<4} bề rộng={st['mean_width']:.3f} "
              f"lỏng trung vị={st['median_slack']:.1f}x "
              f"oracle={avg['oracle']['frac_exact']:.3f} "
              f"penumbra4={avg['penumbra4']['frac_exact']:.3f}")

    print("\n== 6. Bẫy: lưu norm sai số thiếu -> chứng nhận nói dối ==")
    shadow, errs = quantize_keys(scene.keys, 4)
    for ns in (1.0, 0.7, 0.4, 0.2, 0.0):
        viol = tot = 0
        for q in scene.queries:
            lo, hi = shadow_intervals(scene, q, shadow, errs, ns)
            for a, s, b in zip(lo, true_scores(scene, q), hi):
                viol += 0 if a - 1e-9 <= s <= b + 1e-9 else 1
                tot += 1
        avg = run_average(scene, {
            "p": lambda s, q, n=ns: select_penumbra(s, q, 4, 0.90,
                                                     norm_scale=n)})
        print(f"  norm_scale={ns:.1f} khoảng vi phạm={viol / tot:.3f} "
              f"frac_exact={avg['p']['frac_exact']:.3f} "
              f"min_retained={avg['p']['min_retained']:.3f} "
              f"certified={avg['p']['certified_rate']:.2f}")

    print("\n== 7. Outlier phá scale chung toàn tensor ==")
    sco = make_scene(seed=1)
    sco.keys[0][0] *= 30
    avg = run_average(sco, {
        "per_key": lambda s, q: select_penumbra(s, q, 4, 0.90, True),
        "per_tensor": lambda s, q: select_penumbra(s, q, 4, 0.90, False),
    })
    show(avg, "một kênh key x30")
    print(f"  bề rộng khoảng per-key="
          f"{interval_stats(sco, sco.queries[0], 4, True)['mean_width']:.3f} "
          f"per-tensor="
          f"{interval_stats(sco, sco.queries[0], 4, False)['mean_width']:.3f}")


if __name__ == "__main__":
    main()
