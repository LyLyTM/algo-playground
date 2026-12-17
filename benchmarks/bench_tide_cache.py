"""Benchmark TideCache (arXiv:2612.26137): stale vs rephase vs refresh.

Chạy: python benchmarks/bench_tide_cache.py
"""

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from algo_playground.tide_cache import (
    Edit, Scene, apply_edit, make_insert, phase_error_sq,
    repeated_rephase_error, rope_thetas,
)


def avg(vals):
    return sum(vals) / len(vals)


def main():
    print("== 1. Không trôi nội dung (gamma=0): rephase chính xác, stale sai ==")
    sc = Scene(gamma=0.0)
    for m in (1, 2, 3, 4, 6, 7, 12):
        e = make_insert(sc, 32, m)
        st, rp = apply_edit(sc, e, "stale"), apply_edit(sc, e, "rephase")
        print(f"  chèn m={m:2d}: stale out={st['out_rms']:.4f} key={st['key_rms']:.4f}"
              f" | rephase out={rp['out_rms']:.1e}"
              f" | FLOPs rẻ hơn full {rp['full_flops'] / rp['flops']:.1f}x")

    print("== 2. Aliasing cặp tần số cao nhất (theta=1): lỗi pha ~2|sin(m/2)| ==")
    th = rope_thetas(32)
    print("  m:    " + " ".join(f"{m:5d}" for m in range(1, 14)))
    print("  |sin|:" + " ".join(f"{abs(math.sin(m / 2)):5.3f}" for m in range(1, 14)))
    k = [1.0, 0.0] + [0.0] * 30
    print("  lỗi cặp j=0 đỉnh tại m=3, hõm tại m=6 (gần 2*pi):",
          round(math.sqrt(phase_error_sq(k, 3, th)), 3),
          round(math.sqrt(phase_error_sq(k, 6, th)), 3))

    print("== 3. Có trôi nội dung (gamma=0.5, R=4): sàn lỗi của rephase ==")
    sc = Scene(gamma=0.5)
    for m in (1, 4, 12):
        e = make_insert(sc, 32, m)
        st, rp = apply_edit(sc, e, "stale"), apply_edit(sc, e, "rephase")
        print(f"  chèn m={m:2d}: stale out={st['out_rms']:.4f}"
              f" | rephase out={rp['out_rms']:.4f}"
              f" key={rp['key_rms']:.4f} val={rp['val_rms']:.4f}")
    d = apply_edit(sc, Edit(32, -4), "rephase")
    print(f"  xóa 4 token: rephase out={d['out_rms']:.4f}")
    for g in (0.25, 0.5, 1.0, 2.0):
        s2 = Scene(gamma=g)
        print(f"  gamma={g}: sàn rephase out="
              f"{apply_edit(s2, make_insert(s2, 32, 4), 'rephase')['out_rms']:.4f}")

    print("== 4. Refresh chọn lọc: xếp theo trôi / gần điểm sửa / ngẫu nhiên ==")
    for mode in ("drift", "near", "random"):
        row = []
        for f in (0.05, 0.10, 0.15, 0.20):
            vals = [apply_edit(sc, make_insert(sc, p, 4, seed=10 + s),
                               "rephase", refresh_frac=f, refresh_mode=mode,
                               seed=s)["out_rms"]
                    for p in (8, 24, 32, 40, 56) for s in range(3)]
            row.append(f"f={f:.2f}:{avg(vals):.5f}")
        print(f"  {mode:7s} " + "  ".join(row))
    r = apply_edit(sc, make_insert(sc, 32, 4), "rephase", refresh_frac=0.15)
    print(f"  refresh 15% theo trôi: out={r['out_rms']:.1e},"
          f" FLOPs rẻ hơn full {r['full_flops'] / r['flops']:.2f}x")

    print("== 5. Vị trí sửa và bán kính ngữ cảnh ==")
    for p in (0, 16, 32, 48, 64):
        e = make_insert(sc, p, 4)
        print(f"  sửa tại p={p:2d}: stale out={apply_edit(sc, e, 'stale')['out_rms']:.4f}"
              f" rephase out={apply_edit(sc, e, 'rephase')['out_rms']:.4f}")
    for radius in (1, 4, 16, 64):
        s2 = Scene(gamma=0.5, radius=radius)
        e = make_insert(s2, 32, 4)
        print(f"  R={radius:2d}: rephase out={apply_edit(s2, e, 'rephase')['out_rms']:.4f}"
              f" +refresh25% drift="
              f"{apply_edit(s2, e, 'rephase', refresh_frac=0.25)['out_rms']:.4f}")

    print("== 6. Rephase lặp lại trên cache lượng tử hóa ==")
    for steps in (1, 10, 50, 200):
        req = repeated_rephase_error(steps=steps, quantize_bits=8, requantize=True)
        mas = repeated_rephase_error(steps=steps, quantize_bits=8, requantize=False)
        print(f"  {steps:3d} lần: ghi lại bản lượng tử lỗi={req:.4f}"
              f" | giữ master float lỗi={mas:.4f}")
    print(f"  float thuần 200 lần: {repeated_rephase_error(steps=200):.1e}")

    print("== 7. Ước lượng độ dịch sai và base RoPE ==")
    s0 = Scene(gamma=0.0)
    e1 = make_insert(s0, 32, 1)
    for dh in (0, 1, 2, -1):
        print(f"  delta thật=1, delta_hat={dh:+d}: key_rms="
              f"{apply_edit(s0, e1, 'rephase', delta_hat=dh)['key_rms']:.4f}")
    for base in (500, 10000, 500000):
        s2 = Scene(gamma=0.0, base=base)
        print(f"  base={base}: stale key_rms (m=4)="
              f"{apply_edit(s2, make_insert(s2, 32, 4), 'stale')['key_rms']:.4f}")


if __name__ == "__main__":
    main()
