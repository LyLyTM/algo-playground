"""Benchmark cập nhật residual trực giao (mô phỏng OLT, arXiv:2612.24410).

Chạy: python3 benchmarks/bench_orthogonal_loop.py
"""

import math
import random
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from algo_playground.orthogonal_loop import (
    MODES,
    novelty_task,
    norm,
    orthonormal_basis,
    quadratic_descent,
    random_block_loops,
    target_reaching,
)

mean = statistics.mean


def section_alignment():
    print("== 1. Góc delta-h: phần năng lượng giữ lại sin^2(theta), rescale phóng 1/sin(theta) ==")
    print(f"{'theta':>6} {'retained':>9} {'rescale x':>10}")
    for deg in (5, 10, 15, 30, 45, 60, 80, 90):
        theta = math.radians(deg)
        print(f"{deg:>5}° {math.sin(theta) ** 2:>9.3f} {1.0 / math.sin(theta):>10.2f}")


def section_novelty():
    print("\n== 2. Novelty: delta = v_k + beta*h_hat, đích tổng đều K=8 thành phần ==")
    print(f"{'beta':>5} " + " ".join(f"{m:>28}" for m in MODES))
    for beta in (0.0, 0.5, 1.0, 2.0, 4.0):
        cells = []
        for mode in MODES:
            r = novelty_task(components=8, beta=beta, mode=mode)
            cells.append(f"relerr={r['relative_error']:.3f} cos={r['cosine_to_target']:.3f}")
        print(f"{beta:>5} " + " ".join(f"{c:>28}" for c in cells))
    print("hệ số thành phần beta=1 (đích mọi hệ số = 1):")
    for mode in MODES:
        r = novelty_task(components=8, beta=1.0, mode=mode)
        print(f"  {mode:>22}: {[round(c, 2) for c in r['coefficients']]}")
    print("quét K, beta=1, lỗi tương đối:")
    for k in (2, 4, 8, 16, 32):
        row = {m: novelty_task(components=k, beta=1.0, mode=m)["relative_error"]
               for m in MODES}
        print(f"  K={k:>2}: " + "  ".join(f"{m}={v:.3f}" for m, v in row.items()))


def section_target():
    print("\n== 3. Target reaching delta=0,5*(t-h), 32 vòng: lỗi cuối (chuẩn cuối) ==")
    basis = orthonormal_basis(16, 2, seed=1)
    print(f"{'góc':>5} {'||t||/||h0||':>12} " + " ".join(f"{m:>24}" for m in MODES))
    for angle in (0, 10, 30, 60, 90):
        for ratio in (0.5, 1.0, 2.0):
            a = math.radians(angle)
            h0 = list(basis[0])
            target = [ratio * (math.cos(a) * basis[0][i]
                               + math.sin(a) * basis[1][i]) for i in range(16)]
            cells = []
            for mode in MODES:
                r = target_reaching(h0, target, alpha=0.5, mode=mode, steps=32)
                cells.append(f"{r['errors'][-1]:.3f} ({r['norms'][-1]:.2f})")
            print(f"{angle:>4}° {ratio:>12} " + " ".join(f"{c:>24}" for c in cells))


def section_random_block():
    print("\n== 4. Lớp ngẫu nhiên cố định delta=tanh(W LN(h)+b), d=64, TB 20 seed ==")
    for gain in (0.5, 1.0, 2.0):
        for loops in (4, 8, 16):
            print(f"gain={gain} loops={loops}:")
            for mode in MODES:
                trs = [random_block_loops(loops=loops, mode=mode, seed=s,
                                          gain=gain) for s in range(20)]
                print(f"  {mode:>22}: ||h||={mean([t.norms[-1] for t in trs]):7.2f} "
                      f"cos(delta,h)={mean([mean(t.cos_delta_h) for t in trs]):+.3f} "
                      f"retained={mean([mean(t.retained) for t in trs]):.3f} "
                      f"PR bước={mean([t.step_participation_ratio for t in trs]):.2f} "
                      f"cos bước kề={mean([mean(t.successive_step_cosines) for t in trs]):+.3f}")


def section_norm_growth():
    print("\n== 5. Luật tăng chuẩn theo số vòng (gain=1, TB 12 seed) + căn chỉnh tự tăng ==")
    print(f"{'loops':>6} " + " ".join(f"{m:>22}" for m in MODES))
    series = {m: [] for m in MODES}
    for loops in (1, 2, 4, 8, 16, 32, 64):
        cells = []
        for mode in MODES:
            n = mean([random_block_loops(loops=loops, mode=mode, seed=s).norms[-1]
                      for s in range(12)])
            series[mode].append((loops, n))
            cells.append(f"{n:.2f}")
        print(f"{loops:>6} " + " ".join(f"{c:>22}" for c in cells))
    for mode in MODES:
        pts = [(math.log(l), math.log(n)) for l, n in series[mode][2:]]
        mx, my = mean([p[0] for p in pts]), mean([p[1] for p in pts])
        slope = (sum((x - mx) * (y - my) for x, y in pts)
                 / sum((x - mx) ** 2 for x, _ in pts))
        print(f"  độ dốc log-log {mode:>22}: {slope:.3f} "
              f"(1 = tuyến tính, 0,5 = căn bậc hai)")
    for mode in ("standard", "orthogonal"):
        trs = [random_block_loops(loops=16, mode=mode, seed=s) for s in range(20)]
        idx = (0, 1, 3, 7, 15)
        print(f"  {mode}: cos(delta,h) vòng {[i + 1 for i in idx]} = "
              f"{[round(mean([t.cos_delta_h[i] for t in trs]), 3) for i in idx]}, "
              f"retained = {[round(mean([t.retained[i] for t in trs]), 3) for i in idx]}")


def section_quadratic():
    print("\n== 6. Gradient descent bậc hai, d=32, 200 bước: năng lượng cuối ==")
    d = 32
    rng = random.Random(3)
    target = [rng.gauss(0.0, 1.0) for _ in range(d)]
    print(f"||t|| = {norm(target):.2f}")
    for kappa in (1, 10, 100, 1000):
        eig = [kappa ** (i / (d - 1)) for i in range(d)]
        for label, eta in (("eta=1/kappa", 1.0 / kappa),
                           ("eta=2/(1+kappa)", 2.0 / (1.0 + kappa))):
            cells = []
            for mode in MODES:
                r = quadratic_descent(eig, [0.0] * d, target, eta=eta,
                                     mode=mode, steps=200)
                cells.append(f"{mode}={r['energies'][-1]:.3e}")
            print(f"kappa={kappa:>5} {label:>16}: " + "  ".join(cells))


if __name__ == "__main__":
    section_alignment()
    section_novelty()
    section_target()
    section_random_block()
    section_norm_growth()
    section_quadratic()
