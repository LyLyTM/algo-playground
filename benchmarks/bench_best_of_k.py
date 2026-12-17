"""Benchmark Best-of-k một bit (mô phỏng arXiv:2612.26595).

Chạy: python benchmarks/bench_best_of_k.py
"""
import math
import random
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from algo_playground.best_of_k import (
    METHODS,
    deploy_quality,
    dot,
    evaluate,
    expected_max_normal,
    make_scene,
    norm,
    tie_probability,
)


def hack_dir(scene):
    rng = random.Random(5)
    u = [rng.gauss(0, 1) for _ in range(scene.d)]
    c = dot(u, scene.w)
    u = [a - c * b for a, b in zip(u, scene.w)]
    n = norm(u)
    return [a / n for a in u]


def main():
    print("== 1. Trần Best-of-k dạng đóng E[max k N(0,1)] và tỉ lệ hòa ==")
    for k in (1, 2, 4, 16, 64, 256):
        print(f"  k={k:4d}  E[max]={expected_max_normal(k):.4f}")
    for sc in (0.0, 1.0, 3.0, 10.0):
        print(f"  sigma_c={sc:5.1f}  P(hòa hai bit)={tie_probability(sc):.4f}")

    print("\n== 2. Offset prompt quét (n=2000 prompt, shortfall BoK k=16) ==")
    print("  sigma_c | " + " | ".join(f"{m:>9s}" for m in METHODS))
    for sc in (0.0, 1.0, 3.0, 10.0):
        scene = make_scene(sigma_c=sc)
        row = [evaluate(scene, 2000, m, seeds=range(3))["shortfall"] for m in METHODS]
        print(f"  {sc:7.1f} | " + " | ".join(f"{v:9.4f}" for v in row))

    print("\n== 3. Độ phức tạp mẫu (sigma_c=3, shortfall theo n prompt) ==")
    scene = make_scene(sigma_c=3.0)
    print("  n     | " + " | ".join(f"{m:>9s}" for m in METHODS))
    for n in (100, 400, 1600, 6400):
        row = [evaluate(scene, n, m, seeds=range(3))["shortfall"] for m in METHODS]
        print(f"  {n:5d} | " + " | ".join(f"{v:9.4f}" for v in row))

    print("\n== 4. Số chiều d (n=1600, sigma_c=3) ==")
    for d in (2, 8, 32):
        s2 = make_scene(d=d, sigma_c=3.0)
        row = {m: evaluate(s2, 1600, m, seeds=range(3))["shortfall"]
               for m in METHODS[1:]}
        print(f"  d={d:3d} " + " ".join(f"{m}={v:.4f}" for m, v in row.items()))

    print("\n== 5. Nhiễu nhãn lật bit (n=1600, sigma_c=3) ==")
    for flip in (0.0, 0.1, 0.3):
        row = {m: evaluate(scene, 1600, m, seeds=range(3), flip=flip)["shortfall"]
               for m in METHODS[1:]}
        print(f"  flip={flip:.1f} " + " ".join(f"{m}={v:.4f}" for m, v in row.items()))

    print("\n== 6. Overoptimization: selector thừa cân đặc trưng hack ==")
    u = hack_dir(scene)
    for beta in (0.0, 0.5, 1.0, 2.0):
        theta = [a + beta * b for a, b in zip(scene.w, u)]
        row = {k: deploy_quality(theta, scene, u, k, trials=800)
               for k in (4, 16, 64, 256)}
        print(f"  beta={beta:.1f} " + " ".join(f"k{k}={v:.3f}" for k, v in row.items()))

    print("\n== 7. Copeland / slate chống overoptimization (beta=2) ==")
    theta = [a + 2.0 * b for a, b in zip(scene.w, u)]
    for picker, slate in (("argmax", None), ("copeland", None),
                          ("copeland", 8), ("copeland", 4)):
        row = {k: deploy_quality(theta, scene, u, k, picker=picker,
                                 slate=slate, trials=300)
               for k in (16, 64, 256)}
        label = picker + (f" slate={slate}" if slate else "")
        print(f"  {label:18s} " + " ".join(f"k{k}={v:.3f}" for k, v in row.items()))


if __name__ == "__main__":
    main()
