"""Benchmark lượng tử hóa ngân sách digit CSD (arXiv:2612.20748 thu nhỏ).

Ma trận trọng số tổng hợp 128x128: Gaussian + 1% outlier x6 (giống
phân phối trọng số LLM có outlier). Quét lambda, đối đầu int8/int4/
ternary/power-of-two, và biến thể biết độ nhạy cột (đường chéo Hessian
giả lập: độ nhạy log-normal trải ~100x giữa các cột).
"""

import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from algo_playground.csd_quant import (  # noqa: E402
    metrics,
    quantize_digit_budget,
    quantize_power_of_two,
    quantize_ternary,
    quantize_uniform,
)


def make_weights(rows=128, cols=128, seed=42):
    rng = random.Random(seed)
    w = [[rng.gauss(0, 1) for _ in range(cols)] for _ in range(rows)]
    for _ in range(int(rows * cols * 0.01)):
        w[rng.randrange(rows)][rng.randrange(cols)] *= 6
    return w


def row(name, m):
    print(
        f"{name:<28} {m.rel_mse * 100:>9.3f}% {m.digits_per_weight:>8.3f} "
        f"{m.add_ops_per_weight:>8.3f} {m.zero_fraction * 100:>7.1f}%"
    )


def main():
    w = make_weights()
    rng = random.Random(1)
    sens = [10 ** rng.uniform(-1, 1) for _ in range(len(w[0]))]

    print("Ma trận 128x128 Gaussian + 1% outlier x6, scale đối xứng theo từng hàng")
    print(f"{'phương pháp':<28} {'relMSE':>10} {'digit/w':>8} {'add/w':>8} {'zero':>8}")
    row("int8 (round gần nhất)", metrics(w, quantize_uniform(w, 8)))
    row("int4", metrics(w, quantize_uniform(w, 4)))
    for lam in (0.05, 0.2, 0.5, 1.0, 2.0, 3.0, 5.0, 15.0):
        row(f"digit-budget lam={lam:g}", metrics(w, quantize_digit_budget(w, lam)))
    row("ternary {-1,0,1}", metrics(w, quantize_ternary(w)))
    row("power-of-two", metrics(w, quantize_power_of_two(w)))

    print()
    print("Có độ nhạy cột (log-normal 0,1x-10x): relMSE có trọng số độ nhạy")
    print(f"{'phương pháp':<28} {'relMSE_s':>10} {'digit/w':>8} {'add/w':>8} {'zero':>8}")
    row("int8", metrics(w, quantize_uniform(w, 8), sens))
    for lam in (0.02, 0.05, 0.1, 0.2, 0.5):
        plain = quantize_digit_budget(w, lam)
        aware = quantize_digit_budget(w, lam, col_sensitivity=sens)
        row(f"lam={lam:g} không biết sens", metrics(w, plain, sens))
        row(f"lam={lam:g} biết sens", metrics(w, aware, sens))


if __name__ == "__main__":
    main()
