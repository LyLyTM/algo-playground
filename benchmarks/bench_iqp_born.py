"""Benchmark IQP Born sampler cổ điển (mô phỏng arXiv:2612.25784).

Chạy: python benchmarks/bench_iqp_born.py
"""

import itertools
import math
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from algo_playground.iqp_born import (
    IQPModel,
    classical_distribution,
    coupling_rms,
    independent_distribution,
    make_model,
    make_sparse_model,
    marginal_tv,
    moment_bound,
    pair_gap_closed,
    pair_mmd2,
    parity_moment_classical,
    parity_moment_quantum,
    parity_moments,
    quantum_distribution,
    sample_classical,
    scaled_coupling_model,
    triple_mmd2,
    tv_distance,
)


def section(title):
    print(f"\n=== {title} ===")


def main():
    t0 = time.time()

    section("1. Đẳng thức 1-bit/cặp và cận moment mọi tập S")
    for n, c in [(10, 0.3), (10, 0.5), (10, 0.8), (10, 1.5), (12, 0.5)]:
        m = make_model(n, c, seed=1)
        mq = parity_moments(quantum_distribution(m))
        mc = parity_moments(classical_distribution(m))
        sing = max(abs(mq[1 << i] - mc[1 << i]) for i in range(n))
        pair_id = max(
            abs((mq[(1 << i) | (1 << j)] - mc[(1 << i) | (1 << j)])
                - pair_gap_closed(m, i, j))
            for i, j in itertools.combinations(range(n), 2))
        worst, worst_s = 0.0, None
        for mask in range(1 << n):
            subset = [i for i in range(n) if mask >> i & 1]
            if len(subset) < 2:
                continue
            b = moment_bound(m, subset)
            if b > 0 and abs(mq[mask] - mc[mask]) / b > worst:
                worst = abs(mq[mask] - mc[mask]) / b
                worst_s = subset
        print(f"n={n} c={c}: lệch 1-bit {sing:.1e}, lỗi đẳng thức cặp "
              f"{pair_id:.1e}, tỉ lệ |gap|/cận lớn nhất {worst:.3f} tại S={worst_s}")

    section("2. TV marginal theo cỡ tập vs TV toàn cục (n=10)")
    for c in (0.3, 0.5, 0.8, 1.5):
        m = make_model(10, c, seed=1)
        pq, pc = quantum_distribution(m), classical_distribution(m)
        marg = [max(marginal_tv(pq, pc, s)
                    for s in itertools.combinations(range(10), k))
                for k in (1, 2, 3, 4)]
        print(f"c={c}: TV toàn cục {tv_distance(pq, pc):.4f}, "
              f"TV độc lập {tv_distance(pq, independent_distribution(m)):.4f}, "
              f"marginal TV max k=1..4: "
              + " ".join(f"{v:.4f}" for v in marg))

    section("3. Pair/triple MMD^2 theo n (coupling c/sqrt(n), trung bình seed)")
    for c in (0.3, 0.5, 0.8):
        pts = []
        for n in (16, 32, 64, 128):
            vals = [pair_mmd2(make_model(n, c, seed=s)) for s in range(3)]
            pts.append((n, sum(vals) / len(vals)))
        slope = ((math.log(pts[-1][1]) - math.log(pts[0][1]))
                 / (math.log(pts[-1][0]) - math.log(pts[0][0])))
        print(f"c={c}: " + " ".join(f"n={n}:{v:.3e}" for n, v in pts)
              + f"  dốc log-log {slope:.2f}")
    for n in (8, 12, 16, 24):
        m = make_model(n, 0.5, seed=2)
        print(f"n={n}: pair MMD^2 {pair_mmd2(m):.3e}, "
              f"triple MMD^2 {triple_mmd2(m):.3e}")

    section("4. Parity toàn cục: phía cổ điển bị giết, phía lượng tử còn")
    for ts in (0.0, 0.1, 0.3, 0.6, 1.0):
        m = make_model(10, 0.5, seed=1, theta_sd=ts)
        pq, pc = quantum_distribution(m), classical_distribution(m)
        mq, mc = parity_moments(pq), parity_moments(pc)
        print(f"theta_sd={ts}: TV {tv_distance(pq, pc):.4f}, "
              f"mu_Q(toàn cục) {mq[-1]:.4f}, mu_C {mc[-1]:.4f}, "
              f"pair MMD^2 {pair_mmd2(m):.3e}")
    for n in (8, 12, 16, 20):
        m = make_model(n, 0.5, seed=3)
        gq = parity_moment_quantum(m, range(n))
        gc = parity_moment_classical(m, range(n))
        print(f"n={n}: mu_Q(toàn cục) {gq:.5f}, mu_C {gc:.5f}, "
              f"mẫu cần để phân biệt ~{1.0 / max(abs(gq - gc), 1e-9) ** 2:.0f}")

    section("5. Co coupling alpha trong sampler: đổi chính xác 1-bit lấy TV")
    m = make_model(10, 0.5, seed=1)
    pq = quantum_distribution(m)
    mq = parity_moments(pq)
    for alpha in (0.0, 0.5, 0.8, 0.9, 1.0, 1.1, 1.25):
        ms = scaled_coupling_model(m, alpha)
        pc = classical_distribution(ms)
        mc = parity_moments(pc)
        sing = max(abs(mq[1 << i] - mc[1 << i]) for i in range(10))
        pair_gap = max(abs(mq[(1 << i) | (1 << j)] - mc[(1 << i) | (1 << j)])
                       for i, j in itertools.combinations(range(10), 2))
        print(f"alpha={alpha}: TV {tv_distance(pq, pc):.4f}, "
              f"lệch 1-bit max {sing:.4f}, lệch cặp max {pair_gap:.4f}")

    section("6. Ngoài chế độ paper: coupling thưa mạnh / có cấu trúc cùng RMS")
    for strength in (0.3, 0.7, 1.2):
        m = make_sparse_model(10, 3, strength, seed=1)
        pq, pc = quantum_distribution(m), classical_distribution(m)
        pair_tv = max(marginal_tv(pq, pc, s)
                      for s in itertools.combinations(range(10), 2))
        print(f"thưa strength={strength}: TV {tv_distance(pq, pc):.4f}, "
              f"pair TV max {pair_tv:.4f}, cận toàn cục "
              f"{moment_bound(m, range(10)):.1f} (vô nghĩa khi >2)")
    n = 12
    rng = random.Random(5)
    theta = [rng.gauss(0, 0.3) for _ in range(n)]
    u = [rng.choice([-1, 1]) for _ in range(n)]
    for kind in ("ferro", "rank1", "random"):
        coupling = [[0.0] * n for _ in range(n)]
        for i in range(n):
            for j in range(i + 1, n):
                if kind == "ferro":
                    v = 0.5 / math.sqrt(n)
                elif kind == "rank1":
                    v = 0.5 * u[i] * u[j] / math.sqrt(n)
                else:
                    v = rng.gauss(0, 0.5 / math.sqrt(n))
                coupling[i][j] = coupling[j][i] = v
        m = IQPModel(list(theta), coupling)
        pq, pc = quantum_distribution(m), classical_distribution(m)
        mq, mc = parity_moments(pq), parity_moments(pc)
        print(f"{kind} (RMS {coupling_rms(m):.4f}): TV {tv_distance(pq, pc):.4f}, "
              f"pair MMD^2 {pair_mmd2(m):.3e}, mu_Q(toàn cục) {mq[-1]:.4f}, "
              f"mu_C {mc[-1]:.4f}")

    section("7. Chi phí phát hiện + kiểm chứng Monte Carlo sampler")
    for n in (16, 32, 64, 128):
        m = make_model(n, 0.5, seed=2)
        gaps = [abs(pair_gap_closed(m, i, j))
                for i, j in itertools.combinations(range(n), 2)]
        print(f"n={n}: lệch cặp max {max(gaps):.4f} "
              f"(mẫu ~{1.0 / max(gaps) ** 2:.0f}), "
              f"trung bình {sum(gaps) / len(gaps):.4f}")
    m = make_model(10, 0.5, seed=1)
    pc = classical_distribution(m)
    rng = random.Random(7)
    trials = 40000
    parity = 0
    bit0 = 0
    for _ in range(trials):
        x = sample_classical(m, rng)
        parity += 1 if sum(x) % 2 == 0 else -1
        bit0 += x[0]
    p_bit0 = sum(p for x, p in enumerate(pc) if x & 1)
    print(f"MC {trials} mẫu: parity {parity / trials:.4f} "
          f"(chính xác {parity_moments(pc)[-1]:.4f}), "
          f"P(x0=1) {bit0 / trials:.4f} (chính xác {p_bit0:.4f})")

    print(f"\nTổng thời gian: {time.time() - t0:.1f} giây")


if __name__ == "__main__":
    main()
