"""Benchmark batch greedy weakly modular (mô phỏng arXiv:2612.22912).

Chạy: python benchmarks/bench_weakly_modular.py
"""

import itertools
import random
import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from algo_playground.weakly_modular import (  # noqa: E402
    SetFunction,
    batch_greedy,
    coverage,
    guarantee,
    guarantee_no_curvature,
    local_swap,
    modular,
    pairwise,
    random_coverage,
    random_pairwise,
    random_set_value,
    sampled_ratios,
)


def clones_instance():
    sets = [{0, 10 + i} for i in range(5)] + [{i} for i in range(1, 8)]
    ew = [10] + [9] * 7 + [0] * 3 + [0.01] * 5
    return SetFunction(coverage(sets, ew), 12)


def synergy_trap(n_decoy=4):
    n = n_decoy + 4
    a = [3.0] * n_decoy + [2.9] * 4
    pair = [[0.0] * n for _ in range(n)]
    for i in range(n_decoy, n):
        for j in range(n_decoy, n):
            if i != j:
                pair[i][j] = 2.0
    return SetFunction(pairwise(a, pair), n)


def exact_random_ratio(sf, k):
    opt, _ = sf.opt(k)
    combos = list(itertools.combinations(range(sf.n), k))
    mean = sum(sf.value(sum(1 << i for i in c)) for c in combos) / len(combos)
    return mean / opt


def main():
    print("== 1. Bảo đảm theo alpha (gamma=eta=1): cũ kẹt 1-1/e, mới -> 1 ==")
    for alpha in (0.0, 0.1, 0.25, 0.5, 0.75, 1.0):
        print(f"  alpha={alpha:<5} bound={guarantee(alpha, 1, 1):.4f} "
              f"old={guarantee_no_curvature(1, 1):.4f}")
    rng = random.Random(7)
    sf = SetFunction(modular([rng.uniform(0.2, 2) for _ in range(12)]), 12)
    opt, _ = sf.opt(5)
    mask, rounds, evals = batch_greedy(sf, 5, 5)
    print(f"  modular thật: batch=5 một vòng đạt {sf.value(mask)/opt:.4f} OPT "
          f"({rounds} vòng, {evals} eval) — bảo đảm cũ chỉ hứa 0,6321")

    print("\n== 2. Bốn họ ngẫu nhiên n=12 k=5 (6 seed/họ): bound vs thật ==")
    fams = {
        "coverage": lambda r: random_coverage(12, 30, 0.18, r),
        "redundancy": lambda r: random_pairwise(12, r, -0.25, 0.0),
        "synergy": lambda r: random_pairwise(12, r, 0.0, 0.35),
        "mixed": lambda r: random_pairwise(12, r, -0.2, 0.25),
    }
    for name, gen in fams.items():
        rows = []
        for seed in range(6):
            sf = SetFunction(gen(random.Random(100 + seed)), 12)
            gamma, eta = sf.ratios(max_batch=5)
            alpha, inverse = sf.curvature()
            opt, _ = sf.opt(5)
            ratios = {b: sf.value(batch_greedy(sf, 5, b)[0]) / opt
                      for b in (1, 2, 5)}
            rows.append((gamma, eta, alpha, inverse,
                         guarantee(alpha, gamma, eta),
                         guarantee_no_curvature(gamma, eta), ratios,
                         random_set_value(sf, 5, random.Random(seed), 800) / opt))
        print(f"  {name:<11} gamma={st.mean(r[0] for r in rows):.3f} "
              f"eta={st.mean(r[1] for r in rows):.3f} "
              f"alpha={st.mean(r[2] for r in rows):.3f} "
              f"inv={st.mean(r[3] for r in rows):.3f} "
              f"bound={st.mean(r[4] for r in rows):.3f} "
              f"(cũ {st.mean(r[5] for r in rows):.3f}) "
              f"ngẫu nhiên={st.mean(r[7] for r in rows):.3f}")
        for b in (1, 2, 5):
            vals = [r[6][b] for r in rows]
            viol = sum(v < r[4] - 1e-9 for v, r in zip(vals, rows))
            print(f"    batch={b}: tỉ lệ TB {st.mean(vals):.4f} "
                  f"min {min(vals):.4f} vi phạm bound {viol}/6")

    print("\n== 3. Clone redundancy: batch một phát sụp, tuần tự tối ưu ==")
    sf = clones_instance()
    opt, _ = sf.opt(5)
    gamma, eta = sf.ratios(max_batch=5)
    alpha, _ = sf.curvature()
    for b in (1, 2, 5):
        mask, rounds, evals = batch_greedy(sf, 5, b)
        print(f"  batch={b}: {sf.value(mask)/opt:.4f} OPT "
              f"({rounds} vòng, {evals} eval)")
    print(f"  gamma={gamma:.3f} eta={eta:.3f} alpha={alpha:.3f} "
          f"bound={guarantee(alpha, gamma, eta):.4f} "
          f"ngẫu nhiên chính xác={exact_random_ratio(sf, 5):.4f}")

    print("\n== 4. Bẫy synergy: alpha=0 mù, bound gần chặt, mọi batch thua ==")
    for n_decoy in (4, 8):
        sf = synergy_trap(n_decoy)
        opt, _ = sf.opt(4)
        gamma, eta = sf.ratios(max_batch=4)
        alpha, inverse = sf.curvature()
        mask, _, _ = batch_greedy(sf, 4, 4)
        print(f"  decoy={n_decoy}: batch {sf.value(mask)/opt:.4f} "
              f"ngẫu nhiên {exact_random_ratio(sf, 4):.4f} "
              f"gamma={gamma:.4f} eta={eta:.3f} alpha={alpha:.3f} "
              f"inv={inverse:.3f} bound={guarantee(alpha, gamma, eta):.4f}")
    sf = synergy_trap()
    g2, e2 = sf.ratios(max_batch=2)
    print(f"  giới hạn |S|<=cỡ lô (2) cho bound giả "
          f"{guarantee(0.0, g2, e2):.4f} > tỉ lệ thật 0,5085: "
          f"gamma phải xét |S| tới k")

    print("\n== 5. Sàn modular hạ alpha: bound leo, hành vi gần như không đổi ==")
    base = random_coverage(12, 30, 0.25, random.Random(3))
    for c in (0.0, 0.1, 0.3, 1.0, 3.0, 10.0):
        sf = SetFunction(lambda S, c=c: c * len(S) + base(S), 12)
        gamma, eta = sf.ratios(max_batch=5)
        alpha, _ = sf.curvature()
        opt, _ = sf.opt(5)
        mask, _, _ = batch_greedy(sf, 5, 5)
        print(f"  c={c:<5} alpha={alpha:.4f} eta={eta:.4f} "
              f"bound={guarantee(alpha, gamma, eta):.4f} "
              f"(cũ {guarantee_no_curvature(gamma, eta):.4f}) "
              f"batch5 thật={sf.value(mask)/opt:.4f}")

    print("\n== 6. Ước lượng gamma/eta/alpha từ mẫu: lạc quan, bound cắm vào sai ==")
    for name, sf, k in (("clones", clones_instance(), 5),
                        ("synergy", synergy_trap(), 4)):
        gamma, eta = sf.ratios(max_batch=k)
        alpha, _ = sf.curvature()
        opt, _ = sf.opt(k)
        mask, _, _ = batch_greedy(sf, k, k)
        ratio = sf.value(mask) / opt
        for samples in (200, 2000, 20000):
            gh, eh, ah = sampled_ratios(sf, random.Random(5), samples)
            print(f"  {name} mẫu={samples:<6} gamma_hat={gh:.3f} "
                  f"eta_hat={eh:.3f} alpha_hat={ah:.3f} "
                  f"bound_hat={guarantee(ah, gh, eh):.4f} "
                  f"(thật gamma={gamma:.3f} eta={eta:.3f} alpha={alpha:.3f}, "
                  f"tỉ lệ batch={ratio:.4f})")

    print("\n== 7. Local swap 1-1 sau batch: cứu redundancy, bất lực synergy ==")
    sf = clones_instance()
    opt, _ = sf.opt(5)
    for b in (2, 5):
        mask, _, _ = batch_greedy(sf, 5, b)
        fixed, swaps = local_swap(sf, mask)
        print(f"  clones batch={b}: {sf.value(mask)/opt:.4f} -> "
              f"{sf.value(fixed)/opt:.4f} sau {swaps} swap")
    trap = synergy_trap()
    opt, _ = trap.opt(4)
    mask, _, _ = batch_greedy(trap, 4, 4)
    fixed, swaps = local_swap(trap, mask)
    print(f"  synergy batch=4: {trap.value(mask)/opt:.4f} -> "
          f"{trap.value(fixed)/opt:.4f} sau {swaps} swap "
          f"(đổi 1 món không bao giờ có lợi, phải đổi cả cụm)")


if __name__ == "__main__":
    main()
