"""Benchmark U-calibration (arXiv:2612.25866).

Chạy: python benchmarks/bench_u_calibration.py
"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from algo_playground.u_calibration import (  # noqa: E402
    LOSSES,
    PROPER_LOSSES,
    bernstein_gap,
    iid_expected_regret,
    minimax_regret,
    regret_decomposition,
    sequence_regret,
    worst_case_path,
    worst_case_regret,
)


def main():
    start = time.time()
    print("== 1. Regret worst-case T=200: phổ quát vs chuyên biệt ==")
    print(f"{'loss':<10}{'sample a=1':>12}{'mean a=1':>10}{'mean a=.5':>11}"
          f"{'minimax':>10}{'L_F':>8}{'sample/minimax':>16}")
    for name in LOSSES:
        sample = worst_case_regret(name, "sample", 200)
        mean1 = worst_case_regret(name, "mean", 200)
        mean05 = worst_case_regret(name, "mean", 200, alpha=0.5)
        if name in PROPER_LOSSES:
            mm = minimax_regret(name, 200)
            gap, _ = bernstein_gap(name, 200)
            print(f"{name:<10}{sample:>12.3f}{mean1:>10.3f}{mean05:>11.3f}"
                  f"{mm:>10.3f}{gap:>8.3f}{sample / mm:>16.2f}")
        else:
            print(f"{name:<10}{sample:>12.3f}{mean1:>10.3f}{mean05:>11.3f}"
                  f"{'(improper)':>10}")

    print("\n== 2. Thang theo T (sample alpha=1) ==")
    for name in PROPER_LOSSES:
        row = [worst_case_regret(name, "sample", t) for t in (25, 50, 100, 200, 400)]
        print(name, " ".join(f"T={t}:{v:.3f}" for t, v in zip((25, 50, 100, 200, 400), row)))

    print("\n== 3. Quét alpha (sample, T=200) ==")
    for name in PROPER_LOSSES:
        row = [(a, worst_case_regret(name, "sample", 200, alpha=a))
               for a in (0.1, 0.25, 0.5, 1.0, 2.0, 4.0)]
        print(name, " ".join(f"a={a}:{v:.3f}" for a, v in row))

    print("\n== 4. Quét nhiệt độ c: Dir(c*(N+1)), T=200 ==")
    for name in PROPER_LOSSES:
        row = [(c, worst_case_regret(name, "sample", 200, c=c))
               for c in (0.25, 0.5, 1.0, 2.0, 4.0, 8.0)]
        print(name, " ".join(f"c={c}:{v:.3f}" for c, v in row))

    print("\n== 5. Đường adversary tối ưu (mean, zero_one, T=200) ==")
    path = worst_case_path("zero_one", "mean", 200)
    runs = []
    for x in path:
        if runs and runs[-1][0] == x:
            runs[-1][1] += 1
        else:
            runs.append([x, 1])
    print("đếm cuối", path.count(0), path.count(1), "số run", len(runs),
          "run cuối", runs[-3:])

    print("\n== 6. Phân rã BTPL + stability trên dãy adversary của sample ==")
    for name in PROPER_LOSSES:
        seq = worst_case_path(name, "sample", 200)
        regret, btpl, stability = regret_decomposition(name, seq)
        print(f"{name:<10} regret={regret:.3f} btpl={btpl:.3f} stability={stability:.3f}")

    print("\n== 7. i.i.d. q=0.5 vs worst-case (sample, T=200) và tau pinball ==")
    for name in PROPER_LOSSES:
        print(f"{name:<10} iid={iid_expected_regret(name, 'sample', 200, 0.5):.3f} "
              f"worst={worst_case_regret(name, 'sample', 200):.3f}")
    for tau in (0.05, 0.2, 0.5, 0.8):
        print(f"pinball tau={tau}: sample={worst_case_regret('pinball', 'sample', 200, tau=tau):.3f} "
              f"minimax={minimax_regret('pinball', 200, tau=tau):.3f} "
              f"mean={worst_case_regret('pinball', 'mean', 200, tau=tau):.3f}")

    print(f"\nTổng thời gian: {time.time() - start:.1f} giây")


if __name__ == "__main__":
    main()
