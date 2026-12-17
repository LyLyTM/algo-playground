"""Benchmark huấn luyện pool orchestration (mô phỏng MORL/D-MORL).

Chạy: python benchmarks/bench_morl.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from algo_playground.morl import (
    dead_group_prob,
    make_allocator,
    make_pool,
    oracle_dp,
    oracle_signal_expected,
    run_average,
    simulate,
)

SEEDS = range(40)


def table(avg: dict, title: str) -> None:
    print(title)
    print(f"  {'allocator':14s} {'skill':>6s} {'best':>6s} {'mean':>6s} "
          f"{'trainR':>7s} {'dead':>6s}")
    for name, v in avg.items():
        print(f"  {name:14s} {v['skill']:6.3f} {v['best_reward']:6.3f} "
              f"{v['mean_reward']:6.3f} {v['train_reward']:7.3f} "
              f"{v['dead_frac']:6.3f}")
    print()


def main() -> None:
    pool = make_pool("ladder")

    print("=== 1. Cơ sở: pool 5 orchestration, 60 vòng x 16 nhóm x G=8 ===")
    factories = {
        "single0": lambda: make_allocator("single", arm=0),
        "single1": lambda: make_allocator("single", arm=1),
        "uniform": lambda: make_allocator("uniform"),
        "greedy": lambda: make_allocator("greedy"),
        "ucb": lambda: make_allocator("ucb", c=0.5),
        "ducb": lambda: make_allocator("ducb", c=0.5, gamma=0.90),
        "sig_ducb": lambda: make_allocator("sig_ducb", c=0.15, gamma=0.88),
        "softmax_sig": lambda: make_allocator("softmax_sig"),
        "oracle_signal": lambda: make_allocator("oracle_signal"),
    }
    table(run_average(pool, factories, seeds=SEEDS),
          "(40 seed, rollout-matched; best/mean = p_k tại kỹ năng cuối)")
    dp_skill, dp_path = oracle_dp(pool)
    switches = [(i, k) for i, k in enumerate(dp_path)
                if i == 0 or k != dp_path[i - 1]]
    print(f"  oracle DP (kỳ vọng, biết trước): skill cuối {dp_skill:.3f}, "
          f"lịch leo bậc {switches}\n")

    print("=== 2. Phân bổ theo pha + kỹ năng theo vòng ===")
    for name, factory in [
        ("uniform", lambda: make_allocator("uniform")),
        ("ducb", lambda: make_allocator("ducb", c=0.5, gamma=0.90)),
        ("sig_ducb", lambda: make_allocator("sig_ducb", c=0.15, gamma=0.88)),
    ]:
        results = [simulate(pool, factory(), seed=s) for s in SEEDS]
        phases = []
        for lo, hi in ((0, 20), (20, 40), (40, 60)):
            share = [
                sum(r.alloc_hist[t][k] for r in results for t in range(lo, hi))
                / (len(results) * (hi - lo) * 16)
                for k in range(len(pool))
            ]
            phases.append(" ".join(f"{x:.2f}" for x in share))
        skills = [
            sum(r.skill_path[t] for r in results) / len(results)
            for t in (15, 30, 60)
        ]
        print(f"  {name:10s} share[0-19]=[{phases[0]}] [20-39]=[{phases[1]}] "
              f"[40-59]=[{phases[2]}] skill@15/30/60="
              + "/".join(f"{s:.3f}" for s in skills))
    print()

    print("=== 3. Quét gamma (discount) ===")
    print(f"  {'gamma':>6s} {'ducb skill':>11s} {'ducb trainR':>12s} "
          f"{'sig_ducb skill':>15s} {'sig dead':>9s}")
    for gamma in (1.0, 0.97, 0.93, 0.90, 0.85, 0.75):
        avg = run_average(
            pool,
            {
                "ducb": lambda g=gamma: make_allocator("ducb", c=0.5, gamma=g),
                "sig": lambda g=gamma: make_allocator("sig_ducb", c=0.15, gamma=g),
            },
            seeds=SEEDS,
        )
        print(f"  {gamma:6.2f} {avg['ducb']['skill']:11.3f} "
              f"{avg['ducb']['train_reward']:12.3f} {avg['sig']['skill']:15.3f} "
              f"{avg['sig']['dead_frac']:9.3f}")
    print("  (gamma=1: số đếm không phai, orchestration bị bỏ rơi không hồi sinh)\n")

    print("=== 4. Thành phần pool: bậc thang / một cầu nối / không cầu nối ===")
    for kind in ("ladder", "bridge", "gap"):
        p = make_pool(kind)
        avg = run_average(
            p,
            {
                "uniform": lambda: make_allocator("uniform"),
                "sig_ducb": lambda: make_allocator("sig_ducb", c=0.15, gamma=0.88),
            },
            seeds=SEEDS,
        )
        oracle_skill, _ = oracle_signal_expected(p)
        print(f"  {kind:7s} K={len(p)} uniform skill={avg['uniform']['skill']:.3f} "
              f"dead={avg['uniform']['dead_frac']:.3f} | sig_ducb "
              f"skill={avg['sig_ducb']['skill']:.3f} "
              f"dead={avg['sig_ducb']['dead_frac']:.3f} | "
              f"oracle kỳ vọng={oracle_skill:.3f}")
    print()

    print("=== 5. Kích thước nhóm G (rollout-matched 128/vòng) + nhóm chết ===")
    print(f"  {'G':>4s} {'groups':>7s} {'sig_ducb skill':>15s} {'dead':>6s} | "
          "P(nhóm chết) dạng đóng theo p:")
    for g in (2, 4, 8, 16, 32):
        avg = run_average(
            pool,
            {"sig": lambda: make_allocator("sig_ducb", c=0.15, gamma=0.88)},
            seeds=SEEDS, groups=128 // g, group_size=g,
        )
        closed = " ".join(
            f"p={p}:{dead_group_prob(p, g):.3f}" for p in (0.05, 0.3, 0.5, 0.9)
        )
        print(f"  {g:4d} {128 // g:7d} {avg['sig']['skill']:15.3f} "
              f"{avg['sig']['dead_frac']:6.3f} | {closed}")
    print()

    print("=== 6. Sự cố công cụ (orchestration 2 sụp vòng 20-39) + prompt dị thể ===")

    def drift(t, k):
        return 0.05 if (k == 2 and 20 <= t < 40) else 1.0

    factories6 = {
        "uniform": lambda: make_allocator("uniform"),
        "ucb": lambda: make_allocator("ucb", c=0.5),
        "ducb": lambda: make_allocator("ducb", c=0.5, gamma=0.90),
        "sig_ducb": lambda: make_allocator("sig_ducb", c=0.15, gamma=0.88),
    }
    table(run_average(pool, factories6, seeds=SEEDS, drift=drift),
          "(sự cố: p của plan-search nhân 0,05 trong 20 vòng rồi hồi phục)")
    print(f"  {'prompt_sigma':>13s} {'uniform skill':>14s} {'uniform dead':>13s} "
          f"{'sig_ducb skill':>15s} {'sig dead':>9s}")
    for sigma in (0.0, 0.05, 0.10, 0.15):
        avg = run_average(
            pool,
            {
                "uniform": lambda: make_allocator("uniform"),
                "sig": lambda: make_allocator("sig_ducb", c=0.15, gamma=0.88),
            },
            seeds=SEEDS, prompt_sigma=sigma,
        )
        print(f"  {sigma:13.2f} {avg['uniform']['skill']:14.3f} "
              f"{avg['uniform']['dead_frac']:13.3f} {avg['sig']['skill']:15.3f} "
              f"{avg['sig']['dead_frac']:9.3f}")


if __name__ == "__main__":
    main()
