"""Benchmark độ dài chunk hành động thích ứng (v0.29.0).

Tái lập: python benchmarks/bench_action_horizon.py
Mỗi ô: 400 episode, cùng tập môi trường cho mọi policy (common random
numbers, seed=1). Agent đi 3,0 đơn vị, bước 0,1, tối đa 60 bước.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from algo_playground.action_horizon import (  # noqa: E402
    EpisodeConfig,
    Policy,
    pareto_frontier,
    simulate,
)

EPISODES = 400
SEED = 1

REGIMES = {
    "calm (sigma=0,01)": EpisodeConfig(noise_sigma=0.01),
    "gusty (gió 0,06, slip 2%)": EpisodeConfig(
        noise_sigma=0.01, gust_prob=0.04, gust_magnitude=0.06, slip_prob=0.02
    ),
    "storm (gió 0,09, slip 5%)": EpisodeConfig(
        noise_sigma=0.02, gust_prob=0.08, gust_magnitude=0.09, slip_prob=0.05
    ),
}

POLICIES = (
    [(f"fixed-{k}", Policy("fixed", chunk=k)) for k in (1, 2, 4, 8, 16)]
    + [
        (f"adaptive t={t}", Policy("adaptive", threshold=t, signal_noise=0.02))
        for t in (0.05, 0.10, 0.15, 0.25)
    ]
    + [("oracle t=0,10", Policy("oracle", threshold=0.10))]
)


def fmt(x: float, digits: int = 2) -> str:
    return f"{x:.{digits}f}".replace(".", ",")


def main() -> None:
    for regime, config in REGIMES.items():
        print(f"\n== {regime} ==")
        print(f"{'policy':<16} {'thành công':>10} {'lần gọi':>8} "
              f"{'bước':>6} {'lệch TB':>8}")
        results = []
        for name, policy in POLICIES:
            agg = simulate(config, policy, EPISODES, seed=SEED)
            results.append((name, agg))
            print(f"{name:<16} {fmt(agg.success_rate * 100, 1) + '%':>10} "
                  f"{fmt(agg.mean_policy_calls):>8} "
                  f"{fmt(agg.mean_steps, 1):>6} "
                  f"{fmt(agg.mean_divergence, 3):>8}")
        print("Pareto (ít lần gọi × thành công cao):",
              ", ".join(pareto_frontier(results)))

    storm = REGIMES["storm (gió 0,09, slip 5%)"]

    print("\n== Quét ngưỡng thích ứng (storm, nhiễu đo 0,02) ==")
    for t in (0.02, 0.05, 0.08, 0.10, 0.15, 0.20, 0.30, 0.50):
        agg = simulate(
            storm, Policy("adaptive", threshold=t, signal_noise=0.02),
            EPISODES, seed=SEED,
        )
        print(f"t={fmt(t)}  thành công {fmt(agg.success_rate * 100, 1)}%  "
              f"lần gọi {fmt(agg.mean_policy_calls)}  "
              f"bước {fmt(agg.mean_steps, 1)}")

    print("\n== Chất lượng tín hiệu (storm, adaptive t=0,10) ==")
    print("-- nhiễu đo sigma (báo động giả) --")
    for noise in (0.0, 0.02, 0.05, 0.10, 0.20, 0.40):
        agg = simulate(
            storm, Policy("adaptive", threshold=0.10, signal_noise=noise),
            EPISODES, seed=SEED,
        )
        print(f"sigma={fmt(noise)}  thành công {fmt(agg.success_rate * 100, 1)}%  "
              f"lần gọi {fmt(agg.mean_policy_calls)}")
    print("-- hệ số hiệu chuẩn scale (báo thiếu khi < 1) --")
    for scale in (1.0, 0.7, 0.5, 0.3, 0.15):
        agg = simulate(
            storm,
            Policy("adaptive", threshold=0.10, signal_noise=0.02,
                   signal_scale=scale),
            EPISODES, seed=SEED,
        )
        print(f"scale={fmt(scale)}  thành công {fmt(agg.success_rate * 100, 1)}%  "
              f"lần gọi {fmt(agg.mean_policy_calls)}")


if __name__ == "__main__":
    main()
