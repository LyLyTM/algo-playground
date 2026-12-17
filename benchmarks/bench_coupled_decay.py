"""Benchmark coupled weight decay trong Adam (mô phỏng arXiv:2612.24452).

Chạy: python benchmarks/bench_coupled_decay.py
"""

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from algo_playground.coupled_decay import (
    accuracy,
    adamw_closed_form,
    adamw_half_life,
    continual_experiment,
    half_life,
    make_scene,
    mean_row_norm,
    noisy_drift_approx,
    quadratic_coupled_equilibrium,
    simulate_noisy_silent,
    simulate_quadratic,
    simulate_silent,
    train_classifier,
)


def part1_lambda_invariance():
    print("== 1. Tham số im lặng, trạng thái tươi: lambda không đổi tốc độ coupled ==")
    print(f"{'lambda':>8} {'coupled w500':>13} {'coupled half':>13} "
          f"{'AdamW w500':>11} {'AdamW half':>11}")
    for lam in (1e-4, 1e-3, 0.01, 0.1, 1.0, 10.0):
        coupled = simulate_silent(1.0, 2000, weight_decay=lam)
        adamw_w500 = adamw_closed_form(1.0, 500, 1e-3, lam)
        adamw_half = math.ceil(math.log(0.5) / math.log(1.0 - 1e-3 * lam))
        print(f"{lam:>8g} {coupled[500]:>13.4f} {half_life(coupled):>13} "
              f"{adamw_w500:>11.4f} {adamw_half:>11} "
              f"(lý thuyết {adamw_half_life(1e-3, lam):.0f})")


def part2_scaling():
    print("\n== 2. Half-life coupled tỉ lệ |w0|/lr; beta2 hãm đuôi ==")
    for w0 in (0.1, 0.5, 1.0, 2.0, 5.0):
        traj = simulate_silent(w0, 10000)
        print(f"w0={w0:g}: half={half_life(traj)} (w0/(2lr)={w0 / 0.002:.0f})")
    for lr in (1e-4, 3e-4, 1e-3, 3e-3, 1e-2):
        traj = simulate_silent(1.0, 20000, lr=lr)
        hl = half_life(traj)
        print(f"lr={lr:g}: half={hl} half*lr={hl * lr:.4f}")
    for beta2 in (0.9, 0.99, 0.999, 0.9999):
        traj = simulate_silent(1.0, 2000, beta2=beta2)
        print(f"beta2={beta2}: half={half_life(traj)} w1000={traj[1000]:.4f}")


def part3_shield():
    print("\n== 3. Khiên/khuếch đại trạng thái: thang gradient lịch sử G vs lambda*w=0.01 ==")
    for g_scale in (0.0, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0):
        traj = simulate_silent(1.0, 6000, weight_decay=0.01,
                               initial_m=0.01, initial_v=g_scale ** 2,
                               initial_t=10000)
        print(f"G={g_scale:g}: w500={traj[500]:.4f} w2000={traj[2000]:.4f} "
              f"half={half_life(traj)}")
    print("-- cùng G=0.1, quét lambda (ngưỡng phá khiên):")
    for lam in (0.001, 0.01, 0.05, 0.1, 0.5):
        traj = simulate_silent(1.0, 1000, weight_decay=lam,
                               initial_m=lam, initial_v=0.1 ** 2,
                               initial_t=10000)
        print(f"lambda={lam:g}: lambda*w/G={lam / 0.1:.2f} w1000={traj[1000]:.4f}")


def part4_eps_noise():
    print("\n== 4. Vùng eps và nhiễu gradient bảo vệ tham số ==")
    for eps in (1e-8, 1e-6, 1e-4, 1e-3):
        traj = simulate_silent(0.01, 500, weight_decay=0.01, eps=eps)
        print(f"eps={eps:g} (lambda*w=1e-4): w100={traj[100]:.6f} w500={traj[500]:.6f}")
    for sigma in (0.0, 0.003, 0.01, 0.03, 0.1, 0.3):
        finals = [simulate_noisy_silent(1.0, 200, sigma, seed=s)[-1]
                  for s in range(20)]
        mean_final = sum(finals) / len(finals)
        pred = 1.0 - 200 * noisy_drift_approx(1e-3, 0.01, 1.0, sigma)
        print(f"sigma={sigma:g}: w200 trung bình={mean_final:.4f} "
              f"dự đoán trôi={pred:.4f}")


def part5_quadratic():
    print("\n== 5. Cân bằng toàn phương a=1, w*=1, lambda=0.1 ==")
    for mode in ("coupled", "decoupled", "none"):
        traj = simulate_quadratic(0.0, 3000, weight_decay=0.1, mode=mode)
        print(f"{mode}: w3000={traj[-1]:.4f} "
              f"dao động 100 bước cuối [{min(traj[-100:]):.4f}, {max(traj[-100:]):.4f}]")
    print(f"điểm co coupled lý thuyết: "
          f"{quadratic_coupled_equilibrium(1.0, 1.0, 0.1):.4f}")


def part6_continual(scene):
    print("\n== 6. Continual learning: học 5 lớp cũ, rồi 5 lớp mới 1000 bước lr=0.003 ==")
    print(f"{'cấu hình':<42} {'old':>6} {'old-only':>9} {'new':>6} {'chuẩn hàng cũ':>14}")
    configs = [
        ("coupled lambda=0.01 mask", dict(mode="coupled")),
        ("decoupled lambda=0.01 mask", dict(mode="decoupled")),
        ("none mask", dict(mode="none")),
        ("coupled lambda=0.001 mask", dict(mode="coupled", weight_decay=0.001)),
        ("coupled lambda=0.1 mask", dict(mode="coupled", weight_decay=0.1)),
        ("coupled lambda=0.01 không mask", dict(mode="coupled", masked=False)),
        ("coupled + replay 5%", dict(mode="coupled", replay_frac=0.05)),
        ("coupled + replay 20%", dict(mode="coupled", replay_frac=0.2)),
        ("coupled reset state", dict(mode="coupled", reset_state=True)),
    ]
    for label, kwargs in configs:
        r = continual_experiment(scene, **kwargs)
        print(f"{label:<42} {r.old_acc:>6.3f} {r.old_only_acc:>9.3f} "
              f"{r.new_acc:>6.3f} {r.old_row_norm_before:.3f} -> {r.old_row_norm:.3f}")


def part7_trajectory_recovery(scene):
    print("\n== 7. Quỹ đạo quên theo bước + chi phí học lại ==")
    for steps in (100, 300, 600, 1000, 2000, 3000):
        r = continual_experiment(scene, mode="coupled", steps=steps)
        print(f"coupled {steps:>5} bước: old={r.old_acc:.3f} "
              f"old-only={r.old_only_acc:.3f} new={r.new_acc:.3f} "
              f"chuẩn hàng cũ={r.old_row_norm:.3f}")
    # Học lại lớp cũ sau khi quên: đếm bước tới old_acc >= 0.95.
    weights = [[0.0] * scene.dim for _ in range(scene.n_classes)]
    state = train_classifier(weights, scene.old_train, 3000, lr=0.01,
                             weight_decay=0.01, mode="decoupled",
                             active_classes=list(range(scene.split)))
    train_classifier(weights, scene.new_train, 1000, lr=0.003,
                     weight_decay=0.01, mode="coupled",
                     active_classes=list(range(scene.split, scene.n_classes)),
                     state=state)
    print(f"sau quên: old={accuracy(weights, scene.old_test):.3f} "
          f"chuẩn hàng cũ={mean_row_norm(weights, list(range(scene.split))):.3f}")
    steps = 0
    while accuracy(weights, scene.old_test) < 0.95 and steps < 5000:
        train_classifier(weights, scene.old_train, 50, lr=0.003,
                         weight_decay=0.01, mode="decoupled",
                         active_classes=list(range(scene.split)),
                         state=state, seed=100 + steps)
        steps += 50
    print(f"học lại tới old>=0.95 cần ~{steps} bước "
          f"(old={accuracy(weights, scene.old_test):.3f}, "
          f"new={accuracy(weights, scene.new_test):.3f})")


def main():
    part1_lambda_invariance()
    part2_scaling()
    part3_shield()
    part4_eps_noise()
    part5_quadratic()
    scene = make_scene()
    part6_continual(scene)
    part7_trajectory_recovery(scene)


if __name__ == "__main__":
    main()
