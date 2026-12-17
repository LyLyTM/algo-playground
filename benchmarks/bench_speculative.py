"""Benchmark giải mã suy đoán: chính xác (sampling) vs nới lỏng FLy (greedy).

Chạy: python benchmarks/bench_speculative.py
Mô phỏng trên phân phối tổng hợp, seed cố định. Chi phí draft giả định
0,1 lượt forward target mỗi token draft.
"""

import random
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from algo_playground.speculative import (
    acceptance_rate,
    expected_tokens_per_round,
    make_noisy_context_model,
    perturb_distribution,
    random_distribution,
    simulate_greedy_fn,
    simulate_sampling_iid,
    speedup,
    tv_distance,
)

DRAFT_COST = 0.1


def bench_sampling() -> None:
    print("== Lấy mẫu suy đoán chính xác (i.i.d., vocab 64, p nhiệt độ 0,7) ==")
    print("Draft q = p nhiễu logit sigma. Token/vòng đo vs lý thuyết")
    print("(1-alpha^(gamma+1))/(1-alpha); tăng tốc với draft_cost=0,1.")
    print(f"{'sigma':>6} {'alpha':>6} {'TV(p,q)':>8} | " +
          " | ".join(f"gamma={g:<2} tok/vòng (lý thuyết) tăng tốc" for g in (1, 4, 8, 16)))
    p = random_distribution(64, 0.7, random.Random(42))
    for sigma in (0.0, 0.25, 0.5, 1.0, 1.5, 2.0):
        q = perturb_distribution(p, sigma, random.Random(1))
        alpha = acceptance_rate(p, q)
        cells = []
        for gamma in (1, 4, 8, 16):
            s = simulate_sampling_iid(p, q, gamma, rounds=6000, seed=7)
            cells.append(
                f"{s.tokens_per_round:5.2f} ({expected_tokens_per_round(alpha, gamma):5.2f})"
                f" {speedup(s.tokens_per_round, gamma, DRAFT_COST):5.2f}x"
            )
        print(f"{sigma:6.2f} {alpha:6.3f} {tv_distance(p, q):8.3f} | " + " | ".join(cells))
    print()
    # Độ trung thực phân phối: draft tệ, đầu ra vẫn là p.
    q = perturb_distribution(p, 1.5, random.Random(2))
    s = simulate_sampling_iid(p, q, gamma=4, rounds=20000, seed=9)
    print(f"Draft tệ sigma=1,5: TV(p,q)={tv_distance(p, q):.3f} nhưng "
          f"TV(tần suất đầu ra, p)={s.output_tv:.4f} sau {s.rounds} vòng "
          f"-> đầu ra là p, không phải q.")
    print()


def bench_greedy() -> None:
    print("== Greedy: kiểm chứng chính xác vs nới lỏng FLy ==")
    print("Mô hình ngữ cảnh nhiễu (vocab 32, sigma_context=0,7), gamma=8,")
    print("600 token/chuỗi, trung bình 8 mô hình seed khác nhau (dùng chung")
    print("mô hình cho mọi cấu hình). off = % token lệch argmax target;")
    print("regret = log p(argmax)-log p(token phát ra) trung bình (nats).")
    configs = [
        ("chính xác", 0, 1.1),
        ("FLy W=1 th=0,5", 1, 0.5),
        ("FLy W=2 th=0,5", 2, 0.5),
        ("FLy W=4 th=0,5", 4, 0.5),
        ("FLy W=8 th=0,5", 8, 0.5),
        ("FLy W=2 th=0,7", 2, 0.7),
        ("FLy W=4 th=0,7", 4, 0.7),
    ]
    for temperature, sigma in ((0.5, 0.7), (0.8, 0.7), (0.8, 1.2), (1.2, 0.7)):
        models = [
            make_noisy_context_model(
                32, temperature=temperature, sigma_draft=sigma,
                sigma_context=0.7, seed=100 + seed,
            )
            for seed in range(8)
        ]
        print(f"\n-- nhiệt độ target {temperature}, sigma draft {sigma} --")
        print(f"{'cấu hình':<18} {'tok/vòng':>9} {'tăng tốc':>9} {'off %':>7} "
              f"{'regret':>8} {'rollback/chuỗi':>15} {'lệch vĩnh viễn/chuỗi':>21}")
        for name, window, theta in configs:
            tprs, offs, regrets, rollbacks, permanents = [], [], [], [], []
            for seed, (target_fn, draft_fn) in enumerate(models):
                s = simulate_greedy_fn(
                    target_fn, draft_fn, seed % 32, 600, gamma=8,
                    fly_window=window, fly_entropy_threshold=theta,
                )
                tprs.append(s.tokens_per_round)
                offs.append(s.off_target_rate)
                regrets.append(s.mean_regret)
                rollbacks.append(s.rollbacks)
                permanents.append(s.permanent_mismatches)
            tpr = statistics.mean(tprs)
            print(f"{name:<18} {tpr:9.2f} {speedup(tpr, 8, DRAFT_COST):8.2f}x "
                  f"{statistics.mean(offs) * 100:7.2f} {statistics.mean(regrets):8.4f} "
                  f"{statistics.mean(rollbacks):15.0f} {statistics.mean(permanents):21.1f}")


if __name__ == "__main__":
    bench_sampling()
    bench_greedy()
