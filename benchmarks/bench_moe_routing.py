"""Benchmark định tuyến MoE: token-choice vs expert-choice vs bias cân bằng.

Chạy: python benchmarks/bench_moe_routing.py
Mọi phương pháp cùng ngân sách lượt gán n*k (trừ token-choice bị sức chứa
cắt). Số liệu seed cố định; đọc tỉ lệ, không đọc tuyệt đối.
"""

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from algo_playground.moe_routing import (
    make_batch,
    route_bias_balanced,
    route_expert_choice,
    route_oracle,
    route_token_choice,
)

N, E, K = 4096, 16, 2


def fmt(r):
    return f"q={r.quality:.3f} rớt={r.dropped:6.1%} imb={r.imbalance:.2f}"


def main():
    print(f"n={N} expert={E} k={K}, oracle quality=1.000 mọi kịch bản\n")
    print("== 1. Bốn chế độ phân phối ==")
    scenarios = [
        ("đều", {}),
        ("Zipf chủ đề", {"zipf": 1.0}),
        ("expert 0 nổi tiếng +0,6", {"popularity": 0.6}),
        ("Zipf + nổi tiếng", {"zipf": 1.0, "popularity": 0.6}),
        ("router nhiễu sigma=0,5", {"noise": 0.5}),
    ]
    for name, kw in scenarios:
        batch = make_batch(n=N, experts=E, seed=1, **kw)
        batches = [make_batch(n=N, experts=E, seed=100 + i, **kw) for i in range(20)]
        bias = route_bias_balanced(batches, k=K, lr=0.05)
        last5 = sum(r.imbalance for r in bias.results[-5:]) / 5
        print(f"{name:26s}")
        for cf in (1.0, 1.25, 2.0, math.inf):
            label = "inf" if math.isinf(cf) else f"{cf:g}"
            print(f"  token-choice cf={label:4s} {fmt(route_token_choice(batch, k=K, capacity_factor=cf))}")
        ec = route_expert_choice(batch, k=K)
        print(f"  expert-choice        {fmt(ec)} max/token={max(ec.per_token)}")
        print(f"  bias cân bằng 20 batch q={bias.mean_quality:.3f} rớt= 0.0% "
              f"imb(5 cuối)={last5:.2f}")

    print("\n== 2. Quét k (Zipf + nổi tiếng, cf=1,25) ==")
    batch = make_batch(n=N, experts=E, seed=1, zipf=1.0, popularity=0.6)
    for k in (1, 2, 4, 8):
        tc = route_token_choice(batch, k=k, capacity_factor=1.25)
        ec = route_expert_choice(batch, k=k)
        print(f"k={k} token-choice {fmt(tc)} | expert-choice {fmt(ec)}")

    print("\n== 3. Shared expert sàn 0,45 (Zipf + nổi tiếng) ==")
    for name, fn in (
        ("token-choice cf=1,25", lambda s: route_token_choice(batch, k=K, capacity_factor=1.25, shared_quality=s)),
        ("expert-choice", lambda s: route_expert_choice(batch, k=K, shared_quality=s)),
    ):
        print(f"{name:22s} không shared {fmt(fn(None))} | có shared {fmt(fn(0.45))}")

    print("\n== 4. Nhiễu router (phân phối đều, cf=inf) ==")
    for noise in (0.0, 0.15, 0.3, 0.6, 1.0):
        b = make_batch(n=N, experts=E, seed=1, noise=noise)
        print(f"sigma={noise:<4g} token-choice {fmt(route_token_choice(b, k=K, capacity_factor=math.inf))}"
              f" | expert-choice {fmt(route_expert_choice(b, k=K))}")

    print("\n== 5. Phân phối dịch chuyển: bias học ở Zipf cũ, chủ đề xoay 8 ==")
    pre = [make_batch(n=N, experts=E, seed=200 + i, zipf=1.0) for i in range(20)]
    learned = route_bias_balanced(pre, k=K, lr=0.05)
    print(f"trước dịch chuyển: q={learned.mean_quality:.3f} "
          f"imb cuối={learned.results[-1].imbalance:.2f}")
    post = [make_batch(n=N, experts=E, seed=300 + i, zipf=1.0, topic_shift=8)
            for i in range(20)]
    for lr in (0.0, 0.01, 0.05, 0.2, 0.5):
        run = route_bias_balanced(post, k=K, lr=lr, initial_bias=learned.final_bias)
        last5 = sum(r.imbalance for r in run.results[-5:]) / 5
        print(f"lr={lr:<4g} q={run.mean_quality:.3f} imb batch đầu="
              f"{run.results[0].imbalance:.2f} imb(5 cuối)={last5:.2f}")
    fresh = route_bias_balanced(post, k=K, lr=0.05)
    print(f"bias mới từ 0, lr=0,05: q={fresh.mean_quality:.3f} "
          f"imb(5 cuối)={sum(r.imbalance for r in fresh.results[-5:]) / 5:.2f}")


if __name__ == "__main__":
    main()
