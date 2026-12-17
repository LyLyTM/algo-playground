"""Benchmark kiểm tra tuần tự k-of-n (mô phỏng arXiv:2612.22510).

Chạy: python benchmarks/bench_k_of_n.py
"""

import random
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from algo_playground.k_of_n import (  # noqa: E402
    EpsilonGreedy,
    OptimisticPlugin,
    PluginGreedy,
    Thompson,
    best_static,
    cumulative,
    heuristic_perm,
    loglog_slope,
    optimal_policy,
    optimal_value,
    random_instance,
    run_learner,
    static_value,
)

LEARNERS = [
    ("plugin", PluginGreedy, {}),
    ("thompson", Thompson, {}),
    ("epsilon", EpsilonGreedy, {}),
    ("opt-high", OptimisticPlugin, {"mode": "high"}),
    ("opt-low", OptimisticPlugin, {"mode": "low"}),
    ("opt-both", OptimisticPlugin, {"mode": "both"}),
]


def section_adaptivity():
    print("== 1. Thích ứng vs thứ tự tĩnh tốt nhất (n=7, 40 instance) ==")
    for k in (1, 2, 3, 4, 5, 6, 7):
        gaps = []
        for s in range(40):
            rng = random.Random(s)
            p, c = random_instance(7, rng)
            _, sv = best_static(p, c, k)
            gaps.append(sv / optimal_value(p, c, k) - 1)
        print(f"  k={k}: tĩnh/thích ứng - 1 trung bình "
              f"{statistics.mean(gaps):.4f}, max {max(gaps):.4f}")


def section_heuristics():
    print("== 2. Heuristic thứ tự tĩnh (n=9, 300 instance, k ngẫu nhiên) ==")
    names = ["cheap", "high_p", "p_over_c", "fail_over_c", "info",
             "ratio_k1", "ratio_kn"]
    ratios = {name: [] for name in names}
    for s in range(300):
        rng = random.Random(s)
        p, c = random_instance(9, rng)
        k = rng.randint(1, 9)
        v = optimal_value(p, c, k)
        for name in names:
            perm = heuristic_perm(p, c, k, name)
            ratios[name].append(static_value(p, c, k, perm) / v)
    for name in names:
        print(f"  {name:12s} tỉ lệ chi phí/tối ưu trung bình "
              f"{statistics.mean(ratios[name]):.4f}, "
              f"max {max(ratios[name]):.4f}")


def section_nonmonotone():
    print("== 3. Không đơn điệu: tăng p_0 thêm 0,2 (n=5, 200 instance) ==")
    for k in (1, 2, 3, 4, 5):
        ups = downs = 0
        for s in range(200):
            rng = random.Random(s)
            p, c = random_instance(5, rng)
            v0 = optimal_value(p, c, k)
            p2 = p[:]
            p2[0] = min(1.0, p2[0] + 0.2)
            v1 = optimal_value(p2, c, k)
            ups += v1 > v0 + 1e-9
            downs += v1 < v0 - 1e-9
        print(f"  k={k}: chi phí tối ưu tăng {ups}/200, giảm {downs}/200")
    p = [0.864, 0.318, 0.083, 0.158, 0.073]
    c = [2.363, 2.637, 0.930, 2.793, 1.113]
    first0 = optimal_policy(p, c, 5)[(0, 0)]
    p2 = p[:]
    p2[2] += 0.3
    first1 = optimal_policy(p2, c, 5)[(0, 0)]
    print(f"  ví dụ k=5: test đầu {first0} (p=0,083 rẻ, fail-fast); "
          f"tăng p của nó lên 0,383 -> test đầu thành {first1}")


def section_value_hump():
    print("== 4. Chi phí tối ưu theo k (instance cố định n=6) ==")
    p = [0.81, 0.73, 0.43, 0.28, 0.51, 0.41]
    c = [2.39, 1.05, 1.53, 1.83, 2.74, 1.61]
    vals = [optimal_value(p, c, k) for k in range(1, 7)]
    print("  V(k) k=1..6:", " ".join(f"{v:.3f}" for v in vals))


def section_freeze():
    print("== 5. Đóng băng plug-in: A(c=0,8,p=0,8) B(c=1,05,p=1), k=1, "
          "200 seed, T=400 ==")
    p, c, k = [0.8, 1.0], [0.8, 1.05], 1
    print(f"  oracle {optimal_value(p, c, k):.4f}, "
          f"B-trước {static_value(p, c, k, [1, 0]):.4f}")
    for name, cls, kw in LEARNERS:
        tots, frozen = [], 0
        for s in range(200):
            L = cls(c, k, rng=random.Random(s), **kw)
            tots.append(sum(run_learner(L, p, 400)))
            frozen += L.counts()[0] <= 1
        print(f"  {name:10s} regret tích lũy TB "
              f"{statistics.mean(tots):7.2f}, A bị đóng băng "
              f"{frozen / 200:.1%}")


def section_learners_by_k():
    print("== 6. Learner theo chế độ k (n=6, 24 instance, T=300) ==")
    for k in (1, 3, 6):
        print(f"  k={k}:")
        for name, cls, kw in LEARNERS:
            tots = []
            for s in range(24):
                rng = random.Random(500 + s)
                p, c = random_instance(6, rng)
                L = cls(c, k, rng=random.Random(s), **kw)
                tots.append(sum(run_learner(L, p, 300)))
            print(f"    {name:10s} regret tích lũy TB "
                  f"{statistics.mean(tots):7.2f}")


def section_slope_and_counts():
    print("== 7. Dốc regret + mẫu semi-bandit (n=6, k=3, 16 instance) ==")
    for name, cls, kw in [("plugin", PluginGreedy, {}),
                          ("thompson", Thompson, {})]:
        curves, counts = [], []
        for s in range(16):
            rng = random.Random(900 + s)
            p, c = random_instance(6, rng)
            L = cls(c, 3, rng=random.Random(s), **kw)
            r = cumulative(run_learner(L, p, 1600))
            curves.append([r[t - 1] for t in (100, 400, 1600)])
            counts.append(sorted(L.counts(), reverse=True))
        means = [statistics.mean(col) for col in zip(*curves)]
        slope = loglog_slope([100, 400, 1600], means)
        mean_counts = [statistics.mean(col) for col in zip(*counts)]
        print(f"  {name:10s} regret@100/400/1600 "
              + "/".join(f"{m:.2f}" for m in means)
              + f", dốc log-log {slope:.3f}")
        print(f"             số mẫu/test (sắp giảm dần) TB: "
              + " ".join(f"{x:.0f}" for x in mean_counts))


if __name__ == "__main__":
    t0 = time.time()
    section_adaptivity()
    section_heuristics()
    section_nonmonotone()
    section_value_hump()
    section_freeze()
    section_learners_by_k()
    section_slope_and_counts()
    print(f"(tổng {time.time() - t0:.1f} giây)")
