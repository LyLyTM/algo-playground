"""Benchmark giao thức peer nghiên cứu qua bảng tin chung (mô phỏng Hydra).

Chạy: python benchmarks/bench_hydra_peers.py
Mọi số là trung bình 5 seed, 120 mảnh bằng chứng, kỹ năng peer lognormal
sigma=0,5 trừ khi ghi khác. Common random numbers: cùng seed cho mọi chính sách.
"""

import math
import random
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from algo_playground.hydra_peers import (  # noqa: E402
    make_peers,
    make_shards,
    oracle_bound,
    simulate,
)

SEEDS = range(5)


def avg(policy, k, skill_sigma=0.5, peer_kwargs=None, **kwargs):
    rows = []
    for s in SEEDS:
        shards = make_shards(random.Random(s))
        peers = make_peers(random.Random(100 + s), k,
                           skill_sigma=skill_sigma, **(peer_kwargs or {}))
        r = simulate(shards, peers, policy, seed=s, **kwargs)
        rows.append((r, oracle_bound(shards, peers, kwargs.get("budget") or 40.0)))
    def mean(attr):
        return statistics.mean(getattr(r, attr) for r, _ in rows)
    return {
        "reward": mean("reward"), "cost": mean("cost"),
        "makespan": mean("makespan"), "dup": mean("duplicates"),
        "dup_cost": mean("duplicate_cost"), "corrupted": mean("corrupted"),
        "verified": mean("verified"), "reopened": mean("reopened"),
        "hung": mean("hung"),
        "bound": statistics.mean(b for _, b in rows),
    }


def main():
    print("== 1. Ngân sách chi phí cố định 40: thêm peer có đáng không? ==")
    print(f"{'policy':<14}{'K':>3}{'reward':>9}{'bound':>8}{'makespan':>10}"
          f"{'dup':>7}{'dup_cost':>10}")
    for policy in ("independent", "board", "lease"):
        for k in (1, 2, 4, 8):
            m = avg(policy, k, budget=40.0)
            print(f"{policy:<14}{k:>3}{m['reward']:>9.2f}{m['bound']:>8.2f}"
                  f"{m['makespan']:>10.2f}{m['dup']:>7.1f}{m['dup_cost']:>10.2f}")

    print("\n== 2. Hạn chót cố định 12: thêm peer mua thưởng bằng chi phí ==")
    print(f"{'policy':<14}{'K':>3}{'reward':>9}{'cost':>9}{'reward/cost':>13}{'dup':>7}")
    for policy in ("independent", "board", "lease"):
        for k in (1, 2, 4, 8):
            m = avg(policy, k, budget=None, deadline=12.0)
            print(f"{policy:<14}{k:>3}{m['reward']:>9.2f}{m['cost']:>9.2f}"
                  f"{m['reward'] / m['cost']:>13.2f}{m['dup']:>7.1f}")

    print("\n== 3. Độ trễ bảng tin (K=4, ngân sách 40) ==")
    print(f"{'policy':<10}{'delay':>7}{'reward':>9}{'dup':>7}{'dup_cost':>10}")
    for policy in ("board", "lease"):
        for delay in (0.0, 0.5, 1.0, 2.0, 4.0):
            m = avg(policy, 4, budget=40.0, board_delay=delay)
            print(f"{policy:<10}{delay:>7.1f}{m['reward']:>9.2f}"
                  f"{m['dup']:>7.1f}{m['dup_cost']:>10.2f}")

    print("\n== 4. Bảng tin không giám sát: lỗi trích xuất + kiểm chứng (K=4) ==")
    print(f"{'error':>6}{'lease':>9}{'verify_all':>12}{'verify>=3':>11}"
          f"{'corrupted':>11}{'reopened':>10}")
    for err in (0.0, 0.05, 0.1, 0.2, 0.4):
        kw = {"peer_kwargs": {"error": err}}
        lease = avg("lease", 4, budget=40.0, **kw)
        vall = avg("lease_verify", 4, budget=40.0, verify_threshold=0.0, **kw)
        vsel = avg("lease_verify", 4, budget=40.0, verify_threshold=3.0, **kw)
        print(f"{err:>6.2f}{lease['reward']:>9.2f}{vall['reward']:>12.2f}"
              f"{vsel['reward']:>11.2f}{lease['corrupted']:>11.1f}"
              f"{vsel['reopened']:>10.1f}")

    print("\n== 5. Lease TTL: thuế trùng lặp vs cứu peer treo (K=4, hạn chót 12) ==")
    print(f"{'hang':>6}{'ttl':>7}{'reward':>9}{'cost':>9}{'dup':>7}{'hung':>7}")
    for hang in (0.0, 0.05, 0.15):
        for ttl in (0.5, 1.0, 2.0, 4.0, math.inf):
            m = avg("lease", 4, budget=None, deadline=12.0,
                    lease_ttl=ttl, hang_prob=hang)
            label = "inf" if ttl == math.inf else f"{ttl:.1f}"
            print(f"{hang:>6.2f}{label:>7}{m['reward']:>9.2f}{m['cost']:>9.2f}"
                  f"{m['dup']:>7.1f}{m['hung']:>7.1f}")

    print("\n== 6. Đa dạng kỹ năng và peer đắt ngồi ngoài (ngân sách 40) ==")
    print(f"{'skill_sigma':>12}{'K=1':>9}{'K=4 lease':>11}{'bound K=4':>11}")
    for ss in (0.0, 0.5, 1.0):
        m1 = avg("lease", 1, skill_sigma=ss, budget=40.0)
        m4 = avg("lease", 4, skill_sigma=ss, budget=40.0)
        print(f"{ss:>12.1f}{m1['reward']:>9.2f}{m4['reward']:>11.2f}"
              f"{m4['bound']:>11.2f}")
    mix = {"peer_kwargs": {"cost_rates": (0.5, 0.5, 2.0, 2.0),
                           "speeds": (0.7, 0.7, 1.4, 1.4)}}
    for ratio in (0.0, 0.6):
        m = avg("lease", 4, budget=40.0, min_efficiency_ratio=ratio, **mix)
        print(f"peer rẻ+đắt, min_efficiency_ratio={ratio}: reward "
              f"{m['reward']:.2f} (bound {m['bound']:.2f}), "
              f"makespan {m['makespan']:.2f}")


if __name__ == "__main__":
    main()
