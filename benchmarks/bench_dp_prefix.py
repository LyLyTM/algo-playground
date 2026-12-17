"""Benchmark DP-Prefix: cổng admission nhiễu cho prefix cache dùng chung.

Chạy: python benchmarks/bench_dp_prefix.py
"""

import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from algo_playground.dp_prefix import (
    admission_probability,
    attacker_advantage,
    make_stream,
    simulate,
    threshold_for,
)

SEEDS = (1, 2, 3)


def avg(policy, stream_kw=None, **kw):
    rows = [simulate(make_stream(seed=s, **(stream_kw or {})),
                     policy=policy, seed=s, **kw) for s in SEEDS]
    return (statistics.mean(r.hit_rate for r in rows),
            statistics.mean(r.hit_popular for r in rows),
            statistics.mean(r.hit_private for r in rows),
            statistics.mean(r.ttft for r in rows),
            statistics.mean(len(r.admitted) for r in rows))


def main():
    print("== 1. Chính sách chính (50 user, 200 prefix phổ biến Zipf, "
          "30% riêng tư, 20k query, cache 128, TB 3 seed) ==")
    print(f"{'policy':<22}{'hit':>7}{'pop':>7}{'priv':>7}{'ttft':>7}{'admit':>8}")
    for label, policy, kw in [
            ("isolated (chia đều)", "isolated", {}),
            ("shared (không cổng)", "shared", {}),
            ("k_anon k=2", "k_anon", {"k": 2}),
            ("k_anon k=5", "k_anon", {"k": 5}),
            ("k_anon k=10", "k_anon", {"k": 10}),
            ("noisy eps=0.5", "noisy", {"epsilon": 0.5}),
            ("noisy eps=1", "noisy", {"epsilon": 1.0}),
            ("noisy eps=2", "noisy", {"epsilon": 2.0}),
            ("noisy eps=4", "noisy", {"epsilon": 4.0})]:
        hit, pop, priv, ttft, adm = avg(policy, **kw)
        print(f"{label:<22}{hit:>7.3f}{pop:>7.3f}{priv:>7.3f}"
              f"{ttft:>7.2f}{adm:>8.0f}")

    print("\n== 2. Quét epsilon + xác suất admit dạng đóng theo count ==")
    print(f"{'eps':>6}{'ngưỡng':>9}{'hit':>7}{'admit':>8}"
          f"{'P(c=1)':>10}{'P(c=2)':>10}{'P(c=5)':>10}{'P(c=10)':>10}")
    for eps in (0.25, 0.5, 1.0, 2.0, 4.0, 8.0):
        hit, _, _, _, adm = avg("noisy", epsilon=eps)
        t = threshold_for(eps)
        probs = "".join(f"{admission_probability(c, eps, t):>10.4f}"
                        for c in (1, 2, 5, 10))
        print(f"{eps:>6}{t:>9.2f}{hit:>7.3f}{adm:>8.0f}{probs}")

    print("\n== 3. Quét dung lượng cache (hit rate) ==")
    print(f"{'cap':>6}{'isolated':>10}{'shared':>9}{'k=5':>9}{'noisy1':>9}")
    for cap in (16, 32, 64, 128, 256, 512):
        row = [avg(p, capacity=cap, **kw)[0] for p, kw in
               [("isolated", {}), ("shared", {}), ("k_anon", {"k": 5}),
                ("noisy", {"epsilon": 1.0})]]
        print(f"{cap:>6}" + "".join(f"{v:>10.3f}" if i == 0 else f"{v:>9.3f}"
                                     for i, v in enumerate(row)))

    print("\n== 4. Quét tỉ lệ prefix riêng tư (cache 128, hit rate) ==")
    print(f"{'priv%':>6}{'shared':>9}{'k=5':>9}{'noisy1':>9}{'isolated':>10}")
    for pf in (0.0, 0.15, 0.3, 0.5, 0.7):
        row = [avg(p, stream_kw={"private_frac": pf}, **kw)[0]
               for p, kw in [("shared", {}), ("k_anon", {"k": 5}),
                             ("noisy", {"epsilon": 1.0}), ("isolated", {})]]
        print(f"{pf:>6.2f}" + "".join(f"{v:>9.3f}" for v in row[:3])
              + f"{row[3]:>10.3f}")

    print("\n== 5. Lợi thế kẻ tấn công suy luận thành viên "
          "(nền 200 query, 200 trial) ==")
    for label, policy, kw in [
            ("shared", "shared", {}),
            ("isolated", "isolated", {}),
            ("k_anon k=2", "k_anon", {"k": 2}),
            ("k_anon k=5", "k_anon", {"k": 5}),
            ("k_anon k=5 + 3 Sybil", "k_anon", {"k": 5, "sybil": 3}),
            ("k_anon k=5 + 4 Sybil", "k_anon", {"k": 5, "sybil": 4}),
            ("noisy eps=1", "noisy", {"epsilon": 1.0}),
            ("noisy eps=2", "noisy", {"epsilon": 2.0}),
            ("noisy eps=4", "noisy", {"epsilon": 4.0}),
            ("noisy eps=8", "noisy", {"epsilon": 8.0})]:
        adv = attacker_advantage(policy, trials=200, background=200, **kw)
        print(f"{label:<24} advantage = {adv:.3f}")
    print("shared, nền 1000 query (eviction xóa kênh): advantage = "
          f"{attacker_advantage('shared', trials=200, background=1000):.3f}")

    print("\n== 6. Thổi phồng đếm, clip đóng góp, độ trễ prefix mới nổi ==")
    stream = [(7, ("priv", 7, 0))] * 50 + [(8, ("priv", 7, 0))]
    for mode in ("distinct", "query"):
        for label, policy, kw in [("k=5", "k_anon", {"k": 5}),
                                  ("noisy1", "noisy", {"epsilon": 1.0})]:
            r = simulate(stream, policy=policy, count_mode=mode,
                         record_hits=True, **kw)
            print(f"1 user lặp prefix riêng 50 lần, đếm {mode:<8} {label:<7}"
                  f"admitted={('priv', 7, 0) in r.admitted} "
                  f"probe user khác hit={r.hits[-1]}")
    heavy = [(u, ("pop", i)) for u in (1, 2, 3) for i in range(100)]
    for clip in (None, 10, 1):
        r = simulate(heavy, policy="k_anon", k=3, user_clip=clip)
        print(f"3 user x 100 prefix, user_clip={clip}: "
              f"admitted={len(r.admitted)}")
    base = make_stream(seed=1, n_queries=10000)
    emerge = [(i % 50, ("pop", 999)) for i in range(2000)]
    for label, policy, kw in [("shared", "shared", {}),
                              ("k_anon k=5", "k_anon", {"k": 5}),
                              ("noisy eps=0.5", "noisy", {"epsilon": 0.5}),
                              ("noisy eps=1", "noisy", {"epsilon": 1.0}),
                              ("noisy eps=2", "noisy", {"epsilon": 2.0})]:
        delays, seg_hits = [], []
        for s in range(10):
            r = simulate(base + emerge, policy=policy, seed=s,
                         record_hits=True, **kw)
            seg = r.hits[10000:]
            delays.append(next(i for i, h in enumerate(seg) if h))
            seg_hits.append(sum(seg) / len(seg))
        print(f"prefix mới nổi {label:<14} hit đầu sau "
              f"{statistics.mean(delays):>5.1f} query, "
              f"hit đoạn mới {statistics.mean(seg_hits):.3f}")


if __name__ == "__main__":
    main()
