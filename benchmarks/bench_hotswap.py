"""Benchmark cắt token thị giác vs HotSwap (mô phỏng arXiv:2612.24366).

Chạy: python benchmarks/bench_hotswap.py
Mọi số là trung bình 5 seed, n=1.024 token, 32 lớp, cắt ở lớp 2.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from algo_playground.hotswap import (
    budget_for_cost,
    cost_floor,
    make_token_field,
    simulate_pruning,
)

SEEDS = range(5)


def avg(fn):
    rows = [fn(seed) for seed in SEEDS]
    return (
        sum(r.quality for r in rows) / len(rows),
        sum(r.answer_recall for r in rows) / len(rows),
        sum(r.cost for r in rows) / len(rows),
    )


def fmt(q, ans, c):
    return f"q={q:.3f} ans={ans:.3f} cost={c:.3f}"


print("== 1. Cùng ngân sách hot b, quét độ trôi drift ==")
print("(q = khối lượng liên quan giữ được; ans = recall token đáp án 1/4 lớp cuối)")
for drift in (0.0, 0.3, 0.6):
    for b in (0.01, 0.05, 0.10, 0.25):
        cells = {}
        for name, policy, kw in [
            ("static", "static", {}),
            ("progressive", "progressive", {}),
            ("hotswap/stale", "hotswap", {"estimate": "stale"}),
            ("hotswap/group", "hotswap", {"estimate": "group"}),
            ("hotswap/blend.8", "hotswap", {"estimate": "blend", "gamma": 0.8}),
            ("oracle", "oracle", {}),
        ]:
            cells[name] = avg(
                lambda s, p=policy, k=kw: simulate_pruning(
                    make_token_field(seed=s, drift=drift), p, b, seed=s, **k
                )
            )
        print(f"drift={drift} b={b}: " + "  ".join(f"{k} {fmt(*v)}" for k, v in cells.items()))

print("\n== 2. Cùng tổng chi phí, quét chi phí đường cold kv_frac (drift=0,3) ==")
print("(static được ngân sách hot lớn hơn để bù chi phí KV của hotswap/group)")
for target in (0.15, 0.25, 0.35):
    b_static = budget_for_cost("static", target)
    q_s = avg(
        lambda s: simulate_pruning(make_token_field(seed=s, drift=0.3), "static", b_static, seed=s)
    )
    print(f"cost~{target}: static(b={b_static:.3f}) {fmt(*q_s)}")
    for kv in (0.0, 0.02, 0.05, 1 / 6, 0.30):
        b_hot = budget_for_cost("hotswap", target, kv_frac=kv)
        if b_hot is None:
            print(f"  kv={kv:.3f}: không khả thi (sàn chi phí {cost_floor(kv):.3f})")
            continue
        q_h = avg(
            lambda s, b=b_hot, k=kv: simulate_pruning(
                make_token_field(seed=s, drift=0.3), "hotswap", b,
                estimate="group", kv_frac=k, seed=s,
            )
        )
        print(f"  kv={kv:.3f}: hotswap/group(b={b_hot:.3f}) {fmt(*q_h)}")

print("\n== 3. Chất lượng bộ ước lượng token cold (b=0,05, drift=0,3) ==")
for name, kw in [
    ("stale", {"estimate": "stale"}),
    ("group", {"estimate": "group"}),
    ("blend gamma=0,25", {"estimate": "blend", "gamma": 0.25}),
    ("blend gamma=0,5", {"estimate": "blend", "gamma": 0.5}),
    ("blend gamma=0,8", {"estimate": "blend", "gamma": 0.8}),
    ("blend gamma=1,0", {"estimate": "blend", "gamma": 1.0}),
    ("perfect", {"estimate": "perfect"}),
]:
    print(name, fmt(*avg(
        lambda s, k=kw: simulate_pruning(
            make_token_field(seed=s, drift=0.3), "hotswap", 0.05, seed=s, **k
        )
    )))

print("\n== 4. Trả tiền khám phá chống bẫy cold (b=0,05, drift=0,3, estimate=group) ==")
for name, kw in [
    ("không khám phá", {}),
    ("probe 1% cold/lớp", {"probe_frac": 0.01}),
    ("probe 2% cold/lớp", {"probe_frac": 0.02}),
    ("probe 5% cold/lớp", {"probe_frac": 0.05}),
    ("refresh dense mỗi 16 lớp", {"refresh_every": 16}),
    ("refresh dense mỗi 8 lớp", {"refresh_every": 8}),
    ("refresh dense mỗi 4 lớp", {"refresh_every": 4}),
]:
    print(name, fmt(*avg(
        lambda s, k=kw: simulate_pruning(
            make_token_field(seed=s, drift=0.3), "hotswap", 0.05,
            estimate="group", seed=s, **k,
        )
    )))

print("\n== 5. Sàn chi phí hotswap theo kv_frac (32 lớp, dense 2 lớp đầu) ==")
for kv in (0.0, 0.01, 0.02, 0.05, 0.10, 1 / 6, 0.25, 0.50):
    print(f"kv={kv:.3f}: sàn cost={cost_floor(kv):.3f} "
          f"(b=0,01 cho cost={(2 + 30 * (0.01 + 0.99 * kv)) / 32:.3f})")
