"""Benchmark gốc Dinkelbach trực tuyến cho F1/Jaccard (mô phỏng arXiv:2612.26310).

Chạy: python benchmarks/bench_dinkelbach.py
"""

import math
import random
import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from algo_playground.dinkelbach import (
    DinkelbachRoot,
    FixedThreshold,
    PilotThreshold,
    PluginRoot,
    beta_mixture_dist,
    dinkelbach_root,
    h_value,
    run_stream,
    threshold_stats,
)

RARE = beta_mixture_dist([(0.97, 1, 30), (0.03, 4, 2)])
SEEDS = range(20)


def mean_f1(make, dists, n_seeds=20, **kw):
    return st.mean(run_stream(make(), dists, seed=s, **kw)["f1"] for s in range(n_seeds))


def pop_deficit(make, dist, n, seed):
    """Regret kỳ vọng tích lũy: sum_t [F1* - F1_quần thể(tau_t)]."""
    rng = random.Random(seed)
    cum = dist.cumulative()
    pol = make()
    lam_star = dinkelbach_root(dist)
    tot = 0.0
    for _ in range(n):
        tot += lam_star - threshold_stats(dist, pol.tau)["f1"]
        p = dist.sample_p(rng, cum)
        y = 1 if rng.random() < p else 0
        pol.predict(p)
        pol.observe(p, y)
    return tot


def second_half_f1(make, d1, d2, half, seed):
    rng = random.Random(seed)
    pol = make()
    tp = fp = fn = 0
    for seg, dist in enumerate((d1, d2)):
        cum = dist.cumulative()
        for _ in range(half):
            p = dist.sample_p(rng, cum)
            y = 1 if rng.random() < p else 0
            pred = pol.predict(p)
            if seg == 1:
                tp += pred and y
                fp += pred and not y
                fn += (not pred) and y
            pol.observe(p, y)
    return 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0


print("== 1. Lý thuyết quần thể: ngưỡng F1 tối ưu = F1*/2 ==")
regimes = {
    "cân bằng": beta_mixture_dist([(0.7, 1, 9), (0.3, 5, 2)]),
    "nhiều dương": beta_mixture_dist([(0.4, 1, 4), (0.6, 6, 2)]),
    "hiếm": RARE,
    "rất hiếm": beta_mixture_dist([(0.99, 1, 60), (0.01, 3, 2)]),
    "cực hiếm": beta_mixture_dist([(0.995, 1, 80), (0.005, 3, 2)]),
    "đỉnh gần ngưỡng": beta_mixture_dist([(0.85, 2, 20), (0.15, 3, 6)]),
}
for name, d in regimes.items():
    lam = dinkelbach_root(d)
    print(
        f"  {name:16s} pi={d.pi:.4f} F1*={lam:.4f} tau*={lam/2:.4f} "
        f"F1@0.5={threshold_stats(d, 0.5)['f1']:.4f} "
        f"F1@tất cả={threshold_stats(d, -1)['f1']:.4f} "
        f"pred*={threshold_stats(d, lam/2)['pred_rate']:.3f}"
    )

print("\n== 2. Trực tuyến trên dòng hiếm (n=20.000, 20 seed) ==")
lam = dinkelbach_root(RARE)
policies = {
    "oracle quần thể": lambda: FixedThreshold(lam / 2),
    "cố định 0,5": lambda: FixedThreshold(0.5),
    "dinkelbach c=4": lambda: DinkelbachRoot(c=4.0),
    "dinkelbach c=12": lambda: DinkelbachRoot(c=12.0),
    "dinkelbach dùng p": lambda: DinkelbachRoot(c=4.0, use_y=False),
    "plug-in toàn bộ": lambda: PluginRoot(refresh=100),
    "plug-in cửa sổ 1000": lambda: PluginRoot(window=1000, refresh=100),
    "pilot 500 đóng băng": lambda: PilotThreshold(500),
    "dự đoán tất cả": lambda: FixedThreshold(-1.0),
}
for name, mk in policies.items():
    print(f"  {name:22s} F1={mean_f1(mk, [(RARE, 20000)]):.4f}")

print("\n== 3. Độ cong h'(lambda*) và hệ số bước c ==")
slope = (h_value(RARE, lam + 1e-5) - h_value(RARE, lam - 1e-5)) / 2e-5
print(f"  h'(lambda*) = {slope:.4f} = -(pred* + pi); c tối ưu ~ {1/abs(slope):.1f}")
for c in (0.5, 1, 2, 4, 8, 12, 20, 40):
    err = st.mean(
        abs(run_stream(DinkelbachRoot(c=c), [(RARE, 20000)], seed=s)["lam_final"] - lam)
        for s in range(30)
    )
    print(f"  c={c:5.1f} |lambda-lambda*|={err:.4f}")
for name, mk in [
    ("dinkelbach c=1", lambda: DinkelbachRoot(c=1.0)),
    ("dinkelbach c=12", lambda: DinkelbachRoot(c=12.0)),
    ("plug-in", lambda: PluginRoot(refresh=100)),
    ("cố định 0,5", lambda: FixedThreshold(0.5)),
]:
    d2k = st.mean(pop_deficit(mk, RARE, 2000, s) for s in range(10))
    d20k = st.mean(pop_deficit(mk, RARE, 20000, s) for s in range(10))
    print(f"  regret kỳ vọng tích lũy {name:16s} n=2k: {d2k:8.2f}  n=20k: {d20k:8.2f}")

print("\n== 4. Pilot đóng băng: chỉnh ngưỡng trên ít dương thì quá khớp ==")
for m in (200, 500, 2000, 5000):
    print(f"  pilot m={m:5d} F1={mean_f1(lambda m=m: PilotThreshold(m), [(RARE, 20000)]):.4f}")

print("\n== 5. Lệch hiệu chuẩn q = p^gamma (n=20.000) ==")
for gamma in (0.5, 2.0):
    tr = lambda p, g=gamma: p**g
    print(
        f"  gamma={gamma}: dinkelbach dùng y "
        f"{mean_f1(lambda: DinkelbachRoot(c=4.0), [(RARE, 20000)], score_transform=tr):.4f}, "
        f"dùng q {mean_f1(lambda: DinkelbachRoot(c=4.0, use_y=False), [(RARE, 20000)], score_transform=tr):.4f}, "
        f"plug-in {mean_f1(lambda: PluginRoot(refresh=100), [(RARE, 20000)], score_transform=tr):.4f} "
        f"(oracle {lam:.4f})"
    )

print("\n== 6. Dịch chuyển phân phối giữa dòng (hiếm -> nhiều dương) ==")
rich = regimes["nhiều dương"]
print(f"  lambda* {lam:.3f} -> {dinkelbach_root(rich):.3f}; F1 nửa sau:")
for name, mk in [
    ("dinkelbach c=4 (1/t)", lambda: DinkelbachRoot(c=4.0)),
    ("dinkelbach bước hằng 0,01", lambda: DinkelbachRoot(c=0.01, step="const")),
    ("plug-in toàn bộ", lambda: PluginRoot(refresh=100)),
    ("plug-in cửa sổ 1000", lambda: PluginRoot(window=1000, refresh=100)),
    ("pilot 500", lambda: PilotThreshold(500)),
]:
    f1 = st.mean(second_half_f1(mk, RARE, rich, 10000, s) for s in SEEDS)
    print(f"  {name:28s} F1 nửa sau={f1:.4f}")

print("\n== 7. Khởi tạo lambda0 và chế độ đỉnh gần ngưỡng ==")
for lam0 in (0.05, 0.5, 0.95):
    print(
        f"  lambda0={lam0}: F1 n=5.000 = "
        f"{mean_f1(lambda l0=lam0: DinkelbachRoot(c=12.0, lam0=l0), [(RARE, 5000)]):.4f}"
    )
peaked = regimes["đỉnh gần ngưỡng"]
lam_p = dinkelbach_root(peaked)
for name, mk in [
    ("oracle", lambda: FixedThreshold(lam_p / 2)),
    ("cố định 0,5", lambda: FixedThreshold(0.5)),
    ("dinkelbach c=4", lambda: DinkelbachRoot(c=4.0)),
    ("pilot 500", lambda: PilotThreshold(500)),
]:
    print(f"  đỉnh gần ngưỡng {name:16s} F1={mean_f1(mk, [(peaked, 20000)]):.4f}")
