"""Benchmark submodular knapsack (mô phỏng arXiv:2612.21633), 7 phần."""

import random
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from algo_playground.submodular_knapsack import (  # noqa: E402
    ONE_MINUS_INV_E,
    CoverageInstance,
    brute_force_optimum,
    density_greedy,
    density_plus_singleton,
    density_trap,
    enumerated_greedy,
    enumeration_trap,
    gain_greedy,
    gain_trap,
    lazy_density_greedy,
    random_instance,
    ratio,
    threshold_greedy,
    tight_cardinality,
)


def part1_traps():
    print("== 1. Ba bẫy dạng đóng ==")
    for name, inst in [
        ("density trap eps=0,01", density_trap()),
        ("gain trap m=10", gain_trap()),
        ("enumeration trap", enumeration_trap()),
    ]:
        opt = brute_force_optimum(inst)
        cells = []
        for label, f in [
            ("density", density_greedy),
            ("gain", gain_greedy),
            ("density+singleton", density_plus_singleton),
            ("enum1", lambda i: enumerated_greedy(i, 1)),
        ]:
            r = f(inst)
            cells.append(f"{label}={ratio(r, opt):.4f} (q={r.queries})")
        print(f"  {name}: OPT={opt.value:.4f} | " + " | ".join(cells))


def part2_tight():
    print("== 2. Instance chặt 1-1/e (unit cost) ==")
    print(f"  1-1/e = {ONE_MINUS_INV_E:.6f}")
    for k in (2, 3, 5, 10, 20, 50):
        inst = tight_cardinality(k)
        r = density_greedy(inst)
        print(
            f"  k={k:2d}: tỉ số greedy={r.value / k:.6f} "
            f"dạng đóng 1-(1-1/k)^k={1 - (1 - 1 / k) ** k:.6f} q={r.queries}"
        )


def part3_random_budget():
    print("== 3. Instance ngẫu nhiên theo tỉ lệ ngân sách (n=16, 40 ca) ==")
    for bf in (0.2, 0.35, 0.5):
        rng = random.Random(7)
        rows = {k: [] for k in ("density", "gain", "d+s", "enum1", "lazy")}
        qs = {k: [] for k in rows}
        for _ in range(40):
            inst = random_instance(rng, n=16, budget_frac=bf)
            opt = brute_force_optimum(inst)
            for name, f in [
                ("density", density_greedy),
                ("gain", gain_greedy),
                ("d+s", density_plus_singleton),
                ("lazy", lazy_density_greedy),
            ]:
                r = f(inst)
                rows[name].append(ratio(r, opt))
                qs[name].append(r.queries)
            r = enumerated_greedy(inst, 1)
            rows["enum1"].append(ratio(r, opt))
            qs["enum1"].append(r.queries)
        print(f"  budget_frac={bf}:")
        for k in rows:
            print(
                f"    {k:8s} mean={statistics.mean(rows[k]):.4f} "
                f"min={min(rows[k]):.4f} q={statistics.mean(qs[k]):.1f}"
            )


def part4_query_scaling():
    print("== 4. Query theo n: density vs lazy; liệt kê seed ==")
    for n in (20, 40, 80, 160):
        rng = random.Random(3)
        inst = random_instance(rng, n=n, universe=120, budget_frac=0.3)
        d = density_greedy(inst)
        lazy = lazy_density_greedy(inst)
        print(
            f"  n={n:3d}: density q={d.queries} lazy q={lazy.queries} "
            f"(chọn giống hệt: {d.chosen == lazy.chosen}, |S|={len(d.chosen)})"
        )
    for n in (12, 16, 20):
        rng = random.Random(3)
        inst = random_instance(rng, n=n, universe=60, budget_frac=0.3)
        q1 = enumerated_greedy(inst, 1).queries
        q2 = enumerated_greedy(inst, 2).queries
        print(f"  enum n={n}: seed1 q={q1} seed2 q={q2} (x{q2 / q1:.1f})")


def part5_threshold():
    print("== 5. Threshold một lượt quét, tau=c*OPT/B (n=16, 40 ca) ==")
    for c in (0.3, 0.5, 0.632, 0.8, 1.0):
        rng = random.Random(5)
        rs, qs = [], []
        for _ in range(40):
            inst = random_instance(rng, n=16, budget_frac=0.35)
            opt = brute_force_optimum(inst)
            r = threshold_greedy(inst, tau=c * opt.value / inst.budget)
            rs.append(ratio(r, opt))
            qs.append(r.queries)
        print(
            f"  c={c}: mean={statistics.mean(rs):.4f} min={min(rs):.4f} "
            f"q={statistics.mean(qs):.1f}"
        )
    rng = random.Random(5)
    rs, qs = [], []
    for _ in range(40):
        inst = random_instance(rng, n=16, budget_frac=0.35)
        opt = brute_force_optimum(inst)
        best, totq = 0.0, 0
        for c in (0.1, 0.2, 0.3, 0.45, 0.632, 0.8, 1.0, 1.3):
            r = threshold_greedy(inst, tau=c * opt.value / inst.budget)
            totq += r.queries
            best = max(best, r.value)
        rs.append(best / opt.value)
        qs.append(totq)
    print(
        f"  lưới 8 tau (đoán OPT): mean={statistics.mean(rs):.4f} "
        f"min={min(rs):.4f} q={statistics.mean(qs):.1f}"
    )
    rng = random.Random(21)
    spreads = []
    for _ in range(30):
        inst = random_instance(rng, n=16, budget_frac=0.35)
        opt = brute_force_optimum(inst)
        vals = []
        for _ in range(8):
            perm = list(range(inst.n))
            rng.shuffle(perm)
            shuffled = CoverageInstance(
                [inst.sets[i] for i in perm],
                inst.weights,
                [inst.costs[i] for i in perm],
                inst.budget,
            )
            vals.append(
                ratio(
                    threshold_greedy(
                        shuffled, tau=ONE_MINUS_INV_E * opt.value / inst.budget
                    ),
                    opt,
                )
            )
        spreads.append(max(vals) - min(vals))
    print(
        f"  nhạy thứ tự quét: spread max-min mean={statistics.mean(spreads):.4f} "
        f"max={max(spreads):.4f}"
    )


def part6_regimes():
    print("== 6. Chế độ instance (n=16, 40 ca) ==")
    for label, kw in [
        ("ngân sách tí hon 0,06", dict(budget_frac=0.06)),
        ("cost lệch 0,05-5", dict(cost_lo=0.05, cost_hi=5.0)),
        ("set thưa 0,05", dict(density=0.05)),
        ("set dày 0,5", dict(density=0.5)),
    ]:
        rng = random.Random(9)
        rows = {k: [] for k in ("density", "gain", "d+s", "enum1")}
        for _ in range(40):
            inst = random_instance(rng, n=16, **kw)
            opt = brute_force_optimum(inst)
            for name, f in [
                ("density", density_greedy),
                ("gain", gain_greedy),
                ("d+s", density_plus_singleton),
            ]:
                rows[name].append(ratio(f(inst), opt))
            rows["enum1"].append(ratio(enumerated_greedy(inst, 1), opt))
        cells = " | ".join(
            f"{k}={statistics.mean(v):.4f}/{min(v):.4f}" for k, v in rows.items()
        )
        print(f"  {label}: mean/min {cells}")


def part7_noise():
    print("== 7. Nhiễu oracle nhân exp(N(0,sigma)), lặp query lấy trung bình ==")
    for noise in (0.0, 0.2, 0.5, 1.0):
        for repeats in (1, 4):
            rng = random.Random(13)
            rs, qs = [], []
            for _ in range(25):
                inst = random_instance(rng, n=16, budget_frac=0.35)
                opt = brute_force_optimum(inst)
                r = density_greedy(inst, noise=noise, rng=rng, repeats=repeats)
                rs.append(ratio(r, opt))
                qs.append(r.queries)
            print(
                f"  sigma={noise} repeats={repeats}: mean={statistics.mean(rs):.4f} "
                f"min={min(rs):.4f} q={statistics.mean(qs):.0f}"
            )


if __name__ == "__main__":
    part1_traps()
    part2_tight()
    part3_random_budget()
    part4_query_scaling()
    part5_threshold()
    part6_regimes()
    part7_noise()
