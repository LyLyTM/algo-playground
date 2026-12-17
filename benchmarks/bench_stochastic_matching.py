"""Benchmark stochastic matching (arXiv:2612.26918): ngân sách Theta(1/p).

Chạy: python benchmarks/bench_stochastic_matching.py
"""

import math
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from algo_playground.stochastic_matching import (  # noqa: E402
    BipartiteInstance,
    bridge_instance,
    conditional_use_probability,
    greedy_marginal,
    mean_sampled_ratio,
    optimal_query,
    random_instance,
    star_budget_for_ratio,
    star_ratio,
    top_p,
    top_w,
    top_wp,
    weighted_trap_instance,
)


def section(title):
    print(f"\n== {title} ==")


def main():
    section("1. Sao: cận dưới Omega(1/p) dạng đóng")
    for p in (0.5, 0.2, 0.1, 0.05, 0.02, 0.01):
        b95 = star_budget_for_ratio(p, 0.95)
        print(f"p={p:<5} b=3 cố định: tỉ lệ {star_ratio(10000, p, 3):.4f} | "
              f"b=ceil(3/p)={math.ceil(3 / p):>3}: "
              f"{star_ratio(10000, p, math.ceil(3 / p)):.4f} | "
              f"b cho 95%: {b95:>3} (b*p={b95 * p:.2f}, ln20={math.log(20):.2f})")

    section("2. Đồ thị nhỏ chính xác: hợp mẫu vs heuristic theo điểm")
    for p in (0.05, 0.1, 0.2, 0.4):
        g = random_instance(10, 18, p=p, seed=1)
        line = f"p={p} E[opt]={g.expected_optimum():.3f} hợp mẫu: "
        for r in (2, 5, 13, 34):
            s = mean_sampled_ratio(g, r, trials=60, seed=7)
            line += (f"r{r}:{s['ratio']:.3f}"
                     f"(bậc {s['max_degree']:.1f},|Q| {s['size']:.1f}) ")
        print(line)
        for name, fn in (("top_p", top_p), ("top_w", top_w),
                         ("top_wp", top_wp), ("greedy_marg", greedy_marginal)):
            print(f"   {name:<12} " + " ".join(
                f"b{b}:{g.ratio(fn(g, b)):.3f}" for b in (1, 2, 3, 5)))

    section("3. K_{n,n} Monte Carlo: tỉ lệ sụp theo r*p")
    for n, p in ((8, 0.05), (8, 0.1), (8, 0.2), (12, 0.05), (12, 0.1)):
        inst = BipartiteInstance.random(n, p=p, seed=1)
        rng = random.Random(42)
        evals = [inst.sample_present(rng) for _ in range(200)]
        opt = inst.optimum_mc(evals)
        line = f"K{n} p={p} E[opt]~{opt:.2f}: "
        for r in (4, 8, 16, 32, 64):
            ratios, degs = [], []
            for _ in range(20):
                q = inst.sampled_union_query(r, rng)
                ratios.append(inst.evaluate(q, evals) / opt)
                rows, cols = inst.query_degrees(q)
                degs.append(max(rows + cols))
            line += (f"r{r}(rp={r * p:.2f}):{sum(ratios) / 20:.3f}"
                     f"/bậc{sum(degs) / 20:.1f} ")
        print(line)
        print("   greedy_wp: " + " ".join(
            f"b{b}:{inst.evaluate(inst.greedy_query(b, lambda i, j: inst.w[i][j] * inst.p[i][j]), evals) / opt:.3f}"
            for b in (2, 4, 6)))

    section("4. Cạnh cầu nặng hiếm: 1/p nằm ở cạnh hiếm nhất")
    g, bi = bridge_instance()
    print(f"E[opt]={g.expected_optimum():.4f}, "
          f"P(opt dùng cầu | cầu xuất hiện)="
          f"{conditional_use_probability(g, bi):.3f}, "
          f"trần không cầu={g.ratio(((1 << g.m) - 1) ^ (1 << bi)):.4f}")
    for r in (1, 5, 10, 20, 40, 60):
        s = mean_sampled_ratio(g, r, trials=300, seed=3)
        print(f"hợp mẫu r={r:>2}: tỉ lệ {s['ratio']:.4f} "
              f"bậc tối đa TB {s['max_degree']:.2f} |Q| {s['size']:.2f} "
              f"(P(cầu được truy vấn)={1 - 0.95 ** r:.3f})")
    for name, fn in (("top_p", top_p), ("top_wp", top_wp),
                     ("top_w", top_w), ("greedy_marg", greedy_marginal)):
        print(f"{name:<12} " + " ".join(
            f"b{b}:{g.ratio(fn(g, b)):.4f}"
            f"{'+cầu' if fn(g, b) >> bi & 1 else '-cầu'}" for b in (1, 2)))
    print(f"tối ưu vét cạn: b1 {optimal_query(g, 1)[1]:.4f} "
          f"b2 {optimal_query(g, 2)[1]:.4f}")

    section("5. Bẫy trọng số: cạnh nặng hiếm quanh một đỉnh")
    g = weighted_trap_instance()
    print(f"E[opt]={g.expected_optimum():.4f}")
    for name, fn in (("top_p", top_p), ("top_wp", top_wp),
                     ("greedy_marg", greedy_marginal)):
        print(f"{name:<12} " + " ".join(
            f"b{b}:{g.ratio(fn(g, b)):.4f}" for b in (1, 2, 3)))
    for r in (1, 5, 20, 60):
        s = mean_sampled_ratio(g, r, trials=300, seed=5)
        print(f"hợp mẫu r={r:>2}: tỉ lệ {s['ratio']:.4f} "
              f"bậc tối đa TB {s['max_degree']:.2f}")

    section("6. Lệch mô hình p_hat: đều hóa/hoán vị sụp, phóng đại vô hại")
    g = random_instance(10, 18, p=0.15, seed=2, p_spread=1.0)
    rng = random.Random(0)
    perm = [e.p for e in g.edges]
    rng.shuffle(perm)
    cases = (("p thật", None), ("đều 0,15", [0.15] * g.m),
             ("hoán vị", perm), ("p/2", [e.p / 2 for e in g.edges]),
             ("2p", [min(0.99, e.p * 2) for e in g.edges]),
             ("sqrt(p)", [e.p ** 0.5 for e in g.edges]))
    for name, ph in cases:
        line = f"{name:<10} "
        for r in (4, 12):
            s = mean_sampled_ratio(g, r, trials=100, seed=11, p_hat=ph)
            line += f"r{r}:{s['ratio']:.4f}(|Q| {s['size']:.1f}) "
        print(line)

    section("7. Xác suất dùng có điều kiện và kế toán bậc")
    g = random_instance(8, 14, p=0.2, seed=4)
    cond = [conditional_use_probability(g, i) for i in range(g.m)]
    print("P(opt dùng e | e xuất hiện): min "
          f"{min(cond):.3f} TB {sum(cond) / len(cond):.3f} max {max(cond):.3f}")
    print("P(e vào một matching mẫu) = p_e * P(dùng | xuất hiện) chính xác; "
          f"TB {sum(g.edges[i].p * cond[i] for i in range(g.m)) / g.m:.3f} "
          f"so p TB {sum(e.p for e in g.edges) / g.m:.3f}")
    g = random_instance(10, 18, p=0.2, seed=1)
    for r in (8, 21, 55):
        s = mean_sampled_ratio(g, r, trials=60, seed=7)
        print(f"r={r:>2}: tỉ lệ {s['ratio']:.4f} bậc tối đa TB "
              f"{s['max_degree']:.2f} (trần lý thuyết {r}) |Q| {s['size']:.1f}")


if __name__ == "__main__":
    main()
