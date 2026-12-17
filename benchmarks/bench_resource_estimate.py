"""Benchmark ước lượng tài nguyên ba mức estimate/analyze/track.

Chạy: python benchmarks/bench_resource_estimate.py
"""

import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from algo_playground.resource_estimate import (
    Call, Choice, Gates, Par, Repeat, Seq, analyze, ancilla_need, estimate,
    estimate_program, make_chain_registry, make_demo_registry, pareto_frontier,
    peephole, program_scalar_bounds, rus_quantile, rus_tail, scalar_cost,
    scalar_reachable, synthesis_t_total, track_program,
)

W = {"T": 10.0, "CNOT": 1.0, "H": 0.1, "RZ": 5.0}
reg = make_demo_registry()

print("== 1. Estimate DP vs analyze mở rộng đầy đủ (chia sẻ subcircuit) ==")
for depth in (5, 10, 15, 20, 25):
    chain = make_chain_registry(depth)
    t0 = time.perf_counter()
    est = estimate(chain, f"op{depth}", {"T": 1})
    t_est = time.perf_counter() - t0
    ana = analyze(chain, f"op{depth}", est.choices)
    print(f"depth={depth:2d} estimate thăm {est.ops_visited:3d} op "
          f"({t_est * 1e3:.2f} ms), analyze mở {ana.nodes_expanded:,} node, "
          f"T={ana.counts['T']:,}")

print("\n== 2. Trọng số vô hướng hóa lật đường phân rã ==")
for w_t in (0.05, 0.2, 0.5, 1.0, 3.0, 10.0):
    est = estimate(reg, "workload", {"T": w_t, "CNOT": 1, "H": 0.1, "RZ": 5})
    print(f"w_T={w_t:5.2f} workload={est.choices['workload']:8s} "
          f"toffoli={est.choices['toffoli']:10s} T={est.counts['T']:5d} "
          f"CNOT={est.counts['CNOT']:5d} H={est.counts['H']}")
base = estimate(reg, "workload", W)
forced = estimate(reg, "workload", W, forced={"toffoli": "cnot-light"})
print(f"ép toffoli=cnot-light: T {base.counts['T']}->{forced.counts['T']} "
      f"(+{forced.counts['T'] - base.counts['T']}), "
      f"CNOT {base.counts['CNOT']}->{forced.counts['CNOT']} "
      f"({forced.counts['CNOT'] - base.counts['CNOT']:+d})")

print("\n== 3. Frontier Pareto và điểm non-convex mù vô hướng hóa ==")
frontier = pareto_frontier(reg, "workload")
print(f"workload: {len(frontier)} điểm Pareto, "
      f"T {min(p['T'] for p in frontier)}..{max(p['T'] for p in frontier)}, "
      f"CNOT {min(p['CNOT'] for p in frontier)}..{max(p['CNOT'] for p in frontier)}")
toy = pareto_frontier(reg, "pareto-op")
reach = scalar_reachable(toy, "T", "CNOT")
print(f"pareto-op: frontier {toy}, chạm được bằng trọng số: {len(reach)}/3 "
      f"(điểm giữa T=40/CNOT=70 không trọng số nào chọn)")

print("\n== 4. Ngân sách ancilla: estimate lạc quan vs khả thi ==")
for budget in (None, 8, 7, 4, 3, 2, 1, 0):
    est = estimate(reg, "workload", W, ancilla_budget=budget)
    print(f"budget={str(budget):4s} adder={est.choices['adder']:9s} "
          f"mcx8={est.choices['mcx8']:6s} toffoli={est.choices['toffoli']:10s} "
          f"T={est.counts['T']:5d} CNOT={est.counts['CNOT']:5d} "
          f"cost={scalar_cost(est.counts, W):9.1f}")
par = Par([Call("mcx8")] * 4)
print(f"4x mcx8 song song: ancilla thật {ancilla_need(par, reg, W)}, "
      f"giả định tuần tự {ancilla_need(par, reg, W, assume_sequential=True)}")

print("\n== 5. Track vs estimate danh nghĩa: RUS + rẽ nhánh hiếm đắt ==")
prog = Seq([Call("adder"),
            Repeat(Call("toffoli"), nominal=10, success_p=0.1),
            Choice(0.05, Seq([Call("mcx8")] * 10), Seq([]))])
est_cost = scalar_cost(estimate_program(prog, reg, W), W)
lo, hi = program_scalar_bounds(prog, reg, W)
rng = random.Random(2)
costs = sorted(scalar_cost(track_program(prog, reg, W, rng), W)
               for _ in range(4000))
print(f"estimate danh nghĩa {est_cost:.1f}, bounds [{lo:.1f}, {hi}]")
print(f"track 4000 mẫu: mean {sum(costs) / len(costs):.1f} "
      f"p50 {costs[2000]:.1f} p95 {costs[3800]:.1f} p99 {costs[3960]:.1f} "
      f"max {costs[-1]:.1f}")
print(f"P(track > estimate) = {sum(c > est_cost for c in costs) / len(costs):.3f}, "
      f"P(track > 2x estimate) = {sum(c > 2 * est_cost for c in costs) / len(costs):.3f}")
print(f"RUS p=0.1: mean 10 vòng, P(>20) = {rus_tail(0.1, 20):.4f}, "
      f"phân vị 99% = {rus_quantile(0.1, 0.99)} vòng")

print("\n== 6. Hủy cổng kề nhau: estimate đếm thô vs track peephole ==")
rng = random.Random(1)
styles = {
    "ngẫu nhiên 5 loại/4 qubit": [(rng.choice(["H", "X", "S", "T", "CNOT"]),
                                   (rng.randint(0, 3),)) for _ in range(1000)],
    "H,H lặp": [("H", (0,)), ("H", (0,))] * 500,
    "RZ(0.01) x1000 cùng qubit": [("RZ", (0,), 0.01)] * 1000,
    "T x1000 cùng qubit": [("T", (0,))] * 1000,
}
for name, toks in styles.items():
    print(f"{name:28s} estimate {len(toks):5d} cổng -> track {len(peephole(toks)):5d}")

print("\n== 7. Ngân sách lỗi tổng hợp rotation ==")
for n in (1, 10, 100, 1000, 10000):
    naive = synthesis_t_total(n, 1e-6, "naive")
    split = synthesis_t_total(n, 1e-6, "split")
    print(f"n={n:6d} naive {naive:8,} T, chia ngân sách {split:8,} T "
          f"(thiếu {split - naive:,}, {100 * (split - naive) / split:.1f}%)")
