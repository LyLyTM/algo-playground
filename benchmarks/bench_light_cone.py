"""Benchmark Light-Cone Monte Carlo (mô phỏng arXiv:2612.26150).
Chạy: python benchmarks/bench_light_cone.py"""

import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from algo_playground.light_cone import (
    MPParams,
    cache_error,
    commit_batch,
    cone_cost,
    cross_term,
    cycle_graph,
    evaluate_edit,
    forward,
    full_cost,
    grid_graph,
    run_chain,
    stationary_report,
    summary,
    sweep_costs,
    sweep_time,
)

rng = random.Random(7)

print("== 1. Ngưỡng giao thoa 2L: lỗi cache sau merge hai chỉnh sửa theo khoảng cách ==")
for layers in (1, 2, 3, 4):
    adj = cycle_graph(90)
    x = [rng.gauss(0, 1) for _ in range(90)]
    params = MPParams(layers=layers)
    cache = forward(adj, x, params)
    row = []
    for dist in range(1, 2 * layers + 3):
        edits = [(40, x[40] + 1.3), (40 + dist, x[40 + dist] - 1.1)]
        result = commit_batch(adj, x, cache, edits, [0, 1], params)
        err = cache_error(result.new_cache, forward(adj, result.new_x, params))
        row.append(f"d={dist}:{err:.2e}")
    print(f"  L={layers} (2L={2 * layers}) " + "  ".join(row))

print("== 2. Chi phí nón vs forward đầy đủ (node-layer) ==")
for layers in (1, 2, 4, 8):
    n = {1: 960, 2: 960, 4: 936, 8: 1020}[layers]
    costs = sweep_costs(n, layers)
    print(f"  L={layers} n={n}: nón={costs['cone_cost']} full={costs['full_cost']} "
          f"({costs['full_cost'] / costs['cone_cost']:.0f}x/đề xuất) "
          f"batch tối đa={costs['batch_size']} batch/lượt quét={costs['batches_per_sweep']} "
          f"work quét cục bộ={costs['work_local']} full={costs['work_full']} "
          f"depth light={costs['depth_light_cone']} seq={costs['depth_sequential_local']} "
          f"readout tuần tự={costs['readout_steps']} bước vô hướng")
adj = grid_graph(31, 31)
for layers in (1, 2, 3, 4, 6):
    print(f"  lưới 31x31 L={layers}: nón tâm={cone_cost(adj, 15 * 31 + 15, layers)} "
          f"full={full_cost(31 * 31, layers)}")

print("== 3. Thời gian một lượt quét theo số bộ xử lý P (đơn vị node-layer, n=960, L=2) ==")
for processors in (1, 8, 32, 128, 512, 4096):
    light = sweep_time(960, 2, processors, "light_cone")
    seq = sweep_time(960, 2, processors, "sequential_local")
    full = sweep_time(960, 2, processors, "full")
    print(f"  P={processors:5d} light_cone={light:7d} sequential_local={seq:7d} "
          f"full={full:8d}  light nhanh hơn seq {seq / light:.1f}x")

print("== 4. Readout phi tuyến: số hạng chéo và phân phối dừng (chu trình 9 spin, batch spacing 3, beta=1) ==")
adj = cycle_graph(60)
rng2 = random.Random(0)
x = [rng2.gauss(0, 1) for _ in range(60)]
params = MPParams(layers=2, kappa=0.02)
cache = forward(adj, x, params)
e1 = evaluate_edit(adj, cache, 10, -x[10], params)
e2 = evaluate_edit(adj, cache, 30, -x[30], params)
print(f"  hai chỉnh sửa rời nhau d1={e1.delta_summary:.3f} d2={e2.delta_summary:.3f}: "
      f"số hạng chéo kappa*d1*d2 = {cross_term(e1.delta_summary, e2.delta_summary, 0.02):.4f} "
      f"(kappa=0,02), {cross_term(e1.delta_summary, e2.delta_summary, 0.1):.4f} (kappa=0,1)")
for kappa in (0.0, 0.02, 0.05, 0.1, 0.2, 0.3):
    p = MPParams(layers=1, kappa=kappa)
    seq = stationary_report(9, 3, p, beta=1.0, mode="sequential", iterations=250)
    ind = stationary_report(9, 3, p, beta=1.0, mode="independent", iterations=250)
    joint = stationary_report(9, 3, p, beta=1.0, mode="joint", iterations=250)
    print(f"  kappa={kappa:.2f} TV sequential={seq.tv_distance:.2e} "
          f"independent={ind.tv_distance:.4f} joint={joint.tv_distance:.4f} "
          f"meanE ind={ind.mean_energy:.3f} Boltzmann={ind.boltzmann_mean_energy:.3f}")

print("== 5. Chuỗi Metropolis n=100, L=2, 30 lượt quét, cùng seed (quỹ đạo phải trùng) ==")
for mode in ("light_cone", "sequential_local", "full"):
    r = run_chain(100, MPParams(layers=2, kappa=0.02), beta=1.0, sweeps=30,
                  mode=mode, seed=3)
    print(f"  {mode:18s} chấp nhận {r.accepted}/{r.proposals} work={r.eval_work} "
          f"depth={r.depth} readout={r.readout_steps} meanE={r.mean_energy:.3f} "
          f"lỗi cache max={r.max_cache_error:.1e}")

print("== 6. Nới ngưỡng spacing (L=2, ngưỡng đúng 5) và refresh: n=120, 20 lượt quét ==")
for spacing in (5, 4, 3, 2):
    for refresh in (None, 10, 2):
        r = run_chain(120, MPParams(layers=2, kappa=0.02), beta=1.0, sweeps=20,
                      seed=3, spacing=spacing, refresh_every=refresh)
        print(f"  spacing={spacing} refresh={str(refresh):4s} chấp nhận {r.accepted}/{r.proposals} "
              f"meanE tự báo={r.mean_energy:.3f} meanE thật={r.mean_true_energy:.3f} "
              f"lỗi cache max={r.max_cache_error:.3f} work={r.eval_work} depth={r.depth}")
