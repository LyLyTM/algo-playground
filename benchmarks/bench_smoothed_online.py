"""Benchmark smoothed online learning (mô phỏng arXiv:2612.24094), 7 phần.

Chạy: python benchmarks/bench_smoothed_online.py
"""

import math
import random
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from algo_playground.smoothed_online import (
    alternating_amplitude,
    alternating_z,
    best_constant,
    chase_path,
    dp_oracle,
    ew_movement_path,
    ew_static_path,
    hitting,
    jump_height,
    jump_z,
    lazy_path,
    loglog_slope,
    make_grid,
    ogd_prox_path,
    path_cost,
    path_length,
    piecewise_z,
    quad_switch_decay,
    rademacher_z,
    ramp_z,
    regret,
    stay_path,
)

LEVELS = [0.0, 1.5, -1.0, 0.8, -0.5, 1.2]


def part1_oracle_limits():
    print("== 1. Oracle DP: c=0 minimizer từng vòng, c lớn hằng số ==")
    z = piecewise_z(LEVELS, 100, sigma=0.3, seed=1)
    grid = make_grid(-2.5, 2.5, 101)
    for c in (0.0, 0.05, 0.1, 0.3, 1.0, 3.0, 10.0, 100.0):
        path, cost = dp_oracle(z, grid, a=1.0, c=c, x0=0.0)
        hit = sum(hitting(x, zt) for x, zt in zip(path, z))
        print(f"  c={c:<6} cost={cost:8.2f} hitting={hit:8.2f} "
              f"quãng đường={path_length(path, 0.0):8.2f}")
    x_star, static = best_constant(z, 1.0, 0.3, "quad", 0.0)
    print(f"  comparator tĩnh tối ưu x={x_star:.3f} cost={static:.2f}")


def part2_dead_zone():
    print("== 2. Vùng chết dao động +-d (a=1, c=0.25, ngưỡng 2c/a=0.5) ==")
    grid = make_grid(-2.0, 2.0, 161)
    for d in (0.1, 0.3, 0.5, 0.8, 1.2):
        z = alternating_z(d, 200)
        path, cost = dp_oracle(z, grid, a=1.0, c=0.25, x0=0.0)
        amp = max(abs(x) for x in path[50:150])
        print(f"  d={d}: biên độ oracle={amp:.3f} "
              f"(công thức {alternating_amplitude(d, 1.0, 0.25):.3f}) "
              f"cost/vòng={cost / 200:.4f} "
              f"stay={path_cost(stay_path(z), z, 1.0, 0.25, x0=0.0) / 200:.4f} "
              f"chase={path_cost(chase_path(z), z, 1.0, 0.25, x0=0.0) / 200:.4f}")


def part3_ramp_jump():
    print("== 3. Ramp không trễ; nhảy một lần co chiều cao; switching quad trải ==")
    z = ramp_z(0.05, 100)
    grid = make_grid(-1.0, 6.0, 701)
    path, _ = dp_oracle(z, grid, a=1.0, c=0.5, x0=0.0)
    interior = max(abs(x - zt) for x, zt in zip(path[5:-5], z[5:-5]))
    print(f"  ramp v=0.05 c=0.5: |x-z| interior max={interior:.2e}, "
          f"lệch cuối chân trời={[round(x - zt, 3) for x, zt in zip(path[-4:], z[-4:])]}")
    grid = make_grid(-0.5, 1.5, 401)
    for d in (0.005, 0.015, 0.1, 0.5, 1.0):
        z = jump_z(d, 50, 50)
        path, cost = dp_oracle(z, grid, a=1.0, c=0.5, x0=0.0)
        print(f"  nhảy D={d}: chiều cao={max(path):.4f} "
              f"(công thức {jump_height(d, 1.0, 0.5, 50):.4f}) cost={cost:.4f} "
              f"stay={path_cost(stay_path(z), z, 1.0, 0.5, x0=0.0):.4f}")
    z = jump_z(1.0, 5, 80)
    for s in (1.0, 10.0, 100.0):
        path, _ = dp_oracle(z, grid, a=1.0, c=s, x0=0.0, switch="quad")
        r = quad_switch_decay(1.0, s)
        print(f"  switching quad s={s}: r={r:.3f} tau={-1 / math.log(r):.2f} "
              f"(sqrt(s/a)={math.sqrt(s):.1f}) x 6 vòng sau nhảy="
              f"{[round(x, 3) for x in path[5:11]]}")


def part4_piecewise_algorithms():
    print("== 4. Piecewise có nhiễu: chase/stay/EW/OGD/lazy vs oracle ==")
    z = piecewise_z(LEVELS, 100, sigma=0.3, seed=1)
    grid = make_grid(-2.5, 2.5, 51)
    _, dyn = dp_oracle(z, grid, a=1.0, c=0.3, x0=0.0)
    _, static = best_constant(z, 1.0, 0.3, "quad", 0.0)
    print(f"  oracle động={dyn:.2f} tĩnh={static:.2f} "
          f"chase={path_cost(chase_path(z), z, 1.0, 0.3, x0=0.0):.2f} "
          f"stay={path_cost(stay_path(z), z, 1.0, 0.3, x0=0.0):.2f}")
    for eta in (2, 8, 20, 50, 100, 200):
        row = [round(path_cost(ew_movement_path(z, grid, eta, c_hat=ch),
                               z, 1.0, 0.3, x0=0.0), 1)
               for ch in (0.0, 0.3, 1.0, 3.0)]
        print(f"  EW-di chuyển eta={eta:<4} cost theo c_hat[0,0.3,1,3]={row}")
    for eta in (0.2, 0.5, 1.0, 2.0):
        path = ogd_prox_path(z, eta, a=1.0, c_hat=0.3)
        print(f"  OGD-prox eta={eta}: cost={path_cost(path, z, 1.0, 0.3, x0=0.0):.2f}")
    for th in (0.3, 1.0, 3.0, 10.0):
        path = lazy_path(z, th)
        print(f"  lazy ngưỡng={th}: cost={path_cost(path, z, 1.0, 0.3, x0=0.0):.2f} "
              f"quãng đường={path_length(path, 0.0):.1f}")


def part5_regret_scaling():
    print("== 5. Thang regret tĩnh: quadratic (strongly convex) vs absolute ==")
    grid = make_grid(-1.5, 1.5, 31)
    ts = [250, 1000, 4000, 16000]
    for loss, eta_of_t in (("quad", lambda t: 0.2),
                           ("quad", lambda t: 0.5),
                           ("abs", lambda t: 2.0 / math.sqrt(t)),
                           ("abs", lambda t: 0.05)):
        regs = []
        for t in ts:
            z = rademacher_z(t, seed=3)
            path = ew_static_path(z, grid, eta=eta_of_t(t), loss=loss)
            regs.append(regret(path, z, 1.0, 0.0, loss, 0.0))
        label = "eta=0.2" if loss == "quad" and eta_of_t(1) == 0.2 else \
            "eta=0.5" if loss == "quad" else \
            "eta=2/sqrt(T)" if eta_of_t(100) == 0.2 else "eta=0.05"
        print(f"  {loss} {label}: regret={[round(r, 2) for r in regs]} "
              f"dốc log-log={loglog_slope(ts, regs):.3f}")


def part6_rademacher_switching():
    print("== 6. Rademacher + switching c=0.3: ai cũng thua đứng yên? ==")
    z = rademacher_z(2000, seed=3)
    grid = make_grid(-1.5, 1.5, 31)
    _, dyn = dp_oracle(z, grid, a=1.0, c=0.3, x0=0.0)
    print(f"  oracle động (hậu nghiệm)={dyn:.1f} "
          f"stay={path_cost(stay_path(z), z, 1.0, 0.3, x0=0.0):.1f} "
          f"chase={path_cost(chase_path(z), z, 1.0, 0.3, x0=0.0):.1f}")
    for eta in (1, 4, 20, 100):
        row = [round(path_cost(ew_movement_path(z, grid, eta, c_hat=ch),
                               z, 1.0, 0.3, x0=0.0), 1)
               for ch in (0.3, 1.0)]
        print(f"  EW-di chuyển eta={eta:<4} cost c_hat[0.3,1]={row}")
    for eta in (0.05, 0.1, 0.2):
        row = [round(path_cost(ogd_prox_path(z, eta, c_hat=ch),
                               z, 1.0, 0.3, x0=0.0), 1)
               for ch in (0.0, 0.3, 1.0)]
        print(f"  OGD-prox eta={eta} cost c_hat[0,0.3,1]={row}")


def part7_dynamic_regret_vs_path():
    print("== 7. Dynamic regret theo độ dài đường comparator P_T ==")
    grid = make_grid(-2.5, 2.5, 51)
    ps, reg_ew, reg_chase = [], [], []
    for seg in (400, 200, 100, 50, 25, 10):
        nseg = 2400 // seg
        levels = [1.5 if i % 2 else -1.5 for i in range(nseg)]
        z = piecewise_z(levels, seg, sigma=0.0)
        oracle_path, dyn = dp_oracle(z, grid, a=1.0, c=0.3, x0=0.0)
        p_t = path_length(oracle_path, 0.0)
        ew = ew_movement_path(z, grid, 100.0, c_hat=1.0)
        r_ew = path_cost(ew, z, 1.0, 0.3, x0=0.0) - dyn
        r_chase = path_cost(chase_path(z), z, 1.0, 0.3, x0=0.0) - dyn
        ps.append(p_t)
        reg_ew.append(r_ew)
        reg_chase.append(r_chase)
        print(f"  đoạn={seg:<4} P_oracle={p_t:7.1f} dyn={dyn:7.1f} "
              f"regret EW={r_ew:8.1f} chase={r_chase:8.1f}")
    print(f"  dốc log-log regret theo P: EW={loglog_slope(ps, reg_ew):.3f} "
          f"chase={loglog_slope(ps, reg_chase):.3f} "
          f"(paper: bound T^(1/3) P^(2/3) với tuning theo P_T)")
    rng = random.Random(7)
    for seg in (400, 100, 25):
        nseg = 2400 // seg
        levels = [rng.uniform(-1.5, 1.5) for _ in range(nseg)]
        z = piecewise_z(levels, seg, sigma=0.3, seed=5)
        oracle_path, dyn = dp_oracle(z, grid, a=1.0, c=0.3, x0=0.0)
        ew = ew_movement_path(z, grid, 100.0, c_hat=1.0)
        ogd = ogd_prox_path(z, 0.5, a=1.0, c_hat=0.3)
        print(f"  có nhiễu đoạn={seg:<4} P_oracle={path_length(oracle_path, 0.0):7.1f} "
              f"dyn={dyn:7.1f} regret EW={path_cost(ew, z, 1.0, 0.3, x0=0.0) - dyn:7.1f} "
              f"OGD={path_cost(ogd, z, 1.0, 0.3, x0=0.0) - dyn:7.1f}")


if __name__ == "__main__":
    part1_oracle_limits()
    part2_dead_zone()
    part3_ramp_jump()
    part4_piecewise_algorithms()
    part5_regret_scaling()
    part6_rademacher_switching()
    part7_dynamic_regret_vs_path()
