"""Benchmark Hegselmann-Krause: freezing time từ tuyến tính tới cubic.

Mô phỏng arXiv:2612.23998. Chạy: python benchmarks/bench_hegselmann_krause.py
"""

import random
import sys
import time
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from algo_playground.hegselmann_krause import (
    bridge,
    build_cubic_chain,
    clusters,
    freeze_time,
    loglog_slope,
    random_gaps,
    random_positions,
    simulate,
    simulate_chain,
    spacing_chain,
    step_async,
    step_exact,
    step_fast,
    step_naive,
    step_weighted,
    tensions,
)


def part1_oracle_and_speed():
    print("== 1. Oracle naive vs two-pointer, chi phí mỗi vòng ==")
    rng = random.Random(1)
    x = sorted(random_gaps(200, 0.1, 1.0, rng))
    err = max(abs(a - b) for a, b in zip(step_fast(x), step_naive(x)))
    print(f"  sai số fast vs naive (n=200): {err:.2e}")
    for n in (500, 2000, 8000):
        x = spacing_chain(n, 0.9)
        t0 = time.perf_counter()
        step_fast(x)
        fast_ms = (time.perf_counter() - t0) * 1000
        if n <= 2000:
            t0 = time.perf_counter()
            step_naive(x)
            naive_ms = (time.perf_counter() - t0) * 1000
            print(f"  n={n}: naive {naive_ms:.1f} ms/vòng, fast {fast_ms:.2f} ms/vòng")
        else:
            print(f"  n={n}: fast {fast_ms:.2f} ms/vòng")


def part2_spacing_chain():
    print("== 2. Chuỗi cách đều: đóng băng tuyến tính theo n ==")
    for s in (0.51, 0.9, 1.0):
        ns = [20, 40, 80, 160]
        ts = [freeze_time(spacing_chain(n, s)) for n in ns]
        print(f"  spacing={s}: t={ts}, slope log-log={loglog_slope(ns, ts):.3f}")


def part3_random_families():
    print("== 3. Họ ngẫu nhiên: gap gần 1 mới chậm, vị trí đều thì nhanh ==")
    for name, gen in [
        ("uniform pos L=20", lambda n, rng: random_positions(n, 20.0, rng)),
        ("uniform pos L=3", lambda n, rng: random_positions(n, 3.0, rng)),
        ("gap U[0,1]", lambda n, rng: random_gaps(n, 0.0, 1.0, rng)),
        ("gap U[0.5,1]", lambda n, rng: random_gaps(n, 0.5, 1.0, rng)),
    ]:
        row = []
        for n in (20, 40, 80):
            rng = random.Random(7)
            ts = [freeze_time(gen(n, rng)) for _ in range(30)]
            row.append(f"n={n}: mean {sum(ts)/len(ts):.1f} max {max(ts)}")
        print(f"  {name}: " + "; ".join(row))


def part4_bridge_and_mass():
    print("== 4. Cầu nối hai cụm: ngưỡng sắc d=2, khối lượng là quán tính ==")
    for d in (1.5, 1.9, 2.0, 2.1):
        row = []
        for m in (1, 5, 10):
            t, final = simulate(bridge(m, d))
            row.append(f"m={m}: t={t} cụm={len(clusters(final))}")
        print(f"  d={d}: " + "; ".join(row))
    for name, prof in [("tăng 1..k", lambda k: [i + 1 for i in range(k)]),
                       ("lũy thừa 2", lambda k: [2 ** i for i in range(k)])]:
        row = []
        for k in (8, 12, 16):
            ms = prof(k)
            x = [i * 0.9 for i in range(k)]
            t, _ = simulate(x, ms)
            row.append(f"k={k} n={sum(ms)} t={t}")
        print(f"  profile {name} spacing 0.9: " + "; ".join(row))


def part5_cubic_chain():
    print("== 5. Chain của paper (C=5): cell settle lần lượt, gap Theta(n^2) ==")
    for q, ms in [(8, (1, 2, 3, 4)), (15, (2, 3))]:
        ns, freezes = [], []
        for m in ms:
            r = simulate_chain(q, m, C=5.0)
            gaps = [b - a for a, b in zip(r["settle"], r["settle"][1:])]
            ns.append(r["n"])
            freezes.append(r["freeze"])
            print(f"  q={q} m={m} n={r['n']} M={r['M']} settle={r['settle']} "
                  f"gap={gaps} freeze={r['freeze']}")
        if len(ms) > 2:
            print(f"  q={q}: slope freeze theo n = {loglog_slope(ns, freezes):.3f}")


def part6_constant_sensitivity():
    print("== 6. Hằng số tip C: C=100 của paper phá cơ chế ở cỡ nhỏ ==")
    for C in (2.0, 5.0, 20.0, 100.0):
        ch = build_cubic_chain(15, 3, C=C)
        x = ch["positions"]
        maxdeg = max(sum(1 for u in x if abs(u - v) <= 1 + 1e-12) - 1 for v in x)
        r = simulate_chain(15, 3, C=C, stop_at_last_settle=True)
        print(f"  C={C:g} n={ch['n']} M={ch['M']} maxdeg đầu={maxdeg} "
              f"settle={r['settle']}")


def part7_tension_and_exact():
    print("== 7. Tension identity, endpoint creep, Fraction, bất đồng bộ ==")
    rng = random.Random(5)
    x = sorted(random_gaps(12, 0.3, 0.9, rng))
    mu = [rng.randint(1, 5) for _ in x]
    F = tensions(x, mu)
    y = step_weighted(x, mu)
    err = 0.0
    for j in range(len(x)):
        sigma = sum(mu[k] for k in range(len(x)) if abs(x[k] - x[j]) <= 1 + 1e-12)
        lhs = (F[j] if j < len(F) else 0.0) - (F[j - 1] if j > 0 else 0.0)
        err = max(err, abs(lhs - mu[j] * sigma * (y[j] - x[j])))
    print(f"  |F_j-F_(j-1) - mu sigma s| max = {err:.2e}")
    r = simulate_chain(8, 3, C=5.0)
    print(f"  endpoint creep đo được {r['endpoint_step_mean']:.3e} so s=q/(M(M+1)) "
          f"= {r['s']:.3e} (tỉ lệ {r['endpoint_step_mean']/r['s']:.3f})")
    x = [Fraction(i, 2) for i in range(9)]
    bits = []
    for _ in range(8):
        bits.append(max(v.denominator.bit_length() for v in x))
        x = step_exact(x)
    print(f"  Fraction spacing 1/2 n=9: bit mẫu số lớn nhất theo vòng {bits}")
    for s in (0.6, 0.9, 1.0):
        x = spacing_chain(40, s)
        sync_t, _ = simulate(x)
        y = sorted(x)
        async_t = None
        for t in range(10000):
            z = step_async(y)
            if max(abs(a - b) for a, b in zip(y, z)) < 1e-12:
                async_t = t
                break
            y = z
        print(f"  spacing {s} n=40: đồng bộ {sync_t} vòng, bất đồng bộ {async_t} lượt quét")


if __name__ == "__main__":
    t0 = time.time()
    part1_oracle_and_speed()
    part2_spacing_chain()
    part3_random_families()
    part4_bridge_and_mass()
    part5_cubic_chain()
    part6_constant_sensitivity()
    part7_tension_and_exact()
    print(f"Tổng thời gian benchmark: {time.time()-t0:.1f} giây")
