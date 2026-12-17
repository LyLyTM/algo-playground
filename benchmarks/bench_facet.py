"""Benchmark Facet-style chunk summaries (arXiv:2612.23927 simulation).

Run: python benchmarks/bench_facet.py
"""

import math
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from algo_playground.facet import (
    approx_log_mass,
    approx_output,
    evaluate,
    exact_chunk,
    log_mass_bracket,
    make_scene,
    output_error_bound,
    summarize,
)

BASE = dict(n_chunks=16, chunk_size=32, n_queries=32)
SEEDS = (1, 2, 3)


def avg(policy, scene_kw=None, **eval_kw):
    scene_kw = scene_kw or {}
    reports = [evaluate(make_scene(seed=s, **{**BASE, **scene_kw}), policy, **eval_kw)
               for s in SEEDS]
    n = len(reports)
    return {attr: sum(getattr(r, attr) for r in reports) / n
            for attr in ("output_err", "log_mass_err", "exact_chunks",
                         "ops_per_query", "bound")}


def section1_distance():
    print("== 1. Log-mass / output error vs distance from anchor (1 chunk) ==")
    scene = make_scene(seed=1, **BASE)
    keys, values = scene.chunks[0]
    full = summarize(keys, values, scene.anchor)
    diag = summarize(keys, values, scene.anchor, hess_mode="diag")
    zero = summarize(keys, values, [0.0] * scene.dim)
    rng = random.Random(0)
    print(f"{'dist':>5} {'zero':>9} {'tangent':>9} {'diag':>9} {'full':>9} "
          f"{'bracketW':>9} {'outErr':>9} {'outBound':>9}")
    for dist in (0.05, 0.1, 0.2, 0.4, 0.8, 1.6):
        acc = dict.fromkeys(
            ("zero", "tan", "diag", "full", "width", "out", "bound"), 0.0)
        trials = 200
        for _ in range(trials):
            u = [rng.gauss(0, 1) for _ in range(scene.dim)]
            norm = math.sqrt(sum(x * x for x in u))
            q = [scene.anchor[j] + dist * u[j] / norm for j in range(scene.dim)]
            lm, out = exact_chunk(keys, values, q)
            acc["zero"] += abs(approx_log_mass(zero, q) - lm)
            acc["tan"] += abs(approx_log_mass(full, q, order=1) - lm)
            acc["diag"] += abs(approx_log_mass(diag, q) - lm)
            acc["full"] += abs(approx_log_mass(full, q) - lm)
            lo, hi = log_mass_bracket(full, q)
            acc["width"] += hi - lo
            ao = approx_output(full, q)
            acc["out"] += math.sqrt(sum((a - b) ** 2 for a, b in zip(ao, out)))
            acc["bound"] += output_error_bound(full, q)
        print(f"{dist:5.2f} " + " ".join(
            f"{acc[k] / trials:9.5f}"
            for k in ("zero", "tan", "diag", "full", "width", "out", "bound")))


def section2_policies():
    print("\n== 2. Policies at default geometry (16 chunks x 32, 32 queries, "
          "3 seeds) ==")
    print(f"{'policy':<16} {'outErr':>8} {'lmErr':>8} {'exact':>6} {'ops/q':>8} "
          f"{'bound':>8}")
    for policy, kw in [("exact", {}), ("summary_zero", {}),
                       ("summary_tangent", {}), ("summary_diag", {}),
                       ("summary", {})]:
        r = avg(policy, **kw)
        print(f"{policy:<16} {r['output_err']:8.4f} {r['log_mass_err']:8.4f} "
              f"{r['exact_chunks']:6.1f} {r['ops_per_query']:8.0f} "
              f"{r['bound']:8.4f}")
    print(f"\n{'budget r':>8} {'prune':>8} {'hybrid':>8} {'hybMass':>8} "
          f"{'pruneOps':>9} {'hybOps':>8}")
    for r_ in (0, 2, 4, 8, 12):
        prune = avg("prune", exact_budget=r_) if r_ else None
        hybrid = avg("hybrid", exact_budget=r_)
        mass = avg("hybrid_mass", exact_budget=r_)
        print(f"{r_:8d} "
              f"{prune['output_err'] if prune else float('nan'):8.4f} "
              f"{hybrid['output_err']:8.4f} {mass['output_err']:8.4f} "
              f"{prune['ops_per_query'] if prune else float('nan'):9.0f} "
              f"{hybrid['ops_per_query']:8.0f}")


def section3_spreads():
    print("\n== 3. Query-block spread (anchor staleness) ==")
    print(f"{'qSpread':>8} {'zero':>8} {'tangent':>8} {'diag':>8} {'full':>8} "
          f"{'prune4':>8} {'hybrid4':>8}")
    for qs in (0.05, 0.15, 0.3, 0.6, 1.0):
        row = [avg(p, {"query_spread": qs},
                   **({"exact_budget": 4} if p in ("prune", "hybrid") else {}))
               for p in ("summary_zero", "summary_tangent", "summary_diag",
                         "summary", "prune", "hybrid")]
        print(f"{qs:8.2f} " + " ".join(f"{r['output_err']:8.4f}" for r in row))

    print("\n== 4. Key spread inside chunk (chunk radius) ==")
    print(f"{'kSpread':>8} {'zero':>8} {'tangent':>8} {'diag':>8} {'full':>8} "
          f"{'prune4':>8} {'hybrid4':>8}")
    for ks in (0.1, 0.35, 0.7, 1.2):
        row = [avg(p, {"key_spread": ks},
                   **({"exact_budget": 4} if p in ("prune", "hybrid") else {}))
               for p in ("summary_zero", "summary_tangent", "summary_diag",
                         "summary", "prune", "hybrid")]
        print(f"{ks:8.2f} " + " ".join(f"{r['output_err']:8.4f}" for r in row))


def section5_cost():
    print("\n== 5. Ops per query per chunk: exact vs summary (setup amortized) ==")
    print("exact chunk = m(d+dv); summary = setup/Q + approx, dv=8")
    print(f"{'dim':>4} {'chunk':>6} {'Q':>5} {'exact':>8} {'tangent':>8} "
          f"{'diag':>8} {'full':>8}")
    for dim in (8, 16, 32, 64):
        for chunk_size in (32, 256):
            for n_queries in (32, 256):
                scene = make_scene(seed=1, n_chunks=2, chunk_size=chunk_size,
                                   dim=dim, n_queries=2)
                keys, values = scene.chunks[0]
                exact = chunk_size * (dim + 8)
                cells = []
                for mode in ("none", "diag", "full"):
                    s = summarize(keys, values, scene.anchor, hess_mode=mode)
                    cells.append(s.setup_ops / n_queries + s.approx_ops)
                print(f"{dim:4d} {chunk_size:6d} {n_queries:5d} {exact:8.0f} "
                      + " ".join(f"{c:8.0f}" for c in cells))


def section6_needle_and_bound():
    print("\n== 6. Needle chunk + concentrated mass ==")
    for label, kw in [("needle", {"needle": True}),
                      ("needle qSpread=0.4", {"needle": True,
                                              "query_spread": 0.4}),
                      ("concentrated c=4 q=2", {"center_scale": 4.0,
                                                 "query_scale": 2.0}),
                      ("diffuse c=1 q=1", {"center_scale": 1.0,
                                           "query_scale": 1.0})]:
        zero = avg("summary_zero", kw)
        full = avg("summary", kw)
        prune = avg("prune", kw, exact_budget=4)
        hybrid = avg("hybrid", kw, exact_budget=4)
        mass = avg("hybrid_mass", kw, exact_budget=4)
        print(f"{label:<22} zero={zero['output_err']:.4f} "
              f"full={full['output_err']:.4f} prune4={prune['output_err']:.4f} "
              f"hybrid4={hybrid['output_err']:.4f} "
              f"hybMass4={mass['output_err']:.4f}")

    print("\n== 7. Certified bound as a stopping rule (hybrid tol) ==")
    print(f"{'tol':>8} {'exactChunks':>12} {'outErr':>8} {'ops/q':>8} "
          f"{'boundLeft':>10}")
    for tol in (1.0, 0.1, 0.01, 0.001):
        r = avg("hybrid", tol=tol)
        print(f"{tol:8.3f} {r['exact_chunks']:12.1f} {r['output_err']:8.4f} "
              f"{r['ops_per_query']:8.0f} {r['bound']:10.4f}")
    summary = avg("summary")
    print(f"summary-only reference: outErr={summary['output_err']:.4f} "
          f"bound={summary['bound']:.4f} "
          f"(bound/actual = {summary['bound'] / summary['output_err']:.0f}x)")


if __name__ == "__main__":
    section1_distance()
    section2_policies()
    section3_spreads()
    section5_cost()
    section6_needle_and_bound()
