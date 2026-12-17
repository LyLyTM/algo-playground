"""Benchmark xếp hạng tiến độ robot (mô phỏng RoboPRM, arXiv:2612.23627).

Chạy: python benchmarks/bench_robo_prm.py
"""

import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from algo_playground.robo_prm import (
    METHODS,
    closed_loop,
    evaluate,
    evaluate_random,
    make_groups,
    train_scorer,
)


def avg(rows, key):
    return sum(r[key] for r in rows) / len(rows)


def main():
    print("== 1. Chính: 3 seed, train/test 400 nhóm x K=8 ==")
    print(f"{'method':<20}{'pair_acc':>9}{'regret':>9}{'slip':>8}{'utility':>9}  weights(seed0)")
    for m in METHODS:
        rows, w0 = [], None
        for seed in range(3):
            train = make_groups(random.Random(seed), 400, 8)
            test = make_groups(random.Random(1000 + seed), 400, 8)
            w = train_scorer(m, train, seed=seed)
            if seed == 0:
                w0 = w
            rows.append(evaluate(w, test))
        print(f"{m:<20}{avg(rows,'pair_acc'):>9.4f}{avg(rows,'regret'):>9.4f}"
              f"{avg(rows,'slip_rate'):>8.3f}{avg(rows,'utility'):>9.4f}  "
              f"[{w0[0]:.3f}, {w0[1]:.3f}, {w0[2]:.3f}]")
    test = make_groups(random.Random(1000), 400, 8)
    for name, ev in (("oracle", evaluate(None, test)), ("random", evaluate_random(test))):
        print(f"{name:<20}{ev['pair_acc']:>9.4f}{ev['regret']:>9.4f}{ev['slip_rate']:>8.3f}{ev['utility']:>9.4f}")

    print("\n== 2. Trọng số loss ranking trong combined (seed 0) ==")
    train = make_groups(random.Random(0), 400, 8)
    for rw in (0.0, 0.01, 0.05, 0.25, 1.0, 5.0, 25.0):
        w = train_scorer("combined", train, seed=0, rank_weight=rw)
        ev = evaluate(w, test)
        print(f"rank_weight={rw:<6} w=[{w[0]:.3f}, {w[1]:.3f}, {w[2]:.3f}] "
              f"pair={ev['pair_acc']:.4f} regret={ev['regret']:.4f} slip={ev['slip_rate']:.3f}")

    print("\n== 3. Quality quan trọng tới đâu thì local mới thắng (seed 0) ==")
    for qw, sp in ((0.0, 0.0), (0.02, 0.05), (0.08, 0.2), (0.16, 0.4)):
        kw = dict(quality_weight=qw, slip_penalty=sp)
        tr = make_groups(random.Random(0), 400, 8, **kw)
        te = make_groups(random.Random(1000), 400, 8, **kw)
        cells = []
        for m in ("global", "local", "combined"):
            ev = evaluate(train_scorer(m, tr, seed=0), te)
            cells.append(f"{m} pair={ev['pair_acc']:.4f} regret={ev['regret']:.4f}")
        print(f"quality_weight={qw} slip_penalty={sp}: " + " | ".join(cells))

    print("\n== 4. Nhiễu đo alignment (seed 0) ==")
    for noise in (0.0, 0.25, 1.0, 2.0, 4.0):
        kw = dict(alignment_noise=noise)
        tr = make_groups(random.Random(0), 400, 8, **kw)
        te = make_groups(random.Random(1000), 400, 8, **kw)
        cells = []
        for m in ("global", "local", "combined"):
            ev = evaluate(train_scorer(m, tr, seed=0), te)
            cells.append(f"{m} pair={ev['pair_acc']:.4f} regret={ev['regret']:.4f}")
        print(f"alignment_noise={noise}: " + " | ".join(cells))

    print("\n== 5. Best-of-K: regret/utility theo K (scorer train 1 lần, seed 0) ==")
    ws = {m: train_scorer(m, train, seed=0) for m in ("global", "local", "combined")}
    for k in (2, 4, 8, 16, 32, 64):
        te = make_groups(random.Random(7), 300, k)
        cells = " | ".join(
            f"{m} regret={evaluate(w, te)['regret']:.4f} util={evaluate(w, te)['utility']:.4f}"
            for m, w in ws.items())
        print(f"K={k:<3} oracle_util={evaluate(None, te)['utility']:.4f} | {cells}")

    print("\n== 6. Nhiễu ngữ cảnh: train corr(context,quality)=0.6, test đảo dấu ==")
    tr = make_groups(random.Random(0), 400, 8, context_quality_corr=0.6)
    for rho in (0.6, 0.0, -0.6):
        te = make_groups(random.Random(1000), 400, 8, context_quality_corr=rho)
        cells = []
        for m in ("global", "local", "cross_history"):
            w = train_scorer(m, tr, seed=0)
            ev = evaluate(w, te)
            cells.append(f"{m} w_spurious={w[2]:.3f} pair={ev['pair_acc']:.4f} regret={ev['regret']:.4f}")
        print(f"rho_test={rho}: " + " | ".join(cells))

    print("\n== 7. Vòng kín: target=1.1, horizon=16, K=8, 300 episode (seed 0) ==")
    for m in METHODS:
        w = train_scorer(m, train, seed=0)
        r = closed_loop(w, seed=0, episodes=300, target=1.1, horizon=16)
        print(f"{m:<20} success={r['success']:.3f} steps={r['steps']:.2f} slips/ep={r['slips_per_episode']:.3f}")
    r = closed_loop(None, seed=0, episodes=300, target=1.1, horizon=16)
    print(f"{'oracle':<20} success={r['success']:.3f} steps={r['steps']:.2f} slips/ep={r['slips_per_episode']:.3f}")


if __name__ == "__main__":
    main()
