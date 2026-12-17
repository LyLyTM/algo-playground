"""Benchmark: exactly-once side effects under crashes.

Reproduce: python benchmarks/bench_exactly_once.py
Deterministic (fixed seeds); read the duplicates/lost/attempts columns.
"""

import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from algo_playground.exactly_once import (  # noqa: E402
    WINDOWS,
    generate_chain,
    generate_layered_dag,
    run_workflow,
)

CONFIGS = [
    ("naive", dict()),
    ("checkpoint", dict()),
    ("ledger + sink thuong, redo", dict(sink_idempotent=False, recovery="redo")),
    ("ledger + sink thuong, skip", dict(sink_idempotent=False, recovery="skip")),
    ("ledger + sink idempotent", dict(sink_idempotent=True)),
]


def strategy_of(label):
    return label.split()[0]


def single_crash_table():
    print("== 1 crash duy nhat tai t10 (chuoi 20 task): trung / mat / attempts ==")
    tasks = generate_chain(20)
    print(f"{'chien luoc':32s} " + " ".join(f"{w:>22s}" for w in WINDOWS))
    for label, kw in CONFIGS:
        cells = []
        for window in WINDOWS:
            m = run_workflow(tasks, strategy_of(label),
                             crash_plan={("t10", window)}, **kw)
            cells.append(f"{m.duplicates:>6d} /{m.lost:>3d} /{m.attempts:>4d}    ")
        print(f"{label:32s} " + " ".join(cells))
    print()


def random_crash_sweep():
    print("== Crash ngau nhien: DAG 50 task (width 5), trung binh 30 seed ==")
    print("   cot: trung / mat / attempts / durable writes")
    tasks = generate_layered_dag(50, width=5, seed=11)
    for prob in (0.01, 0.05, 0.10):
        print(f"-- crash_prob={prob} moi task attempt")
        for label, kw in CONFIGS:
            runs = [run_workflow(tasks, strategy_of(label),
                                 crash_prob=prob, seed=s, **kw)
                    for s in range(30)]
            print(
                f"   {label:32s} "
                f"{statistics.mean(m.duplicates for m in runs):7.2f} /"
                f"{statistics.mean(m.lost for m in runs):6.2f} /"
                f"{statistics.mean(m.attempts for m in runs):8.1f} /"
                f"{statistics.mean(m.durable_writes for m in runs):7.1f}"
            )
    print()


def naive_collapse():
    print("== Naive sup theo do dai workflow (crash_prob=0.02, 20 seed) ==")
    print("   attempts trung binh de hoan thanh; checkpoint/ledger de doi chieu")
    for n in (10, 25, 50, 100, 200):
        tasks = generate_chain(n)
        row = []
        for label, kw in (CONFIGS[0], CONFIGS[1], CONFIGS[4]):
            runs = [run_workflow(tasks, strategy_of(label),
                                 crash_prob=0.02, seed=s, **kw)
                    for s in range(20)]
            row.append(
                f"{label.split()[0]}={statistics.mean(m.attempts for m in runs):9.1f}"
                f" (trung {statistics.mean(m.duplicates for m in runs):8.1f})"
            )
        print(f"   n={n:4d}  " + "   ".join(row))
    print()


def batching_tradeoff():
    print("== Checkpoint theo lo: DAG 200 task, crash_prob=0.05, 30 seed ==")
    tasks = generate_layered_dag(200, width=10, seed=4)
    for every in (1, 2, 5, 10, 25, 50):
        runs = [run_workflow(tasks, "checkpoint", checkpoint_every=every,
                             crash_prob=0.05, seed=s) for s in range(30)]
        print(
            f"   flush moi {every:3d} task: durable writes "
            f"{statistics.mean(m.durable_writes for m in runs):7.1f}, "
            f"trung {statistics.mean(m.duplicates for m in runs):6.2f}, "
            f"attempts {statistics.mean(m.attempts for m in runs):7.1f}"
        )
    runs = [run_workflow(tasks, "ledger", sink_idempotent=True,
                         crash_prob=0.05, seed=s) for s in range(30)]
    print(
        f"   ledger idempotent    : durable writes "
        f"{statistics.mean(m.durable_writes for m in runs):7.1f}, "
        f"trung {statistics.mean(m.duplicates for m in runs):6.2f}, "
        f"attempts {statistics.mean(m.attempts for m in runs):7.1f}"
    )


if __name__ == "__main__":
    single_crash_table()
    random_crash_sweep()
    naive_collapse()
    batching_tradeoff()
