"""Benchmark suy luận tăng dần vs chạy lại toàn tiền tố (mô phỏng InferGen).

Chạy: python benchmarks/bench_incremental.py
Mô hình đồ chơi d=16, m=8 (step = 384 MAC). Số bước là số đo thật từ
bộ đếm của engine; thời gian chỉ đo ở quy mô vừa vì Python thuần.
"""

import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from algo_playground.incremental import (  # noqa: E402
    FullRecomputeEngine,
    IncrementalEngine,
    SequenceModel,
    checkpoint_cost,
    generate_tokens,
    optimal_checkpoint_interval,
    stale_edit_error,
)


def fmt(x: float) -> str:
    return f"{x:,.1f}".replace(",", " ")


def bench_append() -> None:
    print("== Nối thêm token (append-only): bước tính và bộ nhớ trạng thái ==")
    print(f"{'n':>6} {'full bước':>12} {'incr bước':>10} {'tỉ lệ':>8} "
          f"{'state float k=1':>16} {'k=16':>8} {'không ckpt':>11}")
    model = SequenceModel(dim=16, input_dim=8, seed=0)
    for n in (64, 256, 1024, 4096):
        tokens = generate_tokens(n, 8, seed=1)
        inc = IncrementalEngine(model, checkpoint_every=1)
        for t in tokens:
            inc.append(t)
        inc16 = IncrementalEngine(model, checkpoint_every=16)
        for t in tokens:
            inc16.append(t)
        full_steps = n * (n + 1) // 2  # công thức, kiểm chứng ở test
        print(f"{n:>6} {full_steps:>12,} {inc.stats().steps_computed:>10,} "
              f"{full_steps / n:>7.1f}x {inc.stats().state_floats:>16,} "
              f"{inc16.stats().state_floats:>8,} {0:>11,}")

    # Thời gian thật ở n=256 (full chạy 32.896 bước Python thuần).
    tokens = generate_tokens(256, 8, seed=1)
    for name, eng in (("full", FullRecomputeEngine(model)),
                      ("incremental", IncrementalEngine(model))):
        start = time.perf_counter()
        for t in tokens:
            eng.append(t)
        print(f"  thời gian n=256 {name}: "
              f"{(time.perf_counter() - start) * 1000:.1f} ms "
              f"({eng.stats().steps_computed:,} bước)")


def bench_edit() -> None:
    print("\n== Sửa một token ở vị trí p trong chuỗi n=512: bước phát lại ==")
    print(f"{'p/n':>6} {'k=1':>8} {'k=16':>8} {'không ckpt':>11} "
          f"{'full sửa+chạy lại':>18}")
    model = SequenceModel(dim=16, input_dim=8, seed=0)
    tokens = generate_tokens(512, 8, seed=2)
    new = generate_tokens(1, 8, seed=3)[0]
    for frac in (0.0, 0.25, 0.5, 0.75, 0.99):
        pos = int(frac * 511)
        row = []
        for k in (1, 16, None):
            eng = IncrementalEngine(model, checkpoint_every=k)
            for t in tokens:
                eng.append(t)
            before = eng.stats().steps_computed
            eng.edit(pos, new)
            row.append(eng.stats().steps_computed - before)
        print(f"{frac:>6.2f} {row[0]:>8,} {row[1]:>8,} {row[2]:>11,} "
              f"{512:>18,}")


def bench_branches() -> None:
    print("\n== Rẽ nhánh: n=512, B lần rollback về vị trí ngẫu nhiên rồi "
          "nối 32 token lệch ==")
    print(f"{'k':>6} {'state float':>12} {'replay B=20':>12} "
          f"{'replay B=200':>13} {'replay/nhánh':>13}")
    model = SequenceModel(dim=16, input_dim=8, seed=0)
    tokens = generate_tokens(512, 8, seed=4)
    rng = random.Random(7)
    targets = [rng.randrange(512) for _ in range(200)]
    branch_tokens = generate_tokens(32, 8, seed=5)
    for k in (1, 4, 16, 64, 256, None):
        base = IncrementalEngine(model, checkpoint_every=k)
        for t in tokens:
            base.append(t)
        replay = {}
        for branches in (20, 200):
            total = 0
            for target in targets[:branches]:
                child = base.fork()
                child.rollback(target)
                total += child.stats().replay_steps
                for t in branch_tokens:
                    child.append(t)
            replay[branches] = total
        label = str(k) if k is not None else "không"
        print(f"{label:>6} {base.stats().state_floats:>12,} "
              f"{replay[20]:>12,} {replay[200]:>13,} "
              f"{replay[200] / 200:>13.1f}")

    print("\n  Khoảng checkpoint tối ưu k* = sqrt(2*giá_float*n*d/B):")
    for branches in (5, 50, 500):
        for price in (0.001, 0.01, 0.1):
            k_star = optimal_checkpoint_interval(512, 16, branches, price)
            print(f"    B={branches:>4}, giá float={price:<6} "
                  f"k*={k_star:6.1f}  chi phí mô hình="
                  f"{fmt(checkpoint_cost(512, 16, branches, price, k_star))} bước")


def bench_stale() -> None:
    print("\n== Quên vô hiệu hóa cache: sai số đầu ra cuối theo khoảng cách "
          "từ chỗ sửa (n=120, trung bình 6 seed) ==")
    print(f"{'scale W':>8} " + " ".join(
        f"{'xa ' + str(d):>10}" for d in (0, 5, 10, 20, 40, 119)))
    for scale in (0.5, 1.0, 2.5):
        errs = []
        for dist in (0, 5, 10, 20, 40, 119):
            total = 0.0
            for seed in range(6):
                model = SequenceModel(dim=16, input_dim=8, seed=seed,
                                      scale=scale)
                tokens = generate_tokens(120, 8, seed=100 + seed)
                new = generate_tokens(1, 8, seed=200 + seed)[0]
                total += stale_edit_error(model, tokens, 119 - dist, new)
            errs.append(total / 6)
        print(f"{scale:>8.1f} " + " ".join(f"{e:>10.2e}" for e in errs))


if __name__ == "__main__":
    bench_append()
    bench_edit()
    bench_branches()
    bench_stale()
