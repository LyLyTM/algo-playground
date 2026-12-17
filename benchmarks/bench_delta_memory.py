"""Benchmark bộ nhớ liên kết kích thước cố định (mô phỏng Delta-Softmax).

Chạy: python benchmarks/bench_delta_memory.py
Trung bình 10 seed (5 seed cho quét filler dài), dim=64 trừ khi ghi khác.
Mọi cấu hình ma trận có trạng thái đúng 64 số thực bất kể độ dài dòng;
SlotMemory giữ khóa tường minh nên tốn slots*(dim+1) số thực — chỉ làm đối
chứng rời rạc, không cùng ngân sách.
"""

import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from algo_playground.delta_memory import (  # noqa: E402
    MatrixMemory,
    SlotMemory,
    evaluate,
    generate_stream,
)

CATS = ("persistent", "overwritten", "twin", "recent")


def agg(make, seeds=range(1, 11), **gen):
    overall, cats = [], {c: [] for c in CATS}
    for seed in seeds:
        stream = generate_stream(seed=seed, **gen)
        report = evaluate(make(), stream)
        overall.append(report.overall)
        for c in CATS:
            if c in report.accuracy:
                cats[c].append(report.accuracy[c])
    return statistics.mean(overall), {
        c: statistics.mean(v) for c, v in cats.items() if v
    }


def pct(x):
    return f"{100 * x:5.1f}%"


def row(label, make, **gen):
    overall, cats = agg(make, **gen)
    cells = " | ".join(pct(cats.get(c, 0.0)) for c in CATS)
    print(f"{label:34s} | {pct(overall)} | {cells}")


def header(title):
    print(f"\n{title}")
    print(f"{'cấu hình':34s} | {'tổng':>6s} | " + " | ".join(f"{c:>11s}" for c in CATS))


def main():
    base = dict(n_keys=64, dim=64)
    header("== Bảng chính: 64 khóa, dim 64, trạng thái ma trận 64 số thực ==")
    row("additive (linear attention)", lambda: MatrixMemory(64, "additive"), **base)
    row("decay gamma=0.99", lambda: MatrixMemory(64, "decay", gamma=0.99), **base)
    row("delta beta=1.0", lambda: MatrixMemory(64, "delta"), **base)
    row("delta beta=0.5", lambda: MatrixMemory(64, "delta", beta=0.5), **base)
    row(
        "delta_sharp beta=0.5 p=5",
        lambda: MatrixMemory(64, "delta_sharp", beta=0.5, power=5.0),
        **base,
    )
    row("slot 32 tau=0.99 (2080 số thực)", lambda: SlotMemory(32, tau=0.99), **base)
    row("slot 64 tau=0.99 (4160 số thực)", lambda: SlotMemory(64, tau=0.99), **base)

    header("== Quét beta (delta thuần): xóa mạnh <-> giữ fact bền ==")
    for beta in (0.2, 0.3, 0.5, 0.8, 1.0, 1.2):
        row(f"delta beta={beta}", lambda b=beta: MatrixMemory(64, "delta", beta=b), **base)

    header("== Quét power làm sắc kernel (beta=0.5) ==")
    for p in (1, 2, 3, 5, 8):
        row(
            f"delta_sharp p={p}",
            lambda p=p: MatrixMemory(64, "delta_sharp", beta=0.5, power=float(p)),
            **base,
        )

    header("== Tải: số khóa / dim (dim=64) ==")
    for n in (32, 64, 128, 256):
        for label, make in (
            ("additive", lambda: MatrixMemory(64, "additive")),
            ("delta beta=0.5", lambda: MatrixMemory(64, "delta", beta=0.5)),
            (
                "delta_sharp b=0.5 p=5",
                lambda: MatrixMemory(64, "delta_sharp", beta=0.5, power=5.0),
            ),
        ):
            row(f"n={n:3d} {label}", make, n_keys=n, dim=64)

    header("== Độ dài dòng: filler dùng-một-lần (5 seed) ==")
    for filler in (0, 200, 1000):
        for label, make in (
            ("additive", lambda: MatrixMemory(64, "additive")),
            ("decay gamma=0.999", lambda: MatrixMemory(64, "decay", gamma=0.999)),
            ("delta beta=0.5", lambda: MatrixMemory(64, "delta", beta=0.5)),
            (
                "delta_sharp b=0.5 p=5",
                lambda: MatrixMemory(64, "delta_sharp", beta=0.5, power=5.0),
            ),
        ):
            overall, cats = agg(
                make, seeds=range(1, 6), filler_writes=filler, **base
            )
            cells = " | ".join(pct(cats.get(c, 0.0)) for c in CATS)
            print(f"filler={filler:5d} {label:24s} | {pct(overall)} | {cells}")

    header("== Twin gần nhau dần (cos xấp xỉ 1/sqrt(1+noise^2)) ==")
    for noise in (0.15, 0.35, 0.7, 1.5):
        for label, make in (
            ("delta beta=0.5", lambda: MatrixMemory(64, "delta", beta=0.5)),
            (
                "delta_sharp b=0.5 p=5",
                lambda: MatrixMemory(64, "delta_sharp", beta=0.5, power=5.0),
            ),
            ("slot 64 tau=0.9", lambda: SlotMemory(64, tau=0.9)),
        ):
            row(f"noise={noise} {label}", make, twin_noise=noise, **base)


if __name__ == "__main__":
    main()
