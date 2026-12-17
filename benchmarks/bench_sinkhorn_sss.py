"""Benchmark semi-stochastic Sinkhorn (mô phỏng arXiv:2612.24791).

Chạy: python benchmarks/bench_sinkhorn_sss.py
Đơn vị chi phí là đánh giá kernel exp((f+g-C)/eps), không phải vòng lặp.
Lịch sử lỗi biên đo bằng oracle quét toàn bộ, không tính vào chi phí
(phần 7 tính riêng giá của việc kiểm tra dừng thật).
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from algo_playground.sinkhorn_sss import (
    block_sinkhorn,
    evals_to_tol,
    full_sinkhorn,
    make_problem,
    marginals,
    sss_sinkhorn,
)

TOLS = (1e-1, 1e-2, 1e-3, 1e-4, 1e-6)


def fmt(x):
    return f"{x:,}".replace(",", ".") if x is not None else "—"


def main() -> None:
    prob = make_problem(1000, 20, eps=0.05, seed=0)
    full = full_sinkhorn(prob, tol=1e-9)
    block50 = block_sinkhorn(prob, block=50, tol=1e-9, record_every=5)

    print("== 1. Lệch kích thước m=1000, n=20, eps=0.05: evals tới tol ==")
    print("tol        full      block50 cyclic   tỉ lệ")
    for tol in TOLS:
        fe, be = evals_to_tol(full, tol), evals_to_tol(block50, tol)
        print(f"{tol:<10g} {fmt(fe):>9} {fmt(be):>14}   {fe / be:.2f}x")

    print("\n== 2. Cỡ khối (tol 1e-6, gồm lượt quét khởi tạo mn) ==")
    for blk in (5, 10, 25, 50, 100, 200, 500, 1000):
        r = block_sinkhorn(prob, block=blk, tol=1e-6,
                           record_every=max(1, (1000 // blk) // 2))
        print(f"block={blk:<5} bước={r.steps:<6} evals={fmt(r.kernel_evals)}")

    print("\n== 3. Thứ tự khối: cyclic vs random (block=50, tol 1e-6) ==")
    print(f"cyclic        evals={fmt(evals_to_tol(block50, 1e-6))}")
    for seed in (0, 1, 2):
        r = block_sinkhorn(prob, block=50, tol=1e-6, order="random",
                           seed=seed, record_every=10)
        print(f"random seed={seed} evals={fmt(r.kernel_evals)} bước={r.steps}")

    print("\n== 4. Quét eps (m=1000, n=20, tol 1e-6) ==")
    for eps in (0.02, 0.05, 0.1, 0.2):
        p = make_problem(1000, 20, eps=eps, seed=0)
        f = full_sinkhorn(p, tol=1e-6)
        b = block_sinkhorn(p, block=50, tol=1e-6, record_every=10)
        print(f"eps={eps:<5} full={fmt(f.kernel_evals):>10} "
              f"block50={fmt(b.kernel_evals):>10} tỉ lệ={f.kernel_evals / b.kernel_evals:.2f}x")

    print("\n== 5. Cân bằng m=n và biên lệch (tol 1e-6) ==")
    bal = make_problem(200, 200, eps=0.05, seed=1)
    f = full_sinkhorn(bal, tol=1e-6)
    b = block_sinkhorn(bal, block=10, tol=1e-6, record_every=10)
    print(f"m=n=200      full={fmt(f.kernel_evals)} block10={fmt(b.kernel_evals)} "
          f"tỉ lệ={f.kernel_evals / b.kernel_evals:.2f}x")
    skew = make_problem(1000, 20, eps=0.05, seed=0, marginal="skew")
    f = full_sinkhorn(skew, tol=1e-6)
    b = block_sinkhorn(skew, block=50, tol=1e-6, record_every=10)
    print(f"biên skew    full={fmt(f.kernel_evals)} block50={fmt(b.kernel_evals)} "
          f"tỉ lệ={f.kernel_evals / b.kernel_evals:.2f}x")

    print("\n== 6. SSS minibatch ước lượng tổng cột (ngân sách cố định) ==")
    cases = [
        ("b=50 eta=1.0 đều", prob, dict(batch=50, eta=1.0)),
        ("b=50 eta=0.2 đều", prob, dict(batch=50, eta=0.2)),
        ("b=50 eta=0.05 đều", prob, dict(batch=50, eta=0.05)),
        ("b=200 eta=0.1 đều", prob, dict(batch=200, eta=0.1)),
        ("b=50 eta=0.2 không importance", prob,
         dict(batch=50, eta=0.2, importance=False)),
        ("skew b=50 eta=0.2 đều", skew, dict(batch=50, eta=0.2)),
        ("skew b=50 eta=0.2 theo khối lượng", skew,
         dict(batch=50, eta=0.2, sampling="mass")),
    ]
    for name, p, kw in cases:
        r = sss_sinkhorn(p, tol=0.0, max_steps=2000, record_every=100, **kw)
        print(f"{name:<38} evals={fmt(r.kernel_evals):>10} "
              f"lỗi cuối={r.history[-1][1]:.3g} lỗi min={min(h[1] for h in r.history):.3g}")
    print(f"(đối chiếu: block50 cyclic tới lỗi 1e-6 chỉ {fmt(evals_to_tol(block50, 1e-6))} evals)")

    print("\n== 7. Giá kiểm tra dừng + bất biến Gauss-Seidel ==")
    mn, bn = 1000 * 20, 50 * 20
    print(f"một bước block50 = {fmt(bn)} evals; kiểm tra lỗi biên đầy đủ = {fmt(mn)} "
          f"({mn // bn}x một bước, bằng cả một epoch)")
    print(f"kiểm tra mỗi epoch cộng thêm {fmt(mn)} vào epoch {fmt(mn)}: tổng gấp đôi")
    duals = [h[2] for h in block50.history]
    print(f"đối ngẫu block50 đơn điệu tăng: {all(y >= x - 1e-12 for x, y in zip(duals, duals[1:]))} "
          f"({duals[0]:.6f} -> {duals[-1]:.6f})")
    _, col = marginals(prob, block50.f, block50.g)
    print(f"lỗi biên cột cuối block50 = {max(abs(c - b) for c, b in zip(col, prob.b)):.2e} "
          f"(khớp tuyệt đối theo cấu trúc)")


if __name__ == "__main__":
    main()
