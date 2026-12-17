"""Benchmark vách trễ + Smith predictor (mô phỏng arXiv:2612.25689).

Chạy: python benchmarks/bench_delay_cliff.py
Cây x'' = 9,8x + u, dt=0,05, policy LQR (Q=diag(1;0,1), R=0,01),
x0=(0,3; 0), 400 bước; chi phí = tổng x^2 + 0,1 v^2 + 0,01 u^2.
Mỗi ô nhiễu trung bình 30 seed.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from algo_playground.delay_cliff import (  # noqa: E402
    A_TRUE,
    integrator_k_max,
    lqr_gain,
    mean_cost,
    scalar_k_window,
    simulate,
)

K, _ = lqr_gain()


def mc(**kw):
    c, f = mean_cost(K=K, **kw)
    return c, f


def main():
    print(f"K LQR = [{K[0]:.3f}, {K[1]:.3f}]")
    print("\n1) Vách trễ: chi phí theo độ trễ d (không nhiễu, mô hình đúng)")
    print("   d   oracle    naive      smith   smith_open")
    for d in range(9):
        row = [simulate(d, m, K=K).cost for m in ("oracle", "naive", "smith", "smith_open")]
        print(f"   {d}   {row[0]:7.3f} {row[1]:10.3f} {row[2]:9.3f} {row[3]:9.3f}")

    print("\n2) Giảm gain naive: gain tốt nhất theo d (lưới 0,10..1,50)")
    for d in range(9):
        best_cost, best_g = min(
            (simulate(d, "naive", gain=g / 20, K=K).cost, g / 20) for g in range(2, 31))
        print(f"   d={d}: gain {best_g:.2f} chi phí {best_cost:.3f}")

    print("\n3) Hệ vô hướng: k_max bộ tích phân + cửa sổ gain cây a=1,2")
    for d in range(8):
        w = scalar_k_window(1.2, d)
        wtxt = "đóng hẳn" if w is None else f"({w[0]:.3f}; {w[1]:.3f})"
        print(f"   d={d}: k_max(a=1)={integrator_k_max(d):.4f}  cửa sổ a=1,2: {wtxt}")

    print("\n4) Lệch mô hình Smith neo lại (d=4): a_hat/a -> chi phí")
    for r in (0.5, 0.7, 0.85, 1.0, 1.15, 1.3, 1.5):
        print(f"   {r:.2f}: {simulate(4, 'smith', a_hat=A_TRUE * r, K=K).cost:.3f}")

    print("\n5) Nhiễu quan sát (d=4): sigma -> smith / naive (chi phí, tỉ lệ sụp)")
    for s in (0.01, 0.03, 0.1):
        cs, fs = mc(delay=4, mode="smith", sigma=s)
        cn, fn = mc(delay=4, mode="naive", sigma=s)
        print(f"   {s:.2f}: smith {cs:.3f} ({fs:.2f})  naive {cn:.1f} ({fn:.2f})")

    print("\n6) Thuốc chữa ở sigma=0,1 (d=4): mượt lambda / lọc EMA beta / innovation")
    for lam in (0, 0.5, 1, 2, 4, 10):
        c, f = mc(delay=4, mode="smith", sigma=0.1, lam=lam)
        print(f"   lam={lam:<4} chi phí {c:.3f} sụp {f:.2f}")
    for beta in (0.2, 0.4, 0.6, 0.8, 1.0):
        c, f = mc(delay=4, mode="smith", sigma=0.1, beta=beta)
        print(f"   beta EMA={beta:<4} chi phí {c:.3f} sụp {f:.2f}")
    for beta in (0.1, 0.3, 0.5, 1.0):
        c, f = mc(delay=4, mode="smith_open", sigma=0.1, beta=beta)
        print(f"   beta innovation={beta:<4} chi phí {c:.3f} sụp {f:.2f}")
    c, f = mc(delay=4, mode="smith_open", sigma=0.03, a_hat=A_TRUE * 0.8, beta=0.3)
    print(f"   innovation + lệch mô hình 0,8: chi phí {c:.3f} sụp {f:.2f} (neo lại sống)")
    c, f = mc(delay=4, mode="smith_open", disturbance=0.05, beta=0.3)
    print(f"   innovation + nhiễu quá trình 0,05: chi phí {c:.3f} sụp {f:.2f}")

    print("\n7) Jitter độ trễ + nhiễu quá trình (d=4, Smith neo lại)")
    for j in (0, 1, 2):
        c, f = mc(delay=4, mode="smith", jitter=j)
        print(f"   jitter +-{j}: chi phí {c:.3f} sụp {f:.2f}")
    for s in (0.01, 0.05, 0.1):
        cs, _ = mc(delay=4, mode="smith", disturbance=s)
        co, _ = mc(delay=4, mode="oracle", disturbance=s)
        print(f"   nhiễu quá trình {s:.2f}: smith {cs:.3f} oracle {co:.3f}")


if __name__ == "__main__":
    main()
