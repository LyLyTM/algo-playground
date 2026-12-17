"""Benchmark ma sát capstan Euler--Eytelwein (mô phỏng MuJoCo 4.2).

Chạy: python benchmarks/bench_capstan.py
Mọi số đều dạng đóng hoặc mô phỏng xác định, tái lập chính xác.
"""

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from algo_playground.capstan import (  # noqa: E402
    Capstan,
    PartialSlip,
    Segment,
    creep_time_to_slip,
    hold_probability,
    mu_quantile,
    slip_acceleration,
    wraps_for_ratio,
)


def section_amplification():
    print("== 1. Khuếch đại theo vòng quấn: tải tối đa với lực giữ 10 N ==")
    print(f"{'mu':>5} " + " ".join(f"{n:>12} vòng" for n in (0.5, 1, 2, 3, 5)))
    for mu in (0.05, 0.1, 0.2, 0.3):
        row = " ".join(f"{Capstan.wraps(mu, n).max_load(10.0):>16,.0f}"
                       for n in (0.5, 1, 2, 3, 5))
        print(f"{mu:>5} {row}")
    print("Mỗi vòng nhân exp(2*pi*mu): mu=0,2 -> x3,51/vòng; mô hình ma sát")
    print("tuyến tính F<=mu*N không có cơ chế nhân này vì N tự nó là lực căng.")


def section_deadband():
    print("\n== 2. Vùng chết hai chiều: khoảng lực giữ cho tải 10.000 N ==")
    for mu, n in [(0.1, 1), (0.2, 1), (0.2, 2), (0.2, 3), (0.3, 3)]:
        c = Capstan.wraps(mu, n)
        lo, hi = c.hold_range(10_000.0)
        print(f"mu={mu} vòng={n}: giữ trong [{lo:,.2f}, {hi:,.0f}] N "
              f"(rộng x{c.deadband_ratio:,.0f}); dưới {lo:,.2f} tải trượt xuống, "
              f"trên {hi:,.0f} N lực giữ kéo ngược tải lên")


def section_partial_slip():
    print("\n== 3. Trượt từng phần + hysteresis (mu=0,2, 2 vòng, giữ 10 N) ==")
    c = Capstan.wraps(0.2, 2)
    m = c.exponent
    ps = PartialSlip.from_impending(c, hold=10.0, direction=+1)
    print(f"sắp trượt: tải {ps.load:,.1f} N, M={m:.3f}")
    for factor in (0.9, 0.7, 0.5, 0.25, 0.1):
        ps = PartialSlip.from_impending(c, hold=10.0, direction=+1)
        depth = ps.set_load(ps.load * factor)
        print(f"giảm tải còn {factor:.0%}: vùng trượt ngược sâu "
              f"{depth:.3f}/{m:.3f} ({depth / m:.0%} chiều dài tiếp xúc), "
              f"phần còn lại giữ nguyên profile cũ")
    # Vòng hysteresis: nạp lên biên, xả về tải ban đầu, profile không trở lại.
    direct = PartialSlip(c, hold=10.0, load=50.0)
    cycled = PartialSlip.from_impending(c, hold=10.0, direction=+1)
    cycled.set_load(50.0)
    print(f"cùng đầu mút (10 -> 50 N): L1 profile trực tiếp vs qua chu trình "
          f"= {direct.profile_l1(cycled):.3f} (log-lực-căng x u); "
          f"điểm giữa {direct.profile_at(m / 2):.1f} vs "
          f"{cycled.profile_at(m / 2):.1f} N")


def section_creep():
    print("\n== 4. Creep: mu tĩnh 0,30 suy giảm về mu động 0,20 (tau=60 s, 2 vòng) ==")
    beta = 4 * math.pi
    for ratio in (10, 15, 20, 25, 30, 40):
        t = creep_time_to_slip(0.3, 0.2, beta, float(ratio), tau=60.0)
        t_str = "không bao giờ" if math.isinf(t) else f"{t:,.1f} s"
        print(f"tỉ lệ tải/giữ {ratio:>3}: dính ở mu tĩnh "
              f"(giới hạn {math.exp(0.3 * beta):.1f}), "
              f"trượt sau {t_str} (giới hạn mu động {math.exp(0.2 * beta):.1f})")


def section_reliability():
    print("\n== 5. Bất định mu: thiết kế danh nghĩa vs phân vị tin cậy ==")
    print("mu lognormal trung vị 0,20, sigma log 0,35; cần giữ tỉ lệ 100")
    for n in (1, 2, 3, 4):
        p = hold_probability(0.2, 0.35, 2 * math.pi * n, 100.0)
        print(f"{n} vòng: P(giữ được) = {p:.1%}")
    n_nominal = wraps_for_ratio(0.2, 100.0)
    mu_05 = mu_quantile(0.2, 0.35, 0.05)
    n_reliable = wraps_for_ratio(mu_05, 100.0)
    print(f"thiết kế theo mu trung vị: {n_nominal:.2f} vòng "
          f"(P giữ {hold_probability(0.2, 0.35, 2 * math.pi * n_nominal, 100.0):.0%}); "
          f"theo phân vị 5% mu={mu_05:.3f}: {n_reliable:.2f} vòng cho P=95%")


def section_order_and_dynamics():
    print("\n== 6. Thứ tự đoạn + động học khi trượt ==")
    hi_first = Capstan([Segment(0.4, math.pi), Segment(0.05, math.pi)])
    hi_last = Capstan([Segment(0.05, math.pi), Segment(0.4, math.pi)])
    for name, c in [("mu cao phía giữ", hi_first), ("mu cao phía tải", hi_last)]:
        p = c.impending_profile(10.0)
        print(f"{name}: profile {[f'{x:.1f}' for x in p]} N, "
              f"cùng tải tối đa {p[-1]:.1f} N nhưng lực căng giữa "
              f"{p[1]:.1f} N (áp lực/mòn cục bộ khác nhau)")
    beta = 4 * math.pi
    for load in (100.0, 150.0, 200.0, 300.0):
        a = slip_acceleration(load, hold=10.0, mu_kinetic=0.15,
                              beta=beta, mass=20.0)
        print(f"tải {load:,.0f} N, giữ 10 N, mu động 0,15, m=20 kg: "
              f"gia tốc trượt {a:+.2f} m/s^2 "
              f"(lực hãm ma sát động {10.0 * math.exp(0.15 * beta):.0f} N)")


if __name__ == "__main__":
    section_amplification()
    section_deadband()
    section_partial_slip()
    section_creep()
    section_reliability()
    section_order_and_dynamics()
