"""Benchmark masking tập trung theo prior (mô phỏng FoDi, arXiv:2612.27166).

Chạy: python benchmarks/bench_focused_masking.py
Quần thể n=2.000 token, trung bình 5 seed trừ khi ghi khác. Lợi ích là
sum a_i (1 - exp(-m_i/tau_i)) với cùng ngân sách mask cho mọi chính sách.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from algo_playground.focused_masking import (  # noqa: E402
    allocate_clip_lose,
    allocate_oracle,
    allocate_proportional,
    allocate_topk,
    allocate_uniform,
    gain_by_group,
    make_population,
    mix_allocations,
    noisy_prior,
    run_epochs,
    shifted_prior,
    total_gain,
    type_only_prior,
)

SEEDS = range(5)


def avg(fn):
    return sum(fn(seed) for seed in SEEDS) / len(list(SEEDS))


def section1_p_sweep():
    print("== 1. Tỉ lệ token quan trọng p (rho=0,15, gamma=1) ==")
    print(f"{'p':>6} {'uniform':>9} {'focused':>9} {'oracle':>9} {'foc/uni':>8} {'foc/oracle':>10}")
    for p in (0.02, 0.05, 0.1, 0.2, 0.5, 1.0):
        def vals(seed, p=p):
            pop = make_population(seed=seed, p_important=p)
            b = 0.15 * len(pop)
            return (
                total_gain(pop, allocate_uniform(len(pop), b)),
                total_gain(pop, allocate_proportional(list(pop.importance), b, 1.0)),
                total_gain(pop, allocate_oracle(pop, b)),
            )
        u, f, o = (avg(lambda s, i=i: vals(s)[i]) for i in range(3))
        print(f"{p:>6} {u:>9.2f} {f:>9.2f} {o:>9.2f} {f/u:>8.3f} {f/o:>10.3f}")


def section2_gamma():
    print("\n== 2. Núm tập trung gamma (p=0,1) ==")
    for rho in (0.05, 0.15):
        print(f"-- rho={rho} (ngân sách {rho*2000:.0f} mask, 200 token quan trọng)")
        for gamma in (0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0, 10.0):
            g = avg(lambda s, gamma=gamma, rho=rho: total_gain(
                (pop := make_population(seed=s)),
                allocate_proportional(list(pop.importance), rho * len(pop), gamma)))
            print(f"   gamma={gamma:<5} gain={g:.2f}")
        topk = avg(lambda s, rho=rho: total_gain(
            (pop := make_population(seed=s)),
            allocate_topk(list(pop.importance), rho * len(pop))))
        oracle = avg(lambda s, rho=rho: total_gain(
            (pop := make_population(seed=s)),
            allocate_oracle(pop, rho * len(pop))))
        typed = avg(lambda s, rho=rho: total_gain(
            (pop := make_population(seed=s)),
            allocate_proportional(type_only_prior(pop), rho * len(pop), 1.0)))
        print(f"   topk={topk:.2f}  type-only={typed:.2f}  oracle={oracle:.2f}")


def section3_rho():
    print("\n== 3. Ngân sách mask rho (p=0,1, gamma=1) ==")
    print(f"{'rho':>6} {'uniform':>9} {'focused':>9} {'oracle':>9} {'foc/uni':>8}")
    for rho in (0.01, 0.03, 0.05, 0.1, 0.15, 0.3, 0.5, 0.8):
        def vals(seed, rho=rho):
            pop = make_population(seed=seed)
            b = rho * len(pop)
            return (
                total_gain(pop, allocate_uniform(len(pop), b)),
                total_gain(pop, allocate_proportional(list(pop.importance), b, 1.0)),
                total_gain(pop, allocate_oracle(pop, b)),
            )
        u, f, o = (avg(lambda s, i=i: vals(s)[i]) for i in range(3))
        print(f"{rho:>6} {u:>9.2f} {f:>9.2f} {o:>9.2f} {f/u:>8.3f}")


def section4_prior_quality():
    print("\n== 4. Chất lượng prior: nhiễu sigma và lệch phân phối q (rho=0,15) ==")
    uni = avg(lambda s: total_gain((pop := make_population(seed=s)),
                                   allocate_uniform(len(pop), 300.0)))
    print(f"uniform = {uni:.2f}")
    for sigma in (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0):
        g = avg(lambda s, sigma=sigma: total_gain(
            (pop := make_population(seed=s)),
            allocate_proportional(noisy_prior(pop, sigma, 100 + s), 300.0, 1.0)))
        print(f"   nhiễu sigma={sigma:<4} gain={g:.2f}")
    for q in (0.0, 0.25, 0.5, 0.75, 0.85, 1.0):
        g = avg(lambda s, q=q: total_gain(
            (pop := make_population(seed=s)),
            allocate_proportional(shifted_prior(pop, q, 200 + s), 300.0, 1.0)))
        print(f"   lệch q={q:<5} gain={g:.2f}")


def section5_floor():
    print("\n== 5. Sàn bảo hiểm eps trộn uniform (rho=0,15) ==")
    print(f"{'eps':>6} {'q=0':>9} {'q=0,75':>9} {'q=1':>9}")
    for eps in (0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0):
        row = []
        for q in (0.0, 0.75, 1.0):
            def val(seed, q=q, eps=eps):
                pop = make_population(seed=seed)
                focused = allocate_proportional(
                    shifted_prior(pop, q, 200 + seed), 300.0, 1.0)
                mixed = mix_allocations(
                    focused, allocate_uniform(len(pop), 300.0), eps)
                return total_gain(pop, mixed)
            row.append(avg(val))
        print(f"{eps:>6} {row[0]:>9.2f} {row[1]:>9.2f} {row[2]:>9.2f}")


def section6_tau_and_filler():
    print("\n== 6. Prior mù thang học tau / độ quan trọng filler (rho=0,15) ==")
    for sigma_tau in (0.0, 0.5, 1.0, 1.5, 2.0):
        def vals(seed, sigma_tau=sigma_tau):
            pop = make_population(seed=seed, sigma_tau=sigma_tau)
            return (
                total_gain(pop, allocate_uniform(len(pop), 300.0)),
                total_gain(pop, allocate_proportional(list(pop.importance), 300.0, 1.0)),
                total_gain(pop, allocate_oracle(pop, 300.0)),
            )
        u, f, o = (avg(lambda s, i=i: vals(s)[i]) for i in range(3))
        print(f"   sigma_tau={sigma_tau:<4} uni={u:.2f} foc={f:.2f} oracle={o:.2f} foc/oracle={f/o:.3f}")
    for a_f in (0.0, 0.02, 0.05, 0.1, 0.2, 0.5):
        def vals2(seed, a_f=a_f):
            pop = make_population(seed=seed, filler_importance=a_f)
            return (
                total_gain(pop, allocate_uniform(len(pop), 300.0)),
                total_gain(pop, allocate_proportional(list(pop.importance), 300.0, 1.0)),
            )
        u, f = (avg(lambda s, i=i: vals2(s)[i]) for i in range(2))
        print(f"   a_filler={a_f:<5} uni={u:.2f} foc={f:.2f} foc/uni={f/u:.3f}")


def section7_epochs_and_clip():
    print("\n== 7. Nhiều epoch (rho=0,15/epoch) và lỗi clip-mất-ngân-sách ==")
    print(f"{'epoch':>6} {'uniform':>9} {'static':>9} {'adaptive':>9} {'oracle':>9}")
    for epochs in (1, 2, 3, 5, 10, 20):
        row = []
        for policy in ("uniform", "static", "adaptive", "oracle"):
            row.append(avg(lambda s, e=epochs, pol=policy: total_gain(
                (pop := make_population(seed=s)),
                run_epochs(pop, e, 0.15, pol))))
        print(f"{epochs:>6} {row[0]:>9.2f} {row[1]:>9.2f} {row[2]:>9.2f} {row[3]:>9.2f}")
    pop = make_population(seed=0)
    clipped = allocate_clip_lose(list(pop.importance), rho=0.3, gamma=2.0)
    capped = allocate_proportional(list(pop.importance), 600.0, 2.0)
    imp_c, fil_c = gain_by_group(pop, capped)
    print(f"clip-lose rho=0,3 gamma=2: dùng {sum(clipped):.1f}/600 mask, "
          f"gain {total_gain(pop, clipped):.2f} vs cap-phân-bổ-lại "
          f"{total_gain(pop, capped):.2f} (quan trọng {imp_c:.2f} + filler {fil_c:.2f})")


if __name__ == "__main__":
    section1_p_sweep()
    section2_gamma()
    section3_rho()
    section4_prior_quality()
    section5_floor()
    section6_tau_and_filler()
    section7_epochs_and_clip()
