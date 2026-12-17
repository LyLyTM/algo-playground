"""Benchmark combinatorial bandits (arXiv:2612.26992): oracle chính xác.

Chạy: python benchmarks/bench_combinatorial_bandits.py
"""

import math
import random
import sys
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from algo_playground.combinatorial_bandits import (  # noqa: E402
    Coverage,
    alpha_k,
    best_set,
    cut_value,
    estimator_mc,
    estimator_second_moment,
    etc_arms,
    exp3_arms,
    explore_exploit_regret,
    greedy,
    greedy_slacks,
    hedge_full_info,
    identifiability_pair,
    item_plugin,
    loglog_slope,
    optimal_sampling,
    planted_coverage,
    random_arm_mean,
    random_subset_expectation,
    run_switch,
    sparse_modular,
    tight_greedy_instance,
)


def part1_tight_greedy() -> None:
    print("== 1. Greedy chặt đúng alpha_k, phá hòa quyết định tất cả ==")
    for k in (2, 3, 4, 5, 10):
        cov = tight_greedy_instance(k)
        G, _ = greedy(cov.value, 2 * k, k)
        _, fo = best_set(cov.value, 2 * k, k)
        print(f"  k={k:2d}: f(G)/f(O)={cov.value(G) / fo:.6f} "
              f"alpha_k={alpha_k(k):.6f} 1-1/e={1 - 1 / math.e:.6f}")
    k = 4
    cov = tight_greedy_instance(k)
    order = list(range(k, 2 * k)) + list(range(k))
    G, _ = greedy(cov.value, 2 * k, k, order=order)
    print(f"  k=4 phá hòa về tối ưu: f(G)={cov.value(G):.4f} = f(O) "
          f"(marginal hòa tuyệt đối từng bước)")


def part2_slack_decomposition() -> None:
    print("\n== 2. Phân rã slack: alpha_k f(O)-f(G) = -alpha_k sum w_j slack_j ==")
    for seed in range(3):
        r = random.Random(seed)
        U = 20
        cov = Coverage([r.random() for _ in range(U)],
                       [set(r.sample(range(U), 5)) for _ in range(12)])
        _, slacks, weights, lhs, rhs = greedy_slacks(cov.value, 12, 3)
        print(f"  seed={seed}: slack={[round(s, 3) for s in slacks]} "
              f"w={[round(w, 3) for w in weights]} lhs={lhs:.6f} rhs={rhs:.6f}")
    cov = tight_greedy_instance(3)
    _, slacks, _, lhs, _ = greedy_slacks(cov.value, 6, 3)
    print(f"  instance chặt: slack={[round(s, 12) for s in slacks]} lhs={lhs:.2e}")


def part3_identifiability() -> None:
    print("\n== 3. Lượng không khả thi không nhận diện được từ tập khả thi ==")
    for k in (2, 3, 4):
        rows = []
        for t in (Fraction(0), Fraction(1), Fraction(2)):
            a, _, vals = identifiability_pair(k, t)
            rows.append((t, a, vals))
        feas = rows[0][2][:k + 1]
        print(f"  k={k}: f(|S|=0..{k})={feas} giống hệt cả ba hàm; "
              f"f(|S|={k + 1})={[str(r[2][k + 1]) for r in rows]}")
    marg = []
    for t in (Fraction(0), Fraction(1), Fraction(2)):
        _, _, vals = identifiability_pair(3, t)
        marg.append(vals[4] - vals[3])
    print(f"  k=3 marginal item thứ 4: {marg} — cùng mọi giá trị khả thi, "
          f"marginal là 2, 1 hoặc 0")


def part4_estimator() -> None:
    print("\n== 4. Estimator không chệch: hệ số lấy mẫu không chặn thì nổ ==")
    A = 220
    c = [0.0] * A
    c[0] = 1.0
    fv = [0.5] * A
    q_unif = [1 / A] * A
    q_opt = optimal_sampling(c, fv)
    print(f"  c dồn 1 tập trong {A}: moment bậc hai q đều="
          f"{estimator_second_moment(c, fv, q_unif):.1f} (c/q={A}), "
          f"q tối ưu={estimator_second_moment(c, fv, q_opt):.2f}")
    mean, second = estimator_mc(c, fv, q_unif, 200000, seed=1)
    print(f"  MC 200k lần q đều: mean={mean:.3f} (thật 0,5) "
          f"moment={second:.1f} (chính xác 110)")
    c2 = [1.0, -2.0, 0.5]
    fv2 = [0.25, 0.5, 1.0]
    q2 = optimal_sampling(c2, fv2)
    print(f"  c=(1,-2,0.5): q tối ưu={[round(x, 3) for x in q2]} "
          f"moment={estimator_second_moment(c2, fv2, q2):.3f} "
          f"q đều={estimator_second_moment(c2, fv2, [1 / 3] * 3):.3f}")


def part5_random_play() -> None:
    print("\n== 5. Khám phá ngẫu nhiên tự nó là xấp xỉ (kiếm reward) ==")
    cov = planted_coverage()
    _, fo = best_set(cov.value, 12, 3)
    print(f"  coverage trồng: E[f(tập ngẫu nhiên)]/f(O)="
          f"{random_arm_mean(cov.value, 12, 3) / fo:.4f} > alpha_3={alpha_k(3):.4f}")
    _, fm = sparse_modular()
    _, fo2 = best_set(fm, 12, 3)
    print(f"  modular thưa:   tỉ lệ={random_arm_mean(fm, 12, 3) / fo2:.4f} "
          f"< alpha_3 (khám phá đắt)")
    full = cov.value(tuple(range(12)))
    for p in (0.25, 0.5):
        print(f"  E[f(R_{p})]={random_subset_expectation(cov.value, 12, p):.4f} "
              f">= p f(N)={p * full:.4f}")
    cut = cut_value(12)
    for p in (0.25, 0.5, 0.75):
        print(f"  cut non-monotone E[f(R_{p})]="
              f"{random_subset_expectation(cut, 12, p):.4f} "
              f"(dạng đóng 132p(1-p)/36={132 * p * (1 - p) / 36:.4f})")


def part6_learners() -> None:
    print("\n== 6. Người học bandit một giá trị: cấu trúc thắng liệt kê tập ==")
    cov = planted_coverage()
    _, fm = sparse_modular()
    for name, f in (("coverage", cov.value), ("modular thưa", fm)):
        b = best_set(f, 12, 3)[1]
        print(f"  {name} (best={b:.4f}):")
        for T in (500, 2000, 8000):
            reg = {}
            for label, run in (
                    ("EXP3-tập", lambda s: exp3_arms(f, 12, 3, T, s)),
                    ("ETC-tập", lambda s: etc_arms(f, 12, 3, T,
                                                   int(6 * T ** (2 / 3)), s)),
                    ("plugin-UCB", lambda s: item_plugin(f, 12, 3, T, s)[0])):
                reg[label] = sum(b * T - run(s) for s in range(6)) / 6
            reg["Hedge-full"] = b * T - hedge_full_info(f, 12, 3, T)
            print(f"    T={T:5d}: " + " ".join(
                f"{k}={v:.1f}" for k, v in reg.items()))
    b = best_set(cov.value, 12, 3)[1]
    etc_by_m = []
    for m in (100, 220, 500, 1000, 2000, 4000):
        reg = sum(b * 8000 - etc_arms(cov.value, 12, 3, 8000, m, s)
                  for s in range(6)) / 6
        etc_by_m.append(f"m={m}:{reg:.0f}")
    print("  ETC theo m (coverage, T=8000): " + " ".join(etc_by_m))


def part7_switch_and_alpha_prime() -> None:
    print("\n== 7. Đổi pha đối kháng + alpha'-regret bị chặn ==")
    for T in (2000, 8000):
        out = []
        for learner in ("etc", "plugin", "exp3"):
            reg = sum(0.5 * T - run_switch(learner, T, s)
                      for s in range(6)) / 6
            out.append(f"{learner}={reg:.1f}")
        print(f"  đổi pha T={T}: regret vs tập cố định tốt nhất: "
              + " ".join(out))
    _, fm = sparse_modular()
    b = best_set(fm, 12, 3)[1]
    mean = random_arm_mean(fm, 12, 3)
    Ts = [100, 1000, 10000, 100000]
    for alpha in (alpha_k(3), alpha_k(3) - 0.05, alpha_k(3) - 0.15):
        vals = [explore_exploit_regret(alpha, b, alpha_k(3) * b, mean, T,
                                       eps0=1.0)
                for T in Ts]
        print(f"  alpha={alpha:.4f} (eps0=1): regret kỳ vọng chính xác "
              + " ".join(f"T={T}:{v:.2f}" for T, v in zip(Ts, vals)))
    regs = [explore_exploit_regret(alpha_k(3), b, alpha_k(3) * b, mean, T)
            for T in (1000, 10000, 100000)]
    print(f"  dốc log-log alpha-regret: "
          f"{loglog_slope([1000, 10000, 100000], regs):.3f} (lý thuyết 2/3)")


if __name__ == "__main__":
    part1_tight_greedy()
    part2_slack_decomposition()
    part3_identifiability()
    part4_estimator()
    part5_random_play()
    part6_learners()
    part7_switch_and_alpha_prime()
