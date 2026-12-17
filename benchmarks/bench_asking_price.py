"""Benchmark giá của việc hỏi lại (mô phỏng The Price of Asking Again,
arXiv:2612.26901). Chạy: python benchmarks/bench_asking_price.py"""

import itertools
import statistics
import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from algo_playground.asking_price import (
    AskParams,
    evaluate_policy,
    future_premium,
    policy_myopic,
    policy_optimal,
    policy_static,
    signal_stats,
    simulate_unknown_tolerance,
    stationary_stats,
    value_iteration,
)


def rel_gap(p, policy_fn):
    V = value_iteration(p)
    ev = evaluate_policy(p, policy_fn(p))[0]
    return V[0], (V[0] - ev) / max(abs(V[0]), 1e-9)


def main():
    base = AskParams()
    stats = signal_stats(base)
    print(f"g_hat tín hiệu thấp {stats[0][2]:.3f} (P={stats[0][0]:.2f}), "
          f"cao {stats[1][2]:.3f} (P={stats[1][0]:.2f}); c0={base.c0}")

    print("\n== 1. Chính sách ở tham số mặc định (giá trị chiết khấu + dừng) ==")
    V = value_iteration(base)
    for name, fn in (("static", policy_static), ("myopic", policy_myopic),
                     ("optimal", lambda p: policy_optimal(p, V))):
        pol = fn(base)
        ev = evaluate_policy(base, pol)[0]
        st = stationary_stats(base, pol)
        print(f"{name:8s} V0 {ev:7.3f}  hỏi {st['ask_rate']:.3f}  "
              f"hỏi thừa {st['redundant_rate']:.3f}  khó chịu TB "
              f"{st['mean_annoyance']:.2f}  thưởng/bước {st['mean_reward']:.3f}")

    print("\n== 2. Lưới tham số: quy tắc tĩnh gần tối ưu ở đâu ==")
    counts = {"static_0.01%": 0, "static_1%": 0, "myopic_1%": 0,
              "static_negative": 0}
    total = 0
    worst = []
    for decay, inc, slope, c0 in itertools.product(
        [0, 1, 2, 4], [1, 2, 4, 8], [0.0, 0.05, 0.12, 0.3], [0.2, 0.55, 1.0]
    ):
        p = replace(base, decay=decay, inc_redundant=inc, slope=slope, c0=c0)
        v0 = value_iteration(p)[0]
        ev_s = evaluate_policy(p, policy_static(p))[0]
        ev_m = evaluate_policy(p, policy_myopic(p))[0]
        gap_s = (v0 - ev_s) / max(abs(v0), 1e-9)
        gap_m = (v0 - ev_m) / max(abs(v0), 1e-9)
        total += 1
        counts["static_0.01%"] += gap_s <= 0.0001
        counts["static_1%"] += gap_s <= 0.01
        counts["myopic_1%"] += gap_m <= 0.01
        counts["static_negative"] += ev_s < 0
        worst.append((gap_s, decay, inc, slope, c0))
    for k, v in counts.items():
        print(f"{k:16s} {v}/{total} = {v / total:.1%}")
    worst.sort(reverse=True)
    print("tệ nhất (gap tương đối, decay, inc, slope, c0):",
          [(round(w[0], 1),) + w[1:] for w in worst[:3]])

    print("\n== 3. Tốc độ hồi phục và độ dốc chi phí ==")
    for decay in [0, 1, 2, 3, 5]:
        p = replace(base, decay=decay)
        v0, gap_s = rel_gap(p, policy_static)
        _, gap_m = rel_gap(p, policy_myopic)
        st = stationary_stats(p, policy_optimal(p))
        print(f"decay {decay}: V0 {v0:6.2f}  gap static {gap_s:.3f}  "
              f"myopic {gap_m:.3f}  hỏi tối ưu {st['ask_rate']:.3f}  "
              f"khó chịu TB {st['mean_annoyance']:.2f}")
    for slope in [0.0, 0.03, 0.12, 0.3, 0.6]:
        p = replace(base, slope=slope)
        v0, gap_s = rel_gap(p, policy_static)
        _, gap_m = rel_gap(p, policy_myopic)
        sta = stationary_stats(p, policy_static(p))
        print(f"slope {slope:.2f}: V0 {v0:6.2f}  gap static {gap_s:.3f}  "
              f"myopic {gap_m:.3f}  thưởng static/bước {sta['mean_reward']:.3f} "
              f"(khó chịu TB {sta['mean_annoyance']:.2f})")

    print("\n== 4. Chất lượng bộ phát hiện mơ hồ ==")
    for sens, fpr in [(1.0, 0.0), (0.95, 0.05), (0.85, 0.25),
                      (0.7, 0.4), (0.55, 0.45), (0.5, 0.5)]:
        p = replace(base, sens=sens, fpr=fpr)
        v0, gap_s = rel_gap(p, policy_static)
        opt = stationary_stats(p, policy_optimal(p))
        sta = stationary_stats(p, policy_static(p))
        print(f"sens {sens:.2f} fpr {fpr:.2f}: V0 {v0:6.2f}  gap static "
              f"{gap_s:.3f}  tối ưu hỏi {opt['ask_rate']:.3f} thừa "
              f"{opt['redundant_rate']:.3f} thưởng {opt['mean_reward']:.3f} | "
              f"static thưởng {sta['mean_reward']:.3f} khó chịu TB "
              f"{sta['mean_annoyance']:.2f}")

    print("\n== 5. Premium tương lai theo trạng thái khó chịu ==")
    prem_hi = [future_premium(base, V, a, stats[1][1]) for a in range(21)]
    prem_lo = [future_premium(base, V, a, stats[0][1]) for a in range(21)]
    print("premium tín hiệu cao:", [round(x, 3) for x in prem_hi])
    print("premium tín hiệu thấp:", [round(x, 3) for x in prem_lo])
    for gamma in [0.0, 0.5, 0.9, 0.99, 0.999]:
        p = replace(base, gamma=gamma)
        v0, gap_s = rel_gap(p, policy_static)
        _, gap_m = rel_gap(p, policy_myopic)
        print(f"gamma {gamma}: V0 {v0:8.2f}  gap static {gap_s:.3f}  "
              f"myopic {gap_m:.3f}")
    for inc_useful in [2, 1, 0, -2, -5]:
        p = replace(base, inc_useful=inc_useful)
        v0, _ = rel_gap(p, policy_static)
        st = stationary_stats(p, policy_optimal(p))
        print(f"inc_useful {inc_useful:+d}: V0 {v0:6.2f}  hỏi tối ưu "
              f"{st['ask_rate']:.3f}  khó chịu TB {st['mean_annoyance']:.2f}")

    print("\n== 6. Lock-out: mức chịu đựng chưa biết (500 bước, 40 seed) ==")
    for true_patient in (True, False):
        for prior in (0.1, 0.3, 0.5):
            print(f"người dùng {'kiên nhẫn' if true_patient else 'khó tính'}, "
                  f"prior kiên nhẫn {prior}:")
            for strat in ("oracle", "greedy", "thompson", "passive", "static"):
                rs = [simulate_unknown_tolerance(base, true_patient, prior,
                                                 strat, steps=500, seed=s)
                      for s in range(40)]
                learned = [r.learned_step for r in rs
                           if r.learned_step is not None]
                print(f"  {strat:9s} thưởng {statistics.mean(r.total_reward for r in rs):8.2f}  "
                      f"hỏi {statistics.mean(r.asks for r in rs):6.1f}  "
                      f"khóa {sum(r.asks == 0 for r in rs) / len(rs):.2f}  "
                      f"học được {len(learned) / len(rs):.2f}"
                      + (f" ở bước {statistics.mean(learned):.1f}" if learned else ""))


if __name__ == "__main__":
    main()
