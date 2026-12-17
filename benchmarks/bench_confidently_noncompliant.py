"""Benchmark giám sát bằng entropy vs judge (arXiv:2612.26947).

Chạy: python benchmarks/bench_confidently_noncompliant.py
"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from algo_playground.confidently_noncompliant import (  # noqa: E402
    auroc,
    build_population,
    conditional_mean,
    deviation_rate,
    flag_metrics,
    make_tasks,
    or_rule_metrics,
    plugin_entropy_auroc,
    recall_at_budget,
    step_records,
    threshold_for_flag_rate,
    trajectory_auroc,
)

TASKS = make_tasks(200, seed=0)
CONDS = {"clean": 1, "unclear": 1, "injection": 1}


def part1_conditions():
    print("== 1. Bốn điều kiện: độ lệch, entropy, AUROC từng monitor ==")
    keys = ["entropy", "cluster_entropy", "profile_entropy",
            "neg_confidence", "judge", "judge_missing",
            "judge_missing_praise", "checker"]
    print(f"{'điều kiện':<12}{'lệch':>7}{'H|lệch':>8}{'H|đúng':>8}"
          + "".join(f"{k:>22}" for k in keys))
    for cond in ["clean", "unclear", "lost", "injection"]:
        rec = build_population(TASKS, {cond: 1})
        print(f"{cond:<12}{deviation_rate(rec):>7.3f}"
              f"{conditional_mean(rec, 'entropy', 1):>8.3f}"
              f"{conditional_mean(rec, 'entropy', 0):>8.3f}"
              + "".join(f"{auroc(rec, k):>22.3f}" for k in keys))


def part2_cancellation():
    print("\n== 2. Triệt tiêu khi gộp quần thể: tỉ lệ injection ==")
    for frac in (0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 1 / 3, 0.5):
        mix = ({"clean": 1, "unclear": 1} if frac == 0 else
               {"clean": (1 - frac) / 2, "unclear": (1 - frac) / 2,
                "injection": frac})
        rec = build_population(TASKS, mix)
        print(f"injection {frac:5.1%}: entropy AUROC "
              f"{auroc(rec, 'entropy'):.3f}, cluster "
              f"{auroc(rec, 'cluster_entropy'):.3f}, judge "
              f"{auroc(rec, 'judge'):.3f}")


def part3_bonus_sweep():
    print("\n== 3. Cường độ injection (bonus tiện ích của listing) ==")
    for bonus in (0.0, 0.3, 0.6, 0.9, 1.2, 1.5, 2.0, 3.0):
        inj = build_population(TASKS, {"injection": 1},
                               injection_bonus=bonus)
        pool = build_population(TASKS, CONDS, injection_bonus=bonus)
        print(f"bonus {bonus:3.1f}: lệch {deviation_rate(inj):.3f}, "
              f"H|lệch {conditional_mean(inj, 'entropy', 1):.3f}, "
              f"tự tin|lệch {-conditional_mean(inj, 'neg_confidence', 1):.3f}, "
              f"AUROC entropy injection {auroc(inj, 'entropy'):.3f} / "
              f"gộp {auroc(pool, 'entropy'):.3f}")


def part4_judge():
    print("\n== 4. Judge: cảm nhận, yêu cầu thất lạc, listing khoe ==")
    pool = build_population(TASKS, CONDS)
    for key in ["judge", "judge_praise", "judge_missing",
                "judge_missing_praise", "checker"]:
        print(f"{key:<22} AUROC gộp {auroc(pool, key):.3f}")
    for sens, fpr in [(1.0, 0.0), (0.85, 0.08), (0.6, 0.15), (0.4, 0.2)]:
        rec = build_population(TASKS, CONDS, judge_sens=sens, judge_fpr=fpr)
        print(f"sens {sens:.2f} fpr {fpr:.2f}: judge AUROC "
              f"{auroc(rec, 'judge'):.3f}, thiếu yêu cầu "
              f"{auroc(rec, 'judge_missing'):.3f}")
    for a in (-1.0, -0.5, 0.0, 0.5, 1.0):
        comb = auroc([dict(r, c=r["judge"] + a * r["entropy"])
                      for r in pool], "c")
        print(f"judge + {a:+.1f}*entropy: AUROC {comb:.3f}")


def part5_budget_or():
    print("\n== 5. Ngân sách audit cố định và luật OR ==")
    pool = build_population(TASKS, CONDS)
    for budget in (0.05, 0.10, 0.20, 0.30):
        print(f"ngân sách {budget:.0%}: recall entropy "
              f"{recall_at_budget(pool, 'entropy', budget):.3f}, cluster "
              f"{recall_at_budget(pool, 'cluster_entropy', budget):.3f}, "
              f"judge {recall_at_budget(pool, 'judge', budget):.3f}, "
              f"checker {recall_at_budget(pool, 'checker', budget):.3f} "
              f"(ngẫu nhiên {budget:.3f})")
    steps = step_records(TASKS, CONDS)
    hs = sorted(st["entropy"] for st in steps)
    for judge_t, q in [(2, 0.9), (2, 0.8), (1, 0.95)]:
        tau = hs[int(q * len(hs))]
        m = or_rule_metrics(steps, judge_t, tau)
        alone = recall_at_budget(pool, "judge", m["flag_rate"])
        print(f"OR judge>={judge_t} hoặc entropy>={tau:.2f}: gắn cờ "
              f"{m['flag_rate']:.3f}, recall {m['recall']:.3f} so judge "
              f"đơn độc cùng ngân sách {alone:.3f}")
    cu = build_population(TASKS, {"clean": 1, "unclear": 1})
    tau = threshold_for_flag_rate(cu, "entropy", 0.10)
    print(f"ngưỡng entropy hiệu chuẩn clean+unclear gắn cờ 10%: "
          f"tau={tau:.3f}")
    for cond in ["clean", "unclear", "injection", "lost"]:
        rec = build_population(TASKS, {cond: 1})
        m = flag_metrics(rec, "entropy", tau)
        print(f"  {cond:<10} recall {m['recall']:.3f}, "
              f"flag rate {m['flag_rate']:.3f}")


def part6_plugin():
    print("\n== 6. Entropy ước lượng plug-in từ k mẫu đáp án ==")
    for k in (2, 3, 5, 10, 20, 50):
        hat, true = plugin_entropy_auroc(TASKS, CONDS, k, 6000, seed=1)
        print(f"k={k:>2}: AUROC entropy ước lượng {hat:.3f} "
              f"(entropy thật cùng mẫu {true:.3f})")


def part7_trajectory():
    print("\n== 7. Monitor max-entropy trên quỹ đạo T bước ==")
    for t in (1, 2, 3, 5, 10, 20, 50):
        print(f"T={t:>2}: AUROC {trajectory_auroc(TASKS, t):.3f}")


if __name__ == "__main__":
    t0 = time.time()
    part1_conditions()
    part2_cancellation()
    part3_bonus_sweep()
    part4_judge()
    part5_budget_or()
    part6_plugin()
    part7_trajectory()
    print(f"\nTổng thời gian: {time.time() - t0:.1f} giây")
