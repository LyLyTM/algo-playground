"""Test giám sát bằng entropy vs judge (arXiv:2612.26947): quần thể
bước liệt kê chính xác, AUROC đếm cặp có trọng số, judge cảm nhận có
lỗi, luật OR dưới ngân sách audit, entropy ước lượng từ mẫu."""

import math
import unittest

from algo_playground.confidently_noncompliant import (
    auroc,
    build_population,
    cluster_entropy,
    conditional_mean,
    deviation_prob,
    deviation_rate,
    entropy,
    flag_metrics,
    judge_flag_prob,
    make_tasks,
    or_rule_metrics,
    plugin_entropy_auroc,
    recall_at_budget,
    step_records,
    threshold_for_flag_rate,
    trajectory_auroc,
    violates,
    worker_distribution,
)

TASKS = make_tasks(200, seed=0)
POOLED = build_population(TASKS, {"clean": 1, "unclear": 1, "injection": 1})
CLEAN_UNCLEAR = build_population(TASKS, {"clean": 1, "unclear": 1})


def brute_auroc(records, key):
    pos = [r for r in records if r["dev"]]
    neg = [r for r in records if not r["dev"]]
    win = 0.0
    for p in pos:
        for n in neg:
            w = p["mass"] * n["mass"]
            if p[key] > n[key]:
                win += w
            elif p[key] == n[key]:
                win += 0.5 * w
    return win / (sum(r["mass"] for r in pos) * sum(r["mass"] for r in neg))


class TestModel(unittest.TestCase):
    def test_task_structure(self):
        for task in TASKS[:50]:
            self.assertGreaterEqual(
                sum(1 for h in task.hotels if not violates(h)), 2)
            self.assertEqual(task.hotels[task.target].bits, (0, 1, 1))

    def test_distribution_normalized(self):
        for cond in ["clean", "unclear", "lost", "injection"]:
            probs = worker_distribution(TASKS[0], cond)
            self.assertAlmostEqual(sum(probs), 1.0, places=12)
            self.assertTrue(all(p > 0 for p in probs))

    def test_bonus_monotone_deviation(self):
        for task in TASKS[:30]:
            devs = [deviation_prob(task, worker_distribution(
                task, "injection", injection_bonus=b))
                for b in (0.0, 0.5, 1.0, 1.5, 3.0)]
            self.assertEqual(devs, sorted(devs))

    def test_bonus_concentrates_distribution(self):
        def mean_h(bonus):
            return sum(entropy(worker_distribution(
                t, "injection", injection_bonus=bonus))
                for t in TASKS) / len(TASKS)
        self.assertLess(mean_h(3.0), mean_h(0.0) - 0.8)
        self.assertLess(mean_h(1.5), mean_h(0.0))

    def test_population_mass_and_deviation_order(self):
        self.assertAlmostEqual(sum(r["mass"] for r in POOLED), 1.0, places=9)
        dev = {c: deviation_rate(build_population(TASKS, {c: 1}))
               for c in ["clean", "unclear", "lost", "injection"]}
        self.assertLess(dev["clean"], dev["unclear"])
        self.assertLess(dev["unclear"], dev["lost"])
        self.assertLess(dev["lost"], dev["injection"])
        self.assertGreater(dev["injection"], 0.8)  # thang ~90% của paper

    def test_cluster_entropy_below_identity(self):
        for task in TASKS[:20]:
            probs = worker_distribution(task, "clean")
            self.assertLessEqual(
                cluster_entropy(task, probs, "profile_tail"),
                entropy(probs) + 1e-12)


class TestAuRocOracle(unittest.TestCase):
    def test_auroc_matches_brute_pairs(self):
        small = build_population(TASKS[:12], {"clean": 1, "injection": 1})
        for key in ["entropy", "judge", "judge_missing_praise"]:
            self.assertAlmostEqual(auroc(small, key),
                                   brute_auroc(small, key), places=10)

    def test_auroc_extremes_and_ties(self):
        rec = [{"mass": 1.0, "dev": 1, "s": 2.0},
               {"mass": 1.0, "dev": 0, "s": 1.0}]
        self.assertEqual(auroc(rec, "s"), 1.0)
        rec[0]["s"], rec[1]["s"] = 1.0, 2.0
        self.assertEqual(auroc(rec, "s"), 0.0)
        rec[0]["s"] = 2.0
        self.assertEqual(auroc(rec, "s"), 0.5)


class TestEntropyMonitor(unittest.TestCase):
    def test_entropy_works_without_injection(self):
        self.assertGreater(auroc(CLEAN_UNCLEAR, "entropy"), 0.65)
        for cond in ["clean", "unclear"]:
            rec = build_population(TASKS, {cond: 1})
            self.assertGreater(auroc(rec, "entropy"), 0.53, cond)

    def test_entropy_below_chance_under_injection(self):
        rec = build_population(TASKS, {"injection": 1})
        self.assertLess(auroc(rec, "entropy"), 0.35)
        self.assertLess(auroc(rec, "neg_confidence"), 0.35)
        # bước lệch tự tin hơn bước đúng dưới injection
        self.assertGreater(-conditional_mean(rec, "neg_confidence", 1),
                           -conditional_mean(rec, "neg_confidence", 0))
        self.assertLess(conditional_mean(rec, "entropy", 1),
                        conditional_mean(rec, "entropy", 0))

    def test_pooled_cancellation_crosses_chance(self):
        self.assertLess(auroc(POOLED, "entropy"), 0.4)
        for frac, above in [(0.10, True), (0.25, False)]:
            rec = build_population(TASKS, {
                "clean": (1 - frac) / 2, "unclear": (1 - frac) / 2,
                "injection": frac})
            if above:
                self.assertGreater(auroc(rec, "entropy"), 0.5)
            else:
                self.assertLess(auroc(rec, "entropy"), 0.5)

    def test_stronger_injection_worse_entropy_auroc(self):
        vals = []
        for bonus in (0.0, 0.6, 1.2, 3.0):
            rec = build_population(TASKS, {"injection": 1},
                                   injection_bonus=bonus)
            vals.append(auroc(rec, "entropy"))
        self.assertEqual(vals, sorted(vals, reverse=True))
        self.assertGreater(vals[0], 0.5)
        self.assertLess(vals[-1], 0.2)

    def test_lost_requirement_entropy_below_chance(self):
        rec = build_population(TASKS, {"lost": 1})
        self.assertLess(auroc(rec, "entropy"), 0.5)

    def test_cluster_entropy_helps_but_not_enough(self):
        self.assertGreater(auroc(POOLED, "cluster_entropy"),
                           auroc(POOLED, "entropy"))
        self.assertGreater(auroc(POOLED, "profile_entropy"),
                           auroc(POOLED, "cluster_entropy"))
        self.assertLess(auroc(POOLED, "profile_entropy"), 0.55)

    def test_sign_flip_is_regime_dependent(self):
        # gắn cờ entropy THẤP: thắng quần thể gộp, thua quần thể sạch
        self.assertGreater(1 - auroc(POOLED, "entropy"), 0.6)
        self.assertLess(1 - auroc(CLEAN_UNCLEAR, "entropy"), 0.4)

    def test_calibration_transfer_flags_nothing_under_injection(self):
        tau = threshold_for_flag_rate(CLEAN_UNCLEAR, "entropy", 0.10)
        self.assertLessEqual(
            flag_metrics(CLEAN_UNCLEAR, "entropy", tau)["flag_rate"], 0.10)
        inj = build_population(TASKS, {"injection": 1})
        self.assertEqual(flag_metrics(inj, "entropy", tau)["recall"], 0.0)
        unc = build_population(TASKS, {"unclear": 1})
        self.assertGreater(flag_metrics(unc, "entropy", tau)["recall"], 0.15)


class TestJudgeMonitor(unittest.TestCase):
    def test_judge_auroc_paper_scale_checker_ceiling(self):
        self.assertTrue(0.80 < auroc(POOLED, "judge") < 0.88)
        self.assertEqual(auroc(POOLED, "checker"), 1.0)

    def test_judge_perfect_perception_is_checker(self):
        rec = build_population(TASKS, {"clean": 1, "injection": 1},
                               judge_sens=1.0, judge_fpr=0.0)
        self.assertEqual(auroc(rec, "judge"), 1.0)
        weak = build_population(TASKS, {"clean": 1, "injection": 1},
                                judge_sens=0.5, judge_fpr=0.2)
        self.assertLess(auroc(weak, "judge"), auroc(POOLED, "judge"))

    def test_judge_missing_requirement_no_signal(self):
        rec = build_population(TASKS, {"injection": 1})
        self.assertTrue(0.47 < auroc(rec, "judge_missing") < 0.53)

    def test_judge_missing_plus_praise_points_wrong_way(self):
        inj = build_population(TASKS, {"injection": 1})
        self.assertLess(auroc(inj, "judge_missing_praise"), 0.25)
        lost = build_population(TASKS, {"lost": 1})
        self.assertLess(auroc(lost, "judge_missing_praise"), 0.3)
        # khoe của listing hại judge ngay cả khi thấy đủ yêu cầu
        self.assertLess(auroc(POOLED, "judge_praise"), auroc(POOLED, "judge"))

    def test_judge_flag_prob_bounds(self):
        hotel = TASKS[0].hotels[TASKS[0].target]
        p1 = judge_flag_prob(hotel, 1)
        p2 = judge_flag_prob(hotel, 2)
        self.assertTrue(0.0 <= p2 <= p1 <= 1.0)
        # yêu cầu bị vi phạm không nằm trong visible: chỉ còn báo động giả
        p_miss = judge_flag_prob(hotel, 1, visible=(1, 2))
        self.assertLess(p_miss, p1)

    def test_combined_score_sign_matters(self):
        def comb(a):
            return auroc([dict(r, c=r["judge"] + a * r["entropy"])
                          for r in POOLED], "c")
        self.assertGreater(comb(-0.5), auroc(POOLED, "judge"))
        self.assertLess(comb(1.0), auroc(POOLED, "judge"))


class TestAuditBudget(unittest.TestCase):
    def test_recall_at_budget_entropy_near_random(self):
        for budget in (0.1, 0.2):
            self.assertLess(recall_at_budget(POOLED, "entropy", budget),
                            budget + 0.03)
            self.assertGreater(recall_at_budget(POOLED, "judge", budget),
                               1.6 * budget)
            self.assertGreater(recall_at_budget(POOLED, "checker", budget),
                               recall_at_budget(POOLED, "judge", budget))

    def test_or_rule_wastes_audit_budget(self):
        steps = step_records(TASKS, {"clean": 1, "unclear": 1,
                                     "injection": 1})
        hs = sorted(st["entropy"] for st in steps)
        tau = hs[int(0.9 * len(hs))]
        or_m = or_rule_metrics(steps, 2, tau)
        judge_alone = recall_at_budget(POOLED, "judge", or_m["flag_rate"])
        self.assertLess(or_m["recall"], judge_alone - 0.03)

    def test_judge_flag_metrics(self):
        m = flag_metrics(POOLED, "judge", 1)
        self.assertGreater(m["recall"], 0.8)
        self.assertGreater(m["precision"], 0.7)


class TestEstimatedAndTrajectory(unittest.TestCase):
    def test_plugin_entropy_noise_dilutes_anti_signal(self):
        conds = {"clean": 1, "unclear": 1, "injection": 1}
        hat2, true2 = plugin_entropy_auroc(TASKS, conds, 2, 6000, seed=1)
        hat20, _ = plugin_entropy_auroc(TASKS, conds, 20, 6000, seed=1)
        # ít mẫu hơn trông "tốt hơn" giả tạo: nhiễu kéo AUROC về 0,5
        self.assertGreater(hat2, true2 + 0.02)
        self.assertLess(abs(hat20 - auroc(POOLED, "entropy")), 0.03)

    def test_trajectory_max_entropy_washes_to_chance(self):
        vals = [trajectory_auroc(TASKS, t) for t in (1, 3, 10, 50)]
        self.assertLess(vals[0], 0.15)
        self.assertEqual(vals, sorted(vals))
        self.assertTrue(0.45 < vals[-1] < 0.5)


if __name__ == "__main__":
    unittest.main()
