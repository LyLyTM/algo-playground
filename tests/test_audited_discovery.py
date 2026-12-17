"""Test khám phá có kiểm toán (mô phỏng Audited Discovery arXiv:2612.23740)."""

import math
import random
import unittest

from algo_playground.audited_discovery import (
    bh_reject,
    bonferroni_reject,
    evaluate,
    expected_false_claims,
    make_scene,
    norm_cdf,
    p_from_z,
    power_at,
    run_average,
    winners_curse,
)


class TestPrimitives(unittest.TestCase):
    def test_norm_cdf_known_values(self):
        self.assertAlmostEqual(norm_cdf(0.0), 0.5, places=12)
        self.assertAlmostEqual(norm_cdf(1.6448536269514722), 0.95, places=9)
        self.assertAlmostEqual(p_from_z(0.0), 0.5, places=12)
        self.assertAlmostEqual(p_from_z(2.3263478740408408), 0.01, places=9)

    def test_power_closed_form(self):
        # delta=0 -> power đúng bằng alpha mọi frac.
        for frac in (0.1, 0.5, 1.0):
            self.assertAlmostEqual(power_at(0.0, frac, 0.05), 0.05, places=6)
        # delta lớn, frac=1 -> power gần 1; tăng frac tăng power.
        self.assertGreater(power_at(5.0, 1.0, 0.05), 0.999)
        self.assertLess(power_at(3.0, 0.2, 0.05), power_at(3.0, 0.8, 0.05))

    def test_expected_false_claims(self):
        self.assertAlmostEqual(expected_false_claims(450, 0.05, 1), 22.5)
        self.assertAlmostEqual(
            expected_false_claims(450, 0.05, 10), 450 * (1 - 0.95**10)
        )
        self.assertEqual(expected_false_claims(0, 0.05, 5), 0.0)


class TestBH(unittest.TestCase):
    def test_bh_hand_example(self):
        # p sắp xếp: 0.001, 0.01, 0.04, 0.20; ngưỡng q*k/4 = .0125,.025,.0375,.05
        # k lớn nhất thỏa: k=2 (0.01<=.025), k=3 trượt (0.04>.0375) -> bác 2.
        self.assertEqual(
            bh_reject([0.20, 0.001, 0.04, 0.01], 0.05),
            [False, True, False, True],
        )

    def test_bh_step_up_rescues_smaller_p(self):
        # p_(2)=0.03 > 0.025 nhưng p_(3)=0.037 <= 0.0375 -> bác cả 3.
        self.assertEqual(
            bh_reject([0.001, 0.03, 0.037, 0.9], 0.05),
            [True, True, True, False],
        )

    def test_bh_extremes(self):
        self.assertEqual(bh_reject([], 0.05), [])
        self.assertEqual(bh_reject([0.9, 0.95], 0.05), [False, False])
        self.assertEqual(bh_reject([1e-9, 1e-8], 0.05), [True, True])
        # q=1 bác bỏ tất cả.
        self.assertEqual(bh_reject([0.5, 0.99], 1.0), [True, True])

    def test_bonferroni_subset_of_bh(self):
        rng = random.Random(7)
        for _ in range(200):
            ps = [rng.random() for _ in range(50)]
            bonf = bonferroni_reject(ps, 0.05)
            bh = bh_reject(ps, 0.05)
            for b, h in zip(bonf, bh):
                if b:
                    self.assertTrue(h)
        self.assertEqual(bonferroni_reject([], 0.05), [])

    def test_bh_all_null_fdr_equals_q(self):
        # BH trên toàn null độc lập: FDR = P(bác bỏ ít nhất một) = q đúng.
        rng = random.Random(11)
        trials = 4000
        hits = sum(
            any(bh_reject([rng.random() for _ in range(200)], 0.05))
            for _ in range(trials)
        )
        self.assertAlmostEqual(hits / trials, 0.05, delta=0.012)


class TestScene(unittest.TestCase):
    def test_scene_counts_and_ranges(self):
        scene = make_scene(m=500, pi1=0.1, seed=3)
        self.assertEqual(sum(scene.truth), 50)
        for p in scene.p_disc + scene.p_audit + scene.p_full:
            self.assertTrue(0.0 <= p <= 1.0)

    def test_null_p_audit_uniform_despite_peeking(self):
        # Claim null chọn bằng p khám phá đã peek: p audit vẫn đều.
        vals = []
        for seed in range(60):
            scene = make_scene(tries=10, seed=seed)
            vals += [
                scene.p_audit[i]
                for i in range(500)
                if not scene.truth[i] and scene.p_disc[i] < 0.05
            ]
        self.assertGreater(len(vals), 5000)
        self.assertAlmostEqual(sum(vals) / len(vals), 0.5, delta=0.02)

    def test_self_report_false_claims_match_closed_form(self):
        # E[claim sai tự báo cáo] = m0*(1-(1-alpha)**tries).
        for tries in (1, 5, 10):
            avg = run_average(range(150), tries=tries)["self"]
            self.assertAlmostEqual(
                avg["false"], expected_false_claims(450, 0.05, tries),
                delta=3.0,
            )

    def test_self_report_true_claims_match_power(self):
        # tries=1: E[claim thật] = m1 * power(delta, frac, alpha).
        avg = run_average(range(200))["self"]
        self.assertAlmostEqual(
            avg["true"], 50 * power_at(3.0, 0.5, 0.05), delta=1.5
        )


class TestStrategies(unittest.TestCase):
    def test_audit_controls_fdr_under_heavy_peeking(self):
        # Điểm cốt lõi của protocol: tries=10 phá tự báo cáo và BH trên
        # dữ liệu khám phá, audit vẫn giữ FDR <= q.
        avg = run_average(range(250), tries=10)
        self.assertGreater(avg["self"]["fdr"], 0.6)
        self.assertGreater(avg["bh_disc"]["fdr"], 0.25)
        self.assertLessEqual(avg["audit"]["fdr"], 0.05)
        self.assertLessEqual(avg["audit_bonf"]["fdr"], 0.05)

    def test_audit_finds_more_true_than_bh_on_discovery(self):
        # Cùng FDR danh nghĩa q: audit báo nhiều phát hiện đúng hơn
        # correction trên nửa dữ liệu khám phá.
        avg = run_average(range(250))
        self.assertGreater(avg["audit"]["true"], 1.5 * avg["bh_disc"]["true"])
        self.assertLessEqual(avg["audit"]["fdr"], 0.05)
        # Nhưng vẫn dưới trần gộp toàn dữ liệu (giá của chia dữ liệu).
        self.assertLess(avg["audit"]["true"], avg["bh_full"]["true"])

    def test_self_report_fdp_high_when_pi1_low(self):
        avg = run_average(range(250), pi1=0.01)
        self.assertGreater(avg["self"]["fdr"], 0.75)
        self.assertLessEqual(avg["audit"]["fdr"], 0.06)

    def test_all_null_audit_rarely_reports(self):
        avg = run_average(range(1200), pi1=0.0)
        # Toàn null: FDP là 1 nếu báo bất cứ gì; FDR = P(báo) <= q
        # (dung sai Monte Carlo: sd ~ sqrt(q(1-q)/1200) ~ 0.006).
        self.assertLessEqual(avg["audit"]["fdr"], 0.07)
        self.assertLessEqual(avg["bh_disc"]["fdr"], 0.07)
        # Tự báo cáo thì gần như luôn báo ~25 claim sai.
        self.assertGreater(avg["self"]["false"], 20.0)
        self.assertAlmostEqual(avg["self"]["fdr"], 1.0, delta=0.01)

    def test_claim_threshold_interior_optimum(self):
        loose = run_average(range(200), claim_alpha=0.3)["audit"]
        mid = run_average(range(200), claim_alpha=0.05)["audit"]
        strict = run_average(range(200), claim_alpha=0.005)["audit"]
        self.assertGreater(mid["true"], loose["true"])
        self.assertGreater(mid["true"], strict["true"])

    def test_split_fraction_interior_optimum(self):
        small = run_average(range(200), frac=0.1)["audit"]
        mid = run_average(range(200), frac=0.5)["audit"]
        big = run_average(range(200), frac=0.9)["audit"]
        self.assertGreater(mid["true"], small["true"])
        self.assertGreater(mid["true"], big["true"])

    def test_peeking_taxes_audit_power_not_validity(self):
        clean = run_average(range(250), tries=1)["audit"]
        peeked = run_average(range(250), tries=10)["audit"]
        self.assertLess(peeked["true"], clean["true"])
        self.assertLessEqual(peeked["fdr"], 0.05)

    def test_winners_curse_null_claims_regress_to_zero(self):
        acc = {"null_z_disc": 0.0, "null_z_audit": 0.0,
               "true_z_disc": 0.0, "true_z_audit": 0.0}
        n = 120
        for seed in range(n):
            w = winners_curse(make_scene(tries=5, seed=seed))
            for k in acc:
                acc[k] += w[k] / n
        # Claim null trông như hiệu ứng z>2 ở khám phá, audit về ~0.
        self.assertGreater(acc["null_z_disc"], 1.8)
        self.assertAlmostEqual(acc["null_z_audit"], 0.0, delta=0.1)
        # Claim thật cũng bị thổi phồng nhưng audit giữ tín hiệu.
        self.assertGreater(acc["true_z_disc"], acc["true_z_audit"])
        self.assertGreater(acc["true_z_audit"], 1.5)

    def test_evaluate_report_consistency(self):
        scene = make_scene(seed=42)
        for rep in evaluate(scene).values():
            self.assertEqual(rep.reported, rep.true_found + rep.false_found)
            if rep.reported:
                self.assertAlmostEqual(
                    rep.fdp, rep.false_found / rep.reported
                )
            else:
                self.assertEqual(rep.fdp, 0.0)
            self.assertTrue(math.isfinite(rep.fdp))


if __name__ == "__main__":
    unittest.main()
