"""Test AstralCache thu nhỏ (arXiv:2612.26411): Shapley game bằng chứng,
bộ chọn đáp án đối chiếu oracle Bayes liệt kê chính xác, nhân bản/bloc
tương quan, admission theo biên và học chéo entry."""

import math
import random
import unittest

from algo_playground.astral_cache import (
    Candidate,
    admission_curve,
    admission_stream,
    bayes_posterior,
    correct_reuse_at_error,
    evidence_value,
    evidence_weight,
    exact_accuracy,
    exact_accuracy_bloc,
    margin_shapley,
    margin_top1,
    margin_vote,
    select_bayes,
    select_count,
    select_mean,
    select_shapley_max,
    select_shapley_sum,
    select_top1,
    select_vote,
    select_vote_capped,
    select_vote_dedup,
    shapley_by_answer,
    shapley_exact,
    shapley_max_game,
    shapley_mc,
)


class TestShapleyGame(unittest.TestCase):
    def test_efficiency_sum_phi_equals_v_full(self):
        rng = random.Random(0)
        for _ in range(50):
            k = rng.randint(1, 8)
            w = [rng.uniform(0, 1) for _ in range(k)]
            a = [rng.randrange(3) for _ in range(k)]
            phi = shapley_exact(w, a)
            self.assertAlmostEqual(sum(phi), evidence_value(w, a, range(k)), places=9)

    def test_dummy_zero_weight_gets_zero(self):
        phi = shapley_exact([0.8, 0.0, 0.6], [0, 1, 1])
        self.assertAlmostEqual(phi[1], 0.0, places=12)

    def test_symmetry_equal_candidates_equal_phi(self):
        phi = shapley_exact([0.7, 0.7, 0.9], [1, 1, 0])
        self.assertAlmostEqual(phi[0], phi[1], places=12)

    def test_same_answer_additive_phi_equals_weight(self):
        w = [0.3, 0.5, 0.9]
        phi = shapley_exact(w, [2, 2, 2])
        for p, wi in zip(phi, w):
            self.assertAlmostEqual(p, wi, places=12)

    def test_distinct_answers_max_game_closed_form(self):
        rng = random.Random(1)
        for _ in range(50):
            k = rng.randint(1, 8)
            w = [rng.uniform(0, 1) for _ in range(k)]
            exact = shapley_exact(w, list(range(k)))
            closed = shapley_max_game(w)
            for p, q in zip(exact, closed):
                self.assertAlmostEqual(p, q, places=9)

    def test_max_game_single_and_equal_weights(self):
        self.assertEqual(shapley_max_game([0.7]), [0.7])
        phi = shapley_max_game([0.6, 0.6, 0.6])
        for p in phi:
            self.assertAlmostEqual(p, 0.2, places=12)

    def test_scaling_weights_scales_phi(self):
        w, a = [0.8, 0.6, 0.55], [0, 1, 1]
        phi1 = shapley_exact(w, a)
        phi2 = shapley_exact([3 * x for x in w], a)
        for p, q in zip(phi1, phi2):
            self.assertAlmostEqual(3 * p, q, places=9)

    def test_mc_estimator_converges_to_exact(self):
        w, a = [0.9, 0.7, 0.65, 0.5, 0.45], [0, 1, 1, 2, 1]
        exact = shapley_exact(w, a)
        mc = shapley_mc(w, a, 20000, random.Random(2))
        for p, q in zip(exact, mc):
            self.assertAlmostEqual(p, q, delta=0.01)

    def test_exact_rejects_too_many(self):
        with self.assertRaises(ValueError):
            shapley_exact([0.5] * 21, [0] * 21)

    def test_collective_evidence_overturns_narrow_leader(self):
        cands = [Candidate(0.62, 0), Candidate(0.58, 1),
                 Candidate(0.57, 1), Candidate(0.55, 1)]
        self.assertEqual(select_top1(cands), 0)
        self.assertEqual(select_vote(cands), 1)
        self.assertEqual(select_shapley_sum(cands), 1)
        self.assertEqual(select_shapley_max(cands), 1)
        totals = shapley_by_answer(cands)
        self.assertGreater(totals[1], totals[0])


class TestSelectorsExact(unittest.TestCase):
    def test_bayes_posterior_sums_to_one_and_favors_agreement(self):
        post = bayes_posterior([0.8, 0.8, 0.8], [1, 1, 0], 3)
        self.assertAlmostEqual(sum(post), 1.0, places=12)
        self.assertGreater(post[1], post[0])
        self.assertGreater(post[0], post[2])

    def test_bayes_weight_vote_equals_bayes_decision(self):
        # Hậu nghiệm Bayes tỉ lệ exp(sum log(r(m-1)/(1-r)) ủng hộ): bỏ
        # phiếu thang "bayes" là Bayes chính xác dưới độc lập, còn
        # log-odds thuần thiếu log(m-1) mỗi người ủng hộ nên lệch khi
        # số người ủng hộ các đáp án khác nhau.
        rng = random.Random(3)
        for _ in range(200):
            k = rng.randint(2, 6)
            cands = [Candidate(rng.uniform(0.51, 0.97), rng.randrange(3))
                     for _ in range(k)]
            self.assertEqual(
                select_vote(cands, "bayes", n_answers=3), select_bayes(cands, 3)
            )

    def test_exact_accuracy_collective_beats_top1_weak_profile(self):
        rel = [0.62, 0.58, 0.57, 0.55]
        top1 = exact_accuracy(rel, 3, select_top1)
        vote = exact_accuracy(rel, 3, select_vote)
        shap = exact_accuracy(rel, 3, select_shapley_sum)
        bayes = exact_accuracy(rel, 3, lambda c: select_bayes(c, 3))
        self.assertAlmostEqual(top1, 0.62, places=9)
        self.assertGreater(vote, top1 + 0.08)
        self.assertGreaterEqual(bayes + 1e-9, shap)
        self.assertGreaterEqual(bayes + 1e-9, vote)

    def test_exact_accuracy_strong_leader_vote_can_lose(self):
        # Một ứng viên 0,9 + ba ứng viên 0,6: bỏ phiếu trọng số thua
        # top-1, max-Shapley ngang oracle Bayes.
        rel = [0.9, 0.6, 0.6, 0.6]
        self.assertLess(exact_accuracy(rel, 3, select_vote), 0.9)
        self.assertAlmostEqual(
            exact_accuracy(rel, 3, select_shapley_max),
            exact_accuracy(rel, 3, lambda c: select_bayes(c, 3)),
            places=9,
        )

    def test_mean_selector_punishes_crowd(self):
        rel = [0.75] * 6
        self.assertGreater(
            exact_accuracy(rel, 3, select_vote),
            exact_accuracy(rel, 3, select_mean) + 0.3,
        )
        self.assertAlmostEqual(
            exact_accuracy(rel, 3, select_count),
            exact_accuracy(rel, 3, select_vote),
            places=9,
        )

    def test_exact_accuracy_rejects_large(self):
        with self.assertRaises(ValueError):
            exact_accuracy([0.7] * 9, 3, select_top1)


class TestClonesAndBloc(unittest.TestCase):
    def test_clone_flip_points(self):
        # Ứng viên đúng 0,95 vs bản sao sai 0,6: bỏ phiếu/tổng Shapley
        # lật ở 2 bản sao, max-Shapley lật ở 3, trần bằng chứng không lật.
        def cands(m):
            return [Candidate(0.95, 0)] + [Candidate(0.6, 1)] * m

        self.assertEqual(select_vote(cands(1)), 0)
        self.assertEqual(select_vote(cands(2)), 1)
        self.assertEqual(select_shapley_sum(cands(2)), 1)
        self.assertEqual(select_shapley_max(cands(2)), 0)
        self.assertEqual(select_shapley_max(cands(3)), 1)
        for m in range(1, 12):
            self.assertEqual(select_vote_capped(cands(m)), 0)
            self.assertEqual(select_top1(cands(m)), 0)

    def test_clone_phi_dilution(self):
        phi2 = shapley_exact([0.95, 0.6, 0.6], [0, 1, 1])
        phi5 = shapley_exact([0.95] + [0.6] * 5, [0] + [1] * 5)
        self.assertLess(phi5[0], phi2[0])          # dẫn đầu bị pha loãng
        self.assertGreater(phi5[1], phi2[1])       # phi bản sao tăng về 0,6
        self.assertLess(phi5[1], 0.6)

    def test_bloc_correlation_collapses_collective(self):
        rel = [0.85, 0.7, 0.7, 0.7, 0.7]
        bloc = [1, 2, 3, 4]
        indep = exact_accuracy_bloc(rel, bloc, 0.0, 3, select_vote)
        full = exact_accuracy_bloc(rel, bloc, 1.0, 3, select_vote)
        self.assertGreater(indep, 0.92)
        self.assertAlmostEqual(full, 0.70, places=9)
        self.assertAlmostEqual(
            exact_accuracy_bloc(rel, bloc, 1.0, 3, select_top1), 0.85, places=9
        )

    def test_dedup_protects_bloc_but_costs_independence(self):
        rel = [0.85, 0.7, 0.7, 0.7, 0.7]
        bloc = [1, 2, 3, 4]
        # Bloc sao chép hoàn toàn: khử trùng khôi phục top-1.
        self.assertAlmostEqual(
            exact_accuracy_bloc(rel, bloc, 1.0, 3, select_vote_dedup),
            0.85, places=9,
        )
        # Bloc thật ra độc lập: khử trùng xóa bằng chứng thật, thua bỏ phiếu.
        self.assertLess(
            exact_accuracy_bloc(rel, bloc, 0.0, 3, select_vote_dedup),
            exact_accuracy_bloc(rel, bloc, 0.0, 3, select_vote) - 0.05,
        )


class TestAdmission(unittest.TestCase):
    def test_margins(self):
        cands = [Candidate(0.9, 0), Candidate(0.6, 1), Candidate(0.55, 1)]
        self.assertAlmostEqual(margin_top1(cands), 0.3, places=12)
        self.assertGreater(margin_vote(cands), 0)
        self.assertGreater(margin_shapley(cands), 0)
        unanimous = [Candidate(0.9, 0), Candidate(0.8, 0)]
        self.assertAlmostEqual(margin_top1(unanimous), 0.9, places=12)
        self.assertAlmostEqual(margin_vote(unanimous), 1.0, places=12)

    def test_admission_curve_and_budget(self):
        samples = [(0.9, True), (0.8, True), (0.7, False), (0.6, True)]
        curve = admission_curve(samples)
        self.assertEqual(len(curve), 4)
        # Ngân sách lỗi 0: chỉ ngưỡng 0,8 (2 đúng/2) hoặc 0,9.
        self.assertAlmostEqual(correct_reuse_at_error(samples, 0.0), 0.5)
        # Ngân sách 25%: nhận hết, 3/4 đúng.
        self.assertAlmostEqual(correct_reuse_at_error(samples, 0.25), 0.75)
        self.assertAlmostEqual(correct_reuse_at_error([(0.9, False)], 0.0), 0.0)

    def test_cross_entry_pooling_helps_new_entries(self):
        samples = admission_stream(
            [0.98, 0.92, 0.75, 0.55], [0.4, 0.3, 0.2, 0.1],
            40000, seed=3,
        )
        own = correct_reuse_at_error(samples["own"], 0.05)
        pooled = correct_reuse_at_error(samples["pooled"], 0.05)
        self.assertGreater(pooled, own + 0.25)

    def test_stale_pooled_history_hurts_after_shift(self):
        # Ngưỡng admission hiệu chuẩn trước dịch chuyển để lỗi <= 5%,
        # giữ nguyên sau khi độ tin cậy nhóm sụp: pooled tin lịch sử cũ
        # nên lỗi thực vượt ngân sách nhiều lần. Quét lại ngưỡng sau
        # dịch chuyển thì tự thích ứng — hại nằm ở ngưỡng cố định.
        rel, weights = [0.98, 0.92, 0.75, 0.55], [0.4, 0.3, 0.2, 0.1]
        pre = admission_stream(rel, weights, 40000, seed=3)
        tau = max(
            ((cr, t) for t, _r, err, cr in admission_curve(pre["pooled"])
             if err <= 0.05),
            default=(0.0, 1.0),
        )[1]
        post = admission_stream(
            rel, weights, 40000, seed=3,
            shifted_reliability=[0.85, 0.8, 0.6, 0.5],
        )
        admitted = [ok for conf, ok in post["pooled"] if conf >= tau]
        self.assertGreater(len(admitted), 1000)
        error = 1.0 - sum(admitted) / len(admitted)
        self.assertGreater(error, 0.12)

    def test_evidence_weight_transforms(self):
        self.assertEqual(evidence_weight(0.7, "score"), 0.7)
        self.assertAlmostEqual(evidence_weight(0.5, "logodds"), 0.0)
        self.assertAlmostEqual(evidence_weight(0.5, "power", 2.0), 0.25)
        with self.assertRaises(ValueError):
            evidence_weight(1.5)
        with self.assertRaises(ValueError):
            evidence_weight(0.5, "nope")


if __name__ == "__main__":
    unittest.main()
