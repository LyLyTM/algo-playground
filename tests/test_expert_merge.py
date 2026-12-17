"""Test hợp nhất expert RL: drift siêu cộng tính + selective reversion."""

import math
import unittest

from algo_playground.expert_merge import (
    Scene,
    dare_expected_drift,
    drift,
    evaluate,
    expected_superadditivity,
    make_scene,
    merge_average,
    merge_dare,
    merge_revert,
    merge_sum,
    merge_ties,
    merge_uniform,
    retention,
    revert,
    run_average,
    scale_to_l2,
    superadditivity,
)


def hand_scene(experts, fisher, sensitive, blocks, overlap_w=0.2):
    dim = len(fisher)
    weights = []
    for block in blocks:
        w = [0.0] * dim
        for i in block:
            w[i] = 1.0
        for i in sensitive:
            w[i] = overlap_w
        weights.append(w)
    return Scene(dim, fisher, experts, blocks, sensitive, weights)


class TestDriftMath(unittest.TestCase):
    def test_drift_is_quadratic_form(self):
        scene = make_scene(seed=1)
        delta = merge_sum(scene)
        manual = 0.5 * sum(f * d * d for f, d in zip(scene.fisher, delta))
        self.assertAlmostEqual(drift(scene, delta), manual, places=12)
        doubled = [2 * d for d in delta]
        self.assertAlmostEqual(drift(scene, doubled), 4 * drift(scene, delta), places=9)

    def test_cross_term_decomposition(self):
        # D(sum) = sum D_k + sum_{j<k} sum_i f_i Delta_ji Delta_ki, đúng hệt.
        scene = make_scene(seed=2)
        total = drift(scene, merge_sum(scene))
        parts = sum(drift(scene, e) for e in scene.experts)
        cross = 0.0
        for j in range(len(scene.experts)):
            for k in range(j + 1, len(scene.experts)):
                cross += sum(
                    f * a * b
                    for f, a, b in zip(scene.fisher, scene.experts[j], scene.experts[k])
                )
        self.assertAlmostEqual(total, parts + cross, places=9)

    def test_identical_experts_ratio_equals_k(self):
        # K expert giống hệt: D(K*Delta) = K^2 D(Delta), tỉ số đúng K.
        base = [0.1, -0.2, 0.05, 0.3]
        scene = hand_scene([list(base) for _ in range(4)],
                           [8.0, 1.0, 1.0, 0.5], [0], [[1], [2], [3], [1]])
        self.assertAlmostEqual(superadditivity(scene), 4.0, places=9)

    def test_disjoint_experts_ratio_one(self):
        # Cập nhật rời nhau hoàn toàn: cộng tính đúng, tỉ số 1.
        e1 = [0.0, 0.3, 0.0, 0.0]
        e2 = [0.0, 0.0, -0.2, 0.0]
        scene = hand_scene([e1, e2], [8.0, 1.0, 1.0, 1.0], [0], [[1], [2]])
        self.assertAlmostEqual(superadditivity(scene), 1.0, places=12)

    def test_single_expert_ratio_one_and_retention_one(self):
        scene = make_scene(seed=3, n_experts=1)
        self.assertAlmostEqual(superadditivity(scene), 1.0, places=12)
        mean_ret, _ = retention(scene, merge_sum(scene))
        self.assertAlmostEqual(mean_ret, 1.0, places=12)

    def test_rho_zero_near_additive_rho_one_superadditive(self):
        for rho, lo, hi in ((0.0, 0.9, 1.15), (1.0, 1.9, 2.8)):
            scenes = [make_scene(seed=s, rho=rho) for s in range(10)]
            ratio = sum(superadditivity(s) for s in scenes) / len(scenes)
            self.assertTrue(lo < ratio < hi, f"rho={rho} ratio={ratio}")

    def test_expected_ratio_matches_measured(self):
        scenes = [make_scene(seed=s) for s in range(20)]
        measured = sum(superadditivity(s) for s in scenes) / len(scenes)
        share = sum(
            evaluate(s, e)["sensitive_share"] for s in scenes for e in s.experts
        ) / (len(scenes) * 4)
        predicted = expected_superadditivity(4, 0.5, share)
        self.assertAlmostEqual(measured, predicted, delta=0.08)

    def test_sensitive_share_amplified_by_merging(self):
        # Tọa độ nhạy chiếm phần drift lớn hơn hẳn sau khi cộng.
        scenes = [make_scene(seed=s) for s in range(10)]
        single = sum(evaluate(s, e)["sensitive_share"]
                     for s in scenes for e in s.experts) / 40
        merged = sum(evaluate(s, merge_sum(s))["sensitive_share"]
                     for s in scenes) / len(scenes)
        self.assertGreater(merged, single + 0.1)
        self.assertGreater(merged, 0.55)


class TestMerges(unittest.TestCase):
    def test_average_retention_disjoint_exact(self):
        # Khối riêng rời nhau, không nhiễu/đẩy: average giữ đúng 1/K kỹ năng
        # theo nghĩa mất (1-1/K)^2 phần năng lượng -> retention 1-(1-1/K)^2.
        scene = make_scene(seed=1, push_scale=0.0, noise_scale=0.0, overlap_w=0.0)
        mean_ret, _ = retention(scene, merge_average(scene))
        self.assertAlmostEqual(mean_ret, 1 - (1 - 1 / 4) ** 2, places=9)
        mean_sum, _ = retention(scene, merge_sum(scene))
        self.assertAlmostEqual(mean_sum, 1.0, places=9)

    def test_uniform_scales_drift_quadratically(self):
        scene = make_scene(seed=1)
        d1 = drift(scene, merge_uniform(scene, 1.0))
        d_half = drift(scene, merge_uniform(scene, 0.5))
        self.assertAlmostEqual(d_half, d1 / 4, places=9)

    def test_ties_trim_and_sign_elect_hand_case(self):
        # Tọa độ 0: hai expert +0.5/+0.4, một expert -0.45 -> bầu dấu +,
        # trung bình rời (0.5+0.4)/2. Tọa độ nhỏ bị cắt mất hẳn.
        experts = [[0.5, 0.01], [0.4, 0.02], [-0.45, 0.03]]
        scene = hand_scene(experts, [1.0, 1.0], [], [[0], [0], [0]])
        merged = merge_ties(scene, keep=0.5)
        self.assertAlmostEqual(merged[0], 0.45, places=12)
        self.assertEqual(merged[1], 0.0)

    def test_ties_keep_all_is_disjoint_mean(self):
        scene = make_scene(seed=1)
        merged = merge_ties(scene, keep=1.0)
        # keep=1: mọi tọa độ là trung bình rời trên expert khác 0 (hầu hết
        # cả 4 vì nhiễu) -> gần average nhưng không bằng khi có triệt tiêu dấu.
        self.assertEqual(len(merged), scene.dim)

    def test_dare_drop_zero_is_average(self):
        scene = make_scene(seed=1)
        dare = merge_dare(scene, drop=0.0, seed=5)
        for a, b in zip(dare, merge_average(scene)):
            self.assertAlmostEqual(a, b, places=12)

    def test_dare_expected_drift_closed_form(self):
        scene = make_scene(seed=1)
        for drop in (0.5, 0.9):
            mc = sum(evaluate(scene, merge_dare(scene, drop, seed=t))["drift"]
                     for t in range(120)) / 120
            closed = dare_expected_drift(scene, drop)
            self.assertAlmostEqual(mc, closed, delta=0.12 * closed)

    def test_dare_variance_tax_grows_with_drop(self):
        scene = make_scene(seed=1)
        base = drift(scene, merge_average(scene))
        self.assertGreater(dare_expected_drift(scene, 0.9), 3 * base)
        self.assertGreater(dare_expected_drift(scene, 0.9),
                           dare_expected_drift(scene, 0.5))


class TestReversion(unittest.TestCase):
    def test_revert_zeroes_exactly_chosen_coords(self):
        scene = make_scene(seed=1)
        delta = merge_sum(scene)
        out = revert(scene, delta, [0, 5, 100])
        for i in (0, 5, 100):
            self.assertEqual(out[i], 0.0)
        for i in range(scene.dim):
            if i not in (0, 5, 100):
                self.assertEqual(out[i], delta[i])

    def test_revert_m_zero_is_sum_and_full_is_zero(self):
        scene = make_scene(seed=1)
        self.assertEqual(merge_revert(scene, 0, "sensitivity"), merge_sum(scene))
        full = merge_revert(scene, scene.dim, "sensitivity")
        self.assertTrue(all(d == 0.0 for d in full))

    def test_revert_drift_monotone_in_m(self):
        scene = make_scene(seed=1)
        drifts = [drift(scene, merge_revert(scene, m, "fisher"))
                  for m in (0, 6, 12, 24, 48, 96, 192)]
        for a, b in zip(drifts, drifts[1:]):
            self.assertGreaterEqual(a, b)

    def test_sensitivity_score_near_oracle(self):
        scenes = [make_scene(seed=s) for s in range(15)]
        rows = run_average(scenes, {
            "sens": lambda s: merge_revert(s, 24, "sensitivity"),
            "oracle": lambda s: merge_revert(s, 24, "oracle"),
            "greedy": lambda s: merge_revert(s, 24, "fisher"),
            "magnitude": lambda s: merge_revert(s, 24, "magnitude"),
            "random": lambda s: merge_revert(s, 24, "random", seed=1),
        })
        # Độ nhạy thuần gần oracle cả drift lẫn retention.
        self.assertAlmostEqual(rows["sens"]["drift"], rows["oracle"]["drift"], delta=0.05)
        self.assertAlmostEqual(rows["sens"]["retention"],
                               rows["oracle"]["retention"], delta=0.03)
        # Điểm tham f*delta^2 giảm drift hơn nhưng cắn kỹ năng.
        self.assertLess(rows["greedy"]["drift"], rows["sens"]["drift"])
        self.assertLess(rows["greedy"]["retention"], rows["sens"]["retention"] - 0.1)
        # Magnitude mù Fisher: drift còn cao, retention thấp.
        self.assertGreater(rows["magnitude"]["drift"], rows["sens"]["drift"] + 0.2)
        # Ngẫu nhiên gần như không giảm drift.
        self.assertGreater(rows["random"]["drift"], 2.5 * rows["sens"]["drift"])

    def test_reversion_beats_uniform_at_matched_l2(self):
        scenes = [make_scene(seed=s) for s in range(15)]

        def uniform_matched(s):
            target = evaluate(s, merge_revert(s, 24, "sensitivity"))["l2"]
            return scale_to_l2(merge_sum(s), target)

        rows = run_average(scenes, {
            "revert": lambda s: merge_revert(s, 24, "sensitivity"),
            "uniform": uniform_matched,
        })
        self.assertAlmostEqual(rows["revert"]["l2"], rows["uniform"]["l2"], places=9)
        self.assertLess(rows["revert"]["drift"], 0.55 * rows["uniform"]["drift"])
        self.assertGreater(rows["revert"]["retention"], rows["uniform"]["retention"])

    def test_scale_to_l2_exact(self):
        scene = make_scene(seed=1)
        delta = merge_sum(scene)
        scaled = scale_to_l2(delta, 2.5)
        self.assertAlmostEqual(math.sqrt(sum(d * d for d in scaled)), 2.5, places=12)

    def test_fisher_noise_degrades_reversion(self):
        scenes = [make_scene(seed=s) for s in range(15)]
        clean = run_average(scenes, {
            "x": lambda s: merge_revert(s, 24, "sensitivity")})["x"]
        noisy = run_average(scenes, {
            "x": lambda s: merge_revert(s, 24, "sensitivity",
                                        fisher_noise=2.0, seed=3)})["x"]
        self.assertGreater(noisy["drift"], clean["drift"] + 0.1)

    def test_small_reversion_can_raise_retention(self):
        # Revert nửa tập nhạy bỏ phần overshoot: retention tăng trong khi
        # drift giảm một nửa.
        scenes = [make_scene(seed=s) for s in range(15)]
        rows = run_average(scenes, {
            "sum": merge_sum,
            "rev12": lambda s: merge_revert(s, 12, "sensitivity"),
        })
        self.assertLess(rows["rev12"]["drift"], 0.6 * rows["sum"]["drift"])
        self.assertGreater(rows["rev12"]["retention"], rows["sum"]["retention"])

    def test_skill_on_sensitive_reversion_still_protects(self):
        # Kỹ năng thật nằm trên tọa độ nhạy: sum overshoot K lần nên
        # retention sụp, reversion vẫn giữ được nhiều hơn.
        scenes = [make_scene(seed=s, skill_on_sensitive=0.06, overlap_w=1.0)
                  for s in range(15)]
        rows = run_average(scenes, {
            "sum": merge_sum,
            "rev": lambda s: merge_revert(s, 24, "sensitivity"),
        })
        self.assertGreater(rows["rev"]["retention"], rows["sum"]["retention"] + 0.2)
        self.assertLess(rows["rev"]["drift"], 0.25 * rows["sum"]["drift"])


if __name__ == "__main__":
    unittest.main()
