"""Test chứng nhận sparse attention bằng shadow key (mô phỏng Penumbra)."""

import math
import unittest

from algo_playground.penumbra import (
    interval_stats,
    make_scene,
    quantize_keys,
    run_average,
    select_dense,
    select_oracle,
    select_penumbra,
    select_shadow_topk,
    select_tile,
    shadow_intervals,
    storage_bits_per_key,
    tile_uppers,
    true_scores,
)


class TestIntervals(unittest.TestCase):
    def test_interval_contains_true_score_all_bits(self):
        for bits in (2, 3, 4, 6, 8):
            for seed in range(3):
                scene = make_scene(seed=seed)
                shadow, errs = quantize_keys(scene.keys, bits)
                for q in scene.queries:
                    lo, hi = shadow_intervals(scene, q, shadow, errs)
                    for a, s, b in zip(lo, true_scores(scene, q), hi):
                        self.assertLessEqual(a, s + 1e-9)
                        self.assertLessEqual(s, b + 1e-9)

    def test_width_shrinks_monotonically_with_bits(self):
        scene = make_scene(seed=1)
        widths = [interval_stats(scene, scene.queries[0], b)["mean_width"]
                  for b in (2, 3, 4, 6, 8)]
        for a, b in zip(widths, widths[1:]):
            self.assertGreater(a, b)

    def test_error_norm_is_exact(self):
        scene = make_scene(seed=2)
        shadow, errs = quantize_keys(scene.keys, 4)
        for k, kh, e in zip(scene.keys, shadow, errs):
            self.assertAlmostEqual(
                e, math.sqrt(sum((a - b) ** 2 for a, b in zip(k, kh))))

    def test_understated_norm_breaks_containment(self):
        # Lưu norm sai số thiếu (làm tròn xuống) -> khoảng không còn
        # chứa điểm thật, chứng nhận thành nói dối lặng lẽ.
        scene = make_scene(seed=1)
        shadow, errs = quantize_keys(scene.keys, 4)
        q = scene.queries[0]
        lo, hi = shadow_intervals(scene, q, shadow, errs, norm_scale=0.0)
        scores = true_scores(scene, q)
        violations = sum(1 for a, s, b in zip(lo, scores, hi)
                         if not (a - 1e-9 <= s <= b + 1e-9))
        self.assertGreater(violations, 0)

    def test_slack_grows_with_dim(self):
        # Cauchy-Schwarz lỏng ~sqrt(dim): sai số lượng tử gần trực giao q.
        slacks = []
        for dim in (8, 32, 128):
            scene = make_scene(dim=dim, seed=1)
            slacks.append(interval_stats(scene, scene.queries[0], 4)
                          ["median_slack"])
        self.assertLess(slacks[0], slacks[1])
        self.assertLess(slacks[1], slacks[2])
        self.assertGreater(slacks[1], 4.0)  # dim 32: lỏng nhiều lần

    def test_tile_upper_bounds_every_key_in_tile(self):
        scene = make_scene(seed=3)
        for q in scene.queries:
            uppers = tile_uppers(scene, q)
            for u, s in zip(uppers, true_scores(scene, q)):
                self.assertGreaterEqual(u + 1e-9, s)


class TestCertifiedSelection(unittest.TestCase):
    def test_certificate_never_violated(self):
        for tau in (0.5, 0.9, 0.99):
            for bits in (2, 4, 8):
                scene = make_scene(seed=1)
                for q in scene.queries:
                    sel = select_penumbra(scene, q, bits, tau)
                    self.assertTrue(sel.certified)
                    self.assertGreaterEqual(sel.retained, tau - 1e-9)

    def test_tile_certificate_never_violated(self):
        scene = make_scene(seed=1)
        for q in scene.queries:
            sel = select_tile(scene, q, 0.90)
            self.assertTrue(sel.certified)
            self.assertGreaterEqual(sel.retained, 0.90 - 1e-9)

    def test_oracle_is_floor(self):
        scene = make_scene(seed=1)
        avg = run_average(scene, {
            "oracle": lambda s, q: select_oracle(s, q, 0.90),
            "pen4": lambda s, q: select_penumbra(s, q, 4, 0.90),
            "tile": lambda s, q: select_tile(s, q, 0.90),
        })
        self.assertLessEqual(avg["oracle"]["frac_exact"],
                             avg["pen4"]["frac_exact"])
        self.assertLessEqual(avg["pen4"]["frac_exact"],
                             avg["tile"]["frac_exact"])

    def test_more_bits_fewer_exact(self):
        scene = make_scene(seed=1)
        fracs = []
        for bits in (2, 3, 4, 6, 8):
            avg = run_average(scene, {
                "p": lambda s, q, b=bits: select_penumbra(s, q, b, 0.90)})
            fracs.append(avg["p"]["frac_exact"])
        for a, b in zip(fracs, fracs[1:]):
            self.assertGreater(a, b)

    def test_higher_tau_more_exact(self):
        scene = make_scene(seed=1)
        fracs = []
        for tau in (0.5, 0.9, 0.99, 0.999):
            avg = run_average(scene, {
                "p": lambda s, q, t=tau: select_penumbra(s, q, 4, t)})
            fracs.append(avg["p"]["frac_exact"])
        for a, b in zip(fracs, fracs[1:]):
            self.assertLess(a, b)

    def test_tau_one_is_dense(self):
        scene = make_scene(seed=1)
        sel = select_penumbra(scene, scene.queries[0], 4, 1.0)
        self.assertEqual(sel.frac_exact, 1.0)
        self.assertAlmostEqual(sel.retained, 1.0)

    def test_dense_output_error_zero(self):
        scene = make_scene(seed=1)
        sel = select_dense(scene, scene.queries[0])
        self.assertAlmostEqual(sel.output_error, 0.0)
        self.assertAlmostEqual(sel.retained, 1.0)

    def test_shadow_topk_can_violate_tau(self):
        # Không khoảng -> không chứng nhận: ước lượng đạt tau nhưng
        # khối lượng thật có thể dưới tau.
        scene = make_scene(seed=1)
        sels = [select_shadow_topk(scene, q, 4, 0.90)
                for q in scene.queries]
        self.assertTrue(any(s.retained < 0.90 for s in sels))
        self.assertTrue(all(not s.certified for s in sels))

    def test_understated_norm_certificate_lies(self):
        scene = make_scene(seed=1)
        sels = [select_penumbra(scene, q, 4, 0.90, norm_scale=0.0)
                for q in scene.queries]
        self.assertTrue(all(s.certified for s in sels))
        self.assertTrue(any(s.retained < 0.90 for s in sels))


class TestRegimes(unittest.TestCase):
    def test_spread_hurts_tile_not_shadow(self):
        # Cụm càng tản, bán kính tile càng lớn -> bound chunk sụp;
        # shadow key từng key gần như không đổi.
        fracs = {}
        for spread in (0.15, 0.7):
            scene = make_scene(spread=spread, seed=1)
            fracs[spread] = run_average(scene, {
                "pen4": lambda s, q: select_penumbra(s, q, 4, 0.90),
                "tile": lambda s, q: select_tile(s, q, 0.90),
            })
        self.assertGreater(fracs[0.7]["tile"]["frac_exact"],
                           fracs[0.15]["tile"]["frac_exact"] + 0.3)
        self.assertLess(abs(fracs[0.7]["pen4"]["frac_exact"]
                            - fracs[0.15]["pen4"]["frac_exact"]), 0.1)

    def test_needle_found_by_shadow(self):
        scene = make_scene(seed=1, needle=True)
        q = scene.queries[0]
        scores = true_scores(scene, q)
        self.assertEqual(max(range(len(scores)), key=lambda i: scores[i]),
                         len(scores) - 1)
        sel = select_penumbra(scene, q, 4, 0.90)
        self.assertIn(len(scores) - 1, sel.exact)
        self.assertGreaterEqual(sel.retained, 0.90 - 1e-9)

    def test_per_tensor_scale_broken_by_outlier(self):
        scene = make_scene(seed=1)
        scene.keys[0][0] *= 30  # một kênh outlier kéo scale chung
        avg = run_average(scene, {
            "per_key": lambda s, q: select_penumbra(s, q, 4, 0.90, True),
            "per_tensor": lambda s, q: select_penumbra(s, q, 4, 0.90,
                                                       False),
        })
        self.assertGreater(avg["per_tensor"]["frac_exact"],
                           avg["per_key"]["frac_exact"] + 0.3)
        # nhưng chứng nhận vẫn đúng — chỉ đắt, không sai
        self.assertGreaterEqual(avg["per_tensor"]["min_retained"],
                                0.90 - 1e-9)

    def test_storage_accounting(self):
        st = storage_bits_per_key(32, 4)
        self.assertEqual(st["exact"], 512)
        self.assertEqual(st["shadow"], 32 * 4 + 32)
        self.assertLess(st["shadow"], st["exact"] / 3)


if __name__ == "__main__":
    unittest.main()
