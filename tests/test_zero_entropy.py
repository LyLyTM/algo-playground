"""Test zero entropy speculative decoding (arXiv:2612.25280)."""

import math
import random
import unittest

from algo_playground.zero_entropy import (
    acceptance_standard,
    bits_match,
    cdf_overlap,
    entropy,
    expected_tokens_per_round,
    generate,
    generate_standard,
    gumbel_match_mc,
    hedged_match,
    inv_cdf,
    make_pair,
    make_scene,
    match_unconditioned,
    mze_step,
    sequential_ze,
    sorted_order,
    standard_output_dist,
    tv_distance,
)


class TestCoupling(unittest.TestCase):
    def test_overlap_equals_mc(self):
        p, q = make_pair(sigma=0.6, seed=3)
        rng = random.Random(0)
        n = 40000
        match = sum(1 for _ in range(n) if inv_cdf(p, (u := rng.random())) == inv_cdf(q, u))
        self.assertAlmostEqual(match / n, cdf_overlap(p, q), delta=0.01)

    def test_overlap_bounded_by_maximal_coupling(self):
        for seed in range(30):
            p, q = make_pair(sigma=0.8, seed=seed)
            self.assertLessEqual(cdf_overlap(p, q), acceptance_standard(p, q) + 1e-12)
            self.assertLessEqual(
                cdf_overlap(p, q, sorted_order(q)), acceptance_standard(p, q) + 1e-12
            )

    def test_perfect_draft_conditioned_matches_always(self):
        p, q = make_pair(sigma=0.0, seed=1)
        self.assertAlmostEqual(cdf_overlap(p, q), 1.0)
        # Draft không điều kiện vẫn trượt: entropy sampling còn nguyên.
        self.assertLess(match_unconditioned(p, q), 0.5)
        self.assertAlmostEqual(
            match_unconditioned(p, q), sum(x * x for x in p)
        )

    def test_conditioned_beats_unconditioned(self):
        for sigma in (0.2, 0.5, 1.0):
            p, q = make_pair(sigma=sigma, seed=5)
            self.assertGreater(cdf_overlap(p, q), match_unconditioned(p, q))

    def test_gumbel_coupling_near_maximal(self):
        # Cùng p, q: Gumbel-max chung gần trần 1-TV hơn inverse-CDF
        # thứ tự vocab rất nhiều.
        p, q = make_pair(sigma=0.7, seed=5)
        g = gumbel_match_mc(p, q, trials=20000, seed=1)
        self.assertGreater(g, cdf_overlap(p, q) + 0.1)
        self.assertLessEqual(g, acceptance_standard(p, q) + 0.02)

    def test_order_matters(self):
        # Thứ tự khoảng đổi xác suất trùng: sắp xếp theo q khác vocab.
        diffs = []
        for seed in range(20):
            p, q = make_pair(sigma=0.7, seed=seed)
            diffs.append(abs(cdf_overlap(p, q) - cdf_overlap(p, q, sorted_order(q))))
        self.assertGreater(max(diffs), 0.05)

    def test_bits_zero_is_greedy_and_large_bits_is_overlap(self):
        p, q = make_pair(sigma=0.5, seed=2)
        greedy = p[max(range(len(q)), key=lambda i: q[i])]
        self.assertAlmostEqual(bits_match(p, q, 0), greedy)
        self.assertAlmostEqual(bits_match(p, q, 14), cdf_overlap(p, q), delta=0.01)

    def test_few_bits_capture_most_gain(self):
        p, q = make_pair(sigma=0.5, seed=2)
        full = cdf_overlap(p, q)
        self.assertGreater(bits_match(p, q, 3), 0.85 * full)

    def test_hedging_helps_only_when_draft_bad(self):
        p, q = make_pair(sigma=1.2, seed=4)
        self.assertGreater(hedged_match(p, q, 0.05), cdf_overlap(p, q))
        p0, q0 = make_pair(sigma=0.0, seed=4)
        self.assertLess(hedged_match(p0, q0, 0.05), 1.0)


class TestMzeStep(unittest.TestCase):
    def test_perfect_draft_no_distortion(self):
        p, q = make_pair(sigma=0.0, seed=1)
        r = mze_step(p, q)
        self.assertAlmostEqual(r.accept_prob, 1.0)
        self.assertAlmostEqual(r.tv, 0.0)
        for a, b in zip(r.dist, p):
            self.assertAlmostEqual(a, b)

    def test_accept_at_least_match_and_logp_gain(self):
        for sigma in (0.3, 0.7, 1.2):
            p, q = make_pair(sigma=sigma, seed=6)
            r = mze_step(p, q)
            self.assertGreaterEqual(r.accept_prob, r.match_prob)
            self.assertAlmostEqual(r.match_prob, cdf_overlap(p, q), delta=1e-9)
            # Token chốt trung bình "tốt" hơn theo log p, nhưng phân
            # phối lệch khỏi p và entropy co lại.
            self.assertGreater(r.mean_logp, -entropy(p))
            self.assertGreater(r.tv, 0.05)
            self.assertLess(r.entropy, entropy(p))

    def test_worse_draft_accept_falls_slower_than_match(self):
        # Draft càng tệ, trùng khớp sụp nhanh nhưng chấp nhận monotone
        # giảm chậm hơn nhiều — khoảng cách nới rộng, và giá là TV
        # phân phối chốt tăng đều.
        def avg(sigma, attr):
            return sum(
                getattr(mze_step(*make_pair(sigma=sigma, seed=s)), attr)
                for s in range(12)
            ) / 12

        gap_good = avg(0.3, "accept_prob") - avg(0.3, "match_prob")
        gap_bad = avg(1.2, "accept_prob") - avg(1.2, "match_prob")
        self.assertGreater(gap_bad, gap_good)
        self.assertGreater(avg(1.2, "tv"), avg(0.3, "tv"))
        self.assertLess(avg(1.2, "accept_prob"), avg(0.3, "accept_prob"))

    def test_dist_matches_mc(self):
        p, q = make_pair(sigma=0.7, seed=8)
        r = mze_step(p, q)
        rng = random.Random(0)
        counts = [0] * len(p)
        n = 60000
        for _ in range(n):
            u = rng.random()
            x, y = inv_cdf(p, u), inv_cdf(q, u)
            counts[y if p[y] >= p[x] else x] += 1
        mc = [c / n for c in counts]
        self.assertLess(tv_distance(mc, r.dist), 0.02)

    def test_standard_output_dist_is_p(self):
        for sigma in (0.0, 0.5, 1.5):
            p, q = make_pair(sigma=sigma, seed=9)
            for a, b in zip(standard_output_dist(p, q), p):
                self.assertAlmostEqual(a, b)


class TestGeneration(unittest.TestCase):
    def setUp(self):
        self.rng = random.Random(11)
        self.us = [self.rng.random() for _ in range(3000)]

    def test_ze_exact_oracle_all_sigma_gamma(self):
        for sigma in (0.0, 0.4, 1.0):
            scene = make_scene(sigma=sigma, seed=7)
            oracle = sequential_ze(scene, 0, self.us)
            for gamma in (1, 4, 8):
                r = generate(scene, 0, self.us, gamma=gamma, mode="ze")
                self.assertEqual(r.tokens, oracle)
                self.assertEqual(r.deviations, 0)

    def test_uncond_and_greedy_also_exact_but_slow(self):
        scene = make_scene(sigma=0.0, seed=7)
        oracle = sequential_ze(scene, 0, self.us)
        ze = generate(scene, 0, self.us, gamma=4, mode="ze")
        for mode in ("uncond", "greedy"):
            r = generate(scene, 0, self.us, gamma=4, mode=mode, seed=2)
            self.assertEqual(r.tokens, oracle)
            # q = p hoàn hảo mà vẫn ~1 token/vòng: entropy chưa bị gỡ.
            self.assertLess(r.tokens_per_round, 1.5)
        self.assertAlmostEqual(ze.tokens_per_round, 5.0)

    def test_mze_inequality_never_violated_but_deviates(self):
        scene = make_scene(sigma=0.6, seed=7)
        r = generate(scene, 0, self.us, gamma=4, mode="mze")
        self.assertEqual(r.violations, 0)
        self.assertGreater(r.deviations, 0)
        ze = generate(scene, 0, self.us, gamma=4, mode="ze")
        self.assertGreater(r.tokens_per_round, ze.tokens_per_round)
        self.assertGreater(r.mean_logp, ze.mean_logp)

    def test_tokens_per_round_formula(self):
        # beta đo từ một bước trung bình trên các hàng của scene.
        scene = make_scene(sigma=0.4, seed=7)
        beta = sum(
            cdf_overlap(scene.p(i), scene.q(i)) for i in range(scene.vocab)
        ) / scene.vocab
        r = generate(scene, 0, self.us, gamma=4, mode="ze")
        self.assertAlmostEqual(
            r.tokens_per_round, expected_tokens_per_round(beta, 4), delta=0.25
        )
        self.assertAlmostEqual(expected_tokens_per_round(1.0, 4), 5.0)
        self.assertAlmostEqual(expected_tokens_per_round(0.0, 4), 1.0)

    def test_standard_fast_but_not_same_sequence(self):
        scene = make_scene(sigma=0.4, seed=7)
        oracle = sequential_ze(scene, 0, self.us)
        std = generate_standard(scene, 0, len(self.us), gamma=4, seed=3)
        ze = generate(scene, 0, self.us, gamma=4, mode="ze")
        # Speculative thường chấp nhận nhiều hơn ZE thứ tự vocab
        # (ghép cặp tối đa), nhưng chuỗi khác oracle gần như mọi vị trí
        # sau điểm lệch đầu tiên.
        self.assertGreater(std.accept_rate, ze.accept_rate)
        same = sum(1 for a, b in zip(std.tokens, oracle) if a == b)
        self.assertLess(same / len(oracle), 0.5)

    def test_stale_bits_collapse_to_unconditioned(self):
        # Draft điều kiện trên u của vị trí kế tiếp (lệch một nhịp):
        # xác suất trùng rơi về mức không điều kiện.
        p, q = make_pair(sigma=0.3, seed=5)
        rng = random.Random(0)
        n = 40000
        match = sum(
            1
            for _ in range(n)
            if inv_cdf(p, rng.random()) == inv_cdf(q, rng.random())
        )
        self.assertAlmostEqual(match / n, match_unconditioned(p, q), delta=0.01)
        self.assertLess(match / n, cdf_overlap(p, q) - 0.2)


if __name__ == "__main__":
    unittest.main()
