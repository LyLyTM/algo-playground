import math
import random
import unittest

from algo_playground.best_of_k import (
    METHODS,
    argmax_pick,
    bok_pass_rate_mc,
    bok_quality,
    bok_shortfall,
    copeland_pick,
    cosine,
    deploy_quality,
    dot,
    evaluate,
    expected_max_normal,
    fit_logistic,
    fit_ridge,
    hack_quality,
    learn,
    make_scene,
    norm,
    sample_prompt,
    sample_response,
    sigmoid,
    tie_probability,
)


class TestClosedForms(unittest.TestCase):
    def test_expected_max_k1_zero(self):
        self.assertEqual(expected_max_normal(1), 0.0)

    def test_expected_max_known_values(self):
        # E[max 2 N(0,1)] = 1/sqrt(pi); k=4,16 theo bảng số.
        self.assertAlmostEqual(expected_max_normal(2), 1 / math.sqrt(math.pi), places=3)
        self.assertAlmostEqual(expected_max_normal(4), 1.0294, places=3)
        self.assertAlmostEqual(expected_max_normal(16), 1.7660, places=3)

    def test_expected_max_monotone_concave(self):
        vals = [expected_max_normal(k) for k in (2, 4, 8, 16, 32, 64)]
        self.assertTrue(all(b > a for a, b in zip(vals, vals[1:])))
        gains = [b - a for a, b in zip(vals, vals[1:])]
        self.assertTrue(all(b < a for a, b in zip(gains, gains[1:])))

    def test_tie_probability_endpoints(self):
        self.assertAlmostEqual(tie_probability(0.0), 0.5, places=12)
        self.assertAlmostEqual(tie_probability(1.0), 2 / 3, places=12)
        self.assertGreater(tie_probability(10.0), 0.95)
        self.assertLess(tie_probability(10.0), 1.0)

    def test_tie_probability_matches_mc(self):
        scene = make_scene(sigma_c=3.0)
        rng = random.Random(3)
        ties = sum(
            1 for _ in range(4000)
            if (lambda ys: ys[0] == ys[1])(sample_prompt(scene, rng)[3])
        )
        self.assertAlmostEqual(ties / 4000, tie_probability(3.0), delta=0.02)

    def test_bok_quality_oracle_and_orthogonal(self):
        scene = make_scene()
        self.assertAlmostEqual(
            bok_quality(scene.w, scene, 16), expected_max_normal(16), places=9)
        # theta trực giao w: chọn ngẫu nhiên theo chất lượng, kỳ vọng 0.
        rng = random.Random(123)  # khác seed của make_scene để u không song song w
        u = [rng.gauss(0, 1) for _ in range(scene.d)]
        c = dot(u, scene.w)
        u = [a - c * b for a, b in zip(u, scene.w)]
        self.assertAlmostEqual(bok_quality(u, scene, 16), 0.0, places=9)
        self.assertAlmostEqual(
            bok_shortfall(u, scene, 16), expected_max_normal(16), places=9)

    def test_bok_quality_matches_mc(self):
        scene = make_scene(sigma_c=2.0)
        theta = [a + 0.5 * b for a, b in zip(scene.w, [1.0] + [0.0] * 7)]
        rng = random.Random(11)
        total, trials = 0.0, 3000
        for _ in range(trials):
            xs = [sample_response(scene, rng) for _ in range(16)]
            total += dot(scene.w, xs[argmax_pick(theta, xs)])
        self.assertAlmostEqual(total / trials, bok_quality(theta, scene, 16), delta=0.05)

    def test_offset_shift_invariance_of_quality(self):
        # Cộng hằng số vào mọi offset không đổi response được chọn/chất lượng
        # tương đối: pass rate đổi, w·x_chọn thì không.
        scene = make_scene(sigma_c=0.0)
        rng = random.Random(4)
        xs = [sample_response(scene, rng) for _ in range(8)]
        pick = argmax_pick(scene.w, xs)
        self.assertEqual(pick, max(range(8), key=lambda i: dot(scene.w, xs[i])))


class TestLearners(unittest.TestCase):
    def test_real_pair_exact_without_noise(self):
        scene = make_scene(sigma_c=5.0)
        theta, _ = learn(scene, 200, "real_pair", seed=1)
        self.assertGreater(cosine(theta, scene.w), 0.999999)

    def test_real_pair_degrades_with_reward_noise(self):
        scene = make_scene(sigma_c=3.0)
        clean, _ = learn(scene, 400, "real_pair", seed=1)
        noisy, _ = learn(scene, 400, "real_pair", seed=1, reward_noise=2.0)
        self.assertGreater(cosine(clean, scene.w), cosine(noisy, scene.w))

    def test_two_bit_labels_never_wrong(self):
        # Cặp khác bit: winner luôn có w·x lớn hơn, bất kể offset.
        scene = make_scene(sigma_c=10.0)
        rng = random.Random(6)
        checked = 0
        for _ in range(2000):
            c, xs, rs, ys = sample_prompt(scene, rng)
            if ys[0] != ys[1]:
                winner = xs[0] if ys[0] > ys[1] else xs[1]
                loser = xs[1] if ys[0] > ys[1] else xs[0]
                self.assertGreater(dot(scene.w, winner), dot(scene.w, loser))
                checked += 1
        self.assertGreater(checked, 50)

    def test_two_bit_pair_count_matches_tie_rate(self):
        scene = make_scene(sigma_c=3.0)
        _, info = learn(scene, 4000, "two_bit", seed=2)
        self.assertAlmostEqual(
            info["pairs"] / 4000, 1 - tie_probability(3.0), delta=0.02)

    def test_all_methods_recover_direction(self):
        scene = make_scene(sigma_c=1.0)
        for method in METHODS:
            theta, _ = learn(scene, 3000, method, seed=3)
            self.assertGreater(cosine(theta, scene.w), 0.9, method)

    def test_huge_offset_kills_one_bit_not_two_bit(self):
        scene = make_scene(sigma_c=10.0)
        two = evaluate(scene, 2000, "two_bit", seeds=range(3))
        one = evaluate(scene, 2000, "one_bit", seeds=range(3))
        self.assertLess(two["shortfall"], 0.1)
        self.assertGreater(one["shortfall"], 5 * two["shortfall"])

    def test_more_prompts_help_one_bit(self):
        scene = make_scene(sigma_c=3.0)
        small = evaluate(scene, 200, "one_bit", seeds=range(3))
        big = evaluate(scene, 3200, "one_bit", seeds=range(3))
        self.assertLess(big["shortfall"], small["shortfall"])

    def test_label_flip_hurts(self):
        scene = make_scene(sigma_c=3.0)
        clean = evaluate(scene, 1600, "two_bit", seeds=range(3))
        flipped = evaluate(scene, 1600, "two_bit", seeds=range(3), flip=0.3)
        self.assertGreater(flipped["shortfall"], 3 * clean["shortfall"])

    def test_unknown_method_rejected(self):
        with self.assertRaises(ValueError):
            learn(make_scene(), 10, "khong_co")

    def test_fit_logistic_separable_direction(self):
        rng = random.Random(0)
        feats, labels = [], []
        for _ in range(500):
            x = [rng.gauss(0, 1), rng.gauss(0, 1)]
            feats.append(x)
            labels.append(1 if x[0] + 2 * x[1] > 0 else 0)
        theta = fit_logistic(feats, labels)
        self.assertGreater(cosine(theta, [1.0, 2.0]), 0.99)

    def test_fit_ridge_recovers_coefficients(self):
        rng = random.Random(0)
        feats = [[rng.gauss(0, 1) for _ in range(3)] for _ in range(300)]
        targets = [dot([1.0, -2.0, 0.5], x) for x in feats]
        theta = fit_ridge(feats, targets)
        for got, want in zip(theta, [1.0, -2.0, 0.5]):
            self.assertAlmostEqual(got, want, places=5)


class TestDeployment(unittest.TestCase):
    def _hack_dir(self, scene):
        rng = random.Random(5)
        u = [rng.gauss(0, 1) for _ in range(scene.d)]
        c = dot(u, scene.w)
        u = [a - c * b for a, b in zip(u, scene.w)]
        n = norm(u)
        return [a / n for a in u]

    def test_hack_quality_penalty_only_above_threshold(self):
        scene = make_scene()
        u = self._hack_dir(scene)
        x = [0.5 * a for a in u]
        self.assertAlmostEqual(hack_quality(x, scene, u), dot(scene.w, x), places=12)
        x2 = [3.0 * a for a in u]
        self.assertAlmostEqual(
            hack_quality(x2, scene, u), dot(scene.w, x2) - 0.5 * 4.0, places=12)

    def test_overoptimization_reverses_with_k(self):
        scene = make_scene()
        u = self._hack_dir(scene)
        theta = [a + 2.0 * b for a, b in zip(scene.w, u)]
        q4 = deploy_quality(theta, scene, u, 4, trials=600)
        q256 = deploy_quality(theta, scene, u, 256, trials=600)
        self.assertGreater(q4, q256 + 0.15)

    def test_oracle_theta_quality_grows_with_k(self):
        scene = make_scene()
        u = self._hack_dir(scene)
        q4 = deploy_quality(scene.w, scene, u, 4, trials=600)
        q64 = deploy_quality(scene.w, scene, u, 64, trials=600)
        self.assertGreater(q64, q4 + 0.5)

    def test_copeland_respects_slate(self):
        scene = make_scene()
        rng = random.Random(9)
        xs = [sample_response(scene, rng) for _ in range(20)]
        pick = copeland_pick(scene.w, xs, rng, slate=3)
        top3 = sorted(range(20), key=lambda i: -dot(scene.w, xs[i]))[:3]
        self.assertIn(pick, top3)

    def test_copeland_strong_signal_picks_best(self):
        # theta phóng đại: xác suất thắng từng cặp -> 1, Copeland = argmax.
        scene = make_scene()
        rng = random.Random(9)
        xs = [sample_response(scene, rng) for _ in range(12)]
        theta = [50.0 * a for a in scene.w]
        self.assertEqual(
            copeland_pick(theta, xs, rng), argmax_pick(scene.w, xs))

    def test_pass_rate_oracle_beats_random(self):
        scene = make_scene(sigma_c=1.0)
        oracle = bok_pass_rate_mc(scene.w, scene, 16, trials=2000)
        zero = bok_pass_rate_mc([0.0] * scene.d, scene, 16, trials=2000)
        self.assertGreater(oracle, zero + 0.1)
        self.assertAlmostEqual(zero, 0.5, delta=0.04)

    def test_sigmoid_symmetry(self):
        for z in (0.0, 1.0, -2.5, 10.0):
            self.assertAlmostEqual(sigmoid(z) + sigmoid(-z), 1.0, places=12)


if __name__ == "__main__":
    unittest.main()
