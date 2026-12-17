import math
import random
import unittest

from algo_playground.robo_prm import (
    Candidate,
    Group,
    closed_loop,
    evaluate,
    evaluate_random,
    make_groups,
    pick,
    ranking_loss_grad,
    regression_loss_grad,
    train_scorer,
)


def _fd_grad(loss_fn, w, eps=1e-6):
    grad = []
    for j in range(len(w)):
        wp = list(w); wp[j] += eps
        wm = list(w); wm[j] -= eps
        grad.append((loss_fn(wp) - loss_fn(wm)) / (2 * eps))
    return grad


class TestRoboPrm(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.train = make_groups(random.Random(0), 300, 8)
        cls.test = make_groups(random.Random(1000), 300, 8)
        cls.weights = {m: train_scorer(m, cls.train, seed=0) for m in
                       ("global", "local", "combined", "utility_regression", "cross_history")}

    def test_regression_gradient_matches_finite_difference(self):
        samples = [((0.2, 1.0, -0.5), 0.3), ((0.4, -0.2, 0.7), 0.5), ((0.0, 0.3, 0.1), -0.1)]
        w = [0.7, -0.2, 0.05]
        _, grad = regression_loss_grad(w, samples)
        fd = _fd_grad(lambda x: regression_loss_grad(x, samples)[0], w)
        for a, b in zip(grad, fd):
            self.assertAlmostEqual(a, b, places=5)

    def test_ranking_gradient_matches_finite_difference(self):
        pairs = [((0.2, 1.0, 0.0), (0.2, -1.0, 0.1)), ((0.4, 0.0, 0.5), (0.0, 0.5, -0.5))]
        w = [0.9, 0.4, -0.1]
        _, grad = ranking_loss_grad(w, pairs)
        fd = _fd_grad(lambda x: ranking_loss_grad(x, pairs)[0], w)
        for a, b in zip(grad, fd):
            self.assertAlmostEqual(a, b, places=5)

    def test_oracle_has_zero_regret_and_perfect_pairs(self):
        ev = evaluate(None, self.test)
        self.assertEqual(ev["regret"], 0.0)
        self.assertEqual(ev["pair_acc"], 1.0)

    def test_random_baseline_pair_acc_is_half(self):
        self.assertEqual(evaluate_random(self.test)["pair_acc"], 0.5)
        self.assertGreater(evaluate_random(self.test)["regret"],
                           evaluate(self.weights["combined"], self.test)["regret"])

    def test_global_regression_is_blind_to_alignment(self):
        # Quality độc lập với nhãn tiến độ -> trọng số alignment ~0,
        # trong khi xếp hạng cục bộ học trọng số alignment dương lớn.
        self.assertLess(abs(self.weights["global"][1]), 0.05)
        self.assertGreater(self.weights["local"][1], 0.5)
        self.assertGreater(self.weights["global"][0], 0.5)  # tiến độ thì học được

    def test_local_and_combined_beat_global_on_regret(self):
        g = evaluate(self.weights["global"], self.test)
        loc = evaluate(self.weights["local"], self.test)
        comb = evaluate(self.weights["combined"], self.test)
        self.assertLess(loc["regret"], g["regret"])
        self.assertLess(comb["regret"], loc["regret"])
        self.assertGreater(comb["pair_acc"], g["pair_acc"])

    def test_global_picks_slipping_candidates_local_does_not(self):
        g = evaluate(self.weights["global"], self.test)
        loc = evaluate(self.weights["local"], self.test)
        self.assertGreater(g["slip_rate"], 0.02)
        self.assertLess(loc["slip_rate"], g["slip_rate"])

    def test_same_progress_tie_broken_by_alignment_only_for_local(self):
        bad = Candidate(features=(0.4, -2.0, 0.0), delta=0.01, quality=-2.0,
                        utility=-0.35, progress_label=0.41, slipped=True)
        good = Candidate(features=(0.4, 1.5, 0.0), delta=0.01, quality=1.5,
                         utility=0.13, progress_label=0.41, slipped=False)
        group = Group(candidates=(bad, good), p0=0.4)
        self.assertIs(pick(self.weights["local"], group), good)
        self.assertIs(pick(self.weights["combined"], group), good)
        # global gần như hòa điểm hai ứng viên cùng tiến độ ước lượng
        from algo_playground.robo_prm import score
        self.assertLess(abs(score(self.weights["global"], bad)
                            - score(self.weights["global"], good)), 0.2)

    def test_rank_weight_zero_combined_equals_global(self):
        w = train_scorer("combined", self.train, seed=0, rank_weight=0.0)
        for a, b in zip(w, self.weights["global"]):
            self.assertAlmostEqual(a, b, places=6)

    def test_k1_regret_is_zero_for_every_scorer(self):
        groups = make_groups(random.Random(3), 50, 1)
        for w in self.weights.values():
            self.assertEqual(evaluate(w, groups)["regret"], 0.0)

    def test_deterministic_training(self):
        w1 = train_scorer("local", self.train, seed=5)
        w2 = train_scorer("local", self.train, seed=5)
        self.assertEqual(w1, w2)

    def test_invalid_method_raises(self):
        with self.assertRaises(ValueError):
            train_scorer("nope", self.train)

    def test_progress_obs_is_noisy_progress_label(self):
        errs = [c.features[0] - c.progress_label for g in self.test for c in g.candidates]
        mean = sum(errs) / len(errs)
        var = sum((e - mean) ** 2 for e in errs) / len(errs)
        self.assertLess(abs(mean), 0.005)
        self.assertAlmostEqual(math.sqrt(var), 0.02, delta=0.005)

    def test_utility_formula_and_slip_flag(self):
        for g in self.test[:20]:
            for c in g.candidates:
                expected = c.delta + 0.08 * c.quality - (0.2 if c.slipped else 0.0)
                self.assertAlmostEqual(c.utility, expected, places=9)
                self.assertEqual(c.slipped, c.quality < -0.8)

    def test_no_quality_signal_no_local_advantage(self):
        # quality_weight=0 và không phạt trượt: utility = delta thuần,
        # xếp hạng cục bộ không còn gì để thắng regression tiến độ.
        kw = dict(quality_weight=0.0, slip_penalty=0.0)
        train = make_groups(random.Random(0), 300, 8, **kw)
        test = make_groups(random.Random(1000), 300, 8, **kw)
        g = evaluate(train_scorer("global", train, seed=0), test)
        loc = evaluate(train_scorer("local", train, seed=0), test)
        self.assertLess(abs(g["pair_acc"] - loc["pair_acc"]), 0.05)

    def test_closed_loop_combined_reaches_faster_than_global(self):
        g = closed_loop(self.weights["global"], seed=0, episodes=150, target=1.1, horizon=16)
        comb = closed_loop(self.weights["combined"], seed=0, episodes=150, target=1.1, horizon=16)
        oracle = closed_loop(None, seed=0, episodes=150, target=1.1, horizon=16)
        self.assertGreaterEqual(comb["success"], g["success"])
        self.assertLess(comb["steps"], g["steps"])
        self.assertLessEqual(oracle["steps"], comb["steps"])
        self.assertGreater(g["slips_per_episode"], comb["slips_per_episode"])


if __name__ == "__main__":
    unittest.main()
