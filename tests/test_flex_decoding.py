"""Test ngoại suy logits thất bại (FLEx) đối chiếu oracle DP chính xác."""

import math
import random
import unittest

from algo_playground.flex_decoding import (
    FlexProblem,
    average_metrics,
    best_alpha,
    exact_metrics,
    flex_logits,
    make_problems,
    sequential_shift,
    simulate_retained,
    softmax,
    temperature_for_unique,
)


class TestShiftMechanics(unittest.TestCase):
    def setUp(self):
        self.problem = FlexProblem(
            logits=(0.0, 1.2, 1.1, 1.3, -0.5, -0.4),
            families=(0, 1, 1, 1, 2, 3),
        )

    def test_no_failures_no_shift(self):
        self.assertEqual(sequential_shift(self.problem, set()), (0.0,) * 6)

    def test_alpha_zero_is_independent(self):
        failed = {1, 4}
        self.assertEqual(
            flex_logits(self.problem, failed, 0.0), self.problem.logits
        )

    def test_alpha_one_is_sequential(self):
        failed = {1, 2}
        shift = sequential_shift(self.problem, failed)
        expected = tuple(
            z + s for z, s in zip(self.problem.logits, shift)
        )
        self.assertEqual(flex_logits(self.problem, failed, 1.0), expected)

    def test_tried_penalized_family_anchored(self):
        shift = sequential_shift(self.problem, {1}, avoid=1.0, anchor=0.5)
        self.assertAlmostEqual(shift[1], -1.0 + 0.5)  # tránh lặp + neo họ
        self.assertAlmostEqual(shift[2], 0.5)  # cùng họ bẫy, chưa thử
        self.assertAlmostEqual(shift[0], 0.0)  # cách đúng không bị dịch
        self.assertAlmostEqual(shift[4], 0.0)

    def test_anchor_saturates_at_cap(self):
        shift = sequential_shift(
            self.problem, {1, 2, 3}, avoid=0.0, anchor=0.5, anchor_cap=2
        )
        self.assertAlmostEqual(shift[1], 1.0)  # 2 * 0.5, không phải 3 * 0.5

    def test_softmax_normalized(self):
        p = softmax((1.0, 2.0, 3.0))
        self.assertAlmostEqual(sum(p), 1.0)
        self.assertTrue(p[0] < p[1] < p[2])


class TestExactOracle(unittest.TestCase):
    def setUp(self):
        self.problems = make_problems(16)

    def test_solve_at_one_is_first_attempt_probability(self):
        for problem in self.problems[:5]:
            p0 = softmax(problem.logits)[0]
            for alpha in (-1.0, 0.0, 1.0, 2.0):
                m = exact_metrics(problem, alpha, budget=1)
                self.assertAlmostEqual(m["solve"], p0, places=12)
                self.assertAlmostEqual(m["unique"], 1.0, places=12)

    def test_solve_monotone_in_budget(self):
        previous = 0.0
        for budget in (1, 2, 4, 8, 16):
            solve = average_metrics(self.problems, -0.75, budget=budget)[
                "solve"
            ]
            self.assertGreaterEqual(solve, previous)
            previous = solve

    def test_unique_bounded_by_budget_and_k(self):
        m = average_metrics(self.problems, 1.0, budget=8)
        self.assertLessEqual(m["unique"], 8)
        self.assertLessEqual(m["unique"], 8)  # K = 8 cách
        self.assertGreaterEqual(m["repeats"], 0.0)

    def test_no_shift_no_alpha_effect(self):
        # avoid = anchor = 0: mọi alpha đều là independent.
        base = average_metrics(self.problems, 0.0, avoid=0.0, anchor=0.0)
        for alpha in (-2.0, 1.0, 3.0):
            m = average_metrics(
                self.problems, alpha, avoid=0.0, anchor=0.0
            )
            self.assertAlmostEqual(m["solve"], base["solve"], places=12)

    def test_pure_avoidance_sequential_wins(self):
        # Không neo họ: học từ thất bại là thuần tốt, khuếch đại càng tốt.
        ind = average_metrics(self.problems, 0.0, avoid=2.0, anchor=0.0)
        seq = average_metrics(self.problems, 1.0, avoid=2.0, anchor=0.0)
        flex = average_metrics(self.problems, 2.0, avoid=2.0, anchor=0.0)
        self.assertGreater(seq["solve"], ind["solve"])
        self.assertGreater(flex["solve"], seq["solve"])

    def test_pure_anchor_reverse_extrapolation_wins(self):
        # Không tránh lặp, chỉ neo họ: sequential kẹt bẫy, ngoại suy
        # ngược hướng (alpha âm) đẩy khỏi họ đã thất bại.
        ind = average_metrics(self.problems, 0.0, avoid=0.0, anchor=0.5)
        seq = average_metrics(self.problems, 1.0, avoid=0.0, anchor=0.5)
        flex = average_metrics(self.problems, -1.0, avoid=0.0, anchor=0.5)
        self.assertLess(seq["solve"], ind["solve"])
        self.assertGreater(flex["solve"], ind["solve"])

    def test_default_regime_matches_paper_ordering(self):
        # Chế độ mặc định (neo họ đáng kể): independent > sequential,
        # và alpha âm vừa phải thắng cả hai — cùng thứ hạng paper báo.
        ind = average_metrics(self.problems, 0.0)
        seq = average_metrics(self.problems, 1.0)
        flex = average_metrics(self.problems, -0.75)
        self.assertGreater(ind["solve"], seq["solve"])
        self.assertGreater(flex["solve"], ind["solve"])
        # Thắng dù ít đa dạng hơn independent: không phải chỉ nhờ đa dạng.
        self.assertLess(flex["unique"], ind["unique"])
        self.assertLess(flex["trap_attempts"], ind["trap_attempts"])

    def test_sign_of_optimum_flips_with_avoid_anchor_ratio(self):
        alphas = [x / 4 for x in range(-8, 17)]
        best_avoid, _ = best_alpha(
            self.problems, alphas, avoid=3.0, anchor=0.6
        )
        best_anchor, _ = best_alpha(
            self.problems, alphas, avoid=1.0, anchor=0.5
        )
        self.assertGreater(best_avoid, 1.0)
        self.assertLess(best_anchor, 0.0)

    def test_ban_tried_is_ceiling_at_small_budget(self):
        ban = average_metrics(self.problems, 0.0, budget=4, ban_tried=True)
        self.assertAlmostEqual(ban["repeats"], 0.0, places=9)
        for alpha in (-1.0, 0.0, 1.0, 2.0):
            m = average_metrics(self.problems, alpha, budget=4)
            self.assertGreaterEqual(ban["solve"], m["solve"])

    def test_infinite_temperature_is_uniform(self):
        # Nhiệt độ vô cực: mỗi lần thử đều 1/K, solve@k dạng đóng.
        problem = self.problems[0]
        m = exact_metrics(problem, 0.0, budget=8, temperature=1e9)
        expected = 1.0 - (1.0 - 1.0 / problem.k) ** 8
        self.assertAlmostEqual(m["solve"], expected, places=6)

    def test_temperature_matched_diversity_does_not_match_flex(self):
        flex = average_metrics(self.problems, -0.75)
        temp = temperature_for_unique(self.problems, flex["unique"])
        control = average_metrics(self.problems, 0.0, temperature=temp)
        self.assertAlmostEqual(control["unique"], flex["unique"], places=3)
        self.assertLess(control["solve"], flex["solve"])

    def test_single_trap_member_sequential_wins(self):
        # Họ bẫy chỉ một thành viên: neo họ không còn ai để neo,
        # tránh lặp thuần túy thắng.
        problems = make_problems(16, trap_size=1, neutral_size=6)
        ind = average_metrics(problems, 0.0)
        seq = average_metrics(problems, 1.0)
        self.assertGreater(seq["solve"], ind["solve"])


class TestRetainedSimulation(unittest.TestCase):
    def setUp(self):
        self.problems = make_problems(16)

    def test_retained_zero_is_independent(self):
        a = simulate_retained(
            self.problems, -0.75, retained=0, trials_per_problem=100
        )
        b = simulate_retained(
            self.problems, 2.0, retained=0, trials_per_problem=100
        )
        self.assertEqual(a, b)  # cùng seed, alpha vô nghĩa khi không giữ gì

    def test_retained_all_matches_exact_dp(self):
        exact = average_metrics(self.problems, -0.75)
        sim = simulate_retained(
            self.problems, -0.75, retained=8, trials_per_problem=1200
        )
        self.assertAlmostEqual(sim["solve"], exact["solve"], delta=0.02)
        self.assertAlmostEqual(sim["unique"], exact["unique"], delta=0.05)

    def test_more_retained_failures_help_flex_hurt_sequential(self):
        flex1 = simulate_retained(
            self.problems, -0.75, retained=1, trials_per_problem=600
        )
        flex8 = simulate_retained(
            self.problems, -0.75, retained=8, trials_per_problem=600
        )
        seq1 = simulate_retained(
            self.problems, 1.0, retained=1, trials_per_problem=600
        )
        seq8 = simulate_retained(
            self.problems, 1.0, retained=8, trials_per_problem=600
        )
        self.assertGreater(flex8["solve"], flex1["solve"])
        self.assertGreater(seq8["solve"], seq1["solve"] - 0.05)


class TestProblemGeneration(unittest.TestCase):
    def test_shapes_and_families(self):
        rng = random.Random(3)
        problems = make_problems(5, seed=3, trap_size=2, neutral_size=3)
        self.assertEqual(len(problems), 5)
        for problem in problems:
            self.assertEqual(problem.k, 6)
            self.assertEqual(problem.families, (0, 1, 1, 2, 3, 4))
        self.assertIsNotNone(rng)

    def test_deterministic_seed(self):
        self.assertEqual(make_problems(3, seed=42), make_problems(3, seed=42))


if __name__ == "__main__":
    unittest.main()
