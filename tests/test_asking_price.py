"""Test giá của việc hỏi lại (mô phỏng The Price of Asking Again,
arXiv:2612.26901): MDP khó chịu, quy tắc VOI tĩnh/myopic/tối ưu, premium
tương lai, lock-out khi mức chịu đựng chưa biết."""

import statistics
import unittest
from dataclasses import replace

from algo_playground.asking_price import (
    AskParams,
    bellman_residual,
    evaluate_policy,
    future_premium,
    optimal_ask,
    policy_always,
    policy_myopic,
    policy_never,
    policy_optimal,
    policy_static,
    signal_stats,
    simulate_unknown_tolerance,
    stationary_stats,
    value_iteration,
)


class TestAskingPrice(unittest.TestCase):
    def setUp(self):
        self.p = AskParams()
        self.V = value_iteration(self.p)
        self.stats = signal_stats(self.p)

    def test_signal_posterior_bayes(self):
        (p_lo, post_lo, g_lo), (p_hi, post_hi, g_hi) = self.stats
        self.assertAlmostEqual(p_lo + p_hi, 1.0)
        # Luật xác suất toàn phần: posterior trung bình = prior.
        self.assertAlmostEqual(p_lo * post_lo + p_hi * post_hi, self.p.p_amb)
        self.assertLess(post_lo, self.p.p_amb)
        self.assertGreater(post_hi, self.p.p_amb)
        self.assertAlmostEqual(g_hi, post_hi * self.p.gain)

    def test_perfect_detector_posteriors(self):
        p = replace(self.p, sens=1.0, fpr=0.0)
        (_, post_lo, _), (_, post_hi, _) = signal_stats(p)
        self.assertEqual(post_lo, 0.0)
        self.assertEqual(post_hi, 1.0)

    def test_value_iteration_bellman_residual(self):
        self.assertLess(bellman_residual(self.p, self.V), 1e-9)

    def test_value_decreasing_in_annoyance(self):
        for a in range(self.p.a_max):
            self.assertGreater(self.V[a], self.V[a + 1])

    def test_optimal_is_ceiling(self):
        for pol in (
            policy_never(self.p),
            policy_always(self.p),
            policy_static(self.p),
            policy_myopic(self.p),
        ):
            ev = evaluate_policy(self.p, pol)
            for a in range(self.p.a_max + 1):
                self.assertGreaterEqual(self.V[a] + 1e-9, ev[a])

    def test_never_ask_value_zero(self):
        ev = evaluate_policy(self.p, policy_never(self.p))
        self.assertTrue(all(abs(v) < 1e-12 for v in ev))

    def test_gamma_zero_optimal_is_myopic(self):
        p = replace(self.p, gamma=0.0)
        V = value_iteration(p)
        myopic = policy_myopic(p)
        for a in range(p.a_max + 1):
            for _, post, g_hat in signal_stats(p):
                if abs(g_hat - p.cost(a)) > 1e-9:
                    self.assertEqual(optimal_ask(p, V, a, post), myopic(a, g_hat, post))

    def test_slope_zero_static_is_optimal(self):
        # Chi phí không phụ thuộc khó chịu thì trạng thái vô nghĩa: VOI
        # tĩnh là tối ưu dù khó chịu tích lũy cao.
        p = replace(self.p, slope=0.0)
        V = value_iteration(p)
        ev = evaluate_policy(p, policy_static(p))
        self.assertAlmostEqual(V[0], ev[0], places=9)
        st = stationary_stats(p, policy_static(p))
        self.assertGreater(st["mean_annoyance"], 5.0)

    def test_no_annoyance_jump_static_is_optimal(self):
        p = replace(self.p, inc_redundant=0, inc_useful=0, decay=1)
        V = value_iteration(p)
        ev = evaluate_policy(p, policy_static(p))
        self.assertAlmostEqual(V[0], ev[0], places=9)

    def test_fast_recovery_static_is_optimal(self):
        p = replace(self.p, decay=5)
        V = value_iteration(p)
        ev = evaluate_policy(p, policy_static(p))
        self.assertAlmostEqual(V[0], ev[0], places=9)

    def test_static_collapses_default(self):
        # Mặc định: static mất hơn 30% giá trị tối ưu, myopic mất ít hơn.
        ev_static = evaluate_policy(self.p, policy_static(self.p))[0]
        ev_myopic = evaluate_policy(self.p, policy_myopic(self.p))[0]
        self.assertLess(ev_static, 0.7 * self.V[0])
        self.assertGreater(ev_myopic, ev_static)
        self.assertLess(ev_myopic, self.V[0])

    def test_premium_positive_and_signal_ordered(self):
        # Tín hiệu thấp (dễ hỏi thừa) premium cao hơn tín hiệu cao.
        for a in range(self.p.a_max + 1):
            prem_lo = future_premium(self.p, self.V, a, self.stats[0][1])
            prem_hi = future_premium(self.p, self.V, a, self.stats[1][1])
            self.assertGreater(prem_lo, 0.0)
            self.assertGreaterEqual(prem_lo, prem_hi)

    def test_premium_hump_and_cap_drop(self):
        prem = [
            future_premium(self.p, self.V, a, self.stats[1][1])
            for a in range(self.p.a_max + 1)
        ]
        peak = max(range(len(prem)), key=lambda a: prem[a])
        self.assertGreater(peak, 0)
        self.assertLess(peak, self.p.a_max)
        # Ở trần khó chịu, hỏi thừa không đẩy khó chịu cao hơn được nữa
        # nên premium tụt hẳn so với đỉnh.
        self.assertLess(prem[-1], 0.6 * prem[peak])

    def test_threshold_identity(self):
        # Hỏi tối ưu iff g_hat > c(a) + premium (trừ hòa).
        for a in range(self.p.a_max + 1):
            for _, post, g_hat in self.stats:
                thr = self.p.cost(a) + future_premium(self.p, self.V, a, post)
                if abs(g_hat - thr) > 1e-9:
                    self.assertEqual(
                        optimal_ask(self.p, self.V, a, post), g_hat > thr
                    )

    def test_optimal_asks_less_than_static_stationary(self):
        opt = stationary_stats(self.p, policy_optimal(self.p, self.V))
        sta = stationary_stats(self.p, policy_static(self.p))
        self.assertLess(opt["ask_rate"], sta["ask_rate"])
        self.assertLess(opt["mean_annoyance"], sta["mean_annoyance"])
        self.assertGreater(opt["mean_reward"], 2.0 * sta["mean_reward"])
        self.assertAlmostEqual(sum(opt["dist"]), 1.0, places=9)

    def test_no_recovery_finite_question_budget(self):
        # decay=0: khó chịu là tài nguyên cả đời hữu hạn; quá ngưỡng thì
        # không bao giờ hỏi nữa và V = 0.
        p = replace(self.p, decay=0)
        V = value_iteration(p)
        post_hi = signal_stats(p)[1][1]
        self.assertTrue(optimal_ask(p, V, 0, post_hi))
        self.assertFalse(optimal_ask(p, V, p.a_max, post_hi))
        self.assertAlmostEqual(V[p.a_max], 0.0, places=9)
        # Myopic trùng tối ưu khi không hồi phục ở tham số này.
        ev = evaluate_policy(p, policy_myopic(p))
        self.assertAlmostEqual(V[0], ev[0], places=6)

    def test_weak_detector_static_pinned_at_cap(self):
        p = replace(self.p, sens=0.7, fpr=0.4)
        sta = stationary_stats(p, policy_static(p))
        self.assertAlmostEqual(sta["mean_annoyance"], p.a_max, delta=0.01)
        self.assertLess(sta["mean_reward"], 0.0)
        opt = stationary_stats(p, policy_optimal(p))
        self.assertGreater(opt["mean_reward"], 0.0)

    def test_perfect_detector_no_redundant(self):
        p = replace(self.p, sens=1.0, fpr=0.0)
        opt = stationary_stats(p, policy_optimal(p))
        self.assertAlmostEqual(opt["redundant_rate"], 0.0, places=12)
        ev = evaluate_policy(p, policy_static(p))
        self.assertAlmostEqual(value_iteration(p)[0], ev[0], places=9)

    def test_relief_useful_question_asks_more(self):
        rates = []
        for inc_useful in (2, 0, -5):
            p = replace(self.p, inc_useful=inc_useful)
            rates.append(stationary_stats(p, policy_optimal(p))["ask_rate"])
        self.assertLess(rates[0], rates[1])
        self.assertLess(rates[1], rates[2])

    # --- Lock-out -------------------------------------------------------

    def _run(self, true_patient, prior, strategy, seeds=range(40)):
        return [
            simulate_unknown_tolerance(
                self.p, true_patient, prior, strategy, steps=500, seed=s
            )
            for s in seeds
        ]

    def test_greedy_lockout_pessimistic_prior(self):
        rs = self._run(True, 0.1, "greedy")
        self.assertTrue(all(r.asks == 0 for r in rs))
        self.assertTrue(all(r.total_reward == 0.0 for r in rs))
        self.assertTrue(all(r.learned_step is None for r in rs))
        oracle = self._run(True, 0.1, "oracle")
        self.assertGreater(statistics.mean(r.total_reward for r in oracle), 200.0)

    def test_thompson_escapes_lockout_cheap(self):
        thompson = self._run(True, 0.1, "thompson")
        oracle = self._run(True, 0.1, "oracle")
        self.assertTrue(all(r.learned_step is not None for r in thompson))
        self.assertGreater(
            statistics.mean(r.total_reward for r in thompson),
            0.9 * statistics.mean(r.total_reward for r in oracle),
        )
        # Giá thăm dò khi người dùng thật khó tính: đúng một câu hỏi rồi học.
        impatient = self._run(False, 0.1, "thompson")
        self.assertTrue(all(r.asks == 1 for r in impatient))
        self.assertGreater(statistics.mean(r.total_reward for r in impatient), -2.0)

    def test_passive_escapes_slower_than_thompson(self):
        passive = self._run(True, 0.1, "passive")
        thompson = self._run(True, 0.1, "thompson")
        self.assertTrue(all(r.learned_step is not None for r in passive))
        self.assertGreater(
            statistics.mean(r.learned_step for r in passive),
            statistics.mean(r.learned_step for r in thompson),
        )

    def test_greedy_optimistic_prior_no_lockout(self):
        greedy = self._run(True, 0.8, "greedy")
        oracle = self._run(True, 0.8, "oracle")
        self.assertAlmostEqual(
            statistics.mean(r.total_reward for r in greedy),
            statistics.mean(r.total_reward for r in oracle),
            places=9,
        )

    def test_static_catastrophic_for_impatient(self):
        static = self._run(False, 0.5, "static")
        self.assertLess(statistics.mean(r.total_reward for r in static), -200.0)


if __name__ == "__main__":
    unittest.main()
