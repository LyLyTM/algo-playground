"""Test bộ nhớ nguyên tắc chưng cất (mô phỏng DiME)."""

import random
import statistics as st
import unittest

from algo_playground.dime_memory import (
    BEST_P,
    N_METHODS,
    N_REGIMES,
    OTHER_P,
    DistilledMemory,
    GlobalBandit,
    OraclePolicy,
    RawLogMemory,
    Task,
    generate_stream,
    run_stream,
    success_prob,
)


def make_task(regime=0, cue=None, family=0, phase=1, u=0.0, poisoned=False):
    return Task(
        regime=regime,
        cue=regime if cue is None else cue,
        family=family,
        surface=(0.0,) * 12,
        phase=phase,
        u_success=u,
        poisoned=poisoned,
    )


def feed(memory, cue, method, successes, failures):
    task = make_task(regime=cue, cue=cue)
    for _ in range(successes):
        memory.observe(task, method, True)
    for _ in range(failures):
        memory.observe(task, method, False)


class TestStream(unittest.TestCase):
    def test_deterministic_same_seed(self):
        a = generate_stream(seed=7)
        b = generate_stream(seed=7)
        self.assertEqual(a, b)
        self.assertNotEqual(a, generate_stream(seed=8))

    def test_cue_accuracy_extremes(self):
        perfect = generate_stream(cue_accuracy=1.0, seed=3)
        self.assertTrue(all(t.cue == t.regime for t in perfect))
        never = generate_stream(cue_accuracy=0.0, seed=3)
        self.assertTrue(all(t.cue != t.regime for t in never))

    def test_phase2_families_are_new(self):
        tasks = generate_stream(n_families=10, seed=3)
        seen = {t.family for t in tasks if t.phase == 1}
        new = {t.family for t in tasks if t.phase == 2}
        self.assertTrue(seen.isdisjoint(new))

    def test_invalid_params(self):
        with self.assertRaises(ValueError):
            generate_stream(cue_accuracy=1.5)
        with self.assertRaises(ValueError):
            generate_stream(poison_rate=-0.1)
        with self.assertRaises(ValueError):
            DistilledMemory(decay=0.0)
        with self.assertRaises(ValueError):
            DistilledMemory(gated_fallback="bogus")
        with self.assertRaises(ValueError):
            RawLogMemory(k=0)

    def test_success_prob_matrix(self):
        best = tuple(range(N_REGIMES))
        for regime in range(N_REGIMES):
            for method in range(N_METHODS):
                expected = BEST_P if method == regime else OTHER_P
                self.assertEqual(success_prob(regime, method, best), expected)


class TestPolicies(unittest.TestCase):
    def test_oracle_picks_best_and_scores_by_threshold(self):
        # u = 0,5: phương pháp tốt nhất (p=0,9) thành công, khác (0,4) thua.
        tasks = [make_task(regime=r, u=0.5) for r in range(N_REGIMES)]
        report = run_stream(OraclePolicy(), tasks, seed=1)
        self.assertEqual(report.overall, 1.0)

    def test_distilled_learns_correct_principle(self):
        memory = DistilledMemory(epsilon=0.0)
        for cue in range(N_REGIMES):
            feed(memory, cue, cue, successes=30, failures=3)
            for other in range(N_METHODS):
                if other != cue:
                    feed(memory, cue, other, successes=4, failures=6)
        self.assertEqual(
            memory.principles(), {r: r for r in range(N_REGIMES)}
        )
        rng = random.Random(0)
        for cue in range(N_REGIMES):
            self.assertEqual(memory.choose(make_task(cue=cue), rng), cue)

    def test_gate_needs_support_and_margin(self):
        memory = DistilledMemory(epsilon=0.0, gated=True, min_support=20, margin=0.15)
        feed(memory, 0, 0, successes=10, failures=0)  # hỗ trợ chưa đủ
        self.assertIsNone(memory.principle(0))
        feed(memory, 0, 0, successes=20, failures=0)
        feed(memory, 0, 1, successes=27, failures=3)  # nhì quá sát
        self.assertIsNone(memory.principle(0))
        feed(memory, 0, 1, successes=0, failures=40)  # nhì tụt hẳn
        self.assertEqual(memory.principle(0), 0)

    def test_gated_global_fallback_starves_evidence(self):
        # Fallback toàn cục chỉ thử phương pháp phổ biến: nguyên tắc cho gợi
        # ý khác không bao giờ đủ hỗ trợ. Least-tried thì mở được cổng.
        tasks = generate_stream(seed=1)
        starved = run_stream(
            DistilledMemory(gated=True, gated_fallback="global"), tasks, seed=1
        )
        exploring = run_stream(DistilledMemory(gated=True), tasks, seed=1)
        self.assertLess(starved.adopted_principles, exploring.adopted_principles)
        self.assertLess(
            starved.success_by_phase[2], exploring.success_by_phase[2] - 0.05
        )

    def test_systematic_poison_becomes_confident_wrong_principle(self):
        # Chỉ nghe phản hồi đầu độc: phương pháp sai được khen, đúng bị chê.
        memory = DistilledMemory(epsilon=0.0)
        feed(memory, 0, 1, successes=40, failures=0)   # phương pháp độc
        feed(memory, 0, 0, successes=0, failures=40)   # phương pháp đúng
        self.assertEqual(memory.principle(0), 1)

    def test_decay_forgets_old_counts(self):
        memory = DistilledMemory(epsilon=0.0, decay=0.9)
        feed(memory, 0, 0, successes=1, failures=0)
        before = memory.counts[(0, 0)][0]
        feed(memory, 1, 1, successes=10, failures=0)
        self.assertLess(memory.counts[(0, 0)][0], before * 0.9**9)

    def test_memory_size_bounds(self):
        tasks = generate_stream(n_phase1=300, n_phase2=100, seed=2)
        raw = run_stream(RawLogMemory(), tasks, seed=2)
        distilled = run_stream(DistilledMemory(), tasks, seed=2)
        self.assertEqual(raw.memory_size, 400)
        self.assertEqual(distilled.memory_size, N_REGIMES * N_METHODS + N_METHODS)
        self.assertGreater(raw.distance_evals, 400 * 100)

    def test_raw_knn_follows_neighbours(self):
        memory = RawLogMemory(k=5, epsilon=0.0)
        task = make_task()
        for _ in range(10):
            memory.observe(task, 2, True)
            memory.observe(task, 1, False)
        self.assertEqual(memory.choose(task, random.Random(0)), 2)

    def test_global_bandit_learns_majority_method(self):
        memory = GlobalBandit(epsilon=0.0)
        task = make_task()
        for _ in range(50):
            memory.observe(task, 3, True)
            memory.observe(task, 0, False)
        self.assertEqual(memory.choose(task, random.Random(0)), 3)


class TestSimulation(unittest.TestCase):
    def _phase2(self, make, seeds=range(1, 5), drift_at=None, **kw):
        reps = [
            run_stream(make(), generate_stream(seed=s, **kw), seed=s, drift_at=drift_at)
            for s in seeds
        ]
        return st.mean(r.success_by_phase[2] for r in reps), reps

    def test_distilled_transfers_to_new_families(self):
        distilled, _ = self._phase2(DistilledMemory)
        global_, _ = self._phase2(GlobalBandit)
        oracle, _ = self._phase2(OraclePolicy)
        self.assertGreater(distilled, global_ + 0.15)
        self.assertLess(distilled, oracle)  # gợi ý nhiễu đặt trần dưới oracle

    def test_surface_dominance_breaks_raw_not_distilled(self):
        raw_clean, _ = self._phase2(RawLogMemory, surface_scale=0.5)
        raw_drowned, _ = self._phase2(RawLogMemory, surface_scale=4.0)
        distilled, _ = self._phase2(DistilledMemory, surface_scale=4.0)
        self.assertLess(raw_drowned, raw_clean - 0.08)
        self.assertGreater(distilled, raw_drowned + 0.08)

    def test_poison_collapse_and_wrong_principles(self):
        clean, _ = self._phase2(DistilledMemory, poison_rate=0.0)
        poisoned, reps = self._phase2(DistilledMemory, poison_rate=0.45)
        self.assertLess(poisoned, clean - 0.25)
        self.assertGreater(st.mean(r.wrong_principles for r in reps), 1.0)

    def test_drift_needs_decay(self):
        stale, _ = self._phase2(DistilledMemory, drift_at=1200)
        decaying, _ = self._phase2(
            lambda: DistilledMemory(decay=0.995), drift_at=1200
        )
        raw, _ = self._phase2(RawLogMemory, drift_at=1200)
        self.assertGreater(decaying, stale + 0.15)
        self.assertLess(raw, decaying - 0.15)

    def test_no_exploration_locks_in(self):
        greedy, _ = self._phase2(lambda: DistilledMemory(epsilon=0.0), seeds=range(1, 7))
        exploring, _ = self._phase2(DistilledMemory, seeds=range(1, 7))
        self.assertLess(greedy, exploring - 0.02)


if __name__ == "__main__":
    unittest.main()
