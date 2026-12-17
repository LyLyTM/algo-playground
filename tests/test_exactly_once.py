import unittest

from algo_playground.exactly_once import (
    WINDOWS,
    Sink,
    WorkflowTask,
    enumerate_single_crashes,
    generate_chain,
    generate_layered_dag,
    run_workflow,
)


class TestNoCrash(unittest.TestCase):
    def test_all_strategies_exactly_once_without_crashes(self):
        tasks = generate_layered_dag(60, width=7, seed=3)
        for strategy in ("naive", "checkpoint", "ledger"):
            for idempotent in (True, False):
                m = run_workflow(tasks, strategy, sink_idempotent=idempotent)
                self.assertTrue(m.exactly_once, (strategy, idempotent, m))
                self.assertEqual(m.attempts, 60)
                self.assertEqual(m.crashes, 0)

    def test_durable_write_counts(self):
        tasks = generate_chain(20)
        self.assertEqual(run_workflow(tasks, "naive").durable_writes, 0)
        self.assertEqual(run_workflow(tasks, "checkpoint").durable_writes, 20)
        batched = run_workflow(tasks, "checkpoint", checkpoint_every=6)
        self.assertEqual(batched.durable_writes, 4)  # ceil(20/6)
        # Ledger pays two durable writes per task: intent + done.
        self.assertEqual(run_workflow(tasks, "ledger").durable_writes, 40)


class TestSingleCrashWindows(unittest.TestCase):
    """Chain of 10, crash at t4 (the 5th task) in each window."""

    def setUp(self):
        self.tasks = generate_chain(10)

    def run_at(self, strategy, window, **kw):
        return run_workflow(
            self.tasks, strategy, crash_plan={("t4", window)}, **kw
        )

    def test_naive_redoes_everything(self):
        for window in WINDOWS:
            m = self.run_at("naive", window)
            self.assertEqual(m.lost, 0)
            # Effects already applied before the crash are duplicated:
            # t0..t3 always, plus t4 itself unless crash was before it.
            expected_dup = 4 if window == "before_effect" else 5
            self.assertEqual(m.duplicates, expected_dup, window)

    def test_checkpoint_only_after_effect_duplicates(self):
        self.assertEqual(self.run_at("checkpoint", "before_effect").duplicates, 0)
        m = self.run_at("checkpoint", "after_effect")
        self.assertEqual(m.duplicates, 1)
        self.assertEqual(m.effect_counts["t4"], 2)
        self.assertEqual(self.run_at("checkpoint", "after_commit").duplicates, 0)
        for window in WINDOWS:
            self.assertEqual(self.run_at("checkpoint", window).lost, 0)

    def test_ledger_idempotent_sink_is_exactly_once(self):
        for window in WINDOWS:
            m = self.run_at("ledger", window, sink_idempotent=True)
            self.assertTrue(m.exactly_once, (window, m))
            # Attempts are still at-least-once: the crashed task retries,
            # except when the crash came after its commit.
            self.assertEqual(m.attempts, 10 if window == "after_commit" else 11)

    def test_ledger_nonidempotent_sink_impossibility(self):
        # redo: safe if the effect never happened, duplicate if it did.
        m = self.run_at("ledger", "before_effect",
                        sink_idempotent=False, recovery="redo")
        self.assertTrue(m.exactly_once)
        m = self.run_at("ledger", "after_effect",
                        sink_idempotent=False, recovery="redo")
        self.assertEqual((m.duplicates, m.lost), (1, 0))
        # skip: the mirror image -- safe after, lost before.
        m = self.run_at("ledger", "before_effect",
                        sink_idempotent=False, recovery="skip")
        self.assertEqual((m.duplicates, m.lost), (0, 1))
        self.assertEqual(m.effect_counts["t4"], 0)
        m = self.run_at("ledger", "after_effect",
                        sink_idempotent=False, recovery="skip")
        self.assertTrue(m.exactly_once)
        # After commit both policies are safe: done is durable.
        for recovery in ("redo", "skip"):
            m = self.run_at("ledger", "after_commit",
                            sink_idempotent=False, recovery=recovery)
            self.assertTrue(m.exactly_once)


class TestBatchedCheckpoint(unittest.TestCase):
    def test_batch_widens_the_duplicate_window(self):
        tasks = generate_chain(20)
        # Flush every 5: t0..t4 durable. t5, t6 done only in the volatile
        # buffer, t7's effect applied, then crash before its commit.
        m = run_workflow(tasks, "checkpoint", checkpoint_every=5,
                         crash_plan={("t7", "after_effect")})
        self.assertEqual(m.duplicates, 3)  # t5, t6, t7 all redone
        self.assertEqual(m.lost, 0)
        # Same crash with per-task checkpoint duplicates only t7.
        m1 = run_workflow(tasks, "checkpoint", checkpoint_every=1,
                          crash_plan={("t7", "after_effect")})
        self.assertEqual(m1.duplicates, 1)
        self.assertLess(m.durable_writes, m1.durable_writes)

    def test_crash_after_commit_still_loses_unflushed_buffer(self):
        tasks = generate_chain(20)
        m = run_workflow(tasks, "checkpoint", checkpoint_every=5,
                         crash_plan={("t6", "after_commit")})
        self.assertEqual(m.duplicates, 2)  # t5, t6 recorded but not durable


class TestExhaustiveEnumeration(unittest.TestCase):
    def test_every_single_crash_cell(self):
        tasks = generate_layered_dag(24, width=6, seed=1)
        table = enumerate_single_crashes(
            tasks, strategy="ledger", sink_idempotent=True
        )
        self.assertEqual(len(table), 24 * len(WINDOWS))
        self.assertTrue(all(m.exactly_once for m in table.values()))

        table = enumerate_single_crashes(tasks, strategy="checkpoint")
        for (task_id, window), m in table.items():
            self.assertEqual(m.lost, 0)
            self.assertEqual(
                m.duplicates, 1 if window == "after_effect" else 0,
                (task_id, window),
            )


class TestRandomCrashes(unittest.TestCase):
    def test_ledger_idempotent_invariant_under_random_crashes(self):
        tasks = generate_layered_dag(80, width=8, seed=5)
        for seed in range(30):
            m = run_workflow(tasks, "ledger", sink_idempotent=True,
                             crash_prob=0.2, seed=seed)
            self.assertTrue(m.exactly_once, (seed, m))
            self.assertGreater(m.crashes, 0)

    def test_checkpoint_never_loses_but_duplicates(self):
        tasks = generate_layered_dag(80, width=8, seed=5)
        total_dup = 0
        for seed in range(30):
            m = run_workflow(tasks, "checkpoint",
                             crash_prob=0.2, seed=seed)
            self.assertEqual(m.lost, 0)
            total_dup += m.duplicates
        self.assertGreater(total_dup, 0)

    def test_ledger_skip_trades_duplicates_for_losses(self):
        tasks = generate_layered_dag(80, width=8, seed=5)
        redo = [run_workflow(tasks, "ledger", sink_idempotent=False,
                             recovery="redo", crash_prob=0.2, seed=s)
                for s in range(20)]
        skip = [run_workflow(tasks, "ledger", sink_idempotent=False,
                             recovery="skip", crash_prob=0.2, seed=s)
                for s in range(20)]
        self.assertTrue(all(m.lost == 0 for m in redo))
        self.assertTrue(all(m.duplicates == 0 for m in skip))
        self.assertGreater(sum(m.duplicates for m in redo), 0)
        self.assertGreater(sum(m.lost for m in skip), 0)

    def test_naive_eventually_completes_small_workflow(self):
        tasks = generate_chain(12)
        m = run_workflow(tasks, "naive", crash_prob=0.1, seed=0)
        self.assertEqual(m.lost, 0)
        self.assertGreater(m.attempts, 12)


class TestSinkAndValidation(unittest.TestCase):
    def test_idempotent_sink_deduplicates_by_key(self):
        sink = Sink(idempotent=True)
        self.assertTrue(sink.apply("k"))
        self.assertFalse(sink.apply("k"))
        self.assertEqual(sink.duplicates, 0)
        plain = Sink(idempotent=False)
        plain.apply("k")
        plain.apply("k")
        self.assertEqual(plain.duplicates, 1)

    def test_invalid_inputs_raise(self):
        tasks = generate_chain(3)
        with self.assertRaises(ValueError):
            run_workflow(tasks, "magic")
        with self.assertRaises(ValueError):
            run_workflow(tasks, "ledger", recovery="pray")
        with self.assertRaises(ValueError):
            run_workflow(tasks, "checkpoint", checkpoint_every=0)
        with self.assertRaises(ValueError):
            run_workflow(tasks, "naive", crash_prob=1.0)
        with self.assertRaises(ValueError):
            run_workflow([WorkflowTask("a", ("b",)), WorkflowTask("b")])
        with self.assertRaises(ValueError):
            run_workflow([WorkflowTask("a"), WorkflowTask("a")])
        with self.assertRaises(ValueError):
            run_workflow(tasks, "naive", crash_plan={("t0", "during_lunch")})


if __name__ == "__main__":
    unittest.main()
