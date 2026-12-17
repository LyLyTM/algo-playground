import math
import random
import unittest

from algo_playground.tally import (
    FactStream,
    WeightedMG,
    guaranteed_horizon,
    make_fact_stream,
    simulate_slots,
)


class TestWeightedMG(unittest.TestCase):
    def test_guarantee_never_violated_random_streams(self):
        for decay in (1.0, 0.9995, 0.998):
            for slots in (4, 16, 64):
                stream = make_fact_stream(steps=6000, seed=slots, phase_shift_at=0.5)
                report = simulate_slots(
                    stream, "tally", slots=slots, decay=decay,
                    check_guarantee_every=250,
                )
                self.assertEqual(report.guarantee_violations, 0, (decay, slots))
                self.assertEqual(report.heavy_recall, 1.0, (decay, slots))
                self.assertLessEqual(report.kept, slots)

    def test_estimate_underestimates_with_bounded_error(self):
        rng = random.Random(3)
        for decay in (1.0, 0.999):
            mg = WeightedMG(16, decay)
            true = {}
            total = 0.0
            for t in range(4000):
                mg.advance_to(t)
                fact = rng.randrange(500)
                w = rng.expovariate(1.0)
                mg.offer(fact, w)
                for f in list(true):
                    true[f] *= decay
                true[fact] = true.get(fact, 0.0) + w
                total = total * decay + w
            bound = total / 17
            for fact, w in true.items():
                est = mg.estimate(fact)
                self.assertLessEqual(est, w + 1e-9)
                self.assertGreaterEqual(est, w - bound - 1e-9)
                if w > bound:
                    self.assertIn(fact, mg)
            self.assertAlmostEqual(mg.total_decayed(), total, places=6)

    def test_heavy_fact_survives_many_distinct_competitors(self):
        mg = WeightedMG(8, decay=1.0)
        mg.offer(0, 100.0)
        for t in range(1, 500):
            mg.advance_to(t)
            mg.offer(t, 1.0)  # mỗi đối thủ một fact riêng, trọng số 1
        # total = 599, ngưỡng bảo đảm 599/9 ≈ 66,6 < 100
        self.assertIn(0, mg)
        self.assertLessEqual(len(mg), 8)

    def test_boost_only_for_kept_fact_and_counts_into_total(self):
        mg = WeightedMG(2, decay=1.0)
        mg.offer(1, 5.0)
        mg.offer(2, 5.0)
        before = mg.total_decayed()
        self.assertTrue(mg.boost(1, 3.0))
        self.assertAlmostEqual(mg.total_decayed(), before + 3.0)
        self.assertFalse(mg.boost(99, 3.0))  # không cứu được thứ đã mất
        self.assertAlmostEqual(mg.total_decayed(), before + 3.0)

    def test_long_run_renormalization_keeps_estimates_sane(self):
        mg = WeightedMG(4, decay=0.99)
        for t in range(20000):
            mg.advance_to(t)
            mg.offer(t % 7, 1.0)
        # total dừng ≈ 1/(1-0,99) = 100
        self.assertAlmostEqual(mg.total_decayed(), 100.0, delta=1.0)
        self.assertTrue(all(math.isfinite(v) for v in mg.counters.values()))

    def test_invalid_params(self):
        with self.assertRaises(ValueError):
            WeightedMG(0)
        with self.assertRaises(ValueError):
            WeightedMG(4, decay=0.0)
        with self.assertRaises(ValueError):
            simulate_slots(make_fact_stream(steps=10), "khong-biet")


class TestGuaranteedHorizon(unittest.TestCase):
    def test_no_decay_linear(self):
        # w0*(M+1) = 50*65 = 3250, rate 1 -> horizon 3250
        self.assertAlmostEqual(guaranteed_horizon(50, 1.0, 1.0, 64), 3250.0)
        self.assertEqual(guaranteed_horizon(50, 0.0, 1.0, 64), math.inf)
        self.assertEqual(guaranteed_horizon(1, 1.0, 1.0, 64, total0=1000), 0.0)

    def test_decay_matches_brute_force_root(self):
        for w0, rate, decay, slots in (
            (50, 1.0, 0.9995, 64),
            (10, 2.0, 0.999, 16),
            (200, 1.0, 0.998, 32),
        ):
            h = guaranteed_horizon(w0, rate, decay, slots, total0=w0)

            def guaranteed(t):
                total = w0 * decay**t + rate * (1 - decay**t) / (1 - decay)
                return w0 * decay**t > total / (slots + 1)

            self.assertTrue(guaranteed(h - 1), (w0, rate, decay, slots, h))
            self.assertFalse(guaranteed(h + 1), (w0, rate, decay, slots, h))

    def test_actual_eviction_not_before_guaranteed(self):
        for w0, decay in ((50.0, 0.9995), (20.0, 1.0), (100.0, 0.999)):
            slots = 16
            mg = WeightedMG(slots, decay)
            mg.offer(0, w0)
            evicted_at = None
            for t in range(1, 200000):
                mg.advance_to(t)
                mg.offer(t, 1.0)  # đối thủ phân biệt, rate = 1/bước
                if 0 not in mg:
                    evicted_at = t
                    break
            horizon = guaranteed_horizon(w0, 1.0, decay, slots, total0=w0)
            self.assertIsNotNone(evicted_at)
            self.assertGreaterEqual(evicted_at, horizon - 1, (w0, decay))

    def test_refresh_extends_retention(self):
        def eviction_step(refresh_every):
            mg = WeightedMG(16, 0.9995)
            mg.offer(0, 30.0)
            for t in range(1, 100000):
                mg.advance_to(t)
                mg.offer(t, 1.0)
                if refresh_every and t % refresh_every == 0:
                    mg.boost(0, 5.0)
                if 0 not in mg:
                    return t
            return math.inf

        self.assertGreater(eviction_step(200), eviction_step(0))


class TestSlotPolicies(unittest.TestCase):
    def test_oracle_is_ceiling_and_tally_beats_lru_and_top_salience(self):
        for seed in range(3):
            stream = make_fact_stream(seed=seed, phase_shift_at=0.5)
            reports = {
                p: simulate_slots(stream, p, slots=64, decay=0.9995)
                for p in ("lru", "top_salience", "tally", "oracle")
            }
            self.assertGreaterEqual(
                reports["oracle"].weighted_recall,
                reports["tally"].weighted_recall,
            )
            self.assertGreater(
                reports["tally"].weighted_recall, reports["lru"].weighted_recall
            )
            self.assertGreater(
                reports["tally"].weighted_recall,
                reports["top_salience"].weighted_recall,
            )

    def test_overwrite_beats_averaging_on_updated_facts(self):
        # Fact 0 nhắc nhiều lần, giá trị đổi ở lần nhắc cuối; các fact khác
        # lấp dòng. Trung bình trả giá trị sai dù giữ được slot.
        mentions = [(0, 5.0, 1.0)] * 50 + [(0, 5.0, -1.0)]
        mentions += [(1 + (i % 100), 0.1, 0.0) for i in range(500)]
        stream = FactStream(mentions, 101, {0: -1.0}, {0})
        over = simulate_slots(stream, "tally", slots=8, decay=1.0)
        avg = simulate_slots(stream, "tally_avg", slots=8, decay=1.0)
        self.assertEqual(over.updated_accuracy, 1.0)
        self.assertEqual(over.stale_rate, 0.0)
        self.assertEqual(avg.updated_accuracy, 0.0)
        self.assertGreater(avg.stale_rate, 0.0)

    def test_updated_stream_stale_rate(self):
        stream = make_fact_stream(seed=1, update_frac=0.02)
        over = simulate_slots(stream, "tally", slots=64, decay=0.9995)
        avg = simulate_slots(stream, "tally_avg", slots=64, decay=0.9995)
        self.assertEqual(over.stale_rate, 0.0)
        self.assertGreater(avg.stale_rate, 0.05)
        self.assertGreater(over.updated_accuracy, avg.updated_accuracy)
        # Cùng slot giữ được: khác biệt chỉ ở giá trị lưu.
        self.assertAlmostEqual(over.weighted_recall, avg.weighted_recall)

    def test_matched_decay_beats_mismatched(self):
        # Thước đo horizon dài (eval_decay 0,9999): decay policy nhanh quên
        # fact cũ vẫn bị hỏi. Thước đo horizon ngắn (0,998) sau đổi pha:
        # không decay giữ fact pha cũ quá lâu.
        streams = [make_fact_stream(seed=s, phase_shift_at=0.5) for s in range(3)]

        def mean(decay, eval_decay):
            return sum(
                simulate_slots(s, "tally", slots=64, decay=decay,
                               eval_decay=eval_decay).weighted_recall
                for s in streams
            ) / len(streams)

        self.assertGreater(mean(1.0, 0.9999), mean(0.995, 0.9999) + 0.05)
        self.assertGreater(mean(0.998, 0.998), mean(1.0, 0.998))

    def test_refresh_boost_helps_weighted_recall(self):
        streams = [make_fact_stream(seed=s) for s in range(3)]

        def mean(boost):
            return sum(
                simulate_slots(s, "tally", slots=64, decay=0.9995,
                               refresh_boost=boost, read_every=50).weighted_recall
                for s in streams
            ) / len(streams)

        self.assertGreater(mean(20.0), mean(0.0))


if __name__ == "__main__":
    unittest.main()
