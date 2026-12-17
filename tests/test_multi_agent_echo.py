import math
import unittest

from algo_playground.multi_agent_echo import (
    Fact,
    aggregate,
    collision_rate,
    fingerprint,
    simulate_hidden_profile,
)


class TestAggregate(unittest.TestCase):
    def test_naive_counts_echo_dedup_does_not(self):
        shared = Fact("s", -1, 1.5)
        reports = [[shared, Fact(f"p{a}", 1, 0.6)] for a in range(5)]
        naive = aggregate(reports, "naive")
        dedup = aggregate(reports, "dedup")
        self.assertEqual(naive.label, -1)  # echo lấn át: -7.5 + 3.0
        self.assertEqual(dedup.label, 1)  # -1.5 + 3.0
        self.assertEqual(dedup.mentions, 10)
        self.assertEqual(dedup.counted, 6)
        self.assertEqual(dedup.duplicates_removed, 4)

    def test_dedup_invariant_under_replication(self):
        base = [[Fact("a", 1, 0.7), Fact("b", -1, 0.4)]]
        once = aggregate(base, "dedup")
        many = aggregate(base * 17, "dedup")
        self.assertEqual(once.score, many.score)
        self.assertGreater(aggregate(base * 17, "naive").score, once.score)

    def test_sqrt_and_cap_dampen_between(self):
        shared = Fact("s", -1, 1.0)
        reports = [[shared] for _ in range(9)]
        self.assertAlmostEqual(aggregate(reports, "naive").score, -9.0)
        self.assertAlmostEqual(aggregate(reports, "dedup").score, -1.0)
        self.assertAlmostEqual(aggregate(reports, "sqrt").score, -3.0)
        self.assertAlmostEqual(aggregate(reports, "cap", cap=2).score, -2.0)

    def test_paraphrase_defeats_fingerprint_but_not_origin(self):
        # Cùng nguồn gốc, id khác nhau (paraphrase): fingerprint coi là 2 fact.
        reports = [
            [Fact("dien-dat-1", -1, 1.2, origin="nguon-x")],
            [Fact("dien-dat-2", -1, 1.2, origin="nguon-x")],
            [Fact("rieng", 1, 1.5)],
        ]
        self.assertEqual(aggregate(reports, "dedup").label, -1)
        self.assertEqual(aggregate(reports, "origin").label, 1)

    def test_fingerprint_bits_and_collision_merge(self):
        self.assertEqual(fingerprint("abc"), fingerprint("abc"))
        self.assertLess(fingerprint("abc", bits=8), 256)
        with self.assertRaises(ValueError):
            fingerprint("abc", bits=0)
        # Tìm cặp id va chạm ở 4 bit rồi kiểm chứng chúng bị gộp thành một.
        seen = {}
        pair = None
        for i in range(200):
            fp = fingerprint(f"fact-{i}", bits=4)
            if fp in seen:
                pair = (seen[fp], f"fact-{i}")
                break
            seen[fp] = f"fact-{i}"
        self.assertIsNotNone(pair)
        reports = [[Fact(pair[0], 1, 1.0), Fact(pair[1], 1, 1.0)]]
        self.assertEqual(aggregate(reports, "dedup", fingerprint_bits=4).counted, 1)
        self.assertEqual(aggregate(reports, "dedup", fingerprint_bits=64).counted, 2)

    def test_validation_and_tie(self):
        with self.assertRaises(ValueError):
            Fact("x", 0, 1.0)
        with self.assertRaises(ValueError):
            Fact("x", 1, 0.0)
        with self.assertRaises(ValueError):
            aggregate([], "khong-co")
        tie = aggregate([[Fact("a", 1, 1.0), Fact("b", -1, 1.0)]], "dedup")
        self.assertEqual(tie.label, 0)
        self.assertAlmostEqual(tie.probability_a, 0.5)


class TestSimulation(unittest.TestCase):
    def test_more_agents_hurt_naive_help_dedup(self):
        few = simulate_hidden_profile(3, trials=4000, seed=1)
        many = simulate_hidden_profile(17, trials=4000, seed=1)
        self.assertLess(many["naive"]["accuracy"], few["naive"]["accuracy"])
        self.assertLess(many["naive"]["accuracy"], 0.10)
        self.assertGreater(many["dedup"]["accuracy"], few["dedup"]["accuracy"])
        self.assertGreater(many["dedup"]["accuracy"], 0.95)
        # Giảm chấn nằm giữa: sqrt/cap vẫn bị echo kéo xuống khi agent đông.
        self.assertLess(many["sqrt"]["accuracy"], many["dedup"]["accuracy"])

    def test_shared_correct_naive_overconfident_brier(self):
        # Fact chung đúng 80%: naive nhân độ tự tin theo số agent nên Brier
        # tệ hơn dedup dù accuracy tương đương/cao hơn.
        res = simulate_hidden_profile(
            17, trials=4000, seed=2, shared_correct_prob=0.8
        )
        self.assertGreater(res["naive"]["brier"], res["dedup"]["brier"])

    def test_collision_rate_matches_birthday_scale(self):
        # 64 fact trong 256 ô (8 bit): tỉ lệ mất kỳ vọng ~ 1 - (256/64)(1-e^{-64/256}) ~ 11%
        rate = collision_rate(64, bits=8, trials=100)
        expected = 1 - (256 / 64) * (1 - math.exp(-64 / 256))
        self.assertAlmostEqual(rate, expected, delta=0.03)
        self.assertEqual(collision_rate(1000, bits=64, trials=5), 0.0)


if __name__ == "__main__":
    unittest.main()
