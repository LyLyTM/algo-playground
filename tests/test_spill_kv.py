"""Test mô phỏng bộ nhớ phân tầng SpillKV: bất biến GPU O(1), awareness
hoàn hảo = oracle toàn văn, không awareness = stale/miss đo được, tóm tắt
giữ fact nổi bật và thua cập nhật lặng lẽ, chính sách L2."""

import random
import unittest
from collections import Counter, defaultdict

from algo_playground.spill_kv import (
    MemoryFact,
    TieredMemory,
    generate_stream,
    latest_truth,
    run_queries,
)


def fact(key, value, segment, salience=0.5, position=None):
    return MemoryFact(key, value, segment, salience, segment * 100 + key if position is None else position)


def feed(memory, segments):
    for segment in segments:
        memory.ingest(segment)
    return memory


class TestTieredMemory(unittest.TestCase):
    def test_gpu_tokens_bounded_independent_of_stream_length(self):
        for n in (10, 100, 1000):
            memory = feed(TieredMemory(), generate_stream(n, seed=1))
            self.assertLessEqual(memory.gpu_tokens, memory.gpu_token_bound)
            if n >= 100:
                self.assertEqual(memory.gpu_tokens, memory.gpu_token_bound)

    def test_perfect_awareness_matches_full_context_oracle(self):
        segments = generate_stream(300, seed=2)
        truth = latest_truth(segments)
        memory = feed(TieredMemory(awareness=1.0), segments)
        for key, expected in truth.items():
            self.assertEqual(memory.query(key).value, expected.value)

    def test_no_awareness_never_fetches_and_can_miss(self):
        segments = generate_stream(300, seed=2)
        truth = latest_truth(segments)
        memory = feed(TieredMemory(awareness=0.0), segments)
        result = run_queries(memory, list(truth), truth)
        self.assertEqual(result["fetches_per_query"], 0.0)
        self.assertGreater(result["miss"], 0.5)  # phần lớn khóa đã tràn khỏi GPU
        self.assertAlmostEqual(result["exact"] + result["stale"] + result["miss"], 1.0)

    def test_recent_fact_answered_from_l0_without_fetch(self):
        memory = TieredMemory(l0_segments=2, awareness=1.0)
        feed(memory, [[fact(1, 10, 0)], [fact(2, 20, 1)]])
        result = memory.query(2)
        self.assertEqual((result.value, result.source, result.fetched), (20, "l0", False))

    def test_quiet_update_loses_to_summary_slot_and_goes_stale(self):
        # Khóa 1 nổi bật ở segment 0, cập nhật lặng lẽ ở segment 5; cả hai
        # rời L0 (2 segment) trước khi hỏi. Không awareness -> stale;
        # awareness hoàn hảo -> fetch L3 ra giá trị mới.
        segments = [[fact(1, 100, 0, salience=0.9)]]
        segments += [[fact(10 + i, i, i + 1, salience=0.1)] for i in range(4)]
        segments.append([fact(1, 200, 5, salience=0.01)])
        segments += [[fact(20 + i, i, 6 + i, salience=0.1)] for i in range(3)]

        blind = feed(
            TieredMemory(l0_segments=2, l1_slots=8, l2_segments=0, awareness=0.0),
            segments,
        )
        result = blind.query(1)
        self.assertEqual((result.value, result.source), (100, "l1"))  # cũ

        aware = feed(
            TieredMemory(l0_segments=2, l1_slots=8, l2_segments=0, awareness=1.0),
            segments,
        )
        result = aware.query(1)
        self.assertEqual((result.value, result.source, result.fetched), (200, "l3", True))

    def test_loud_update_replaces_summary_slot(self):
        segments = [[fact(1, 100, 0, salience=0.5)]]
        segments += [[fact(10 + i, i, i + 1, salience=0.1)] for i in range(3)]
        segments.append([fact(1, 200, 4, salience=0.9)])
        segments += [[fact(20 + i, i, 5 + i, salience=0.1)] for i in range(3)]
        memory = feed(
            TieredMemory(l0_segments=2, l1_slots=8, l2_segments=0, awareness=0.0),
            segments,
        )
        self.assertEqual(memory.query(1).value, 200)

    def test_summary_keeps_most_salient_facts(self):
        segments = [[fact(i, i * 10, i, salience=i / 10)] for i in range(10)]
        # segment i chứa khóa i, salience tăng dần; L1 chỉ có 3 slot
        memory = feed(
            TieredMemory(l0_segments=1, l1_slots=3, l2_segments=0, awareness=0.0),
            segments,
        )
        self.assertIsNone(memory.query(0).value)
        self.assertEqual(memory.query(8).value, 80)

    def test_l2_salience_keeps_salient_segment_recency_keeps_latest(self):
        segments = [[fact(1, 100, 0, salience=0.99)]]
        segments += [[fact(10 + i, i, i + 1, salience=0.1)] for i in range(6)]

        salient = feed(
            TieredMemory(l0_segments=1, l1_slots=0, l2_segments=2,
                         l2_policy="salience", awareness=0.0),
            segments,
        )
        self.assertEqual(salient.query(1).value, 100)

        recent = feed(
            TieredMemory(l0_segments=1, l1_slots=0, l2_segments=2,
                         l2_policy="recency", awareness=0.0),
            segments,
        )
        self.assertIsNone(recent.query(1).value)

    def test_same_segment_latest_position_wins(self):
        segment = [
            MemoryFact(1, 100, 0, 0.9, position=0),
            MemoryFact(1, 200, 0, 0.1, position=1),
        ]
        memory = feed(
            TieredMemory(l0_segments=1, l1_slots=4, l2_segments=0, awareness=1.0),
            [segment, [fact(2, 2, 1)], [fact(3, 3, 2)]],
        )
        self.assertEqual(memory.query(1).value, 200)

    def test_false_fetch_costs_without_changing_answer(self):
        segments = [[fact(1, 100, 0)], [fact(2, 200, 1)]]
        memory = feed(
            TieredMemory(l0_segments=4, awareness=1.0, false_fetch=1.0), segments
        )
        result = memory.query(1)
        self.assertEqual(result.value, 100)
        self.assertTrue(result.fetched)
        self.assertEqual(result.tokens_reloaded, memory.segment_tokens)

    def test_unknown_key_misses_without_fetch(self):
        memory = feed(TieredMemory(awareness=1.0), [[fact(1, 100, 0)]])
        result = memory.query(999)
        self.assertEqual((result.value, result.source, result.fetched), (None, "miss", False))

    def test_awareness_monotone_in_exact_recall(self):
        segments = generate_stream(400, seed=3)
        truth = latest_truth(segments)
        keys = list(truth)
        exacts = []
        for awareness in (0.0, 0.25, 0.5, 0.75, 1.0):
            memory = feed(TieredMemory(awareness=awareness, seed=5), segments)
            exacts.append(run_queries(memory, keys, truth)["exact"])
        self.assertEqual(exacts, sorted(exacts))
        self.assertEqual(exacts[-1], 1.0)

    def test_bigger_summary_converts_miss_to_stale_not_only_exact(self):
        # Trên dòng dài có cập nhật lặng lẽ, tăng slot L1 làm miss giảm
        # nhưng stale tăng: tóm tắt nhớ bản cũ tự tin hơn.
        segments = generate_stream(1000, seed=1)
        truth = latest_truth(segments)
        first, max_salience, counts = {}, defaultdict(float), Counter()
        for segment in segments:
            for f in segment:
                first.setdefault(f.key, f.segment)
                max_salience[f.key] = max(max_salience[f.key], f.salience)
                counts[f.key] += 1
        old_salient = [
            k for k, f in truth.items()
            if first[k] < 500 and 999 - f.segment >= 100 and max_salience[k] >= 0.5
        ]
        self.assertGreater(len(old_salient), 50)
        small = feed(TieredMemory(l1_slots=32, l2_segments=0, awareness=0.0), segments)
        large = feed(TieredMemory(l1_slots=1024, l2_segments=0, awareness=0.0), segments)
        r_small = run_queries(small, old_salient, truth)
        r_large = run_queries(large, old_salient, truth)
        self.assertLess(r_large["miss"], r_small["miss"])
        self.assertGreater(r_large["stale"], r_small["stale"])
        self.assertGreater(r_large["exact"], r_small["exact"])

    def test_invalid_config_rejected(self):
        with self.assertRaises(ValueError):
            TieredMemory(awareness=1.5)
        with self.assertRaises(ValueError):
            TieredMemory(l2_policy="magic")
        with self.assertRaises(ValueError):
            TieredMemory(l1_slots=-1)

    def test_generator_deterministic_and_values_are_positions(self):
        a = generate_stream(50, seed=7)
        b = generate_stream(50, seed=7)
        self.assertEqual(a, b)
        for segment in a:
            for f in segment:
                self.assertEqual(f.value, f.position)


if __name__ == "__main__":
    unittest.main()
