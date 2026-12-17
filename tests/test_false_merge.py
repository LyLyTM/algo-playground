import random
import unittest

from algo_playground.false_merge import (
    ConsistencyStore,
    Mention,
    NamedOnlyStore,
    PhraseStore,
    ProvenanceStore,
    RecencyStore,
    SpeakerStore,
    World,
    coincidence_probability,
    evaluate,
    nested_false_merge_probability,
    run_store,
)


class TestFalseMerge(unittest.TestCase):
    def test_speaker_store_is_oracle(self):
        for seed in range(5):
            world = World.generate(4, seed=seed)
            store = run_store(SpeakerStore(), world.mentions(seed=seed))
            result = evaluate(store, world)
            self.assertEqual(result.accuracy, 1.0)
            self.assertEqual(result.swap_rate, 0.0)
            self.assertEqual(result.false_merge_keys, 0)
            self.assertEqual(store.purity, 1.0)

    def test_phrase_store_merges_every_relation(self):
        world = World.generate(4, seed=0)
        store = run_store(PhraseStore(), world.mentions(seed=1))
        self.assertEqual(store.n_keys, len(world.relations))
        self.assertEqual(store.false_merge_keys, len(world.relations))
        self.assertEqual(store.purity, 0.0)
        result = evaluate(store, world)
        self.assertLess(result.accuracy, 0.6)
        self.assertGreater(result.swap_rate, 0.4)

    def test_two_speakers_handbuilt_swap(self):
        store = PhraseStore()
        store.write(Mention(0, "brother", "city", "Hue"))
        store.write(Mention(1, "brother", "city", "Vinh"))
        # Speaker 0 hỏi "my brother" nhận thành phố của anh trai speaker 1.
        self.assertEqual(store.query(0, "brother", "city"), "Vinh")
        self.assertEqual(store.false_merge_keys, 1)
        self.assertEqual(store.misfiled, 1)

    def test_named_mentions_never_merge(self):
        world = World.generate(4, seed=2)
        store = run_store(PhraseStore(),
                          world.mentions(named_fraction=1.0, seed=3))
        self.assertEqual(store.false_merge_keys, 0)
        self.assertEqual(store.purity, 1.0)
        # Nhưng hỏi tương đối thì không thấy fact nêu tên.
        self.assertEqual(evaluate(store, world).missing_rate, 1.0)

    def test_named_query_recovers_named_facts(self):
        world = World.generate(4, seed=2)
        store = run_store(NamedOnlyStore(),
                          world.mentions(named_fraction=1.0, seed=3))
        for (s, rel), facts in world.facts.items():
            for attr, value in facts.items():
                self.assertEqual(store.query(s, rel, attr, named=True), value)

    def test_partial_naming_only_saves_named_half(self):
        accs_named, accs_rel = [], []
        for seed in range(5):
            world = World.generate(4, seed=seed)
            store = run_store(NamedOnlyStore(),
                              world.mentions(named_fraction=0.5, seed=seed + 10))
            accs_rel.append(evaluate(store, world).accuracy)
            ok = tot = 0
            for (s, rel), facts in world.facts.items():
                for attr, value in facts.items():
                    tot += 1
                    ok += store.query(s, rel, attr, named=True) == value
            accs_named.append(ok / tot)
        self.assertGreater(sum(accs_named) / 5, sum(accs_rel) / 5 + 0.05)

    def test_consistency_splits_on_conflict(self):
        store = ConsistencyStore()
        store.write(Mention(0, "brother", "city", "Hue"))
        store.write(Mention(1, "brother", "city", "Vinh"))
        self.assertEqual(store.n_keys, 2)
        self.assertEqual(store.false_merge_keys, 0)

    def test_consistency_merges_silently_on_coincidence(self):
        store = ConsistencyStore()
        store.write(Mention(0, "brother", "city", "Hue"))
        store.write(Mention(1, "brother", "city", "Hue"))  # trùng tình cờ
        self.assertEqual(store.n_keys, 1)
        self.assertEqual(store.false_merge_keys, 1)

    def test_require_match_trades_purity_for_fragmentation(self):
        world = World.generate(4, seed=0)
        mentions = world.mentions(seed=1)
        loose = run_store(ConsistencyStore(), mentions)
        strict = run_store(ConsistencyStore(require_match=True), mentions)
        self.assertGreater(strict.purity, loose.purity)
        self.assertGreater(strict.n_keys, len(world.facts))
        # Cả hai đều không cứu được accuracy: truy vấn tương đối vẫn mơ hồ.
        self.assertLess(evaluate(strict, world).accuracy, 0.6)
        self.assertLess(evaluate(loose, world).accuracy, 0.6)

    def test_update_looks_like_conflict(self):
        # Cùng một người chuyển thành phố: require_match tách thành 2 thực thể.
        store = ConsistencyStore(require_match=True)
        store.write(Mention(0, "brother", "city", "Hue"))
        store.write(Mention(0, "brother", "city", "Vinh"))
        self.assertEqual(store.n_keys, 2)
        self.assertEqual(store.false_merge_keys, 0)  # tách nhầm, không gộp nhầm

    def test_recency_needs_speaker_metadata(self):
        world = World.generate(4, seed=0)
        mentions = world.mentions(seed=1)
        blind = RecencyStore()
        for m in mentions:
            blind.write(m, speaker_known=False)
        self.assertLess(evaluate(blind, world).accuracy, 0.3)
        sighted = RecencyStore()
        for m in mentions:
            sighted.write(m, speaker_known=True)
        self.assertEqual(evaluate(sighted, world).accuracy, 1.0)

    def test_recency_accuracy_grows_with_known_fraction(self):
        accs = {}
        for known in (0.0, 0.5, 1.0):
            vals = []
            for seed in range(5):
                world = World.generate(4, seed=seed)
                rng = random.Random(seed)
                store = RecencyStore()
                for m in world.mentions(seed=seed + 10):
                    store.write(m, speaker_known=rng.random() < known)
                vals.append(evaluate(store, world).accuracy)
            accs[known] = sum(vals) / 5
        self.assertLess(accs[0.0], accs[0.5])
        self.assertLess(accs[0.5], accs[1.0])

    def test_provenance_repair_is_exact(self):
        world = World.generate(4, seed=2)
        store = run_store(ProvenanceStore(), world.mentions(seed=3))
        self.assertEqual(store.repair(), world.facts)
        self.assertEqual(store.purity, 0.0)  # trước sửa vẫn gộp hết

    def test_without_log_repair_impossible(self):
        world = World.generate(4, seed=2)
        store = run_store(ProvenanceStore(keep_log=False),
                          world.mentions(seed=3))
        self.assertEqual(store.repair(), {})

    def test_accuracy_decays_with_speakers(self):
        accs = {}
        for n in (2, 8):
            vals = []
            for seed in range(5):
                world = World.generate(n, seed=seed)
                store = run_store(PhraseStore(), world.mentions(seed=seed + 10))
                vals.append(evaluate(store, world).accuracy)
            accs[n] = sum(vals) / 5
        self.assertGreater(accs[2], accs[8] + 0.15)

    def test_small_value_pool_inflates_accuracy_not_purity(self):
        # Pool nhỏ: trùng giá trị tình cờ làm accuracy trông cao dù gộp hết.
        accs = {}
        for pool in (2, 8):
            vals = []
            for seed in range(5):
                world = World.generate(4, seed=seed, pool_size=pool)
                store = run_store(PhraseStore(), world.mentions(seed=seed + 10))
                self.assertEqual(store.purity, 0.0)
                vals.append(evaluate(store, world).accuracy)
            accs[pool] = sum(vals) / 5
        self.assertGreater(accs[2], accs[8] + 0.1)

    def test_nested_probability_closed_form(self):
        self.assertAlmostEqual(nested_false_merge_probability(1, 4), 0.75)
        self.assertAlmostEqual(nested_false_merge_probability(2, 4), 0.9375)
        self.assertAlmostEqual(nested_false_merge_probability(3, 2), 0.875)
        with self.assertRaises(ValueError):
            nested_false_merge_probability(0, 4)

    def test_coincidence_probability(self):
        self.assertAlmostEqual(coincidence_probability(8, 1), 0.125)
        self.assertAlmostEqual(coincidence_probability(8, 4), 0.125 ** 4)
        self.assertAlmostEqual(coincidence_probability(2, 0), 1.0)


if __name__ == "__main__":
    unittest.main()
