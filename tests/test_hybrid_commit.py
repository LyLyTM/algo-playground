import random
import unittest

from algo_playground.hybrid_commit import (
    accuracy,
    answer_scores,
    corrupt_chain,
    make_chain,
    make_keys,
    margin,
    predict,
    prefill,
    repair,
    swap_components,
)


def episode(n=64, dim=32, n_values=8, seed=7, **kwargs):
    rng = random.Random(seed)
    keys = make_keys(n, dim, rng)
    bindings = [(i, rng.randrange(n_values)) for i in range(n)]
    state = prefill(bindings, keys, n_values, rng=rng, **kwargs)
    return bindings, keys, state


class TestHybridCommit(unittest.TestCase):
    def test_hybrid_perfect_at_scale(self):
        bindings, _, state = episode(n=256)
        self.assertEqual(accuracy(state, bindings, "hybrid"), 1.0)

    def test_recurrent_capacity_collapses(self):
        small, _, small_state = episode(n=4)
        large, _, large_state = episode(n=256)
        self.assertEqual(accuracy(small_state, small, "recurrent"), 1.0)
        self.assertLess(accuracy(large_state, large, "recurrent"), 0.6)

    def test_memory_accounting(self):
        _, _, state = episode(n=64)
        self.assertEqual(state.recurrent_floats, 32 * 8)
        self.assertEqual(len(state.kv), 64)
        self.assertEqual(state.kv_floats, 64 * (32 + 8))
        _, _, bigger = episode(n=128)
        self.assertEqual(bigger.recurrent_floats, state.recurrent_floats)
        self.assertEqual(bigger.kv_floats, 2 * state.kv_floats)

    def test_no_commit_kv_cannot_answer(self):
        bindings, _, state = episode(commit="none")
        # KV thô: token giá trị nằm dưới key riêng, query theo tên mù.
        self.assertLess(accuracy(state, bindings, "hybrid"), 0.35)
        # Nhưng recurrent vẫn tính được binding như thường.
        self.assertGreater(accuracy(state, bindings, "recurrent"), 0.5)

    def test_swap_recurrent_flips_nothing(self):
        bindings, keys, state_a = episode()
        rng = random.Random(99)
        counterfactual = [(i, (v + 1 + rng.randrange(7)) % 8) for i, v in bindings]
        state_b = prefill(counterfactual, keys, 8, rng=rng)
        swapped = swap_components(state_a, state_b, recurrent=True)
        self.assertEqual(accuracy(swapped, bindings, "hybrid"), 1.0)
        self.assertEqual(accuracy(swapped, counterfactual, "hybrid"), 0.0)

    def test_swap_kv_moves_answers(self):
        bindings, keys, state_a = episode()
        rng = random.Random(99)
        counterfactual = [(i, (v + 1 + rng.randrange(7)) % 8) for i, v in bindings]
        state_b = prefill(counterfactual, keys, 8, rng=rng)
        swapped = swap_components(state_a, state_b, kv=True)
        self.assertEqual(accuracy(swapped, counterfactual, "hybrid"), 1.0)
        self.assertEqual(accuracy(swapped, bindings, "hybrid"), 0.0)

    def test_recurrent_mode_follows_swapped_state(self):
        bindings, keys, state_a = episode(n=16)
        rng = random.Random(99)
        counterfactual = [(i, (v + 1 + rng.randrange(7)) % 8) for i, v in bindings]
        state_b = prefill(counterfactual, keys, 8, rng=rng)
        swapped = swap_components(state_a, state_b, recurrent=True)
        self.assertGreater(
            accuracy(swapped, counterfactual, "recurrent"),
            accuracy(swapped, bindings, "recurrent"),
        )

    def test_recurrent_weight_leaks_answers(self):
        bindings, keys, state_a = episode()
        rng = random.Random(99)
        counterfactual = [(i, (v + 1 + rng.randrange(7)) % 8) for i, v in bindings]
        state_b = prefill(counterfactual, keys, 8, rng=rng)
        swapped = swap_components(state_a, state_b, recurrent=True)
        clean = accuracy(swapped, bindings, "hybrid", recurrent_weight=0.0)
        leaky = accuracy(swapped, bindings, "hybrid", recurrent_weight=2.0)
        self.assertEqual(clean, 1.0)
        self.assertLess(leaky, 0.5)

    def test_repair_commit_restores_cheaply(self):
        bindings, keys, _ = episode(n=32)
        wrong = [(i, (v + 1) % 8 if i == 5 else v) for i, v in bindings]
        state = prefill(wrong, keys, 8, rng=random.Random(3))
        self.assertNotEqual(predict(answer_scores(state, 5)), bindings[5][1])
        fixed, tokens = repair(state, 5, bindings[5][1], "commit")
        self.assertEqual(predict(answer_scores(fixed, 5)), bindings[5][1])
        self.assertEqual(tokens, 2)
        self.assertLess(tokens, state.n_tokens // 10)

    def test_repair_name_token_does_nothing(self):
        bindings, keys, _ = episode(n=32)
        wrong = [(i, (v + 1) % 8 if i == 5 else v) for i, v in bindings]
        state = prefill(wrong, keys, 8, rng=random.Random(3))
        fixed, tokens = repair(state, 5, bindings[5][1], "name_token")
        self.assertEqual(tokens, 1)
        self.assertNotEqual(predict(answer_scores(fixed, 5)), bindings[5][1])

    def test_echo_copies_defeat_local_repair(self):
        bindings, keys, _ = episode(n=32)
        wrong = [(i, (v + 1) % 8 if i == 5 else v) for i, v in bindings]
        state = prefill(wrong, keys, 8, echoes=2, rng=random.Random(3))
        fixed, tokens = repair(state, 5, bindings[5][1], "commit")
        # 1 bản đúng vs 2 bản cũ cùng key: attention chia đều, cũ thắng.
        self.assertNotEqual(predict(answer_scores(fixed, 5)), bindings[5][1])
        self.assertEqual(tokens, 2)
        fixed_all, tokens_all = repair(state, 5, bindings[5][1], "all_copies")
        self.assertEqual(predict(answer_scores(fixed_all, 5)), bindings[5][1])
        self.assertEqual(tokens_all, 4)

    def test_chain_local_repair_leaves_downstream_stale(self):
        rng = random.Random(11)
        n_links, n_values = 32, 8
        values, deltas = make_chain(n_links, n_values, rng)
        keys = make_keys(n_links, 32, rng)
        corrupted = corrupt_chain(values, deltas, at=4, shift=1, n_values=n_values)
        bindings = list(enumerate(corrupted))
        state = prefill(bindings, keys, n_values, rng=rng)
        fixed, tokens = repair(state, 4, values[4], "commit")
        self.assertEqual(tokens, 2)
        self.assertEqual(predict(answer_scores(fixed, 4)), values[4])
        downstream = [(i, values[i]) for i in range(5, n_links)]
        self.assertLess(accuracy(fixed, downstream, "hybrid"), 0.2)
        # Tính lại hậu tố (prefill đúng từ đầu ở đây) mới khôi phục hết.
        rebuilt = prefill(list(enumerate(values)), keys, n_values, rng=rng)
        self.assertEqual(accuracy(rebuilt, downstream, "hybrid"), 1.0)

    def test_commit_all_dilutes_margin(self):
        bindings, keys, selective = episode()
        everything = prefill(
            bindings,
            keys,
            8,
            commit="all",
            distractors=200,
            mentions=200,
            rng=random.Random(5),
        )
        mean_margin = lambda st: sum(
            margin(answer_scores(st, name), value) for name, value in bindings
        ) / len(bindings)
        self.assertGreater(mean_margin(selective), 3 * mean_margin(everything))
        self.assertGreater(len(everything.kv), 8 * len(selective.kv))

    def test_commit_strength_scales_margin(self):
        bindings, keys, strong = episode()
        weak = prefill(
            bindings, keys, 8, commit_strength=0.25, rng=random.Random(5)
        )
        name, value = bindings[0]
        ratio = margin(answer_scores(weak, name), value) / margin(
            answer_scores(strong, name), value
        )
        self.assertAlmostEqual(ratio, 0.25, places=6)

    def test_recurrent_decay_favors_recent(self):
        rng = random.Random(13)
        keys = make_keys(2, 32, rng)
        bindings = [(0, 1), (1, 2)]
        state = prefill(bindings, keys, 8, recurrent_decay=0.5, rng=rng)
        recent = answer_scores(state, 1, "recurrent")[2]
        old = answer_scores(state, 0, "recurrent")[1]
        self.assertGreater(recent, 1.5 * old)

    def test_determinism(self):
        bindings_a, _, state_a = episode(seed=42)
        bindings_b, _, state_b = episode(seed=42)
        self.assertEqual(bindings_a, bindings_b)
        self.assertEqual(
            answer_scores(state_a, 0), answer_scores(state_b, 0)
        )

    def test_invalid_arguments(self):
        bindings, keys, state = episode(n=4)
        with self.assertRaises(ValueError):
            prefill(bindings, keys, 8, commit="sometimes")
        with self.assertRaises(ValueError):
            answer_scores(state, 0, "telepathy")
        with self.assertRaises(ValueError):
            repair(state, 0, 1, "everything")


if __name__ == "__main__":
    unittest.main()
