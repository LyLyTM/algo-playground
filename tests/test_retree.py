import random
import unittest

from algo_playground.retree import (
    EOS,
    DraftNode,
    ReTreeWorld,
    build_draft_tree,
    context_invariance_rate,
    recovery_candidates,
    simulate,
    verify_round,
)


def contexts(world, n=200, seed=7):
    rng = random.Random(seed)
    return [(rng.randrange(1, world.vocab), rng.randrange(1, world.vocab))
            for _ in range(n)]


class TestWorld(unittest.TestCase):
    def test_probs_normalized_and_argmax_consistent(self):
        w = ReTreeWorld(seed=3)
        for ctx in contexts(w, 50):
            p = w.target_probs(ctx)
            self.assertAlmostEqual(sum(p), 1.0, places=9)
            self.assertEqual(w.target_argmax(ctx),
                             max(range(w.vocab), key=lambda t: p[t]))
            self.assertAlmostEqual(sum(w.draft_probs(ctx)), 1.0, places=9)

    def test_sensitivity_zero_is_markov_order_one(self):
        w = ReTreeWorld(seed=3, sensitivity=0.0)
        for b in range(1, w.vocab):
            argmaxes = {w.target_argmax((a, b)) for a in range(w.vocab)}
            self.assertEqual(len(argmaxes), 1)
            self.assertEqual(context_invariance_rate(w, b), 1.0)

    def test_invariance_falls_with_sensitivity(self):
        rates = []
        for s in (0.0, 0.3, 0.7, 1.5):
            w = ReTreeWorld(seed=1, sensitivity=s)
            rates.append(sum(context_invariance_rate(w, t)
                             for t in range(1, w.vocab)) / (w.vocab - 1))
        self.assertEqual(rates[0], 1.0)
        self.assertTrue(all(x > y for x, y in zip(rates, rates[1:])))

    def test_greedy_stops_at_eos(self):
        w = ReTreeWorld(seed=1, eos_bias=10.0)
        self.assertEqual(w.greedy((1, 2), 5), [EOS])


class TestTree(unittest.TestCase):
    def test_budget_branching_and_scoring(self):
        w = ReTreeWorld(seed=1)
        root, nodes = build_draft_tree(w, (1, 2), budget=16, branching=4)
        self.assertEqual(len(nodes) - 1, 16)
        for n in nodes:
            self.assertLessEqual(len(n.children), 4)
            self.assertEqual(n.ctx[1], n.token)
            self.assertEqual(n.scored_argmax, w.target_argmax(n.ctx))
            for c in n.children:
                self.assertEqual(c.ctx, (n.token, c.token))
                self.assertIs(c.parent, n)

    def test_all_expansions_fill_budget(self):
        w = ReTreeWorld(seed=1)
        depths = {}
        for exp in ("best", "breadth", "depth"):
            _, nodes = build_draft_tree(w, (1, 2), budget=16, branching=4,
                                        expansion=exp)
            self.assertEqual(len(nodes) - 1, 16)
            depths[exp] = max(n.depth for n in nodes)
        self.assertGreaterEqual(depths["depth"], depths["breadth"])

    def test_recovery_candidates_exclude_used_and_leaves(self):
        root = DraftNode(token=5, ctx=(1, 5))
        a = DraftNode(token=7, ctx=(5, 7), parent=root)
        a_child = DraftNode(token=8, ctx=(7, 8), parent=a)
        a.children = [a_child]
        leaf = DraftNode(token=7, ctx=(5, 7), parent=root)
        root.children = [a, leaf]
        nodes = [root, a, a_child, leaf]
        self.assertEqual(recovery_candidates(nodes, 7, set()), [a])
        # Cây con chạm nút đã dùng thì bị loại; gốc không bao giờ là ứng viên.
        self.assertEqual(recovery_candidates(nodes, 7, {id(a_child)}), [])
        self.assertEqual(recovery_candidates(nodes, 5, set()), [])


class TestVerify(unittest.TestCase):
    def setUp(self):
        self.w = ReTreeWorld(seed=1)

    def test_baseline_always_exact(self):
        for policy in ("chain", "tree"):
            for ctx in contexts(self.w):
                r = verify_round(self.w, ctx, policy=policy)
                self.assertTrue(r.exact)
                self.assertEqual(r.exact_prefix, r.n_tokens)
                self.assertEqual(r.recoveries, 0)

    def test_chain_equals_tree_branching_one(self):
        for ctx in contexts(self.w, 100):
            a = verify_round(self.w, ctx, policy="chain")
            b = verify_round(self.w, ctx, policy="tree", branching=1)
            self.assertEqual(a.tokens, b.tokens)

    def test_retree_extends_tree_tokens(self):
        # Khôi phục chỉ nối thêm sau token bonus của baseline, không sửa
        # phần đã cam kết trước mismatch.
        for ctx in contexts(self.w):
            base = verify_round(self.w, ctx, policy="tree")
            rec = verify_round(self.w, ctx, policy="retree")
            self.assertEqual(rec.tokens[:base.n_tokens], base.tokens)
            self.assertGreaterEqual(rec.n_tokens, base.n_tokens)

    def test_retree_exact_when_sensitivity_zero(self):
        w = ReTreeWorld(seed=1, sensitivity=0.0)
        for ctx in contexts(w):
            r = verify_round(w, ctx, policy="retree", max_recoveries=99)
            self.assertTrue(r.exact)

    def test_ctx_gate_always_exact(self):
        w = ReTreeWorld(seed=1, sensitivity=1.5)
        for ctx in contexts(w):
            r = verify_round(w, ctx, policy="retree_ctx",
                             max_recoveries=99)
            self.assertTrue(r.exact)

    def test_token_bound_budget_plus_one(self):
        for policy in ("tree", "retree", "retree_prob", "retree_freq"):
            for ctx in contexts(self.w, 100):
                r = verify_round(self.w, ctx, policy=policy, budget=16,
                                 max_recoveries=99, history={})
                self.assertLessEqual(r.n_tokens, 17)
                self.assertLessEqual(r.nodes_used, 16)
                self.assertGreaterEqual(r.wasted, 0)
                self.assertEqual(r.nodes_scored, 16)

    def test_max_recoveries_zero_equals_tree(self):
        for ctx in contexts(self.w, 100):
            a = verify_round(self.w, ctx, policy="tree")
            b = verify_round(self.w, ctx, policy="retree", max_recoveries=0)
            self.assertEqual(a.tokens, b.tokens)

    def test_prob_threshold_extremes(self):
        for ctx in contexts(self.w, 100):
            base = verify_round(self.w, ctx, policy="tree")
            never = verify_round(self.w, ctx, policy="retree_prob",
                                 prob_threshold=1.1)
            always = verify_round(self.w, ctx, policy="retree_prob",
                                  prob_threshold=0.0)
            plain = verify_round(self.w, ctx, policy="retree")
            self.assertEqual(never.tokens, base.tokens)
            self.assertEqual(always.tokens, plain.tokens)

    def test_freq_gate_bad_history_blocks_good_history_allows(self):
        bad = {t: [0, 10] for t in range(self.w.vocab)}
        good = {t: [10, 10] for t in range(self.w.vocab)}
        for ctx in contexts(self.w, 100):
            base = verify_round(self.w, ctx, policy="tree")
            blocked = verify_round(self.w, ctx, policy="retree_freq",
                                   history={t: list(v) for t, v in bad.items()})
            allowed = verify_round(self.w, ctx, policy="retree_freq",
                                   history={t: list(v) for t, v in good.items()})
            plain = verify_round(self.w, ctx, policy="retree")
            self.assertEqual(blocked.tokens, base.tokens)
            self.assertEqual(allowed.tokens, plain.tokens)

    def test_history_updated_on_recovery(self):
        history = {}
        total_rec = 0
        for ctx in contexts(self.w, 200):
            r = verify_round(self.w, ctx, policy="retree_freq",
                             history=history, freq_min_samples=10 ** 9)
            total_rec += r.recoveries
        self.assertGreater(total_rec, 0)
        self.assertEqual(sum(v[1] for v in history.values()), total_rec)
        for succ, tot in history.values():
            self.assertLessEqual(succ, tot)

    def test_eos_guard_no_tokens_after_eos(self):
        w = ReTreeWorld(seed=1, eos_bias=1.0)
        saw_eos = 0
        for ctx in contexts(w):
            r = verify_round(w, ctx, policy="retree", max_recoveries=99)
            if EOS in r.tokens:
                saw_eos += 1
                self.assertEqual(r.tokens[-1], EOS)
                self.assertEqual(r.tokens.count(EOS), 1)
                self.assertTrue(r.stopped_eos)
        self.assertGreater(saw_eos, 0)

    def test_perfect_draft_chain_accepts_all(self):
        w = ReTreeWorld(seed=1, draft_noise=0.0)
        for ctx in contexts(w, 50):
            r = verify_round(w, ctx, policy="chain", budget=16)
            self.assertEqual(r.n_tokens, 17)
            self.assertTrue(r.exact)

    def test_invalid_arguments(self):
        with self.assertRaises(ValueError):
            verify_round(self.w, (1, 2), policy="nope")
        with self.assertRaises(ValueError):
            build_draft_tree(self.w, (1, 2), budget=0)
        with self.assertRaises(ValueError):
            build_draft_tree(self.w, (1, 2), expansion="nope")
        with self.assertRaises(ValueError):
            ReTreeWorld(vocab=2)


class TestSimulate(unittest.TestCase):
    def test_retree_more_tokens_tree_exact(self):
        w = ReTreeWorld(seed=1)
        tree = simulate(w, 600, policy="tree")
        retree = simulate(w, 600, policy="retree")
        self.assertEqual(tree.exact_round_rate, 1.0)
        self.assertGreater(retree.tokens_per_round, tree.tokens_per_round)
        self.assertLess(retree.exact_round_rate, 1.0)
        self.assertGreater(retree.exact_tokens_per_round,
                           tree.exact_tokens_per_round)
        self.assertGreater(retree.recoveries_per_round, 0.1)

    def test_freq_gate_beats_prob_gate_on_exactness(self):
        w = ReTreeWorld(seed=1)
        prob = simulate(w, 600, policy="retree_prob", prob_threshold=0.3)
        freq = simulate(w, 600, policy="retree_freq")
        self.assertGreater(freq.exact_round_rate, prob.exact_round_rate)
        self.assertGreater(freq.exact_tokens_per_round,
                           prob.exact_tokens_per_round)


if __name__ == "__main__":
    unittest.main()
