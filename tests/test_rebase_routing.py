import math
import random
import statistics
import unittest

from algo_playground.rebase_routing import (
    add,
    bound_slack,
    branch_and_bound,
    break_even_horizon,
    brute_topk,
    centered_keys,
    chunk_branch_and_bound,
    chunk_center_bounds,
    chunk_maxnorm_bounds,
    chunk_scores,
    direct_bounds,
    dist,
    dot,
    multi_anchor_bounds,
    norm,
    path_bounds,
    random_keys,
    random_walk,
    rebase_bounds,
    scale,
    scores,
    simulate_rebase_pool,
    simulate_stream,
    triangle_slack,
)


def make(n=200, dim=16, seed=7, drift=0.5):
    rng = random.Random(seed)
    keys = random_keys(n, dim, rng)
    anchor = tuple(rng.gauss(0, 1) for _ in range(dim))
    delta = tuple(rng.gauss(0, 1) for _ in range(dim))
    q = add(anchor, scale(delta, drift / norm(delta)))
    return keys, anchor, q


class TestBoundsValid(unittest.TestCase):
    def test_direct_bound_valid_and_exact_topk(self):
        for seed in range(5):
            keys, anchor, q = make(seed=seed, drift=0.8)
            bounds = direct_bounds(keys, scores(keys, anchor), anchor, q)
            self.assertGreaterEqual(min(bound_slack(keys, q, bounds)), -1e-9)
            result = branch_and_bound(keys, q, 10, bounds)
            self.assertEqual(result.topk, brute_topk(keys, q, 10))
            self.assertLess(result.evaluated, len(keys))

    def test_zero_drift_evaluates_exactly_k(self):
        keys, anchor, _ = make()
        bounds = direct_bounds(keys, scores(keys, anchor), anchor, anchor)
        result = branch_and_bound(keys, anchor, 10, bounds)
        self.assertEqual(result.evaluated, 10)
        self.assertEqual(result.topk, brute_topk(keys, anchor, 10))

    def test_rebase_bound_valid_but_never_tighter_than_direct(self):
        rng = random.Random(1)
        keys, anchor, q = make()
        reference = tuple(rng.gauss(0, 1) for _ in range(16))
        asc = scores(keys, anchor)
        direct = direct_bounds(keys, asc, anchor, q)
        rebased = rebase_bounds(keys, asc, anchor, reference, q)
        self.assertGreaterEqual(min(bound_slack(keys, q, rebased)), -1e-9)
        for d, r in zip(direct, rebased):
            self.assertGreaterEqual(r, d - 1e-12)
        self.assertEqual(
            branch_and_bound(keys, q, 10, rebased).topk, brute_topk(keys, q, 10)
        )

    def test_triangle_slack_zero_on_segment_positive_off_it(self):
        anchor = (0.0, 0.0)
        q = (4.0, 0.0)
        self.assertAlmostEqual(triangle_slack(anchor, (1.5, 0.0), q), 0.0)
        self.assertGreater(triangle_slack(anchor, (2.0, 1.0), q), 0.0)
        self.assertGreater(triangle_slack(anchor, (5.0, 0.0), q), 0.0)  # quá đà

    def test_straight_path_rebase_equals_direct(self):
        rng = random.Random(3)
        keys = random_keys(200, 8, rng)
        anchor = tuple(rng.gauss(0, 1) for _ in range(8))
        direction = tuple(rng.gauss(0, 1) for _ in range(8))
        direction = scale(direction, 1 / norm(direction))
        path = [add(anchor, scale(direction, 0.3 * t)) for t in range(6)]
        q = path[-1]
        asc = scores(keys, anchor)
        for p, d in zip(
            path_bounds(keys, asc, path, q), direct_bounds(keys, asc, anchor, q)
        ):
            self.assertAlmostEqual(p, d, places=9)

    def test_wandering_path_accumulates_slack(self):
        keys, anchor, _ = make()
        walk = random_walk(16, 50, 0.3, random.Random(5))
        asc = scores(keys, walk[0])
        q = walk[-1]
        direct = branch_and_bound(keys, q, 10, direct_bounds(keys, asc, walk[0], q))
        path = branch_and_bound(keys, q, 10, path_bounds(keys, asc, walk, q))
        self.assertGreater(path.evaluated, direct.evaluated)
        self.assertEqual(path.topk, brute_topk(keys, q, 10))

    def test_multi_anchor_bound_is_min_and_valid(self):
        rng = random.Random(2)
        keys, anchor, q = make()
        other = tuple(rng.gauss(0, 1) for _ in range(16))
        anchors = [(anchor, scores(keys, anchor)), (other, scores(keys, other))]
        bounds = multi_anchor_bounds(keys, anchors, q)
        self.assertGreaterEqual(min(bound_slack(keys, q, bounds)), -1e-9)
        single = direct_bounds(keys, scores(keys, anchor), anchor, q)
        for m, s in zip(bounds, single):
            self.assertLessEqual(m, s + 1e-12)

    def test_evaluated_grows_with_drift(self):
        keys, anchor, _ = make(n=500)
        rng = random.Random(8)
        delta = tuple(rng.gauss(0, 1) for _ in range(16))
        delta = scale(delta, 1 / norm(delta))
        asc = scores(keys, anchor)
        counts = []
        for drift in (0.1, 0.5, 1.0, 2.0):
            q = add(anchor, scale(delta, drift))
            counts.append(
                branch_and_bound(keys, q, 10, direct_bounds(keys, asc, anchor, q)).evaluated
            )
        self.assertEqual(counts, sorted(counts))
        self.assertGreater(counts[-1], 5 * counts[0])

    def test_centered_keys_same_topk_tighter_bound(self):
        rng = random.Random(9)
        keys = random_keys(500, 16, rng, cluster=20.0)
        anchor = tuple(rng.gauss(0, 1) for _ in range(16))
        delta = tuple(rng.gauss(0, 1) for _ in range(16))
        q = add(anchor, scale(delta, 0.5 / norm(delta)))
        raw = branch_and_bound(keys, q, 10, direct_bounds(keys, scores(keys, anchor), anchor, q))
        cen_keys = centered_keys(keys)
        cen = branch_and_bound(
            cen_keys, q, 10, direct_bounds(cen_keys, scores(cen_keys, anchor), anchor, q)
        )
        self.assertEqual(cen.topk, raw.topk)
        self.assertLess(cen.evaluated, raw.evaluated / 2)


class TestPool(unittest.TestCase):
    def setUp(self):
        rng = random.Random(11)
        self.keys = random_keys(500, 16, rng)
        self.queries = random_walk(16, 200, 0.2, rng)

    def test_pool_exact_every_step_all_ref_counts(self):
        for max_refs in (1, 2, 4, 8, None):
            result = simulate_rebase_pool(self.keys, self.queries, 10, max_refs=max_refs)
            self.assertEqual(result.exact_steps, 200)
            if max_refs is not None:
                self.assertLessEqual(result.references_kept, max_refs)

    def test_more_references_cheaper(self):
        totals = [
            simulate_rebase_pool(self.keys, self.queries, 10, max_refs=m).total_evaluated
            for m in (1, 2, 4, 8, None)
        ]
        self.assertEqual(totals, sorted(totals, reverse=True))

    def test_pool_beats_best_reanchor_and_direct(self):
        pool = simulate_rebase_pool(self.keys, self.queries, 10, max_refs=4)
        reanchor = min(
            simulate_stream(self.keys, self.queries, 10, strategy="reanchor", drift_budget=b).total_evaluated
            for b in (0.5, 1.0, 2.0)
        )
        direct = simulate_stream(self.keys, self.queries, 10, strategy="direct").total_evaluated
        self.assertLess(pool.total_evaluated, reanchor)
        self.assertLess(pool.total_evaluated, direct)

    def test_lookahead_costs_more_not_less(self):
        base = simulate_rebase_pool(self.keys, self.queries, 10, max_refs=4)
        ahead = simulate_rebase_pool(self.keys, self.queries, 10, max_refs=4, lookahead=0.3)
        self.assertGreater(ahead.total_evaluated, base.total_evaluated)
        self.assertEqual(ahead.exact_steps, 200)

    def test_stream_strategies_all_exact(self):
        for strategy in ("direct", "rebase", "reanchor", "multi"):
            result = simulate_stream(
                self.keys, self.queries, 10, strategy=strategy, drift_budget=1.0
            )
            self.assertEqual(result.exact_steps, 200, strategy)

    def test_naive_rebase_stream_worse_than_direct(self):
        # Rebase toàn cục (mọi chunk cùng một reference đi vòng) bị bound trực
        # tiếp từ anchor đầu trội hơn hẳn: slack đường đi tích lũy.
        direct = simulate_stream(self.keys, self.queries, 10, strategy="direct")
        rebased = simulate_stream(
            self.keys, self.queries, 10, strategy="rebase", drift_budget=1.0
        )
        self.assertGreater(rebased.total_evaluated, direct.total_evaluated)

    def test_break_even_horizon_finite(self):
        horizon = break_even_horizon(
            self.keys, self.queries[0], self.queries[50], self.queries[51:], 10
        )
        self.assertIsNotNone(horizon)
        self.assertLess(horizon, 50)


class TestChunks(unittest.TestCase):
    def make_chunks(self, ntok, seed=4):
        rng = random.Random(seed)
        chunks = [
            [tuple(rng.gauss(0, 1) for _ in range(16)) for _ in range(ntok)]
            for _ in range(200)
        ]
        anchor = tuple(rng.gauss(0, 1) for _ in range(16))
        delta = tuple(rng.gauss(0, 1) for _ in range(16))
        q = add(anchor, scale(delta, 0.5 / norm(delta)))
        return chunks, anchor, q

    def test_chunk_bounds_valid_exact(self):
        for ntok in (1, 4, 16, 64):
            chunks, anchor, q = self.make_chunks(ntok)
            truth = chunk_scores(chunks, q)
            expected = sorted(range(200), key=lambda i: (-truth[i], i))[:10]
            for bounds in (
                chunk_maxnorm_bounds(chunks, chunk_scores(chunks, anchor), anchor, q),
                chunk_center_bounds(chunks, q),
            ):
                self.assertGreaterEqual(
                    min(b - t for b, t in zip(bounds, truth)), -1e-9
                )
                self.assertEqual(
                    chunk_branch_and_bound(chunks, q, 10, bounds).topk, expected
                )

    def test_center_radius_bound_collapses_with_many_tokens(self):
        chunks, anchor, q = self.make_chunks(16)
        maxnorm = chunk_branch_and_bound(
            chunks, q, 10, chunk_maxnorm_bounds(chunks, chunk_scores(chunks, anchor), anchor, q)
        )
        center = chunk_branch_and_bound(chunks, q, 10, chunk_center_bounds(chunks, q))
        self.assertLess(maxnorm.evaluated, 100)
        self.assertGreater(center.evaluated, 150)

    def test_single_token_center_bound_is_exact_score(self):
        chunks, anchor, q = self.make_chunks(1)
        bounds = chunk_center_bounds(chunks, q)
        for b, t in zip(bounds, chunk_scores(chunks, q)):
            self.assertAlmostEqual(b, t, places=9)


class TestScaling(unittest.TestCase):
    def test_evaluated_grows_with_k(self):
        keys, anchor, q = make(n=500)
        bounds = direct_bounds(keys, scores(keys, anchor), anchor, q)
        counts = [branch_and_bound(keys, q, k, bounds).evaluated for k in (1, 5, 10, 50, 100)]
        self.assertEqual(counts, sorted(counts))

    def test_relative_drift_not_dimension_drives_cost(self):
        # Cùng độ trôi tương đối ||q-a||/||q|| thì chi phí tương tự ở mọi chiều;
        # cùng độ trôi tuyệt đối thì chiều cao rẻ hơn vì điểm phân tán rộng hơn.
        rng = random.Random(7)
        counts = []
        for dim in (8, 32, 128):
            keys = random_keys(500, dim, rng)
            anchor = tuple(rng.gauss(0, 1) for _ in range(dim))
            delta = tuple(rng.gauss(0, 1) for _ in range(dim))
            q = add(anchor, scale(delta, 0.5 / norm(delta)))
            counts.append(
                branch_and_bound(keys, q, 10, direct_bounds(keys, scores(keys, anchor), anchor, q)).evaluated
            )
        self.assertLess(max(counts), 3 * min(counts))

    def test_norm_spread_widens_score_spread_and_cheapens(self):
        counts = []
        for spread in (0.0, 1.0):
            rng = random.Random(9)
            keys = random_keys(500, 16, rng, norm_spread=spread)
            anchor = tuple(rng.gauss(0, 1) for _ in range(16))
            delta = tuple(rng.gauss(0, 1) for _ in range(16))
            q = add(anchor, scale(delta, 0.5 / norm(delta)))
            counts.append(
                branch_and_bound(keys, q, 10, direct_bounds(keys, scores(keys, anchor), anchor, q)).evaluated
            )
        self.assertLess(counts[1], counts[0])

    def test_slack_proportional_to_key_norm(self):
        # Slack rebase = ||k_i|| * slack_tam_giac đúng hệt, chunk chuẩn lớn
        # chịu slack tuyệt đối lớn nhất.
        rng = random.Random(6)
        keys, anchor, q = make()
        reference = tuple(rng.gauss(0, 1) for _ in range(16))
        asc = scores(keys, anchor)
        direct = direct_bounds(keys, asc, anchor, q)
        rebased = rebase_bounds(keys, asc, anchor, reference, q)
        slack = triangle_slack(anchor, reference, q)
        for key, d, r in zip(keys, direct, rebased):
            self.assertAlmostEqual(r - d, norm(key) * slack, places=9)

    def test_gap_determines_candidates(self):
        # Trồng một khoảng cách lớn sau top-10: bound loại được gần hết dù trôi xa.
        rng = random.Random(12)
        dim = 16
        q = tuple(rng.gauss(0, 1) for _ in range(dim))
        keys = []
        for i in range(500):
            base = tuple(rng.gauss(0, 0.1) for _ in range(dim))
            keys.append(add(base, scale(q, 3.0 if i < 10 else 0.0)))
        anchor = add(q, scale(tuple(rng.gauss(0, 1) for _ in range(dim)), 0.3))
        bounds = direct_bounds(keys, scores(keys, anchor), anchor, q)
        result = branch_and_bound(keys, q, 10, bounds)
        self.assertEqual(result.topk, brute_topk(keys, q, 10))
        self.assertLess(result.evaluated, 30)


if __name__ == "__main__":
    unittest.main()
