"""Test chèn cạnh thoát nhóm phân cực (mô phỏng arXiv:2612.26490).

Oracle: vét cạn mọi tổ hợp cạnh ứng viên trên đồ thị nhỏ cho cả ba mục tiêu
(một bước, hitting time, PPR), dạng đóng lợi ích biên, và các đồ thị dựng
tay có hitting time tính được bằng tay.
"""

import math
import unittest

from algo_playground.walk_escape import (
    apply_insertions,
    brute_force_escape,
    brute_force_hitting,
    brute_force_ppr,
    candidate_edges,
    conductance,
    degree_insertions,
    escape_probability,
    greedy_escape,
    greedy_hitting,
    greedy_ppr,
    hitting_score,
    hitting_times,
    make_sbm,
    node_escape,
    ppr_escape_mass,
    random_insertions,
    source_marginal,
)


def upstream_graph():
    """Chuỗi R dồn vào hub 10, lá 11 không ai trỏ tới, B là 12..21, chưa có cầu."""
    n = 22
    adj = [set() for _ in range(n)]
    groups = [0] * 12 + [1] * 10
    for i in range(10):
        adj[i].add((i + 1) % 10)
        adj[i].add(10)
    adj[10] = set(range(10))
    adj[11] = {0}
    for i in range(12, 22):
        adj[i] = {13} if i == 12 else {12}
    return adj, groups


class TestEscapeObjective(unittest.TestCase):
    def test_node_escape_and_mean(self):
        adj = [{1, 2}, {0}, {0, 1}, set()]
        groups = [0, 0, 1, 1]
        self.assertAlmostEqual(node_escape(adj, groups, 0), 0.5)
        self.assertAlmostEqual(node_escape(adj, groups, 3), 0.0)  # cô lập
        self.assertAlmostEqual(
            escape_probability(adj, groups), (0.5 + 0.0 + 1.0 + 0.0) / 4
        )

    def test_marginal_closed_form_matches_recompute(self):
        for seed in range(10):
            adj, groups = make_sbm(5, 0.5, 0.1, seed)
            for u in range(len(adj)):
                targets = [
                    v for v in range(len(adj))
                    if groups[v] != groups[u] and v not in adj[u]
                ]
                cur = adj
                for k, v in enumerate(targets[:3]):
                    predicted = source_marginal(adj, groups, u, already=k)
                    after = apply_insertions(cur, [(u, v)])
                    actual = escape_probability(after, groups) - escape_probability(
                        cur, groups
                    )
                    self.assertAlmostEqual(predicted, actual, places=12)
                    cur = after

    def test_marginal_decreasing_per_source(self):
        adj, groups = make_sbm(6, 0.4, 0.05, 3)
        for u in range(len(adj)):
            marginals = [source_marginal(adj, groups, u, already=k) for k in range(6)]
            for a, b in zip(marginals, marginals[1:]):
                self.assertGreaterEqual(a + 1e-15, b)

    def test_isolated_source_first_marginal(self):
        adj = [set(), {0}, {0}]
        groups = [0, 1, 1]
        self.assertAlmostEqual(source_marginal(adj, groups, 0), 1.0 / 3)
        self.assertAlmostEqual(source_marginal(adj, groups, 0, already=1), 0.0)

    def test_saturated_source_zero_marginal(self):
        # u đã nối tới mọi nút đối diện: f = 1, không còn lợi ích.
        adj = [{1, 2}, {0}, {0}]
        groups = [0, 1, 1]
        self.assertAlmostEqual(node_escape(adj, groups, 0), 1.0)
        self.assertAlmostEqual(source_marginal(adj, groups, 0), 0.0)
        self.assertNotIn((0, 1), candidate_edges(adj, groups))

    def test_target_identity_irrelevant(self):
        # Cùng nguồn, đích đối diện khác nhau -> cùng mục tiêu (tính tách được).
        adj, groups = make_sbm(6, 0.5, 0.0, 11)
        values = {
            escape_probability(apply_insertions(adj, [(0, v)]), groups)
            for v in range(6, 12)
        }
        self.assertEqual(len(values), 1)


class TestGreedyOptimality(unittest.TestCase):
    def test_directed_greedy_equals_brute_force(self):
        for seed in range(30):
            adj, groups = make_sbm(4, 0.5, 0.1, seed)
            for budget in (1, 2, 3):
                greedy = greedy_escape(adj, groups, budget)
                brute = brute_force_escape(adj, groups, budget)
                self.assertAlmostEqual(
                    greedy.objective, brute.objective, places=12,
                    msg=f"seed={seed} budget={budget}",
                )

    def test_directed_greedy_equals_brute_no_cross_edges(self):
        for seed in range(15):
            adj, groups = make_sbm(4, 0.6, 0.0, 100 + seed)
            greedy = greedy_escape(adj, groups, 4)
            brute = brute_force_escape(adj, groups, 4)
            self.assertAlmostEqual(greedy.objective, brute.objective, places=12)

    def test_budget_zero_and_monotone(self):
        adj, groups = make_sbm(10, 0.3, 0.02, 5)
        values = [greedy_escape(adj, groups, b).objective for b in (0, 1, 5, 20, 50)]
        self.assertAlmostEqual(values[0], escape_probability(adj, groups))
        for a, b in zip(values, values[1:]):
            self.assertLessEqual(a, b + 1e-15)

    def test_budget_beyond_candidates_stops(self):
        adj = [{1}, {0}]
        groups = [0, 1]
        result = greedy_escape(adj, groups, 10)
        self.assertEqual(result.edges, ())  # đã nối chéo cả hai chiều
        adj = [set(), set()]
        result = greedy_escape(adj, groups, 10)
        self.assertEqual(len(result.edges), 2)
        self.assertAlmostEqual(result.objective, 1.0)

    def test_group_swap_symmetry(self):
        adj, groups = make_sbm(5, 0.5, 0.1, 7)
        swapped = [1 - g for g in groups]
        self.assertAlmostEqual(
            greedy_escape(adj, groups, 3).objective,
            greedy_escape(adj, swapped, 3).objective,
            places=12,
        )

    def test_undirected_counterexample_greedy_suboptimal(self):
        # Ghép cặp hai đầu mút phá tính tách được: greedy thua oracle.
        adj = [set(x) for x in
               [[2, 3, 4, 7], [2, 7], [0, 1, 3], [0, 2, 6],
                [0, 5, 7], [4, 6, 7], [3, 5, 7], [0, 1, 4, 5, 6]]]
        groups = [0, 0, 0, 0, 1, 1, 1, 1]
        greedy = greedy_escape(adj, groups, 3, undirected=True)
        brute = brute_force_escape(adj, groups, 3, undirected=True)
        self.assertLess(greedy.objective, brute.objective - 1e-9)
        self.assertAlmostEqual(brute.objective - greedy.objective, 0.0020833, places=6)

    def test_greedy_beats_random_and_degree_high(self):
        adj, groups = make_sbm(60, 0.08, 0.01, 7)
        greedy = greedy_escape(adj, groups, 20).objective
        random_mean = sum(
            random_insertions(adj, groups, 20, s).objective for s in range(20)
        ) / 20
        self.assertGreater(greedy, random_mean)
        self.assertGreater(greedy, degree_insertions(adj, groups, 20, "high").objective)
        # Bậc thấp là heuristic đúng hướng: gần greedy hơn hẳn bậc cao.
        self.assertGreater(
            degree_insertions(adj, groups, 20, "low").objective,
            degree_insertions(adj, groups, 20, "high").objective,
        )

    def test_degree_low_equals_greedy_without_cross_edges(self):
        # c=0 mọi nút: lợi ích biên chỉ phụ thuộc bậc -> xếp bậc thấp là tối ưu
        # ở ngân sách không vượt số nguồn (mỗi nguồn tối đa một cạnh).
        adj, groups = make_sbm(60, 0.08, 0.0, 7)
        self.assertAlmostEqual(
            degree_insertions(adj, groups, 20, "low").objective,
            greedy_escape(adj, groups, 20).objective,
            places=12,
        )

    def test_conductance_bounds(self):
        adj, groups = make_sbm(20, 0.2, 0.0, 1)
        self.assertAlmostEqual(conductance(adj, groups), 0.0)
        adj, groups = make_sbm(20, 0.0, 0.2, 1)
        self.assertAlmostEqual(conductance(adj, groups), 1.0)


class TestHittingTime(unittest.TestCase):
    def test_line_graph_exact(self):
        times = hitting_times([{1}, {2}, set()], [0, 0, 1])
        self.assertEqual(times, [2.0, 1.0, 0.0])

    def test_geometric_exact(self):
        # h0 = 1 + h1/2, h1 = 1 + h0/2 -> h0 = h1 = 2
        times = hitting_times([{1, 2}, {0, 2}, set()], [0, 0, 1])
        self.assertAlmostEqual(times[0], 2.0)
        self.assertAlmostEqual(times[1], 2.0)

    def test_dead_branch_is_infinite_and_propagates(self):
        # 0 -> {1, 3}; 1 -> đích; 3 <-> 4 vùng chết: 0 chạm đích với xác
        # suất 1/2 nên kỳ vọng inf, dù 1 hữu hạn.
        adj = [{1, 3}, {2}, set(), {4}, {3}]
        groups = [0, 0, 1, 0, 0]
        times = hitting_times(adj, groups)
        self.assertTrue(math.isinf(times[0]))
        self.assertAlmostEqual(times[1], 1.0)
        self.assertTrue(math.isinf(times[3]))
        self.assertTrue(math.isinf(times[4]))

    def test_isolated_source_infinite(self):
        times = hitting_times([set(), {0}], [0, 1])
        self.assertTrue(math.isinf(times[0]))
        self.assertEqual(times[1], 0.0)

    def test_one_step_optimal_can_be_hitting_worst(self):
        adj, groups = upstream_graph()
        escape_edges = greedy_escape(adj, groups, 1).edges
        self.assertEqual(escape_edges, ((11, 12),))  # lá bậc 1: biên lớn nhất
        # Cạnh tối ưu một bước không cứu được ai về hitting time (kể cả lá:
        # lá còn cạnh về 0 nên xác suất chạm đích chỉ 1/2).
        score = hitting_score(apply_insertions(adj, escape_edges), groups)
        self.assertEqual(score[0], 12)
        hit_edges = brute_force_hitting(adj, groups, 1)
        self.assertEqual(hit_edges, ((10, 12),))  # cầu từ hub cứu cả thượng nguồn
        hit_score = hitting_score(apply_insertions(adj, hit_edges), groups)
        self.assertEqual(hit_score[0], 0)
        self.assertTrue(math.isfinite(hit_score[1]))
        # Đổi lại cầu hub gần như vô hình với mục tiêu một bước.
        self.assertLess(
            escape_probability(apply_insertions(adj, hit_edges), groups),
            escape_probability(apply_insertions(adj, escape_edges), groups) / 5,
        )

    def test_greedy_hitting_close_to_brute(self):
        suboptimal = 0
        trials = 0
        for seed in range(20):
            adj, groups = make_sbm(4, 0.45, 0.08, 1000 + seed)
            greedy_score = hitting_score(
                apply_insertions(adj, greedy_hitting(adj, groups, 2)), groups
            )
            brute_score = hitting_score(
                apply_insertions(adj, brute_force_hitting(adj, groups, 2)), groups
            )
            trials += 1
            if greedy_score > brute_score:
                suboptimal += 1
        # Greedy hitting không có bảo đảm, nhưng thực nghiệm hiếm khi thua.
        self.assertLessEqual(suboptimal, trials // 4)


class TestPPR(unittest.TestCase):
    def test_alpha_one_zero_mass(self):
        adj, groups = make_sbm(5, 0.6, 0.05, 3)
        self.assertEqual(ppr_escape_mass(adj, groups, alpha=1.0), 0.0)

    def test_mass_increases_as_alpha_shrinks(self):
        adj, groups = make_sbm(8, 0.3, 0.03, 3)
        masses = [ppr_escape_mass(adj, groups, alpha=a) for a in (0.85, 0.5, 0.15, 0.05)]
        for a, b in zip(masses, masses[1:]):
            self.assertLess(a, b)
        self.assertTrue(all(0.0 <= m <= 1.0 for m in masses))

    def test_no_cross_edges_zero_mass(self):
        adj, groups = make_sbm(6, 0.5, 0.0, 9)
        self.assertAlmostEqual(ppr_escape_mass(adj, groups, alpha=0.15), 0.0, places=12)
        # Một cạnh cầu duy nhất: khối lượng dương nhưng bị restart kéo về.
        bridged = apply_insertions(adj, [(0, 6)])
        mass = ppr_escape_mass(bridged, groups, alpha=0.15)
        self.assertGreater(mass, 0.0)
        self.assertLess(mass, 0.5)

    def test_greedy_ppr_near_brute(self):
        for alpha in (0.5, 0.15):
            gaps = []
            for seed in range(12):
                adj, groups = make_sbm(4, 0.45, 0.08, 2000 + seed)
                greedy = greedy_ppr(adj, groups, 2, alpha)
                brute = brute_force_ppr(adj, groups, 2, alpha)
                gaps.append(brute.objective - greedy.objective)
            self.assertTrue(all(g >= -1e-12 for g in gaps))
            self.assertLess(max(gaps), 0.02)

    def test_invalid_alpha(self):
        adj, groups = make_sbm(3, 0.5, 0.1, 0)
        with self.assertRaises(ValueError):
            ppr_escape_mass(adj, groups, alpha=0.0)


if __name__ == "__main__":
    unittest.main()
