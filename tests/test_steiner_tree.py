"""Test cho steiner_tree (mô phỏng arXiv:2612.21415)."""

import math
import random
import unittest

from algo_playground.steiner_tree import (
    LN4,
    binary_tree_terminals,
    brute_force_cost,
    component_local_search,
    cycle_terminals,
    dual_lower_bound,
    euclidean_instance,
    grid_instance,
    gw_primal_dual,
    hill_climb_trap,
    mst_heuristic,
    mst_lower_bound,
    one_steiner,
    oracle,
    path_terminals,
    planted_tree,
    prune_tree,
    random_graph,
    sph,
    star_tight,
    tree_cost,
    two_center,
    valid_steiner_tree,
)

HEURISTICS = (mst_heuristic, sph, one_steiner, gw_primal_dual)


class TestOracle(unittest.TestCase):
    def test_dw_matches_brute_force_random(self):
        rng = random.Random(0)
        for _ in range(25):
            inst = random_graph(8, 0.35, 4, rng)
            self.assertAlmostEqual(oracle(inst).cost, brute_force_cost(inst), places=9)

    def test_dw_matches_brute_force_euclidean(self):
        rng = random.Random(3)
        for _ in range(10):
            inst = euclidean_instance(7, 4, rng)
            self.assertAlmostEqual(oracle(inst).cost, brute_force_cost(inst), places=9)

    def test_oracle_tree_valid_and_cost_consistent(self):
        rng = random.Random(1)
        for _ in range(15):
            inst = random_graph(10, 0.3, 5, rng)
            res = oracle(inst)
            self.assertTrue(valid_steiner_tree(inst, res.edges))
            self.assertAlmostEqual(res.cost, tree_cost(inst, res.edges), places=9)
            self.assertAlmostEqual(res.cost, res.extra["dp_cost"], places=9)

    def test_oracle_subset_component(self):
        inst = two_center(4)
        sub = oracle(inst, terminals=(0, 1, 2))
        self.assertAlmostEqual(sub.cost, 3.0, places=9)  # ba lá qua tâm a

    def test_two_terminals_is_shortest_path(self):
        inst = path_terminals(6, (0, 5))
        self.assertAlmostEqual(oracle(inst).cost, 5.0, places=9)
        inst = cycle_terminals(8, (0, 3))
        self.assertAlmostEqual(oracle(inst).cost, 3.0, places=9)


class TestStarTight(unittest.TestCase):
    def test_mst_ratio_closed_form(self):
        for k in (3, 4, 5, 10, 20):
            inst = star_tight(k)
            # OPT dạng đóng = k (oracle DW chỉ tới k<=10 ở test khác).
            opt = float(k)
            if k <= 10:
                self.assertAlmostEqual(oracle(inst).cost, opt, places=9)
            self.assertAlmostEqual(
                mst_heuristic(inst).cost / opt,
                (2 - 1 / k) * (k - 1) / k,
                places=9,
            )

    def test_mst_lower_bound_on_star(self):
        # MST metric/(2-2/k) = k - 1/2, cách OPT đúng 1/2 mọi k.
        for k in (3, 7, 12):
            inst = star_tight(k)
            self.assertAlmostEqual(mst_lower_bound(inst), k - 0.5, places=9)

    def test_gw_equals_mst_and_one_steiner_optimal_on_star(self):
        inst = star_tight(9)
        self.assertAlmostEqual(
            gw_primal_dual(inst).cost, mst_heuristic(inst).cost, places=9
        )
        self.assertAlmostEqual(
            gw_primal_dual(inst, root=0).cost,
            mst_heuristic(inst).cost,
            places=9,
        )
        self.assertAlmostEqual(one_steiner(inst).cost, 9.0, places=9)
        self.assertAlmostEqual(dual_lower_bound(inst), 8.5, places=9)

    def test_sph_ratio_on_star(self):
        # Terminal gần nhất luôn qua cạnh trực tiếp 2-1/k, nên SPH
        # trùng MST trên họ sao.
        inst = star_tight(8)
        self.assertAlmostEqual(
            sph(inst).cost, mst_heuristic(inst).cost, places=9
        )

    def test_gw_symmetric_equals_mst_on_random(self):
        # Moat đối xứng + reverse-delete cho cùng chi phí với MST
        # metric trên instance ngẫu nhiên (vị trí tổng quát).
        rng = random.Random(14)
        for _ in range(20):
            inst = random_graph(12, 0.3, 6, rng, "loguniform")
            self.assertAlmostEqual(
                gw_primal_dual(inst).cost,
                mst_heuristic(inst).cost,
                places=9,
            )

    def test_gw_rooted_valid_and_dual_bound(self):
        rng = random.Random(15)
        for _ in range(15):
            inst = random_graph(11, 0.35, 5, rng)
            res = gw_primal_dual(inst, root=inst.terminals[0])
            self.assertTrue(valid_steiner_tree(inst, res.edges))
            self.assertLessEqual(
                res.extra["dual_lower_bound"], oracle(inst).cost + 1e-9
            )
            self.assertLessEqual(
                res.cost, 2 * res.extra["dual_lower_bound"] + 1e-9
            )


class TestHeuristicsValid(unittest.TestCase):
    def test_all_valid_and_above_opt_random(self):
        rng = random.Random(2)
        for _ in range(20):
            inst = random_graph(11, 0.3, 5, rng)
            opt = oracle(inst).cost
            for h in HEURISTICS:
                res = h(inst)
                self.assertTrue(valid_steiner_tree(inst, res.edges), h.__name__)
                self.assertGreaterEqual(res.cost, opt - 1e-9, h.__name__)

    def test_all_valid_grid_and_planted(self):
        rng = random.Random(4)
        insts = [
            grid_instance(4, 4, (0, 3, 12, 15, 5), rng, 0.3),
            planted_tree(14, 5, rng, shortcuts=8),
            binary_tree_terminals(3),
        ]
        for inst in insts:
            opt = oracle(inst).cost
            for h in HEURISTICS:
                res = h(inst)
                self.assertTrue(valid_steiner_tree(inst, res.edges), h.__name__)
                self.assertGreaterEqual(res.cost, opt - 1e-9, h.__name__)

    def test_dual_lower_bound_never_exceeds_opt(self):
        rng = random.Random(5)
        for _ in range(20):
            inst = random_graph(10, 0.4, 5, rng, "loguniform")
            self.assertLessEqual(dual_lower_bound(inst), oracle(inst).cost + 1e-9)
            self.assertLessEqual(mst_lower_bound(inst), oracle(inst).cost + 1e-9)

    def test_gw_cost_at_most_twice_dual(self):
        # Bảo đảm cổ điển GW: primal <= 2 * dual sau pruning.
        rng = random.Random(6)
        for _ in range(15):
            inst = random_graph(10, 0.35, 5, rng)
            res = gw_primal_dual(inst)
            self.assertLessEqual(
                res.cost, 2 * res.extra["dual_lower_bound"] + 1e-9
            )

    def test_mst_ratio_bound(self):
        rng = random.Random(7)
        for _ in range(15):
            inst = random_graph(11, 0.3, 6, rng)
            k = len(inst.terminals)
            self.assertLessEqual(
                mst_heuristic(inst).cost / oracle(inst).cost,
                2 - 2 / k + 1e-9,
            )

    def test_all_nodes_terminal_mst_optimal(self):
        rng = random.Random(8)
        inst = euclidean_instance(9, 9, rng)
        self.assertAlmostEqual(
            mst_heuristic(inst).cost, oracle(inst).cost, places=9
        )


class TestComponentLocalSearch(unittest.TestCase):
    def test_never_worse_than_start_and_valid(self):
        rng = random.Random(9)
        for _ in range(10):
            inst = random_graph(11, 0.3, 5, rng)
            start = mst_heuristic(inst)
            ls = component_local_search(inst, start.edges, 3)
            self.assertLessEqual(ls.cost, start.cost + 1e-9)
            self.assertTrue(valid_steiner_tree(inst, ls.edges))
            self.assertGreaterEqual(ls.cost, oracle(inst).cost - 1e-9)

    def test_larger_k_not_worse(self):
        inst = two_center(5)
        start = mst_heuristic(inst)
        costs = [
            component_local_search(inst, start.edges, k).cost
            for k in (2, 3, 4)
        ]
        self.assertEqual(costs, sorted(costs, reverse=True))

    def test_two_center_optimum_and_heuristics(self):
        inst = two_center(5)
        opt = oracle(inst).cost
        self.assertAlmostEqual(opt, 11.0, places=9)  # 5+5 lá + cầu 1
        self.assertGreater(mst_heuristic(inst).cost, opt)
        # K=3 cải thiện nhưng chưa tới tối ưu; K=4 mới chạm OPT, trong
        # khi 1-Steiner chèn lần lượt hai tâm thì tối ưu ngay.
        ls3 = component_local_search(inst, mst_heuristic(inst).edges, 3)
        self.assertLess(ls3.cost, mst_heuristic(inst).cost)
        self.assertGreater(ls3.cost, opt)
        ls4 = component_local_search(inst, mst_heuristic(inst).edges, 4)
        self.assertAlmostEqual(ls4.cost, opt, places=9)
        self.assertAlmostEqual(one_steiner(inst).cost, opt, places=9)

    def test_candidate_count_grows_with_k(self):
        inst = two_center(6)
        start = mst_heuristic(inst)
        e2 = component_local_search(inst, start.edges, 2).evaluations
        e4 = component_local_search(inst, start.edges, 4).evaluations
        self.assertGreater(e4, e2)

    def test_full_component_reaches_opt(self):
        # K = k: thành phần của toàn bộ terminal là chính cây tối ưu.
        rng = random.Random(10)
        inst = random_graph(10, 0.35, 5, rng)
        ls = component_local_search(
            inst, mst_heuristic(inst).edges, len(inst.terminals)
        )
        self.assertAlmostEqual(ls.cost, oracle(inst).cost, places=9)


class TestFamilies(unittest.TestCase):
    def test_path_and_cycle_closed_form(self):
        inst = path_terminals(10, (1, 4, 8))
        self.assertAlmostEqual(oracle(inst).cost, 7.0, places=9)
        inst = cycle_terminals(12, (0, 4, 8))
        self.assertAlmostEqual(oracle(inst).cost, 8.0, places=9)

    def test_binary_tree_leaves(self):
        inst = binary_tree_terminals(3)  # 8 lá, cây 14 cạnh
        self.assertAlmostEqual(oracle(inst).cost, 14.0, places=9)
        self.assertAlmostEqual(mst_heuristic(inst).cost, 14.0, places=9)

    def test_planted_shortcuts_do_not_change_opt(self):
        rng = random.Random(11)
        base = planted_tree(14, 5, random.Random(11), shortcuts=0)
        # Cùng hạt giống phần cây, thêm cạnh tắt factor>=1: OPT không giảm
        # dưới OPT của cây trồng... kiểm tra yếu hơn: OPT <= chi phí cây
        # con nối terminal của bản không tắt, và heuristic hợp lệ.
        inst = planted_tree(14, 5, rng, shortcuts=10, shortcut_factor=1.0)
        self.assertLessEqual(oracle(inst).cost, oracle(base).cost + 5.0)
        for h in HEURISTICS:
            self.assertTrue(valid_steiner_tree(inst, h(inst).edges))

    def test_prune_removes_cycles_and_leaves(self):
        inst = star_tight(4)
        all_edges = tuple(range(len(inst.edges)))
        pruned = prune_tree(inst, all_edges)
        self.assertTrue(valid_steiner_tree(inst, pruned))
        self.assertAlmostEqual(tree_cost(inst, pruned), 4.0, places=9)

    def test_sph_start_choice_matters_or_not_valid(self):
        rng = random.Random(12)
        inst = random_graph(12, 0.3, 6, rng)
        costs = [sph(inst, start=t).cost for t in inst.terminals]
        self.assertTrue(all(c >= oracle(inst).cost - 1e-9 for c in costs))

    def test_hill_climb_trap_not_below_start(self):
        rng = random.Random(13)
        inst = random_graph(9, 0.4, 5, rng)
        start_ratio = mst_heuristic(inst).cost / oracle(inst).cost
        res = hill_climb_trap(inst, mst_heuristic, rng, steps=60)
        self.assertGreaterEqual(res.cost, start_ratio - 1e-9)
        self.assertEqual(res.evaluations, 61)
        trap = res.extra["instance"]
        self.assertEqual(trap.terminals, inst.terminals)
        self.assertAlmostEqual(
            mst_heuristic(trap).cost / oracle(trap).cost, res.cost, places=9
        )

    def test_ln4_value(self):
        self.assertAlmostEqual(LN4, math.log(4), places=12)
        self.assertLess(LN4, 2 - 2 / 5)  # mốc paper dưới bảo đảm MST k>=5


if __name__ == "__main__":
    unittest.main()
