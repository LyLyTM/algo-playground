"""Test DFVS rào giai thừa (mô phỏng arXiv:2612.23251)."""

import math
import random
import unittest

from algo_playground.dfvs import (
    bidir_grid,
    brute_force_dfvs,
    bst_dfvs,
    core_vertices,
    cycle_packing_lb,
    disjoint_cycles,
    dp_dfvs,
    eades_dfvs,
    exact_min_dfvs,
    exponent_new,
    exponent_old,
    find_cycle_dfs,
    greedy_dfvs,
    hill_climb_greedy_trap,
    is_dfvs,
    log_star,
    planted_hubs,
    random_digraph,
    shortest_cycle,
    topo_order,
    tournament,
)


class TestBasics(unittest.TestCase):
    def test_dag_core_empty(self):
        arcs = [(0, 1), (1, 2), (0, 2)]
        self.assertEqual(core_vertices(3, arcs), set())
        self.assertEqual(topo_order(3, arcs), [0, 1, 2])
        self.assertIsNone(shortest_cycle(3, arcs))
        self.assertIsNone(find_cycle_dfs(3, arcs))

    def test_self_loop_forced(self):
        arcs = [(0, 0), (0, 1), (1, 2)]
        self.assertEqual(shortest_cycle(3, arcs), [0])
        k, s = brute_force_dfvs(3, arcs)
        self.assertEqual((k, s), (1, {0}))

    def test_two_cycle_girth(self):
        arcs = [(0, 1), (1, 0), (1, 2), (2, 0)]
        self.assertEqual(len(shortest_cycle(3, arcs)), 2)

    def test_peeling_removes_chains_into_cycle(self):
        # chuỗi dài đổ vào một vòng: lõi chỉ còn vòng
        arcs = [(i, i + 1) for i in range(10)] + [(10, 11), (11, 12), (12, 10)]
        self.assertEqual(core_vertices(13, arcs), {10, 11, 12})

    def test_is_dfvs(self):
        arcs = [(0, 1), (1, 0)]
        self.assertFalse(is_dfvs(2, arcs, set()))
        self.assertTrue(is_dfvs(2, arcs, {0}))


class TestOraclesAgree(unittest.TestCase):
    def test_random_small_all_methods(self):
        rng = random.Random(11)
        for n, p in ((10, 0.2), (12, 0.3), (13, 0.15), (11, 0.45)):
            for _ in range(6):
                nn, arcs = random_digraph(n, p, rng)
                k_brute, s_brute = brute_force_dfvs(nn, arcs)
                k_dp, s_dp = dp_dfvs(nn, arcs)
                k_bst, s_bst, _ = exact_min_dfvs(nn, arcs)
                self.assertEqual(k_brute, k_dp)
                self.assertEqual(k_brute, k_bst)
                for s in (s_brute, s_dp, s_bst):
                    self.assertTrue(is_dfvs(nn, arcs, s))
                    self.assertEqual(len(s), k_brute)
                self.assertLessEqual(cycle_packing_lb(nn, arcs), k_brute)
                self.assertGreaterEqual(len(greedy_dfvs(nn, arcs)), k_brute)
                eades, _ = eades_dfvs(nn, arcs)
                self.assertTrue(is_dfvs(nn, arcs, eades))
                self.assertGreaterEqual(len(eades), k_brute)

    def test_bst_decision_boundary(self):
        rng = random.Random(5)
        nn, arcs = random_digraph(14, 0.25, rng)
        k, _ = brute_force_dfvs(nn, arcs)
        for mode in ("short", "dfs"):
            self.assertIsNone(bst_dfvs(nn, arcs, k - 1, mode=mode)[0])
            sol, _ = bst_dfvs(nn, arcs, k, mode=mode)
            self.assertIsNotNone(sol)
            self.assertTrue(is_dfvs(nn, arcs, sol))

    def test_node_cap(self):
        n, arcs = disjoint_cycles(6, 6)
        sol, nodes = bst_dfvs(n, arcs, 5, node_cap=100)
        self.assertIsNone(sol)
        self.assertEqual(nodes, 101)


class TestClosedFormFamilies(unittest.TestCase):
    def test_disjoint_cycles_node_formula(self):
        for length, count in ((3, 5), (4, 4), (5, 4), (6, 5)):
            n, arcs = disjoint_cycles(length, count)
            k, _ = brute_force_dfvs(n, arcs)
            self.assertEqual(k, count)
            # ngân sách thiếu một: cây đầy đủ hệ số nhánh = length
            _, nodes = bst_dfvs(n, arcs, count - 1)
            self.assertEqual(nodes, (length ** count - 1) // (length - 1))
            # ngân sách đủ: đi thẳng nhánh đầu tiên
            sol, nodes_ok = bst_dfvs(n, arcs, count)
            self.assertEqual(nodes_ok, count + 1)
            self.assertTrue(is_dfvs(n, arcs, sol))

    def test_disjoint_cycles_lb_and_components_collapse(self):
        n, arcs = disjoint_cycles(6, 6)
        self.assertEqual(cycle_packing_lb(n, arcs), 6)
        _, nodes_lb = bst_dfvs(n, arcs, 5, use_lb=True)
        self.assertEqual(nodes_lb, 1)  # cận dưới giết ngay ở gốc
        _, nodes_comp = bst_dfvs(n, arcs, 5, use_components=True)
        self.assertLess(nodes_comp, 50)  # so 9.331 không tách

    def test_bidir_grid_vertex_cover(self):
        for rows, cols, k_expected in ((3, 3, 4), (3, 4, 6), (4, 4, 8), (4, 5, 10)):
            n, arcs = bidir_grid(rows, cols)
            k, s, _ = exact_min_dfvs(n, arcs)
            self.assertEqual(k, k_expected)
            self.assertTrue(is_dfvs(n, arcs, s))
            # girth 2, không tỉa được: nút thiếu-ngân-sách đúng 2^k - 1
            _, nodes = bst_dfvs(n, arcs, k - 1)
            self.assertEqual(nodes, 2 ** k - 1)

    def test_tournament_node_formula(self):
        rng = random.Random(3)
        for n in (12, 14, 16):
            nn, arcs = tournament(n, rng)
            k, s = dp_dfvs(nn, arcs)
            self.assertTrue(is_dfvs(nn, arcs, s))
            self.assertEqual(len(shortest_cycle(nn, arcs)), 3)
            _, nodes = bst_dfvs(nn, arcs, k - 1)
            self.assertEqual(nodes, (3 ** k - 1) // 2)

    def test_planted_hubs_opt_is_k(self):
        rng = random.Random(7)
        for k in (3, 4, 5):
            n, arcs = planted_hubs(30, k, 0.1, rng)
            k_opt, s, _ = exact_min_dfvs(n, arcs)
            self.assertEqual(k_opt, k)
            self.assertTrue(is_dfvs(n, arcs, s))
            _, nodes = bst_dfvs(n, arcs, k - 1)
            self.assertEqual(nodes, 2 ** k - 1)  # 2-cycle hub-DAG khắp nơi
            self.assertEqual(len(greedy_dfvs(n, arcs)), k)

    def test_planted_core_peeling_useless(self):
        rng = random.Random(7)
        n, arcs = planted_hubs(30, 5, 0.1, rng)
        # lõi gần như toàn bộ đồ thị dù k chỉ 5: kernel bóc nguồn/giếng vô ích
        self.assertGreaterEqual(len(core_vertices(n, arcs)), n - 2)


class TestBranchingChoice(unittest.TestCase):
    def test_short_cycle_beats_dfs_cycle(self):
        rng = random.Random(7)
        ratios = []
        for n, p in ((16, 0.25), (18, 0.2), (20, 0.2)):
            for _ in range(4):
                nn, arcs = random_digraph(n, p, rng)
                k, _ = brute_force_dfvs(nn, arcs)
                _, nodes_dfs = bst_dfvs(nn, arcs, k - 1, mode="dfs")
                _, nodes_short = bst_dfvs(nn, arcs, k - 1, mode="short")
                # girth 2-3 ở mật độ này: trần cây đầy đủ hệ số nhánh 3
                self.assertLessEqual(nodes_short, (3 ** k - 1) // 2)
                ratios.append(nodes_dfs / max(1, nodes_short))
        self.assertGreater(max(ratios), 5)

    def test_lb_prunes_random(self):
        rng = random.Random(7)
        total_plain = total_lb = 0
        for _ in range(8):
            nn, arcs = random_digraph(18, 0.2, rng)
            k, _ = brute_force_dfvs(nn, arcs)
            total_plain += bst_dfvs(nn, arcs, k - 1)[1]
            total_lb += bst_dfvs(nn, arcs, k - 1, use_lb=True)[1]
        self.assertLess(total_lb, total_plain)


class TestHeuristics(unittest.TestCase):
    def test_greedy_trap_hill_climb(self):
        ratio, k, g, arcs = hill_climb_greedy_trap()
        self.assertGreaterEqual(ratio, 2.0)
        self.assertEqual(len(greedy_dfvs(12, arcs)), g)
        self.assertEqual(brute_force_dfvs(12, arcs)[0], k)

    def test_greedy_optimal_on_disjoint_and_grid(self):
        n, arcs = disjoint_cycles(5, 4)
        self.assertEqual(len(greedy_dfvs(n, arcs)), 4)
        n, arcs = bidir_grid(4, 4)
        self.assertGreaterEqual(len(greedy_dfvs(n, arcs)), 8)

    def test_eades_backward_cover_valid(self):
        rng = random.Random(9)
        nn, arcs = tournament(14, rng)
        removed, backward = eades_dfvs(nn, arcs)
        self.assertTrue(is_dfvs(nn, arcs, removed))
        self.assertLessEqual(len(removed), backward)


class TestExponents(unittest.TestCase):
    def test_log_star_values(self):
        self.assertEqual([log_star(k) for k in (1, 2, 4, 5, 16, 17, 65536)],
                         [0, 1, 2, 3, 3, 4, 4])

    def test_exponent_old_matches_factorial(self):
        for k in (5, 10, 20):
            self.assertAlmostEqual(
                exponent_old(k),
                math.log2(4 ** k * math.factorial(k)), places=9)

    def test_exponent_crossover(self):
        # hằng số ẩn = 1: số mũ cũ nhỏ hơn ở k=5, lớn hơn từ k=10
        self.assertLess(exponent_old(5), exponent_new(5))
        self.assertGreater(exponent_old(10), exponent_new(10))
        self.assertGreater(exponent_old(100) / exponent_new(100), 1.4)


if __name__ == "__main__":
    unittest.main()
