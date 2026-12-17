"""Test cho tsp12_kopt (mô phỏng arXiv:2612.22863)."""

import random
import unittest

from algo_playground.tsp12_kopt import (
    band_graph,
    best_improving_move,
    bipartite_imbalance_bound,
    brute_force_opt,
    candidate_count,
    cheapest_insertion,
    complete_bipartite,
    components_bound,
    cycle_graph,
    degree_bound,
    disjoint_cliques,
    double_bridge,
    escalate,
    graph_from_edges,
    greedy_edges,
    grid_graph,
    held_karp,
    hill_climb_trap,
    is_local_optimum,
    iterated_local_search,
    k_opt,
    lower_bounds,
    nearest_neighbor,
    or_opt,
    random_graph,
    random_tour,
    tour_cost,
    two_edges,
)


class TestOracle(unittest.TestCase):
    def test_held_karp_matches_brute_force(self):
        rng = random.Random(0)
        for n in (6, 8, 9):
            for p in (0.1, 0.3, 0.6):
                for _ in range(8):
                    adj = random_graph(n, p, rng)
                    cost, tour = held_karp(adj)
                    self.assertEqual(cost, brute_force_opt(adj)[0])
                    self.assertEqual(tour_cost(adj, tour), cost)
                    self.assertEqual(sorted(tour), list(range(n)))

    def test_cost_is_n_plus_two_edges(self):
        rng = random.Random(1)
        adj = random_graph(10, 0.3, rng)
        tour = random_tour(10, rng)
        self.assertEqual(tour_cost(adj, tour), 10 + two_edges(adj, tour))

    def test_planted_cycle_opt_is_n(self):
        rng = random.Random(2)
        for p in (0.0, 0.05, 0.3):
            adj = random_graph(11, p, rng, planted_cycle=True)
            self.assertEqual(held_karp(adj)[0], 11)

    def test_empty_and_complete_graph(self):
        empty = graph_from_edges(7, [])
        self.assertEqual(held_karp(empty)[0], 14)
        full = graph_from_edges(
            7, [(i, j) for i in range(7) for j in range(i + 1, 7)])
        self.assertEqual(held_karp(full)[0], 7)


class TestKOpt(unittest.TestCase):
    def test_local_optimum_certificate(self):
        rng = random.Random(3)
        for _ in range(12):
            adj = random_graph(9, 0.25, rng)
            tour = random_tour(9, rng)
            for k in (2, 3, 4):
                r = k_opt(adj, tour, k)
                self.assertEqual(r.cost, tour_cost(adj, r.tour))
                self.assertLessEqual(r.cost, tour_cost(adj, tour))
                self.assertTrue(is_local_optimum(adj, r.tour, k))
                self.assertIsNone(best_improving_move(adj, r.tour, k)[0])

    def test_first_and_best_both_local_optima(self):
        rng = random.Random(4)
        adj = random_graph(14, 0.1, rng, planted_cycle=True)
        tour = random_tour(14, rng)
        for first in (False, True):
            r = k_opt(adj, tour, 3, first_improvement=first)
            self.assertTrue(is_local_optimum(adj, r.tour, 3))

    def test_escalate_monotone_and_local_optimum(self):
        rng = random.Random(5)
        adj = random_graph(13, 0.08, rng, planted_cycle=True)
        tour = random_tour(13, rng)
        r2 = k_opt(adj, tour, 2)
        esc = escalate(adj, tour, (2, 3))
        self.assertLessEqual(esc.cost, r2.cost)
        self.assertTrue(is_local_optimum(adj, esc.tour, 3))

    def test_all_ones_graph_prunes_everything(self):
        # Cắt toàn cạnh 1 không bao giờ cải thiện: 0 evaluation.
        full = graph_from_edges(
            10, [(i, j) for i in range(10) for j in range(i + 1, 10)])
        r = k_opt(full, list(range(10)), 4)
        self.assertEqual((r.cost, r.moves, r.evaluations), (10, 0, 0))

    def test_empty_graph_no_improvement(self):
        empty = graph_from_edges(9, [])
        r = k_opt(empty, list(range(9)), 3)
        self.assertEqual((r.cost, r.moves), (18, 0))

    def test_candidate_count_formula(self):
        # sum_{i=2..k} C(n,i) (i-1)! 2^{i-1}
        self.assertEqual(candidate_count(10, 2), 90)
        self.assertEqual(candidate_count(10, 3), 90 + 960)
        self.assertEqual(candidate_count(30, 3), 33350)
        self.assertGreater(candidate_count(20, 4), 200_000)

    def test_or_opt_local_optimum_and_improves(self):
        rng = random.Random(6)
        adj = random_graph(12, 0.1, rng, planted_cycle=True)
        tour = random_tour(12, rng)
        r = or_opt(adj, tour)
        self.assertLessEqual(r.cost, tour_cost(adj, tour))
        self.assertEqual(r.cost, tour_cost(adj, r.tour))
        # Dời đoạn là nước 3-Opt: cực tiểu Or-opt vẫn có thể còn
        # nước 2-Opt, nhưng kết hợp 2-Opt + Or-opt không tệ hơn 2-Opt.
        r2 = k_opt(adj, tour, 2)
        combo = or_opt(adj, r2.tour)
        self.assertLessEqual(combo.cost, r2.cost)

    def test_double_bridge_is_permutation(self):
        rng = random.Random(7)
        tour = list(range(15))
        kicked = double_bridge(tour, rng)
        self.assertEqual(sorted(kicked), tour)

    def test_ils_never_worse_than_single_run(self):
        rng = random.Random(8)
        adj = random_graph(16, 0.06, rng, planted_cycle=True)
        tour = random_tour(16, rng)
        single = k_opt(adj, tour, 2)
        ils = iterated_local_search(adj, tour, rng, rounds=20, k=2)
        self.assertLessEqual(ils.cost, single.cost)
        self.assertTrue(is_local_optimum(adj, ils.tour, 2))

    def test_invalid_tour_rejected(self):
        adj = cycle_graph(6)
        with self.assertRaises(ValueError):
            k_opt(adj, [0, 1, 2, 3, 4, 4], 2)


class TestStructured(unittest.TestCase):
    def test_bipartite_imbalance_exact(self):
        # K_{5,15}: t* = |15-5| = 10, OPT = 30.
        adj = complete_bipartite(5, 15)
        self.assertEqual(bipartite_imbalance_bound(adj), 10)
        rng = random.Random(9)
        r = k_opt(adj, random_tour(20, rng), 2)
        self.assertEqual(r.cost, 30)

    def test_disjoint_cliques_components_exact(self):
        adj = disjoint_cliques([7, 7, 6])
        self.assertEqual(components_bound(adj), 3)
        rng = random.Random(10)
        r = k_opt(adj, random_tour(20, rng), 2)
        self.assertEqual(r.cost, 23)

    def test_cycle_graph_3opt_exact_2opt_can_stick(self):
        adj = cycle_graph(12)
        rng = random.Random(11)
        stuck = 0
        for _ in range(20):
            tour = random_tour(12, rng)
            self.assertEqual(k_opt(adj, tour, 3).cost, 12)
            if k_opt(adj, tour, 2).cost > 12:
                stuck += 1
        self.assertGreater(stuck, 0)

    def test_band_and_grid_have_hamiltonian_cycle(self):
        self.assertEqual(held_karp(band_graph(12, 2))[0], 12)
        self.assertEqual(held_karp(grid_graph(3, 4))[0], 12)

    def test_degree_bound_path_graph(self):
        # Đường thẳng 0-1-...-7: hai đầu bậc 1, t* >= 1; thật ra
        # tour phải quay về bằng cạnh 2 duy nhất: OPT = 9.
        adj = graph_from_edges(8, [(i, i + 1) for i in range(7)])
        self.assertEqual(degree_bound(adj), 1)
        self.assertEqual(held_karp(adj)[0], 9)

    def test_lower_bounds_never_exceed_opt(self):
        rng = random.Random(12)
        for p in (0.05, 0.15, 0.3, 0.5):
            for _ in range(15):
                adj = random_graph(11, p, rng)
                opt = held_karp(adj)[0]
                for name, bound in lower_bounds(adj).items():
                    if bound is not None:
                        self.assertLessEqual(11 + bound, opt, name)

    def test_bipartite_bound_none_when_odd_cycle(self):
        adj = graph_from_edges(5, [(0, 1), (1, 2), (2, 0), (2, 3), (3, 4)])
        self.assertIsNone(bipartite_imbalance_bound(adj))


class TestConstruction(unittest.TestCase):
    def test_construction_heuristics_produce_tours(self):
        rng = random.Random(13)
        adj = random_graph(14, 0.15, rng)
        for tour in (nearest_neighbor(adj, 0, rng),
                     cheapest_insertion(adj, rng),
                     greedy_edges(adj, rng)):
            self.assertEqual(sorted(tour), list(range(14)))

    def test_greedy_edges_exact_on_disjoint_cliques(self):
        rng = random.Random(14)
        adj = disjoint_cliques([6, 6])
        self.assertEqual(tour_cost(adj, greedy_edges(adj, rng)), 14)

    def test_nearest_neighbor_dead_end(self):
        # NN đi theo cạnh 1 vào ngõ cụt: chu trình trồng nhưng lựa
        # chọn tham lam có thể ép nhiều cạnh 2 hơn OPT = n.
        rng = random.Random(15)
        adj = random_graph(14, 0.05, rng, planted_cycle=True)
        costs = [tour_cost(adj, nearest_neighbor(adj, 0, rng))
                 for _ in range(30)]
        self.assertGreater(max(costs), 14)


class TestTrap(unittest.TestCase):
    def test_hill_climb_trap_is_certified_local_optimum(self):
        rng = random.Random(16)
        adj, start, result = hill_climb_trap(10, 2, rng, iterations=200)
        # OPT = n do chu trình trồng; kết quả là cực tiểu cục bộ thật.
        self.assertEqual(held_karp(adj)[0], 10)
        self.assertTrue(is_local_optimum(adj, result.tour, 2))
        self.assertEqual(result.cost, tour_cost(adj, result.tour))
        self.assertGreaterEqual(result.cost, 10)

    def test_determinism(self):
        adj1, _, r1 = hill_climb_trap(10, 2, random.Random(17),
                                      iterations=100)
        adj2, _, r2 = hill_climb_trap(10, 2, random.Random(17),
                                      iterations=100)
        self.assertEqual(adj1, adj2)
        self.assertEqual(r1.cost, r2.cost)


if __name__ == "__main__":
    unittest.main()
