"""Test cho graphic_tsp (mô phỏng arXiv:2612.25813)."""

import itertools
import random
import unittest

from algo_playground.graphic_tsp import (
    RATIO_GAP,
    RATIO_PAPER,
    binary_tree,
    bridges,
    christofides_metric,
    cube,
    cubic_cactus,
    cubic_with_bridge,
    cycle_graph,
    dfs_tree_walk,
    distances,
    edges_of,
    generalized_petersen,
    hill_climb_worst,
    is_connected,
    ladder,
    lower_bound_bridges,
    max_degree,
    min_matching,
    mobius_ladder,
    nn_2opt,
    oracle_dp,
    oracle_metric,
    petersen,
    random_cubic,
    random_subcubic,
    random_tree_tjoin,
    spanning_tree,
    subdivided,
    tree_tjoin,
    utility_k33,
    valid_closed_walk,
    wilson_tree,
)


class TestOracle(unittest.TestCase):
    def test_petersen_opt_11(self):
        opt, walk = oracle_dp(petersen())
        self.assertEqual(opt, 11)
        self.assertTrue(valid_closed_walk(petersen(), walk))

    def test_hamiltonian_families_opt_equals_n(self):
        for g in (cube(), utility_k33(), ladder(7), mobius_ladder(10),
                  generalized_petersen(7, 2), generalized_petersen(9, 2),
                  cycle_graph(12)):
            opt, walk = oracle_dp(g)
            self.assertEqual(opt, len(g))
            self.assertTrue(valid_closed_walk(g, walk))

    def test_dp_matches_metric_held_karp(self):
        rng = random.Random(3)
        for _ in range(25):
            g = random_cubic(12, rng)
            self.assertEqual(oracle_dp(g)[0], oracle_metric(g))
        for _ in range(25):
            g = random_subcubic(12, rng, extra_prob=0.4)
            self.assertEqual(oracle_dp(g)[0], oracle_metric(g))

    def test_ratio_constants(self):
        self.assertAlmostEqual(RATIO_PAPER, 17 / 13)
        self.assertLess(RATIO_PAPER, RATIO_GAP)


class TestBridgesAndLowerBound(unittest.TestCase):
    def test_bridgeless_families(self):
        self.assertEqual(bridges(petersen()), [])
        self.assertEqual(bridges(cube()), [])
        self.assertEqual(lower_bound_bridges(petersen()), 10)

    def test_tree_lower_bound_tight(self):
        g = binary_tree(3)
        self.assertEqual(len(bridges(g)), len(g) - 1)
        self.assertEqual(lower_bound_bridges(g), 2 * len(g) - 2)
        self.assertEqual(oracle_dp(g)[0], 2 * len(g) - 2)

    def test_cactus_formula_and_gap(self):
        for t in range(1, 6):
            g = cubic_cactus(t)
            self.assertEqual(oracle_dp(g)[0], 5 * t - 2)
            self.assertEqual(len(bridges(g)), t - 1)
            self.assertEqual(lower_bound_bridges(g), max(3, 4 * t - 2))

    def test_cubic_with_single_bridge(self):
        g = cubic_with_bridge(edges_of(petersen()), 10)
        self.assertEqual(len(g), 22)
        self.assertLessEqual(max_degree(g), 3)
        self.assertEqual(len(bridges(g)), 1)
        # hai khối Petersen không Hamiltonian: OPT vượt cận cầu rõ rệt
        self.assertEqual(oracle_dp(g)[0], 26)
        self.assertEqual(lower_bound_bridges(g), 22)

    def test_lower_bound_never_exceeds_opt(self):
        rng = random.Random(5)
        for _ in range(40):
            g = random_subcubic(13, rng, extra_prob=rng.random())
            self.assertLessEqual(lower_bound_bridges(g), oracle_dp(g)[0])


class TestHeuristics(unittest.TestCase):
    def test_dfs_walk_length(self):
        rng = random.Random(1)
        for g in (petersen(), random_cubic(14, rng), cubic_cactus(4)):
            walk = dfs_tree_walk(g)
            self.assertEqual(len(walk) - 1, 2 * (len(g) - 1))
            self.assertTrue(valid_closed_walk(g, walk))

    def test_tree_tjoin_walk_valid(self):
        rng = random.Random(2)
        for _ in range(15):
            g = random_cubic(14, rng)
            dist = distances(g)
            for kind in ("dfs", "bfs", "prim_random"):
                length, walk = tree_tjoin(
                    g, spanning_tree(g, kind, rng=rng), dist)
                self.assertTrue(valid_closed_walk(g, walk))
                self.assertEqual(len(walk) - 1, length)
                self.assertGreaterEqual(length, oracle_dp(g)[0])

    def test_christofides_within_1p5(self):
        rng = random.Random(4)
        for _ in range(30):
            g = random_cubic(14, rng)
            opt = oracle_dp(g)[0]
            length, tour = christofides_metric(g)
            self.assertEqual(sorted(tour), list(range(len(g))))
            self.assertLessEqual(length, 1.5 * opt)

    def test_nn_2opt_petersen_optimal_but_trapped_on_gp83(self):
        self.assertEqual(nn_2opt(petersen())[0], 11)
        g = generalized_petersen(8, 3)
        self.assertEqual(oracle_dp(g)[0], 16)
        self.assertEqual(nn_2opt(g)[0], 18)  # 2-opt kẹt cục bộ

    def test_heuristics_never_beat_oracle(self):
        rng = random.Random(6)
        for _ in range(20):
            g = random_subcubic(13, rng, extra_prob=0.5)
            opt = oracle_dp(g)[0]
            dist = distances(g)
            self.assertGreaterEqual(christofides_metric(g, dist)[0], opt)
            self.assertGreaterEqual(nn_2opt(g, dist)[0], opt)
            best, mean, _ = random_tree_tjoin(g, 30, rng, dist)
            self.assertGreaterEqual(best, opt)
            self.assertLessEqual(best, mean)

    def test_min_matching_exact_vs_brute_force(self):
        rng = random.Random(8)
        g = random_cubic(14, rng)
        dist = distances(g)
        verts = list(range(0, 14, 2))  # 7 đỉnh -> thêm 1 cho chẵn
        verts = list(range(8))
        cost, pairs = min_matching(dist, verts)
        brute = min(
            sum(dist[a][b] for a, b in zip(perm[::2], perm[1::2]))
            for perm in itertools.permutations(verts)
        )
        self.assertEqual(cost, brute)
        self.assertEqual(sorted(v for p in pairs for v in p), verts)

    def test_min_matching_greedy_large_valid(self):
        rng = random.Random(9)
        g = random_cubic(60, rng)
        dist = distances(g)
        verts = list(range(0, 60, 2))
        cost, pairs = min_matching(dist, verts)
        self.assertEqual(sorted(v for p in pairs for v in p), verts)
        self.assertEqual(cost, sum(dist[a][b] for a, b in pairs))


class TestFamiliesAndSearch(unittest.TestCase):
    def test_random_cubic_properties(self):
        rng = random.Random(10)
        for _ in range(20):
            g = random_cubic(16, rng, bridgeless=True)
            self.assertTrue(is_connected(g))
            self.assertTrue(all(len(g[v]) == 3 for v in g))
            self.assertEqual(bridges(g), [])

    def test_wilson_tree_is_spanning_tree(self):
        rng = random.Random(11)
        g = random_cubic(20, rng)
        tree = wilson_tree(g, rng)
        self.assertEqual(len(tree), 19)
        parent = list(range(20))

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        for u, v in tree:
            self.assertIn(v, g[u])
            self.assertNotEqual(find(u), find(v))
            parent[find(u)] = find(v)

    def test_subdivided_petersen(self):
        g = subdivided(petersen(), 1)
        self.assertEqual(len(g), 25)
        self.assertLessEqual(max_degree(g), 3)
        self.assertEqual(bridges(g), [])
        self.assertEqual(oracle_dp(g)[0], 32)  # OPT/n = 1,28

    def test_hill_climb_opt_monotone(self):
        g, opt, history = hill_climb_worst(
            12, random.Random(100), iters=120)
        self.assertEqual(history, sorted(history))
        self.assertEqual(opt, oracle_dp(g)[0])
        self.assertEqual(bridges(g), [])
        self.assertTrue(all(len(g[v]) == 3 for v in g))

    def test_hill_climb_christofides_trap(self):
        g, length, _ = hill_climb_worst(
            14, random.Random(50), iters=150, objective="christofides")
        opt = oracle_dp(g)[0]
        self.assertEqual(length, christofides_metric(g)[0])
        self.assertGreater(length / opt, RATIO_PAPER)


if __name__ == "__main__":
    unittest.main()
