"""Test d-clique unit disk (mô phỏng arXiv:2612.23285)."""

import math
import random
import unittest

from algo_playground.d_clique import (
    adjacency_from_edges,
    adjacency_from_points,
    all_pairs_dist,
    ball,
    best_ball,
    brute_force_max_d_clique,
    ceil_ball_prune,
    coloring_upper_bound,
    exact_max_d_clique,
    expand_greedy,
    greedy_from_each,
    hill_climb_ratio,
    is_d_clique,
    planted_d_clique,
    points_clusters,
    points_grid,
    points_line,
    points_ring,
    points_uniform,
    power_adjacency,
    projective_plane_graph,
    two_ball,
    two_cluster_bridge,
)


def dist_of(points):
    return all_pairs_dist(adjacency_from_points(points))


class TestOracle(unittest.TestCase):
    def test_exact_matches_brute_force(self):
        rng = random.Random(11)
        for _ in range(10):
            pts = points_uniform(rng, 13, 3.0)
            dist = dist_of(pts)
            for d in (2, 3, 4):
                opt, _ = exact_max_d_clique(dist, d)
                self.assertEqual(len(opt), len(brute_force_max_d_clique(dist, d)))
                self.assertTrue(is_d_clique(dist, opt, d))

    def test_exact_on_general_graph(self):
        # Đường thẳng 8 đỉnh: d-clique lớn nhất là cửa sổ d+1 đỉnh.
        adj = adjacency_from_edges(8, [(i, i + 1) for i in range(7)])
        dist = all_pairs_dist(adj)
        for d in (2, 3, 5):
            opt, _ = exact_max_d_clique(dist, d)
            self.assertEqual(len(opt), d + 1)

    def test_power_adjacency_symmetric(self):
        dist = dist_of(points_uniform(random.Random(3), 20, 3.0))
        masks = power_adjacency(dist, 3)
        for i in range(20):
            self.assertFalse((masks[i] >> i) & 1)
            for j in range(20):
                self.assertEqual(bool((masks[i] >> j) & 1),
                                 bool((masks[j] >> i) & 1))

    def test_opt_monotone_in_d(self):
        dist = dist_of(points_uniform(random.Random(4), 30, 3.5))
        sizes = [len(exact_max_d_clique(dist, d)[0]) for d in range(1, 7)]
        self.assertEqual(sizes, sorted(sizes))

    def test_disconnected_components(self):
        pts = [(0.0, 0.0), (0.5, 0.0), (10.0, 10.0), (10.5, 10.0),
               (10.25, 10.4)]
        dist = dist_of(pts)
        opt, _ = exact_max_d_clique(dist, 2)
        self.assertEqual(len(opt), 3)
        self.assertFalse(is_d_clique(dist, {0, 2}, 99))


class TestBall(unittest.TestCase):
    def test_ball_is_d_clique(self):
        rng = random.Random(5)
        for _ in range(8):
            dist = dist_of(points_uniform(rng, 30, 3.0))
            for d in (2, 3, 4, 5):
                got, _ = best_ball(dist, d)
                self.assertTrue(is_d_clique(dist, got, d))

    def test_ceil_ball_need_not_be_d_clique(self):
        # d=3: hai cụm cách nhau 3 bước, ball bán kính 2 quanh điểm
        # chuỗi giữa chứa cả hai cụm nhưng cặp A-B cách đúng 3... dùng
        # chuỗi dài 4: ball ceil quanh tâm chứa hai đầu cách nhau 4 > 3.
        dist = dist_of(points_line(5))
        got = ball(dist, 2, 2)
        self.assertEqual(len(got), 5)
        self.assertFalse(is_d_clique(dist, got, 3))

    def test_two_ball_is_d_clique_and_dominates_ball(self):
        rng = random.Random(6)
        for _ in range(8):
            dist = dist_of(points_uniform(rng, 32, 3.0))
            for d in (2, 3, 4, 5):
                tb, _ = two_ball(dist, d)
                b, _ = best_ball(dist, d)
                self.assertTrue(is_d_clique(dist, tb, d))
                self.assertGreaterEqual(len(tb), len(b))

    def test_two_ball_equals_ball_when_d_even(self):
        dist = dist_of(points_uniform(random.Random(7), 32, 3.0))
        for d in (2, 4, 6):
            tb, pairs = two_ball(dist, d)
            b, _ = best_ball(dist, d)
            self.assertEqual(len(tb), len(b))
            self.assertEqual(pairs, 0)


class TestParityBridge(unittest.TestCase):
    def test_even_d_ball_optimal(self):
        for d in (2, 4, 6):
            pts = two_cluster_bridge(random.Random(1), 25, d)
            dist = dist_of(pts)
            opt, _ = exact_max_d_clique(dist, d)
            b, _ = best_ball(dist, d)
            self.assertEqual(len(opt), len(pts))
            self.assertEqual(len(b), len(pts))

    def test_odd_d_ball_ratio_tends_to_two(self):
        ratios = []
        for k in (5, 20, 60):
            pts = two_cluster_bridge(random.Random(k), k, 3)
            dist = dist_of(pts)
            opt, _ = exact_max_d_clique(dist, 3)
            b, _ = best_ball(dist, 3)
            self.assertEqual(len(opt), 2 * k + 2)
            self.assertEqual(len(b), k + 2)
            ratios.append(len(opt) / len(b))
        self.assertEqual(ratios, sorted(ratios))
        self.assertGreater(ratios[-1], 1.96)

    def test_odd_d_fixes_recover_optimum(self):
        for d in (3, 5, 7):
            pts = two_cluster_bridge(random.Random(2), 30, d)
            dist = dist_of(pts)
            opt, _ = exact_max_d_clique(dist, d)
            tb, _ = two_ball(dist, d)
            self.assertEqual(len(tb), len(opt))
            self.assertEqual(len(greedy_from_each(dist, d)), len(opt))
            self.assertEqual(len(ceil_ball_prune(dist, d)), len(opt))


class TestRing(unittest.TestCase):
    def test_ring_diameter_equals_d_ball_misses(self):
        # Vòng r=1, n=60: đường kính đồ thị = 3 nên OPT d=3 là cả vòng,
        # ball bán kính 1 chỉ phủ một cung.
        dist = dist_of(points_ring(random.Random(1), 60, 1.0))
        opt, _ = exact_max_d_clique(dist, 3)
        b, _ = best_ball(dist, 3)
        self.assertEqual(len(opt), 60)
        self.assertLess(len(b), 30)
        self.assertGreater(len(opt) / len(b), 2.5)

    def test_ring_d2_ratio(self):
        dist = dist_of(points_ring(random.Random(1), 60, 0.65))
        opt, _ = exact_max_d_clique(dist, 2)
        b, _ = best_ball(dist, 2)
        self.assertEqual(len(opt), 60)
        self.assertGreater(len(opt) / len(b), 1.8)


class TestHeuristics(unittest.TestCase):
    def test_greedy_optimal_on_random_instances(self):
        rng = random.Random(21)
        for _ in range(40):
            side = rng.choice([2.0, 2.5, 3.0, 4.0])
            d = rng.choice([2, 3, 4, 5])
            dist = dist_of(points_uniform(rng, 36, side))
            opt, _ = exact_max_d_clique(dist, d)
            self.assertEqual(len(greedy_from_each(dist, d)), len(opt))

    def test_expand_from_ball_seed_maximal(self):
        dist = dist_of(points_uniform(random.Random(8), 30, 3.0))
        b, _ = best_ball(dist, 3)
        got = expand_greedy(dist, 3, seed=tuple(sorted(b)))
        self.assertTrue(is_d_clique(dist, got, 3))
        self.assertGreaterEqual(len(got), len(b))
        # Tối đa (maximal): không đỉnh ngoài nào thêm được.
        for v in range(30):
            if v not in got:
                self.assertFalse(is_d_clique(dist, got | {v}, 3))

    def test_ceil_prune_feasible_and_dominates_nothing(self):
        rng = random.Random(9)
        for _ in range(10):
            dist = dist_of(points_uniform(rng, 30, 3.0))
            for d in (2, 3, 4):
                got = ceil_ball_prune(dist, d)
                self.assertTrue(is_d_clique(dist, got, d))
                opt, _ = exact_max_d_clique(dist, d)
                self.assertLessEqual(len(got), len(opt))

    def test_planted_clique_recovered(self):
        pts = planted_d_clique(random.Random(5), 18, 25, 5.0)
        dist = dist_of(pts)
        opt, _ = exact_max_d_clique(dist, 2)
        self.assertGreaterEqual(len(opt), 18)
        self.assertEqual(len(greedy_from_each(dist, 2)), len(opt))


class TestProjectivePlane(unittest.TestCase):
    def test_counts_and_ratio_growth(self):
        ratios = []
        for q in (2, 3, 5, 7):
            adj, m = projective_plane_graph(q)
            self.assertEqual(m, q * q + q + 1)
            dist = all_pairs_dist(adj)
            opt, _ = exact_max_d_clique(dist, 2)
            b, _ = best_ball(dist, 2)
            self.assertEqual(len(opt), m)
            self.assertEqual(len(b), q + 2)
            ratios.append(len(opt) / len(b))
        self.assertEqual(ratios, sorted(ratios))
        self.assertGreater(ratios[-1], 6.0)

    def test_points_form_2_clique_lines_too(self):
        adj, m = projective_plane_graph(3)
        dist = all_pairs_dist(adj)
        self.assertTrue(is_d_clique(dist, set(range(m)), 2))
        self.assertTrue(is_d_clique(dist, set(range(m, 2 * m)), 2))
        # Điểm + đường không liên thuộc: khoảng cách 3.
        far = [j for j in range(m, 2 * m) if dist[0][j] == 3]
        self.assertTrue(far)

    def test_ceil_prune_stuck_at_ball_greedy_not(self):
        adj, m = projective_plane_graph(5)
        dist = all_pairs_dist(adj)
        self.assertEqual(len(ceil_ball_prune(dist, 2)), 7)
        self.assertEqual(len(greedy_from_each(dist, 2)), m)


class TestCertificate(unittest.TestCase):
    def test_coloring_bound_valid(self):
        rng = random.Random(31)
        for _ in range(10):
            dist = dist_of(points_uniform(rng, 30, 3.0))
            for d in (2, 3, 4):
                opt, _ = exact_max_d_clique(dist, d)
                self.assertGreaterEqual(coloring_upper_bound(dist, d),
                                        len(opt))

    def test_coloring_bound_loose_on_ring(self):
        dist = dist_of(points_ring(random.Random(1), 36, 0.8))
        opt, _ = exact_max_d_clique(dist, 2)
        self.assertGreater(coloring_upper_bound(dist, 2), len(opt))


class TestStructured(unittest.TestCase):
    def test_grid_odd_even(self):
        dist = dist_of(points_grid(random.Random(1), 7, 0.6))
        opt3, _ = exact_max_d_clique(dist, 3)
        b3, _ = best_ball(dist, 3)
        self.assertGreater(len(opt3) / len(b3), 1.7)
        opt4, _ = exact_max_d_clique(dist, 4)
        b4, _ = best_ball(dist, 4)
        self.assertEqual(len(opt4), len(b4))

    def test_line_closed_form(self):
        dist = dist_of(points_line(40))
        for d in (2, 3, 4, 5):
            opt, _ = exact_max_d_clique(dist, d)
            b, _ = best_ball(dist, d)
            self.assertEqual(len(opt), d + 1)
            self.assertEqual(len(b), 2 * (d // 2) + 1)

    def test_clusters_ball_optimal(self):
        pts = points_clusters(random.Random(3), 48,
                              [(0, 0), (3, 0), (0, 3), (3, 3)], 0.35)
        dist = dist_of(pts)
        for d in (2, 3, 4):
            opt, _ = exact_max_d_clique(dist, d)
            b, _ = best_ball(dist, d)
            self.assertEqual(len(opt), len(b))

    def test_hill_climb_improves_ratio(self):
        ratio_found, _, evals = hill_climb_ratio(
            random.Random(50), 24, 3, 2.5, 150)
        self.assertGreater(ratio_found, 1.5)
        self.assertEqual(evals, 151)

    def test_unit_disk_adjacency_threshold(self):
        pts = [(0.0, 0.0), (1.0, 0.0), (2.01, 0.0)]
        adj = adjacency_from_points(pts)
        self.assertIn(1, adj[0])
        self.assertNotIn(2, adj[1])
        dist = all_pairs_dist(adj)
        self.assertEqual(dist[0][1], 1)
        self.assertTrue(math.isinf(dist[0][2]))


if __name__ == "__main__":
    unittest.main()
