import math
import random
import unittest

from algo_playground import (
    NegativeCycleError,
    a_star,
    bellman_ford,
    bidirectional_dijkstra,
    dijkstra,
    reconstruct_path,
    zero_one_bfs,
)


def random_graph(rng, n, p, wmax=20, wmin=0):
    graph = {i: [] for i in range(n)}
    for u in range(n):
        for v in range(n):
            if u != v and rng.random() < p:
                graph[u].append((v, rng.randint(wmin, wmax)))
    return graph


def path_cost(graph, path):
    weights = {(u, v): w for u, es in graph.items() for v, w in es}
    return sum(weights[(a, b)] for a, b in zip(path, path[1:]))


def grid_graph(rows, cols, walls=()):
    walls = set(walls)
    graph = {}
    for r in range(rows):
        for c in range(cols):
            if (r, c) in walls:
                continue
            edges = []
            for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                nb = (r + dr, c + dc)
                if 0 <= nb[0] < rows and 0 <= nb[1] < cols and nb not in walls:
                    edges.append((nb, 1))
            graph[(r, c)] = edges
    return graph


class DijkstraTest(unittest.TestCase):
    def test_matches_bellman_ford_oracle_on_random_graphs(self):
        rng = random.Random(20261217)
        for trial in range(200):
            n = rng.randint(2, 40)
            graph = random_graph(rng, n, p=rng.choice([0.05, 0.15, 0.4]))
            source = rng.randrange(n)
            expected = bellman_ford(graph, source).distances
            got = dijkstra(graph, source)
            self.assertEqual(got.distances, expected, f"trial {trial}")
            # Đường dựng lại phải thật sự có chi phí bằng khoảng cách.
            for node, d in got.distances.items():
                path = reconstruct_path(got.previous, node)
                if d == math.inf:
                    self.assertIsNone(path)
                else:
                    self.assertEqual(path[0], source)
                    self.assertEqual(path[-1], node)
                    self.assertEqual(path_cost(graph, path), d)

    def test_early_stop_at_target(self):
        graph = grid_graph(30, 30)
        full = dijkstra(graph, (0, 0))
        early = dijkstra(graph, (0, 0), target=(2, 2))
        self.assertEqual(early.distances[(2, 2)], 4)
        self.assertLess(early.expanded, full.expanded)

    def test_negative_weight_rejected(self):
        with self.assertRaises(ValueError):
            dijkstra({0: [(1, -1)]}, 0)

    def test_unreachable_and_neighbor_only_node(self):
        result = dijkstra({0: [(1, 3)], 2: []}, 0)
        self.assertEqual(result.distances[1], 3)
        self.assertEqual(result.distances[2], math.inf)
        self.assertIsNone(reconstruct_path(result.previous, 2))


class AStarTest(unittest.TestCase):
    def test_grid_manhattan_optimal_and_expands_less(self):
        walls = {(r, 15) for r in range(29)}  # tường có khe ở hàng cuối
        graph = grid_graph(30, 30, walls)
        source, target = (0, 0), (0, 29)
        dij = dijkstra(graph, source, target=target)
        ast = a_star(
            graph, source, target,
            lambda n: abs(n[0] - target[0]) + abs(n[1] - target[1]),
        )
        self.assertEqual(ast.cost, dij.distances[target])
        self.assertEqual(path_cost(graph, ast.path), ast.cost)
        self.assertLess(ast.expanded, dij.expanded)

    def test_zero_heuristic_equals_dijkstra(self):
        rng = random.Random(7)
        for _ in range(50):
            graph = random_graph(rng, 25, 0.2)
            expected = dijkstra(graph, 0, target=24).distances[24]
            got = a_star(graph, 0, 24, lambda n: 0)
            self.assertEqual(got.cost, expected)
            if expected != math.inf:
                self.assertEqual(path_cost(graph, got.path), expected)
            else:
                self.assertIsNone(got.path)

    def test_source_equals_target(self):
        self.assertEqual(a_star({}, 5, 5, lambda n: 0).path, [5])


class BidirectionalTest(unittest.TestCase):
    def test_matches_dijkstra_on_random_graphs(self):
        rng = random.Random(99)
        for trial in range(300):
            n = rng.randint(2, 35)
            graph = random_graph(rng, n, p=rng.choice([0.05, 0.2, 0.5]))
            source, target = rng.randrange(n), rng.randrange(n)
            expected = dijkstra(graph, source, target=target).distances[target]
            got = bidirectional_dijkstra(graph, source, target)
            self.assertEqual(got.cost, expected, f"trial {trial}")
            if expected == math.inf:
                self.assertIsNone(got.path)
            else:
                self.assertEqual(got.path[0], source)
                self.assertEqual(got.path[-1], target)
                self.assertEqual(path_cost(graph, got.path), expected)

    def test_first_touch_is_not_optimal_counterexample(self):
        # Hai frontier chạm nhau lần đầu ở đỉnh 1 (chi phí 101) nhưng đường
        # tối ưu đi qua 2 (chi phí 4). Dừng ở lần chạm đầu là sai kinh điển.
        graph = {
            0: [(1, 1), (2, 2)],
            1: [(3, 100)],
            2: [(3, 2)],
            3: [],
        }
        got = bidirectional_dijkstra(graph, 0, 3)
        self.assertEqual(got.cost, 4)
        self.assertEqual(got.path, [0, 2, 3])


class ZeroOneBfsTest(unittest.TestCase):
    def test_matches_dijkstra_on_random_01_graphs(self):
        rng = random.Random(1234)
        for trial in range(200):
            n = rng.randint(2, 40)
            graph = {i: [] for i in range(n)}
            for u in range(n):
                for v in range(n):
                    if u != v and rng.random() < 0.15:
                        graph[u].append((v, rng.randint(0, 1)))
            source = rng.randrange(n)
            self.assertEqual(
                zero_one_bfs(graph, source).distances,
                dijkstra(graph, source).distances,
                f"trial {trial}",
            )

    def test_rejects_other_weights(self):
        with self.assertRaises(ValueError):
            zero_one_bfs({0: [(1, 2)]}, 0)


class BellmanFordTest(unittest.TestCase):
    def test_negative_edges_without_cycle(self):
        graph = {0: [(1, 4), (2, 5)], 1: [(2, -3)], 2: [(3, 2)], 3: []}
        result = bellman_ford(graph, 0)
        self.assertEqual(result.distances, {0: 0.0, 1: 4, 2: 1, 3: 3})
        self.assertEqual(reconstruct_path(result.previous, 3), [0, 1, 2, 3])

    def test_reachable_negative_cycle_raises(self):
        graph = {0: [(1, 1)], 1: [(2, -2)], 2: [(1, 1)]}
        with self.assertRaises(NegativeCycleError):
            bellman_ford(graph, 0)

    def test_unreachable_negative_cycle_ignored(self):
        graph = {0: [(1, 1)], 1: [], 2: [(3, -2)], 3: [(2, 1)]}
        result = bellman_ford(graph, 0)
        self.assertEqual(result.distances[1], 1)
        self.assertEqual(result.distances[2], math.inf)


if __name__ == "__main__":
    unittest.main()
