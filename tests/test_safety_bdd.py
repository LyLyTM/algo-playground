import random
import unittest

from algo_playground.safety_bdd import (
    ACTIONS,
    BDD,
    GridWorld,
    checkerboard_cells,
    counterexample_path,
    equality_bdd,
    explicit_reachable,
    frontier_constrained_stats,
    parity_bdd,
    random_ensemble,
    region_bdds,
    stripes_cells,
    symbolic_reachable,
    transition_relation_bdds,
)


class TestBDDCore(unittest.TestCase):
    def test_canonical_ids(self):
        bdd = BDD(3)
        f = bdd.apply("and", bdd.var_node(0), bdd.var_node(1))
        g = bdd.apply("and", bdd.var_node(1), bdd.var_node(0))
        self.assertEqual(f, g)

    def test_reduction_rule(self):
        bdd = BDD(2)
        self.assertEqual(bdd.mk(0, 1, 1), 1)
        self.assertEqual(bdd.mk(0, 0, 0), 0)

    def test_apply_truth_tables(self):
        rng = random.Random(0)
        for _ in range(30):
            n = 5
            bdd = BDD(n)
            rows_f = {tuple(rng.random() < 0.5 for _ in range(n)) for _ in range(12)}
            rows_g = {tuple(rng.random() < 0.5 for _ in range(n)) for _ in range(12)}
            f, g = bdd.from_assignments(rows_f), bdd.from_assignments(rows_g)
            for op, expect in [
                ("and", rows_f & rows_g),
                ("or", rows_f | rows_g),
                ("xor", rows_f ^ rows_g),
            ]:
                h = bdd.apply(op, f, g)
                self.assertEqual(set(bdd.assignments(h)), expect)
                self.assertEqual(bdd.sat_count(h), len(expect))

    def test_negate_and_restrict(self):
        bdd, f = parity_bdd(4)
        self.assertEqual(bdd.sat_count(bdd.negate(f)), 8)
        # restrict bỏ biến khỏi hàm nên sat_count đếm cả hai giá trị của x0: 4 gán của 3 biến còn lại nhân 2.
        self.assertEqual(bdd.sat_count(bdd.restrict(f, 0, True)), 8)
        self.assertEqual(
            bdd.apply("and", f, bdd.negate(f)), 0
        )

    def test_exists_quantification(self):
        bdd = BDD(3)
        f = bdd.from_assignments([(True, True, False), (False, True, True)])
        g = bdd.exists(f, [0])
        self.assertEqual(bdd.sat_count(g), 4)  # x1=1, x0/x2 tự do trừ... kiểm tra trực tiếp
        self.assertTrue(bdd.evaluate(g, (False, True, False)))
        self.assertFalse(bdd.evaluate(g, (True, False, True)))

    def test_rename(self):
        bdd = BDD(4)
        f = bdd.apply("and", bdd.var_node(1), bdd.negate(bdd.var_node(3)))
        g = bdd.rename(f, {1: 0, 3: 2})
        self.assertTrue(bdd.evaluate(g, (True, False, False, True)))
        self.assertFalse(bdd.evaluate(g, (False, True, False, False)))
        self.assertEqual(bdd.sat_count(f), bdd.sat_count(g))

    def test_parity_linear_nodes(self):
        for n in (4, 8, 16, 32):
            bdd, f = parity_bdd(n)
            self.assertEqual(bdd.node_count(f), 2 * n - 1)
            self.assertEqual(bdd.sat_count(f), 1 << (n - 1))

    def test_equality_order_blowup(self):
        for n in (4, 6, 8):
            bi, fi = equality_bdd(n, interleaved=True)
            bb, fb = equality_bdd(n, interleaved=False)
            self.assertEqual(bi.node_count(fi), 3 * n)
            self.assertGreater(bb.node_count(fb), 3 * bi.node_count(fi))
            self.assertEqual(bi.sat_count(fi), 1 << n)
            self.assertEqual(bb.sat_count(fb), 1 << n)

    def test_shannon_vs_cube_or_same_function(self):
        rng = random.Random(1)
        rows = {tuple(rng.random() < 0.5 for _ in range(8)) for _ in range(60)}
        b1, b2 = BDD(8), BDD(8)
        f1 = b1.from_assignments(rows)
        f2 = b2.from_assignments_cube_or(rows)
        self.assertEqual(b1.node_count(f1), b2.node_count(f2))
        self.assertEqual(set(b1.assignments(f1)), rows)
        # OR từng cube tạo node trung gian rác trong manager.
        self.assertGreater(len(b2._var), len(b1._var))


class TestGridSets(unittest.TestCase):
    def test_checkerboard_three_nodes(self):
        for size in (8, 16, 32):
            for interleaved in (False, True):
                w = GridWorld(size, size, interleaved=interleaved)
                bdd = BDD(w.n_vars)
                f = bdd.from_assignments([w.encode(c) for c in checkerboard_cells(w)])
                self.assertEqual(bdd.node_count(f), 3)
                self.assertEqual(bdd.sat_count(f), size * size // 2)

    def test_stripes_one_node(self):
        w = GridWorld(32, 32)
        bdd = BDD(w.n_vars)
        f = bdd.from_assignments([w.encode(c) for c in stripes_cells(w)])
        self.assertEqual(bdd.node_count(f), 1)

    def test_diagonal_order_sensitivity(self):
        counts = {}
        for interleaved in (False, True):
            w = GridWorld(64, 64, interleaved=interleaved)
            bdd = BDD(w.n_vars)
            f = bdd.from_assignments([w.encode((i, i)) for i in range(64)])
            counts[interleaved] = bdd.node_count(f)
            self.assertEqual(bdd.sat_count(f), 64)
        self.assertEqual(counts[True], 18)
        self.assertGreater(counts[False], 10 * counts[True])

    def test_disk_order_reverses(self):
        counts = {}
        for interleaved in (False, True):
            w = GridWorld(64, 64, interleaved=interleaved)
            cells = [
                c for c in w.cells()
                if (c[0] - 32) ** 2 + (c[1] - 32) ** 2 < (64 / 3) ** 2
            ]
            bdd = BDD(w.n_vars)
            f = bdd.from_assignments([w.encode(c) for c in cells])
            counts[interleaved] = bdd.node_count(f)
        self.assertLess(counts[False], counts[True])

    def test_encode_decode_roundtrip(self):
        for interleaved in (False, True):
            w = GridWorld(16, 8, interleaved=interleaved)
            for cell in w.cells():
                self.assertEqual(w.decode(w.encode(cell)), cell)


class TestPolicyRegions(unittest.TestCase):
    def setUp(self):
        self.world = GridWorld(16, 16)
        self.policy = random_ensemble(random.Random(2), self.world, 8, 3)

    def test_regions_partition_grid(self):
        bdd, regions, evaluations = region_bdds(self.world, self.policy)
        self.assertEqual(evaluations, 256)
        self.assertEqual(sum(bdd.sat_count(r) for r in regions), 256)
        for i in range(len(ACTIONS)):
            for j in range(i + 1, len(ACTIONS)):
                self.assertEqual(bdd.apply("and", regions[i], regions[j]), 0)

    def test_region_matches_policy_action(self):
        bdd, regions, _ = region_bdds(self.world, self.policy)
        for cell in self.world.cells():
            bits = self.world.encode(cell)
            chosen = [a for a in range(len(ACTIONS)) if bdd.evaluate(regions[a], bits)]
            self.assertEqual(chosen, [self.policy.action(cell)])

    def test_leaf_combinations_explode(self):
        w = GridWorld(16, 16)
        pol = random_ensemble(random.Random(3), w, 10, 4)
        self.assertGreater(pol.leaf_combinations(), 10**9)
        bdd, regions, _ = region_bdds(w, pol)
        self.assertLess(sum(bdd.node_count(r) for r in regions), 256)

    def test_goal_weight_kills_west_south(self):
        w = GridWorld(16, 16, goal=(15, 15))
        pol = random_ensemble(
            random.Random(5), w, 10, 4, goal=(15, 15), goal_weight=2.0
        )
        bdd, regions, _ = region_bdds(w, pol)
        self.assertEqual(bdd.sat_count(regions[1]), 0)
        self.assertEqual(bdd.sat_count(regions[3]), 0)


class TestReachable(unittest.TestCase):
    def test_symbolic_matches_explicit_random(self):
        for seed in range(25):
            size = 12
            w = GridWorld(size, size, goal=(size - 1, size - 1))
            pol = random_ensemble(
                random.Random(100 + seed), w, 8, 3,
                goal=(size - 1, size - 1), goal_weight=1.5,
            )
            rng = random.Random(seed)
            unsafe = {
                (rng.randrange(size), rng.randrange(size)) for _ in range(6)
            } - {(0, 0)}
            layers, _ = explicit_reachable(w, pol, (0, 0))
            reached = set().union(*layers)
            first = next((i for i, l in enumerate(layers) if l & unsafe), None)
            sym = symbolic_reachable(w, pol, (0, 0), unsafe)
            self.assertEqual(sym["reached_count"], len(reached))
            self.assertEqual(sym["layer_sizes"], [len(l) for l in layers])
            self.assertEqual(sym["first_unsafe_layer"], first)
            self.assertEqual(sym["unsafe"], bool(reached & unsafe))

    def test_symbolic_no_slip_matches(self):
        w = GridWorld(16, 16, goal=(15, 15))
        pol = random_ensemble(random.Random(4), w, 6, 3, goal=(15, 15), goal_weight=2.0)
        layers, _ = explicit_reachable(w, pol, (0, 0), slip=False)
        sym = symbolic_reachable(w, pol, (0, 0), {(8, 8)}, slip=False)
        self.assertEqual(sym["layer_sizes"], [len(l) for l in layers])
        self.assertLess(sym["reached_count"], 64)

    def test_slip_only_unsafe_exists(self):
        found = 0
        for seed in range(60):
            size = 12
            w = GridWorld(size, size, goal=(size - 1, size - 1))
            pol = random_ensemble(
                random.Random(100 + seed), w, 8, 3,
                goal=(size - 1, size - 1), goal_weight=1.5,
            )
            rng = random.Random(seed)
            unsafe = {
                (rng.randrange(size), rng.randrange(size)) for _ in range(6)
            } - {(0, 0)}
            reached_slip = set().union(*explicit_reachable(w, pol, (0, 0), slip=True)[0])
            reached_det = set().union(*explicit_reachable(w, pol, (0, 0), slip=False)[0])
            if not (reached_det & unsafe) and (reached_slip & unsafe):
                found += 1
        self.assertGreaterEqual(found, 10)

    def test_counterexample_path_valid(self):
        w = GridWorld(12, 12, goal=(11, 11))
        pol = random_ensemble(random.Random(101), w, 8, 3, goal=(11, 11), goal_weight=1.5)
        rng = random.Random(1)
        unsafe = {(rng.randrange(12), rng.randrange(12)) for _ in range(6)} - {(0, 0)}
        layers, parent = explicit_reachable(w, pol, (0, 0))
        reached = set().union(*layers)
        hits = reached & unsafe
        self.assertTrue(hits)
        target = min(hits, key=lambda c: next(i for i, l in enumerate(layers) if c in l))
        path = counterexample_path(parent, target)
        self.assertEqual(path[0], (0, 0))
        self.assertEqual(path[-1], target)
        for a, b in zip(path, path[1:]):
            self.assertIn(b, w.outcomes(a, pol.action(a)))

    def test_obstacles_block_and_goal_absorbing(self):
        w = GridWorld(8, 8, obstacles={(1, 0)}, goal=(7, 7))
        self.assertEqual(w.step((0, 0), 0), (0, 0))
        self.assertEqual(w.outcomes((7, 7), 0), {(7, 7)})

    def test_relation_order_blowup(self):
        w = GridWorld(16, 16)
        b_i, rel_i, _, _ = transition_relation_bdds(w, interleaved_pair=True)
        b_b, rel_b, _, _ = transition_relation_bdds(w, interleaved_pair=False)
        self.assertLess(max(b_i.node_count(r) for r in rel_i), 100)
        self.assertGreater(
            min(b_b.node_count(r) for r in rel_b),
            10 * max(b_i.node_count(r) for r in rel_i),
        )


class TestFrontierConstrained(unittest.TestCase):
    def test_deterministic_saves_evaluations(self):
        w = GridWorld(32, 32, goal=(31, 31))
        pol = random_ensemble(random.Random(5), w, 10, 4, goal=(31, 31), goal_weight=2.0)
        stats = frontier_constrained_stats(w, pol, (0, 0), slip=False)
        self.assertEqual(stats["evaluations_full"], 1024)
        self.assertLess(stats["evaluations_frontier"], 1024 // 8)
        self.assertLess(stats["region_nodes_frontier"], stats["region_nodes_full"])

    def test_slip_erases_saving(self):
        w = GridWorld(32, 32, goal=(31, 31))
        pol = random_ensemble(random.Random(5), w, 10, 4, goal=(31, 31), goal_weight=2.0)
        stats = frontier_constrained_stats(w, pol, (0, 0), slip=True)
        self.assertEqual(stats["evaluations_frontier"], stats["evaluations_full"])
        self.assertEqual(stats["region_nodes_frontier"], stats["region_nodes_full"])

    def test_walls_restore_part_of_saving(self):
        obstacles = {(16, y) for y in range(28)}
        w = GridWorld(32, 32, obstacles=obstacles, goal=(31, 31))
        pol = random_ensemble(random.Random(5), w, 10, 4, goal=(31, 31), goal_weight=2.0)
        stats = frontier_constrained_stats(w, pol, (0, 0), slip=True)
        self.assertLess(stats["evaluations_frontier"], stats["evaluations_full"])
        self.assertGreater(stats["evaluations_frontier"], stats["cells"] // 2)


if __name__ == "__main__":
    unittest.main()
