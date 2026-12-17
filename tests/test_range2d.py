import random
import unittest

from algo_playground.range2d import (
    BruteForce2D, CompressedBIT2D, Fenwick2D, PrefixSum2D, QuadTree2D,
    SqrtDecomp2D, cdq_rectangle_queries, make_clustered_points,
    make_random_ops, make_uniform_points, online_rectangle_queries,
)


def run_ops(struct, ops, brute):
    """Chạy ops lên struct, đối chiếu từng query với brute."""
    answers = []
    for op in ops:
        if op[0] == "add":
            struct.add(op[1], op[2], op[3])
            brute.add(op[1], op[2], op[3])
        else:
            got = struct.rect_sum(*op[1:])
            want = brute.rect_sum(*op[1:])
            answers.append((got, want))
    return answers


class TestOracleRandom(unittest.TestCase):
    def test_all_structures_match_brute_random_ops(self):
        for seed in range(8):
            ops = make_random_ops(seed, 250, 30, 24)
            pts = [(op[1], op[2]) for op in ops if op[0] == "add"]
            structs = [PrefixSum2D(30, 24), Fenwick2D(30, 24),
                       SqrtDecomp2D(30, 24, block=4),
                       QuadTree2D(0, 0, 29, 23), CompressedBIT2D(pts)]
            for st in structs:
                for got, want in run_ops(st, ops, BruteForce2D()):
                    self.assertEqual(got, want, type(st).__name__)

    def test_cdq_and_online_match_brute(self):
        for seed in range(8):
            ops = make_random_ops(seed + 100, 300, 40, 40)
            brute = BruteForce2D()
            want = []
            for op in ops:
                if op[0] == "add":
                    brute.add(op[1], op[2], op[3])
                else:
                    want.append(brute.rect_sum(*op[1:]))
            self.assertEqual(cdq_rectangle_queries(ops), want)
            self.assertEqual(online_rectangle_queries(ops), want)

    def test_negative_coordinates_quadtree_compressed_cdq(self):
        rng = random.Random(7)
        ops = []
        for _ in range(200):
            if rng.random() < 0.5:
                x1, y1 = rng.randint(-50, 0), rng.randint(-50, 0)
                ops.append(("query", x1, y1, x1 + rng.randint(0, 60),
                            y1 + rng.randint(0, 60)))
            else:
                ops.append(("add", rng.randint(-50, 50),
                            rng.randint(-50, 50), rng.randint(-3, 9)))
        brute = BruteForce2D()
        qt = QuadTree2D(-100, -100, 100, 100)
        comp = CompressedBIT2D([(op[1], op[2]) for op in ops
                                 if op[0] == "add"])
        for st in (qt, comp):
            for got, want in run_ops(st, ops, BruteForce2D()):
                self.assertEqual(got, want, type(st).__name__)
        want = []
        for op in ops:
            if op[0] == "add":
                brute.add(op[1], op[2], op[3])
            else:
                want.append(brute.rect_sum(*op[1:]))
        self.assertEqual(cdq_rectangle_queries(ops), want)


class TestEdges(unittest.TestCase):
    def test_empty_structures_sum_zero(self):
        for st in (PrefixSum2D(5, 5), Fenwick2D(5, 5),
                   SqrtDecomp2D(5, 5), QuadTree2D(0, 0, 4, 4),
                   CompressedBIT2D([(1, 1)])):
            self.assertEqual(st.rect_sum(0, 0, 4, 4), 0)

    def test_inclusive_borders_and_single_cell(self):
        for st in (PrefixSum2D(4, 4), Fenwick2D(4, 4),
                   SqrtDecomp2D(4, 4, block=2), QuadTree2D(0, 0, 3, 3),
                   CompressedBIT2D([(0, 0), (3, 3), (1, 2)])):
            st.add(0, 0, 1)
            st.add(3, 3, 10)
            st.add(1, 2, 100)
            self.assertEqual(st.rect_sum(0, 0, 3, 3), 111)
            self.assertEqual(st.rect_sum(1, 2, 1, 2), 100)
            self.assertEqual(st.rect_sum(0, 0, 0, 3), 1)
            self.assertEqual(st.rect_sum(2, 0, 3, 2), 0)

    def test_repeated_add_same_point_accumulates_and_cancels(self):
        fw = Fenwick2D(3, 3)
        fw.add(1, 1, 5)
        fw.add(1, 1, -5)
        self.assertEqual(fw.rect_sum(0, 0, 2, 2), 0)
        qt = QuadTree2D(0, 0, 2, 2)
        qt.add(1, 1, 7)
        qt.add(1, 1, -2)
        self.assertEqual(qt.rect_sum(1, 1, 1, 1), 5)

    def test_reversed_rectangle_rejected_everywhere(self):
        for st in (BruteForce2D(), PrefixSum2D(4, 4), Fenwick2D(4, 4),
                   SqrtDecomp2D(4, 4), QuadTree2D(0, 0, 3, 3),
                   CompressedBIT2D([(0, 0)])):
            with self.assertRaises(ValueError):
                st.rect_sum(3, 0, 1, 2)
        with self.assertRaises(ValueError):
            cdq_rectangle_queries([("query", 2, 0, 1, 1)])

    def test_out_of_bounds_add_rejected(self):
        for st in (PrefixSum2D(4, 4), Fenwick2D(4, 4),
                   SqrtDecomp2D(4, 4), QuadTree2D(0, 0, 3, 3)):
            with self.assertRaises(ValueError):
                st.add(4, 0, 1)
            with self.assertRaises(ValueError):
                st.add(0, -1, 1)

    def test_compressed_rejects_undeclared_point(self):
        comp = CompressedBIT2D([(0, 0), (5, 5)])
        comp.add(5, 5, 3)
        self.assertEqual(comp.rect_sum(0, 0, 10, 10), 3)
        with self.assertRaises(ValueError):
            comp.add(1, 1, 1)

    def test_cdq_empty_and_query_before_any_add(self):
        self.assertEqual(cdq_rectangle_queries([]), [])
        ops = [("query", 0, 0, 9, 9), ("add", 1, 1, 4),
               ("query", 0, 0, 9, 9), ("add", 1, 1, -4),
               ("query", 0, 0, 9, 9)]
        self.assertEqual(cdq_rectangle_queries(ops), [0, 4, 0])

    def test_cdq_unknown_op_rejected(self):
        with self.assertRaises(ValueError):
            cdq_rectangle_queries([("delete", 0, 0)])


class TestCosts(unittest.TestCase):
    def test_prefix_query_constant_update_quadrant(self):
        pref = PrefixSum2D(64, 64)
        pref.build(make_uniform_points(1, 500, 64))
        pref.cells_touched = 0
        pref.rect_sum(3, 3, 60, 60)
        self.assertEqual(pref.cells_touched, 4)  # bốn góc bao hàm-loại trừ
        pref.cells_touched = 0
        pref.add(0, 0, 1)
        self.assertEqual(pref.cells_touched, 64 * 64)
        pref.cells_touched = 0
        pref.add(63, 63, 1)
        self.assertEqual(pref.cells_touched, 1)

    def test_fenwick_cost_log_squared(self):
        fw = Fenwick2D(1024, 1024)
        fw.add(0, 0, 1)
        self.assertLessEqual(fw.cells_touched, 11 * 11)
        fw.cells_touched = 0
        fw.rect_sum(0, 0, 1023, 1023)
        self.assertLessEqual(fw.cells_touched, 4 * 11 * 11)

    def test_sqrt_block_extremes(self):
        ops = make_random_ops(3, 200, 32, 32)
        for block in (1, 32, 1000):
            sq = SqrtDecomp2D(32, 32, block=block)
            for got, want in run_ops(sq, ops, BruteForce2D()):
                self.assertEqual(got, want)
        # block=1: query nguyên block chỉ chạm 1 ô/block
        sq = SqrtDecomp2D(32, 32, block=1)
        sq.add(5, 5, 2)
        sq.cells_touched = 0
        self.assertEqual(sq.rect_sum(0, 0, 31, 31), 2)
        self.assertEqual(sq.cells_touched, 32 * 32)

    def test_sqrt_middle_block_beats_extremes_on_mixed_workload(self):
        ops = make_random_ops(4, 600, 128, 128, query_ratio=0.5)
        costs = {}
        for block in (2, 8, 16, 64):
            sq = SqrtDecomp2D(128, 128, block=block)
            for op in ops:
                if op[0] == "add":
                    sq.add(op[1], op[2], op[3])
                else:
                    sq.rect_sum(*op[1:])
            costs[block] = sq.cells_touched
        self.assertLess(min(costs[8], costs[16]), costs[2])
        self.assertLess(min(costs[8], costs[16]), costs[64])

    def test_quadtree_full_query_stops_at_root(self):
        qt = QuadTree2D(0, 0, 1023, 1023)
        for x, y, v in make_uniform_points(5, 2000, 1024):
            qt.add(x, y, v)
        qt.nodes_visited = 0
        total = qt.rect_sum(0, 0, 1023, 1023)
        self.assertEqual(qt.nodes_visited, 1)
        self.assertGreater(total, 0)

    def test_quadtree_clustered_fewer_nodes_than_uniform(self):
        clustered = QuadTree2D(0, 0, 1023, 1023)
        for x, y, v in make_clustered_points(6, 3000, 1024, radius=6):
            clustered.add(x, y, v)
        uniform = QuadTree2D(0, 0, 1023, 1023)
        for x, y, v in make_uniform_points(6, 3000, 1024):
            uniform.add(x, y, v)
        self.assertLess(clustered.node_count, uniform.node_count)

    def test_quadtree_huge_sparse_domain(self):
        qt = QuadTree2D(0, 0, 10**9, 10**9)
        qt.add(10**9, 0, 3)
        qt.add(0, 10**9, 4)
        self.assertEqual(qt.rect_sum(0, 0, 10**9, 10**9), 7)
        self.assertEqual(qt.rect_sum(10**9, 0, 10**9, 0), 3)
        # node chỉ dọc đường tới 2 điểm: O(depth), không O(diện tích)
        self.assertLess(qt.node_count, 500)

    def test_compressed_memory_p_log_p_not_area(self):
        pts = make_uniform_points(8, 4000, 10**9)
        comp = CompressedBIT2D([(x, y) for x, y, _ in pts])
        self.assertGreater(comp.stored, 4000)
        self.assertLess(comp.stored, 4000 * 13)

    def test_cdq_large_sparse_coordinates(self):
        rng = random.Random(9)
        ops = []
        for _ in range(400):
            if rng.random() < 0.5:
                x = rng.randrange(10**9)
                y = rng.randrange(10**9)
                ops.append(("query", x, y, x + rng.randrange(10**8),
                            y + rng.randrange(10**8)))
            else:
                ops.append(("add", rng.randrange(10**9),
                            rng.randrange(10**9), rng.randint(1, 9)))
        brute = BruteForce2D()
        want = []
        for op in ops:
            if op[0] == "add":
                brute.add(op[1], op[2], op[3])
            else:
                want.append(brute.rect_sum(*op[1:]))
        self.assertEqual(cdq_rectangle_queries(ops), want)


if __name__ == "__main__":
    unittest.main()
