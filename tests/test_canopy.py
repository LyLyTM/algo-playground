"""Test sparse attention có bound (canopy) đối chiếu oracle attention dày đặc."""

import math
import random
import unittest

from algo_playground.canopy import (
    CanopyIndex,
    exact_attention,
    flat_chunk_attention,
    generate_clustered,
    generate_query,
    oracle_topk,
    output_error,
    random_selection,
    retained_mass,
)


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


class TestBounds(unittest.TestCase):
    def test_bounds_contain_all_scores(self):
        rng = random.Random(7)
        for trial in range(30):
            dim = rng.choice([2, 8, 32])
            keys = [[rng.gauss(0, 1) for _ in range(dim)] for _ in range(200)]
            index = CanopyIndex(keys, leaf_size=8)
            query = [rng.gauss(0, 1) for _ in range(dim)]
            scale = rng.choice([0.5, 1.0, 4.0])
            stack = [index.root]
            while stack:
                node = stack.pop()
                lo, hi = index.node_bounds(query, node, scale)
                self.assertLessEqual(lo, hi)
                for i in range(node.start, node.end):
                    s = scale * dot(query, keys[i])
                    self.assertLessEqual(lo, s + 1e-9)
                    self.assertGreaterEqual(hi, s - 1e-9)
                if node.left is not None:
                    stack.extend([node.left, node.right])

    def test_box_bound_monotone_down_tree(self):
        # Hộp con nằm trong hộp cha nên bound box đơn điệu; bound ball thì
        # không (tâm con lệch vuông góc) — lý do duyệt cây phải kẹp bound.
        rng = random.Random(3)
        keys = [[rng.gauss(0, 1) for _ in range(16)] for _ in range(256)]
        index = CanopyIndex(keys, leaf_size=16)
        query = [rng.gauss(0, 1) for _ in range(16)]

        def box_hi(node):
            return sum(max(q * lo, q * hi) for q, lo, hi in zip(query, node.lo, node.hi))

        stack = [index.root]
        while stack:
            node = stack.pop()
            if node.left is not None:
                self.assertLessEqual(box_hi(node.left), box_hi(node) + 1e-9)
                self.assertLessEqual(box_hi(node.right), box_hi(node) + 1e-9)
                stack.extend([node.left, node.right])

    def test_each_bound_wins_somewhere(self):
        # Cụm kéo dài vuông góc q: ball lỏng (bán kính lớn), box chặt.
        keys = [[0.0, 10.0], [0.0, -10.0]] * 8
        index = CanopyIndex(keys, leaf_size=16)
        lo, hi = index.node_bounds([1.0, 0.0], index.root)
        self.assertAlmostEqual(hi, 0.0, places=9)  # box thắng: mọi điểm = 0
        # Chiều cao: box cộng dồn khoảng từng kênh nên lỏng dần theo chiều,
        # ball giữ nguyên. Key = ±e_j (d=16), q đều: ball hi = 1, box hi = 4.
        dim = 16
        keys = []
        for j in range(dim):
            for sign in (1.0, -1.0):
                k = [0.0] * dim
                k[j] = sign
                keys.append(k)
        index = CanopyIndex(keys, leaf_size=32)
        lo, hi = index.node_bounds([0.25] * dim, index.root)
        self.assertAlmostEqual(hi, 1.0, places=9)
        self.assertAlmostEqual(lo, -1.0, places=9)


class TestCertified(unittest.TestCase):
    def setUp(self):
        self.data = generate_clustered(n=1024, dim=16, n_clusters=16, seed=5)
        self.index = CanopyIndex(self.data.keys, leaf_size=16)

    def test_certificate_holds(self):
        # Tính chất trung tâm: khối lượng bị bỏ thật <= epsilon đã chứng nhận.
        for qs in range(15):
            query = generate_query(self.data.centers, seed=qs)
            _, weights = exact_attention(query, self.data.keys, self.data.values, 6.0)
            for eps in (0.2, 0.05, 0.01, 0.001):
                result = self.index.attend_certified(query, self.data.values, eps, 6.0)
                dropped = 1.0 - retained_mass(weights, result.selected)
                self.assertLessEqual(dropped, eps + 1e-12)
                self.assertLessEqual(result.certified_dropped, eps + 1e-12)
                self.assertGreaterEqual(result.certified_dropped + 1e-12, dropped)

    def test_smaller_epsilon_selects_more(self):
        query = generate_query(self.data.centers, seed=1)
        counts = [
            len(self.index.attend_certified(query, self.data.values, eps, 6.0).selected)
            for eps in (0.3, 0.1, 0.03, 0.01, 0.0)
        ]
        self.assertEqual(counts, sorted(counts))
        self.assertEqual(counts[-1], len(self.data.keys))  # eps=0: chọn hết

    def test_zero_epsilon_is_exact(self):
        query = generate_query(self.data.centers, seed=2)
        reference, _ = exact_attention(query, self.data.keys, self.data.values, 6.0)
        result = self.index.attend_certified(query, self.data.values, 0.0, 6.0)
        self.assertLess(output_error(result.output, reference), 1e-12)
        self.assertEqual(result.certified_dropped, 0.0)


class TestBudget(unittest.TestCase):
    def setUp(self):
        self.data = generate_clustered(n=2048, dim=32, n_clusters=32, seed=9)
        self.index = CanopyIndex(self.data.keys, leaf_size=16)

    def test_budget_respected_up_to_leaf(self):
        query = generate_query(self.data.centers, seed=4)
        for budget in (16, 100, 256, 1024, 4096):
            result = self.index.attend_budget(query, self.data.values, budget, 6.0)
            self.assertGreaterEqual(len(result.selected), min(budget, 2048))
            self.assertLess(len(result.selected), min(budget, 2048) + 16)
            self.assertEqual(result.pairs_examined, len(result.selected))
            self.assertEqual(len(set(result.selected)), len(result.selected))

    def test_full_budget_is_exact(self):
        query = generate_query(self.data.centers, seed=6)
        reference, weights = exact_attention(
            query, self.data.keys, self.data.values, 6.0
        )
        result = self.index.attend_budget(query, self.data.values, 2048, 6.0)
        self.assertLess(output_error(result.output, reference), 1e-12)
        self.assertAlmostEqual(retained_mass(weights, result.selected), 1.0)

    def test_oracle_is_ceiling(self):
        for qs in range(10):
            query = generate_query(self.data.centers, seed=50 + qs)
            _, weights = exact_attention(query, self.data.keys, self.data.values, 6.0)
            oracle = oracle_topk(query, self.data.keys, self.data.values, 256, 6.0)
            canopy = self.index.attend_budget(query, self.data.values, 256, 6.0)
            flat = flat_chunk_attention(
                query, self.data.keys, self.data.values, 256, 64, 6.0
            )
            rand = random_selection(
                query, self.data.keys, self.data.values, 256, 6.0, seed=qs
            )
            ceiling = retained_mass(weights, oracle.selected)
            for result in (canopy, flat, rand):
                self.assertLessEqual(
                    retained_mass(weights, result.selected), ceiling + 1e-12
                )

    def test_constant_values_renormalize(self):
        values = [[3.0, -1.0]] * len(self.data.keys)
        query = generate_query(self.data.centers, seed=8)
        result = self.index.attend_budget(query, values, 64, 6.0)
        self.assertAlmostEqual(result.output[0], 3.0, places=12)
        self.assertAlmostEqual(result.output[1], -1.0, places=12)

    def test_scale_query_tradeoff_invariant(self):
        query = generate_query(self.data.centers, seed=11)
        doubled = [2.0 * x for x in query]
        a = self.index.attend_budget(query, self.data.values, 256, 6.0)
        b = self.index.attend_budget(doubled, self.data.values, 256, 3.0)
        self.assertEqual(a.selected, b.selected)


class TestNeedle(unittest.TestCase):
    def test_bound_finds_needle_flat_chunk_misses(self):
        # Một key khớp query hoàn hảo nằm trong chunk mà tâm bị kéo lệch
        # bởi các key đối nghịch: chấm tâm (flat) bỏ chunk, bound trên của
        # canopy vẫn cao (bán kính/hộp chứa needle) nên chunk được mở.
        dim = 8
        query = [1.0] + [0.0] * (dim - 1)
        keys, values = [], []
        # 15 chunk "tốt vừa": mọi key cos 0,3 với query.
        for _ in range(15 * 16):
            k = [0.3, 0.9539392014169457] + [0.0] * (dim - 2)
            keys.append(k)
            values.append([0.0])
        # Chunk needle: 1 key cos=1 + 15 key cos=-1 -> tâm cos = -0,875.
        needle_at = len(keys)
        keys.append([1.0] + [0.0] * (dim - 1))
        values.append([1.0])
        for _ in range(15):
            keys.append([-1.0] + [0.0] * (dim - 1))
            values.append([0.0])
        index = CanopyIndex(keys, leaf_size=16)
        canopy = index.attend_budget(query, values, 16, scale=6.0)
        flat = flat_chunk_attention(query, keys, values, 16, chunk_size=16, scale=6.0)
        self.assertIn(needle_at, canopy.selected)
        self.assertNotIn(needle_at, flat.selected)
        _, weights = exact_attention(query, keys, values, 6.0)
        self.assertGreater(
            retained_mass(weights, canopy.selected),
            retained_mass(weights, flat.selected),
        )


class TestOrdering(unittest.TestCase):
    def test_clustered_order_beats_shuffled(self):
        # Cùng key, chỉ khác thứ tự: chunk thuần chủ đề cho bound chặt hơn.
        gains = []
        for seed in range(4):
            ordered = generate_clustered(n=1024, dim=32, n_clusters=32, seed=seed)
            shuffled = generate_clustered(
                n=1024, dim=32, n_clusters=32, seed=seed, shuffle=True
            )
            # Query dùng cùng tâm; trọng số oracle tính trên từng thứ tự.
            for qs in range(4):
                query = generate_query(ordered.centers, seed=200 + qs)
                masses = []
                for data in (ordered, shuffled):
                    index = CanopyIndex(data.keys, leaf_size=16)
                    _, weights = exact_attention(query, data.keys, data.values, 6.0)
                    result = index.attend_budget(query, data.values, 128, 6.0)
                    masses.append(retained_mass(weights, result.selected))
                gains.append(masses[0] - masses[1])
        self.assertGreater(sum(gains) / len(gains), 0.05)


class TestValidation(unittest.TestCase):
    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            CanopyIndex([])
        with self.assertRaises(ValueError):
            CanopyIndex([[1.0, 2.0], [1.0]])
        index = CanopyIndex([[1.0, 0.0]] * 32, leaf_size=8)
        values = [[1.0]] * 32
        with self.assertRaises(ValueError):
            index.attend_budget([1.0, 0.0], values, 0)
        with self.assertRaises(ValueError):
            index.attend_certified([1.0, 0.0], values, 1.0)
        with self.assertRaises(ValueError):
            index.attend_budget([1.0], values, 8)
        with self.assertRaises(ValueError):
            index.attend_budget([1.0, 0.0], values, 8, scale=0.0)
        with self.assertRaises(ValueError):
            exact_attention([1.0, 0.0], [], [])


if __name__ == "__main__":
    unittest.main()
