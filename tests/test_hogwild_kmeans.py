"""Test Hogwild Hartigan k-means đối chiếu oracle brute-force."""

import random
import unittest

from algo_playground.hogwild_kmeans import (
    centers_of,
    cluster_sums,
    hartigan,
    hartigan_delta,
    hogwild,
    hogwild_in_order,
    lloyd,
    make_blobs,
    nmi,
    random_labels,
    sse,
)


def brute_sse(points, labels, k):
    total = 0.0
    for c in range(k):
        members = [p for p, lab in zip(points, labels) if lab == c]
        if not members:
            continue
        center = [sum(p[j] for p in members) / len(members)
                  for j in range(len(points[0]))]
        total += sum(sum((p[j] - center[j]) ** 2 for j in range(len(p)))
                     for p in members)
    return total


class TestDeltaOracle(unittest.TestCase):
    def test_delta_matches_brute_force_all_moves(self):
        rng = random.Random(7)
        for trial in range(30):
            n, k, d = rng.randint(4, 25), rng.randint(2, 4), rng.randint(1, 5)
            points = [tuple(rng.gauss(0, 3) for _ in range(d))
                      for _ in range(n)]
            labels = [rng.randrange(k) for _ in range(n)]
            sums, counts, _ = cluster_sums(points, labels, k)
            base = brute_sse(points, labels, k)
            for i, x in enumerate(points):
                for dst in range(k):
                    if dst == labels[i]:
                        continue
                    moved = labels[:]
                    moved[i] = dst
                    expected = brute_sse(points, moved, k) - base
                    got = hartigan_delta(x, labels[i], dst, sums, counts)
                    self.assertAlmostEqual(got, expected, places=7,
                                           msg=f"trial {trial} i={i} dst={dst}")

    def test_delta_into_empty_and_from_singleton(self):
        points = [(0.0,), (2.0,), (10.0,)]
        labels = [0, 0, 1]
        sums, counts, _ = cluster_sums(points, labels, 3)
        # Chuyển điểm đơn độc (10) vào cụm rỗng: SSE không đổi.
        self.assertAlmostEqual(hartigan_delta(points[2], 1, 2, sums, counts), 0.0)
        # Chuyển 0 vào cụm rỗng: cụm {0,2} SSE 2 -> hai đơn độc SSE 0.
        self.assertAlmostEqual(hartigan_delta(points[0], 0, 2, sums, counts), -2.0)

    def test_sse_matches_brute(self):
        points, true, _ = make_blobs(120, 4, 6, separation=1.0, seed=3)
        self.assertAlmostEqual(sse(points, true, 4), brute_sse(points, true, 4),
                               places=7)


class TestLloydVsHartigan(unittest.TestCase):
    def test_lloyd_stuck_hartigan_escapes_hand_case(self):
        # Điểm 0,1,2,3,5; nhãn [0,0,0,0,1]: tâm 1.5 và 5, mọi điểm đã ở tâm
        # gần nhất (3 cách 1.5 vs 2) nên Lloyd đứng yên ở SSE 5. Hartigan
        # thấy chuyển 3 sang cụm kia: {0,1,2} + {3,5} SSE 2+2=4.
        points = [(float(x),) for x in (0, 1, 2, 3, 5)]
        init = [0, 0, 0, 0, 1]
        lloyd_res = lloyd(points, 2, init)
        self.assertEqual(lloyd_res.moves, 0)
        self.assertAlmostEqual(lloyd_res.sse, 5.0)
        hart_res = hartigan(points, 2, init)
        self.assertAlmostEqual(hart_res.sse, 4.0)
        self.assertEqual(hart_res.labels, [0, 0, 0, 1, 1])

    def test_hartigan_monotone_and_local_optimum_certificate(self):
        points, _, _ = make_blobs(300, 6, 16, separation=0.8, seed=1)
        init = random_labels(300, 6, seed=5)
        res = hartigan(points, 6, init)
        self.assertTrue(res.converged)
        for a, b in zip(res.history, res.history[1:]):
            self.assertLessEqual(b, a + 1e-9)
        # Chứng chỉ tối ưu cục bộ: không nước chuyển đơn lẻ nào giảm SSE.
        sums, counts, _ = cluster_sums(points, res.labels, 6)
        for i, x in enumerate(points):
            for dst in range(6):
                if dst != res.labels[i]:
                    self.assertGreaterEqual(
                        hartigan_delta(x, res.labels[i], dst, sums, counts),
                        -1e-9)

    def test_lloyd_monotone(self):
        points, _, _ = make_blobs(300, 6, 16, separation=0.8, seed=2)
        res = lloyd(points, 6, random_labels(300, 6, seed=6))
        self.assertTrue(res.converged)
        for a, b in zip(res.history, res.history[1:]):
            self.assertLessEqual(b, a + 1e-9)

    def test_hartigan_polish_never_worse_than_lloyd(self):
        for seed in range(4):
            points, _, _ = make_blobs(250, 5, 24, separation=0.75, seed=seed)
            init = random_labels(250, 5, seed=50 + seed)
            lloyd_res = lloyd(points, 5, init)
            polished = hartigan(points, 5, lloyd_res.labels)
            self.assertLessEqual(polished.sse, lloyd_res.sse + 1e-9)

    def test_k1_no_moves(self):
        points, _, _ = make_blobs(50, 1, 4, seed=0)
        res = hartigan(points, 1, [0] * 50)
        self.assertEqual(res.moves, 0)
        self.assertAlmostEqual(res.sse, brute_sse(points, [0] * 50, 1), places=7)


class TestHogwild(unittest.TestCase):
    def test_batch1_in_order_equals_hartigan(self):
        points, _, _ = make_blobs(200, 5, 12, separation=0.9, seed=4)
        init = random_labels(200, 5, seed=9)
        seq = hartigan(points, 5, init)
        hog = hogwild_in_order(points, 5, init, batch_size=1)
        self.assertEqual(hog.labels, seq.labels)
        self.assertAlmostEqual(hog.sse, seq.sse, places=9)
        self.assertEqual(hog.moves, seq.moves)

    def test_guarded_monotone_every_batch(self):
        points, _, _ = make_blobs(400, 8, 32, separation=0.7, seed=0)
        init = random_labels(400, 8, seed=100)
        for batch in (16, 64, 400):
            res = hogwild(points, 8, init, batch, seed=0, guarded=True)
            for a, b in zip(res.history, res.history[1:]):
                self.assertLessEqual(b, a + 1e-9,
                                     msg=f"batch {batch} SSE tăng {a} -> {b}")
            self.assertLess(res.sse, res.history[0])

    def test_unguarded_large_batch_can_increase_sse(self):
        # Snapshot cũ: nhiều mẫu cùng chuyển dựa trên tâm đầu batch, SSE
        # sau batch có thể tăng — tính đơn điệu của Hartigan bị phá.
        increases = 0
        for seed in range(3):
            points, _, _ = make_blobs(400, 8, 32, separation=0.7, seed=seed)
            init = random_labels(400, 8, seed=100 + seed)
            res = hogwild(points, 8, init, 400, seed=seed)
            increases += sum(1 for a, b in zip(res.history, res.history[1:])
                             if b > a + 1e-9)
        self.assertGreater(increases, 0)

    def test_parallel_rounds_shrink_with_batch(self):
        points, _, _ = make_blobs(400, 8, 16, separation=0.9, seed=1)
        init = random_labels(400, 8, seed=3)
        small = hogwild(points, 8, init, 4, seed=0)
        large = hogwild(points, 8, init, 100, seed=0)
        self.assertLess(large.parallel_rounds, small.parallel_rounds)

    def test_validation(self):
        points, _, _ = make_blobs(20, 2, 3, seed=0)
        with self.assertRaises(ValueError):
            hogwild(points, 2, [0] * 20, batch_size=0)
        with self.assertRaises(ValueError):
            hartigan(points, 2, [0] * 19)
        with self.assertRaises(ValueError):
            lloyd(points, 2, [2] * 20)


class TestNmiAndBlobs(unittest.TestCase):
    def test_nmi_perfect_and_permutation(self):
        self.assertAlmostEqual(nmi([0, 0, 1, 1], [1, 1, 0, 0]), 1.0)
        self.assertAlmostEqual(nmi([0, 0, 0], [5, 5, 5]), 1.0)

    def test_nmi_independent_near_zero(self):
        rng = random.Random(0)
        a = [rng.randrange(4) for _ in range(4000)]
        b = [rng.randrange(4) for _ in range(4000)]
        self.assertLess(nmi(a, b), 0.01)

    def test_make_blobs_deterministic_and_separated(self):
        p1, l1, c1 = make_blobs(200, 4, 8, separation=2.0, noise=0.5, seed=8)
        p2, l2, _ = make_blobs(200, 4, 8, separation=2.0, noise=0.5, seed=8)
        self.assertEqual(p1, p2)
        self.assertEqual(l1, l2)
        self.assertEqual(set(l1), {0, 1, 2, 3})
        # Cụm tách rõ: tâm cụm tính từ nhãn thật gần tâm sinh dữ liệu.
        centers = centers_of(p1, l1, 4)
        for got, want in zip(centers, c1):
            dist = sum((a - b) ** 2 for a, b in zip(got, want)) ** 0.5
            self.assertLess(dist, 1.0)


if __name__ == "__main__":
    unittest.main()
