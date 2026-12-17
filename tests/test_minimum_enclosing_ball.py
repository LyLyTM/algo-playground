import math
import random
import unittest

from algo_playground.minimum_enclosing_ball import (
    OLD_LOWER_BOUND,
    STREAMING_THRESHOLD,
    ball_of_balls,
    badoiu_clarkson,
    bc_iterations_to,
    circle_points,
    circumball,
    cross_polytope_points,
    dist,
    exact_meb,
    farthest_point_sample,
    gaussian_points,
    jung_ratio,
    mergeable_balls,
    moment_radius_estimate,
    online_threshold_sample,
    radius_of,
    reservoir_sample,
    simplex_points,
    sliding_window_blocks,
    sphere_points,
    stream_bc_outside,
    stream_expand,
    stream_fixed_step,
    stream_mean,
)


class TestExactOracle(unittest.TestCase):
    def test_threshold_constants(self):
        self.assertAlmostEqual(STREAMING_THRESHOLD, 1.213061, places=6)
        self.assertAlmostEqual(OLD_LOWER_BOUND, 1.207107, places=6)
        self.assertLess(OLD_LOWER_BOUND, STREAMING_THRESHOLD)

    def test_single_point_and_segment(self):
        center, radius, support = exact_meb([(3.0, 4.0)])
        self.assertEqual(radius, 0.0)
        center, radius, support = exact_meb([(0.0, 0.0), (2.0, 0.0), (1.0, 0.5)])
        self.assertAlmostEqual(radius, 1.0)
        self.assertAlmostEqual(center[0], 1.0)
        self.assertAlmostEqual(center[1], 0.0)
        self.assertEqual(len(support), 2)

    def test_square_and_obtuse_triangle(self):
        square = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
        center, radius, _ = exact_meb(square)
        self.assertAlmostEqual(radius, math.sqrt(2) / 2)
        self.assertAlmostEqual(center[0], 0.5)
        # Tam giác tù: MEB là cạnh dài nhất, không phải circumball 3 điểm.
        obtuse = [(0.0, 0.0), (4.0, 0.0), (1.0, 1.0)]
        center, radius, support = exact_meb(obtuse)
        self.assertAlmostEqual(radius, 2.0)
        self.assertEqual(len(support), 2)
        # Circumball 3 điểm có barycentric âm (tâm ngoài tam giác).
        _, _, bary = circumball(obtuse)
        self.assertLess(min(bary), 0.0)

    def test_acute_triangle_support_three(self):
        tri = [(0.0, 0.0), (2.0, 0.0), (1.0, 1.5)]
        center, radius, support = exact_meb(tri)
        self.assertEqual(len(support), 3)
        for p in tri:
            self.assertAlmostEqual(dist(center, p), radius, places=9)

    def test_simplex_jung_tight(self):
        for d in (1, 2, 3, 5):
            pts = simplex_points(d)
            center, radius, support = exact_meb(pts)
            self.assertAlmostEqual(radius, math.sqrt(d / (d + 1)), places=9)
            self.assertAlmostEqual(radius / math.sqrt(2), jung_ratio(d), places=9)
            self.assertEqual(len(support), d + 1)

    def test_cross_polytope(self):
        for d in (2, 4):
            pts = cross_polytope_points(d)
            center, radius, _ = exact_meb(pts)
            self.assertAlmostEqual(radius, 1.0)
            self.assertTrue(all(abs(x) < 1e-9 for x in center))

    def test_exact_encloses_and_support_on_boundary(self):
        rng = random.Random(7)
        for d in (2, 3, 5):
            pts = gaussian_points(12, d, rng)
            center, radius, support = exact_meb(pts)
            self.assertLessEqual(radius_of(center, pts), radius + 1e-9)
            self.assertLessEqual(len(support), d + 1)
            for i in support:
                self.assertAlmostEqual(dist(center, pts[i]), radius, places=7)

    def test_delete_nonsupport_keeps_radius_support_drops(self):
        rng = random.Random(4)
        pts = gaussian_points(14, 2, rng)
        center, radius, support = exact_meb(pts)
        for i in range(len(pts)):
            rest = [p for j, p in enumerate(pts) if j != i]
            _, r2, _ = exact_meb(rest)
            if i in support:
                self.assertLess(r2, radius)
            else:
                self.assertAlmostEqual(r2, radius, places=9)


class TestBadoiuClarkson(unittest.TestCase):
    def test_converges_to_exact(self):
        rng = random.Random(3)
        pts = gaussian_points(14, 3, rng)
        _, r_opt, _ = exact_meb(pts)
        ratios = []
        for t in (10, 100, 1000):
            _, radius = badoiu_clarkson(pts, t)
            ratios.append(radius / r_opt)
        self.assertGreater(ratios[0], ratios[1])
        self.assertGreater(ratios[1], ratios[2])
        self.assertLess(ratios[2], 1.002)

    def test_bc_center_is_average_of_visited_farthest(self):
        # Tâm BC sau t vòng là trung bình của điểm đầu + t điểm xa nhất
        # đã thăm, nên thăm đủ support đúng một lượt là chạm tâm tối ưu:
        # vòng tròn chẵn 1 vòng (điểm đối cực), simplex d sau d vòng.
        _, radius = badoiu_clarkson(circle_points(64), 1)
        self.assertAlmostEqual(radius, 1.0, places=9)
        pts = simplex_points(8)
        _, radius = badoiu_clarkson(pts, 8)
        self.assertAlmostEqual(radius, math.sqrt(8 / 9), places=9)
        # Trước khi đủ một lượt thăm support thì còn lệch rõ.
        _, radius = badoiu_clarkson(pts, 4)
        self.assertGreater(radius / math.sqrt(8 / 9), 1.05)

    def test_iterations_to_eps(self):
        pts = circle_points(65)  # lẻ: không có điểm đối cực đúng
        self.assertEqual(bc_iterations_to(pts, 1.0, 0.1), 1)
        self.assertEqual(bc_iterations_to(pts, 1.0, 0.01), 11)
        t001 = bc_iterations_to(pts, 1.0, 0.001)
        self.assertGreater(t001, 100)
        self.assertLess(t001, 1000)


class TestStreaming(unittest.TestCase):
    def test_expand_always_encloses(self):
        rng = random.Random(9)
        for alpha in (0.1, 0.5, 0.9):
            pts = gaussian_points(200, 4, rng)
            center, radius = stream_expand(pts, alpha=alpha)
            self.assertGreaterEqual(radius + 1e-9, radius_of(center, pts))

    def test_expand_circle_angular_tends_to_three_halves(self):
        ratios = []
        for n in (16, 64, 256, 1024):
            _, radius = stream_expand(circle_points(n))
            ratios.append(radius)  # R_opt = 1
        self.assertTrue(all(a < b for a, b in zip(ratios, ratios[1:])))
        self.assertGreater(ratios[-1], 1.49)
        self.assertLess(ratios[-1], 1.5)
        # Vượt xa ngưỡng streaming tối ưu 2/sqrt(e).
        self.assertGreater(ratios[0], STREAMING_THRESHOLD)

    def test_expand_order_matters(self):
        angular = stream_expand(circle_points(64, "angular"))[1]
        even_odd = stream_expand(circle_points(64, "even-odd"))[1]
        shuffled = stream_expand(circle_points(64, "shuffled"))[1]
        self.assertGreater(angular, even_odd)
        self.assertGreater(even_odd, shuffled)

    def test_expand_alpha_half_best_on_circle(self):
        pts = circle_points(256)
        r_half = stream_expand(pts, alpha=0.5)[1]
        for alpha in (0.1, 0.25, 0.9):
            self.assertLess(r_half, stream_expand(pts, alpha=alpha)[1] + 0.01)
        self.assertLess(r_half, stream_expand(pts, alpha=0.1)[1])

    def test_expand_cross_polytope_exact(self):
        for d in (2, 8):
            _, radius = stream_expand(cross_polytope_points(d))
            self.assertAlmostEqual(radius, 1.0)

    def test_mean_exact_on_symmetric_but_biased_by_duplicates(self):
        pts = circle_points(64)
        self.assertAlmostEqual(radius_of(stream_mean(pts), pts), 1.0, places=9)
        # 99 bản sao tại một cực trị kéo tâm trung bình về phía đó.
        skewed = [(1.0, 0.0)] * 99 + [(-1.0, 0.0)]
        self.assertAlmostEqual(radius_of(stream_mean(skewed), skewed), 1.98, places=9)

    def test_bc_outside_and_fixed_step_on_circle(self):
        pts = circle_points(64)
        r_bc = radius_of(stream_bc_outside(pts), pts)
        self.assertGreater(r_bc, 1.15)
        self.assertLess(r_bc, stream_expand(pts)[1])
        r_fixed = radius_of(stream_fixed_step(pts, 0.1), pts)
        self.assertGreater(r_fixed, 1.6)

    def test_sphere_sorted_order_worse_than_random(self):
        rng = random.Random(7)
        random_pts = sphere_points(500, 5, rng, "random")
        rng = random.Random(7)
        sorted_pts = sphere_points(500, 5, rng, "sorted-x")
        self.assertGreater(stream_expand(sorted_pts)[1],
                           stream_expand(random_pts)[1] + 0.05)


class TestSummaries(unittest.TestCase):
    def test_ball_of_balls(self):
        center, radius = ball_of_balls([0.0, 0.0], 1.0, [4.0, 0.0], 1.0)
        self.assertAlmostEqual(radius, 3.0)
        self.assertAlmostEqual(center[0], 2.0)
        # Quả cầu nhỏ nằm trong quả cầu lớn: giữ nguyên quả lớn.
        center, radius = ball_of_balls([0.0, 0.0], 5.0, [1.0, 0.0], 1.0)
        self.assertEqual(radius, 5.0)
        self.assertEqual(center, [0.0, 0.0])

    def test_mergeable_encloses_but_compounds_on_circle(self):
        pts = circle_points(256)
        center, radius, peak = mergeable_balls(pts, block=1)
        self.assertGreaterEqual(radius + 1e-9, radius_of(center, pts))
        self.assertGreater(radius, 1.9)  # hợp quả cầu mất hình học, ~2,02
        self.assertLessEqual(peak, 9)    # O(log n) quả cầu

    def test_fps_coreset_beats_random_sample(self):
        rng = random.Random(11)
        pts = sphere_points(300, 20, rng)
        coreset = farthest_point_sample(pts, 10)
        center, _ = badoiu_clarkson(coreset, 1500)
        fps_ratio = radius_of(center, pts)
        ratios = []
        for trial in range(10):
            sample = reservoir_sample(pts, 10, random.Random(trial))
            c, _ = badoiu_clarkson(sample, 800)
            ratios.append(radius_of(c, pts))
        self.assertLess(fps_ratio, sum(ratios) / len(ratios))

    def test_online_threshold_keeps_more_in_high_dim(self):
        rng = random.Random(5)
        pts2 = sphere_points(300, 2, rng)
        rng = random.Random(5)
        pts20 = sphere_points(300, 20, rng)
        self.assertLess(len(online_threshold_sample(pts2, 0.5)),
                        len(online_threshold_sample(pts20, 0.5)))

    def test_reservoir_misses_rare_extremes(self):
        pts = [(0.0, 0.0)] * 990 + [(1.0, 0.0), (-1.0, 0.0)] * 5
        random.Random(1).shuffle(pts)
        misses = 0
        for trial in range(100):
            sample = reservoir_sample(pts, 10, random.Random(trial))
            if all(p == (0.0, 0.0) for p in sample):
                misses += 1
        self.assertGreater(misses, 80)

    def test_moment_estimate_underestimates_with_duplicates(self):
        pts = [(1.0, 0.0), (-1.0, 0.0)] + [(0.0, 0.0)] * 998
        self.assertAlmostEqual(moment_radius_estimate(pts), math.sqrt(2 / 1000),
                               places=9)
        circle = circle_points(64)
        self.assertAlmostEqual(moment_radius_estimate(circle), 1.0, places=9)

    def test_sliding_window_blocks_vs_never_shrinking_expand(self):
        pts = [(t * 0.1 + (0.5 if t % 2 else -0.5), 0.0) for t in range(200)]
        _, r_expand = stream_expand(pts)
        center, r_window, n_balls = sliding_window_blocks(pts, window=20, block=5)
        self.assertGreater(r_expand, 10.0)
        self.assertLess(r_window, 2.0)
        self.assertEqual(n_balls, 4)
        window_pts = pts[-20:]
        self.assertGreaterEqual(r_window + 1e-9, radius_of(center, window_pts))


if __name__ == "__main__":
    unittest.main()
