import math
import random
import unittest

from algo_playground.rigid_pe import (
    IDENTITY,
    Pose,
    Token,
    apply,
    camera_tokens,
    compose,
    encode_key_rigid,
    encode_query_rigid,
    encode_rope_2d,
    encode_rotation_only,
    f32,
    invariance_error,
    inverse,
    norm,
    random_content,
    random_pose,
    random_rotation,
    relative,
    rotation_axis_angle,
    rotation_angle,
    score,
    score_f32,
    score_pairwise_oracle,
    transform_token,
)


def make_tokens(seed=0, grid=6):
    rng = random.Random(seed)
    cam = Pose(random_rotation(rng), (0.5, -0.3, 0.2))
    return camera_tokens(cam, grid=grid)


class TestSE3(unittest.TestCase):
    def test_compose_inverse_identity(self):
        rng = random.Random(1)
        for _ in range(50):
            p = random_pose(rng, 2.0)
            ident = compose(p, inverse(p))
            x = (rng.gauss(0, 1), rng.gauss(0, 1), rng.gauss(0, 1))
            y = apply(ident, x)
            for a, b in zip(x, y):
                self.assertAlmostEqual(a, b, places=12)

    def test_compose_associative_and_apply(self):
        rng = random.Random(2)
        for _ in range(50):
            a, b = random_pose(rng), random_pose(rng)
            x = (0.3, -1.2, 2.0)
            lhs = apply(compose(a, b), x)
            rhs = apply(a, apply(b, x))
            for u, v in zip(lhs, rhs):
                self.assertAlmostEqual(u, v, places=12)

    def test_relative_of_self_is_identity(self):
        rng = random.Random(3)
        p = random_pose(rng)
        rel = relative(p, p)
        self.assertAlmostEqual(rotation_angle(rel.R), 0.0, places=12)
        self.assertAlmostEqual(norm(list(rel.t)), 0.0, places=12)

    def test_rotation_axis_angle_quarter_turn(self):
        R = rotation_axis_angle((0, 0, 1), math.pi / 2)
        y = apply(Pose(R, (0, 0, 0)), (1.0, 0.0, 0.0))
        self.assertAlmostEqual(y[0], 0.0, places=12)
        self.assertAlmostEqual(y[1], 1.0, places=12)


class TestRigidEncoding(unittest.TestCase):
    def test_factorized_equals_pairwise_oracle(self):
        rng = random.Random(4)
        toks = make_tokens()
        for scale in (0.3, 1.0, 3.0):
            for a in toks[::7]:
                q = random_content(rng)
                for b in toks[::5]:
                    k = random_content(rng)
                    self.assertAlmostEqual(
                        score("rigid", a, b, q, k, scale),
                        score_pairwise_oracle(a, b, q, k, scale),
                        places=10,
                    )

    def test_global_transform_invariance_exact(self):
        rng = random.Random(5)
        toks = make_tokens()
        g = random_pose(rng, trans_scale=3.0)
        err = invariance_error("rigid", toks, g, random.Random(6))
        self.assertLess(err, 1e-12)

    def test_absolute_3d_breaks_invariance(self):
        rng = random.Random(5)
        toks = make_tokens()
        g = random_pose(rng, trans_scale=3.0)
        err = invariance_error("absolute_3d", toks, g, random.Random(6))
        self.assertGreater(err, 0.5)

    def test_qk_norm_breaks_rigid_invariance(self):
        rng = random.Random(5)
        toks = make_tokens()
        g = random_pose(rng, trans_scale=3.0)
        err = invariance_error("rigid", toks, g, random.Random(6), qk_norm=True)
        self.assertGreater(err, 0.05)

    def test_rotation_only_blind_to_translation(self):
        rng = random.Random(7)
        toks = make_tokens()
        q, k = random_content(rng), random_content(rng)
        shift = Pose(IDENTITY.R, (5.0, -3.0, 2.0))
        for t in toks:
            moved = Token(compose(shift, t.pose), t.uv, t.depth)
            self.assertAlmostEqual(
                score("rotation_only", toks[0], t, q, k),
                score("rotation_only", toks[0], moved, q, k),
                places=12,
            )
            # rigid sees the move
            self.assertGreater(
                abs(score("rigid", toks[0], t, q, k) - score("rigid", toks[0], moved, q, k)),
                1e-6,
            )

    def test_rotation_only_preserves_norm_rigid_does_not(self):
        rng = random.Random(8)
        toks = make_tokens()
        k = random_content(rng)
        for t in toks:
            self.assertAlmostEqual(norm(encode_rotation_only(t.pose, k)), norm(k), places=10)
        far = transform_token(Pose(IDENTITY.R, (100.0, 0.0, 0.0)), toks[0])
        self.assertGreater(norm(encode_key_rigid(far.pose, k)), 5 * norm(k))

    def test_norm_grows_linearly_with_distance_from_origin(self):
        rng = random.Random(9)
        toks = make_tokens()
        q = random_content(rng)
        norms = []
        for d in (10.0, 100.0, 1000.0):
            far = transform_token(Pose(IDENTITY.R, (d, 0.0, 0.0)), toks[0])
            norms.append(norm(encode_query_rigid(far.pose, q)))
        self.assertAlmostEqual(norms[1] / norms[0], 10.0, delta=0.5)
        self.assertAlmostEqual(norms[2] / norms[1], 10.0, delta=0.5)

    def test_f32_error_grows_with_distance(self):
        rng = random.Random(10)
        toks = make_tokens()
        q, k = random_content(rng), random_content(rng)
        errs = []
        for d in (0.0, 1000.0):
            shift = Pose(IDENTITY.R, (d, 0.0, 0.0))
            a, b = transform_token(shift, toks[0]), transform_token(shift, toks[1])
            errs.append(abs(score_f32(a, b, q, k) - score("rigid", a, b, q, k)))
        self.assertGreater(errs[1], 10 * errs[0])

    def test_scale_trades_norm_for_translation_sensitivity(self):
        rng = random.Random(11)
        toks = make_tokens()
        q, k = random_content(rng), random_content(rng)
        small, large = 0.1, 10.0
        self.assertGreater(
            norm(encode_query_rigid(toks[0].pose, q, small)),
            norm(encode_query_rigid(toks[0].pose, q, large)),
        )
        moved = Token(compose(Pose(IDENTITY.R, (0.1, 0.0, 0.0)), toks[1].pose),
                      toks[1].uv, toks[1].depth)
        sens_small = abs(score("rigid", toks[0], moved, q, k, small)
                         - score("rigid", toks[0], toks[1], q, k, small))
        sens_large = abs(score("rigid", toks[0], moved, q, k, large)
                         - score("rigid", toks[0], toks[1], q, k, large))
        self.assertGreater(sens_small, 10 * sens_large)
        # invariance holds at every scale
        g = random_pose(rng, 2.0)
        for s in (small, large):
            self.assertLess(
                invariance_error("rigid", toks, g, random.Random(12), scale=s), 1e-10
            )


class TestRope2DAliasing(unittest.TestCase):
    def test_same_uv_different_camera_identical_rope(self):
        rng = random.Random(13)
        cam_a = Pose(random_rotation(rng), (0.0, 0.0, 0.0))
        cam_b = Pose(random_rotation(rng), (2.0, 1.0, -1.0))
        toks_a = camera_tokens(cam_a, grid=6)
        toks_b = camera_tokens(cam_b, grid=6)
        q, k = random_content(rng), random_content(rng)
        for ta, tb in zip(toks_a, toks_b):
            self.assertEqual(ta.uv, tb.uv)
            self.assertAlmostEqual(
                score("rope_2d", toks_a[0], ta, q, k),
                score("rope_2d", toks_a[0], tb, q, k),
                places=12,
            )
        # rigid distinguishes the two cameras' tokens
        diffs = [
            abs(score("rigid", toks_a[0], ta, q, k) - score("rigid", toks_a[0], tb, q, k))
            for ta, tb in zip(toks_a, toks_b)
        ]
        self.assertGreater(sum(diffs) / len(diffs), 1.0)

    def test_rope_preserves_norm(self):
        rng = random.Random(14)
        q = random_content(rng)
        self.assertAlmostEqual(norm(encode_rope_2d((0.7, -0.4), q)), norm(q), places=10)

    def test_camera_tokens_on_rays(self):
        rng = random.Random(15)
        cam = Pose(random_rotation(rng), (1.0, 2.0, 3.0))
        for t in camera_tokens(cam, grid=4):
            dist = norm([t.pose.t[i] - cam.t[i] for i in range(3)])
            self.assertAlmostEqual(dist, t.depth, places=10)


class TestNoise(unittest.TestCase):
    def test_pose_noise_score_error_scales_with_sigma(self):
        rng = random.Random(16)
        toks = make_tokens()
        q, k = random_content(rng), random_content(rng)
        means = []
        for sigma in (0.01, 0.1):
            r2 = random.Random(17)
            errs = []
            for t in toks:
                noisy = Token(
                    Pose(t.pose.R, tuple(t.pose.t[i] + r2.gauss(0, sigma) for i in range(3))),
                    t.uv, t.depth,
                )
                errs.append(abs(score("rigid", toks[0], noisy, q, k)
                                - score("rigid", toks[0], t, q, k)))
            means.append(sum(errs) / len(errs))
        self.assertGreater(means[1], 5 * means[0])
        self.assertLess(means[0], 0.2)

    def test_f32_roundtrip(self):
        self.assertEqual(f32(1.0), 1.0)
        self.assertLess(abs(f32(0.1) - 0.1), 1e-8)


if __name__ == "__main__":
    unittest.main()
