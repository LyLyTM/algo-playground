import random
import unittest
from fractions import Fraction

from algo_playground.hegselmann_krause import (
    bridge,
    build_cubic_chain,
    clusters,
    freeze_time,
    loglog_slope,
    random_gaps,
    random_positions,
    simulate,
    simulate_chain,
    spacing_chain,
    step_async,
    step_exact,
    step_fast,
    step_naive,
    step_weighted,
    tensions,
)


class TestStep(unittest.TestCase):
    def test_fast_matches_naive_random(self):
        rng = random.Random(1)
        for n in (1, 2, 5, 30, 80):
            for length in (0.5, 3.0, 20.0):
                x = sorted(random_positions(n, length, rng))
                for a, b in zip(step_fast(x), step_naive(x)):
                    self.assertAlmostEqual(a, b, places=12)

    def test_weighted_matches_expanded_units(self):
        rng = random.Random(2)
        x = sorted(random_gaps(10, 0.2, 0.8, rng))
        mu = [rng.randint(1, 6) for _ in x]
        expanded = []
        for v, w in zip(x, mu):
            expanded += [v] * w
        got = step_weighted(x, mu)
        want = step_naive(sorted(expanded))
        # agent trùng vị trí di chuyển cùng nhau: lấy một đại diện mỗi nhóm
        reps = []
        i = 0
        for w in mu:
            reps.append(want[i])
            i += w
        for a, b in zip(got, reps):
            self.assertAlmostEqual(a, b, places=12)

    def test_order_preserved_and_diameter_shrinks(self):
        rng = random.Random(3)
        x = sorted(random_gaps(40, 0.1, 1.0, rng))
        prev_diam = x[-1] - x[0]
        for _ in range(30):
            x = step_fast(x)
            self.assertEqual(x, sorted(x))
            self.assertLessEqual(x[-1] - x[0], prev_diam + 1e-12)
            prev_diam = x[-1] - x[0]

    def test_diameter_at_most_one_consensus_in_one_round(self):
        x = [0.0, 0.2, 0.9, 1.0]
        y = step_fast(x)
        self.assertTrue(all(abs(v - sum(x) / len(x)) < 1e-12 for v in y))

    def test_spacing_above_one_already_frozen(self):
        self.assertEqual(freeze_time(spacing_chain(10, 1.01)), 0)

    def test_exact_matches_float_and_freezes(self):
        x = [Fraction(i, 2) for i in range(9)]
        xf = [float(v) for v in x]
        for _ in range(6):
            x = step_exact(x)
            xf = step_fast(xf)
            for a, b in zip(x, xf):
                self.assertAlmostEqual(float(a), b, places=12)

    def test_async_differs_from_sync(self):
        x = spacing_chain(40, 0.9)
        sync_t, _ = simulate(x)
        y = sorted(x)
        async_t = None
        for t in range(10000):
            z = step_async(y)
            if max(abs(a - b) for a, b in zip(y, z)) < 1e-12:
                async_t = t
                break
            y = z
        self.assertNotEqual(sync_t, async_t)


class TestFamilies(unittest.TestCase):
    def test_bridge_threshold_at_d_two(self):
        # cầu ở d/2 thấy cả hai cụm iff d/2 <= 1
        self.assertEqual(len(clusters(simulate(bridge(5, 2.0))[1])), 1)
        t, final = simulate(bridge(5, 2.1))
        self.assertEqual(t, 0)
        self.assertEqual(len(clusters(final)), 3)

    def test_bridge_inertia_grows_with_cluster_mass(self):
        times = [freeze_time(bridge(m, 1.9)) for m in (1, 2, 5, 10)]
        self.assertEqual(times, sorted(times))
        self.assertGreater(times[-1], times[0])

    def test_spacing_chain_freeze_grows_linearly(self):
        ts = [freeze_time(spacing_chain(n, 1.0)) for n in (20, 40, 80, 160)]
        self.assertEqual(ts, sorted(ts))
        slope = loglog_slope([20, 40, 80, 160], ts)
        self.assertGreater(slope, 0.8)
        self.assertLess(slope, 1.2)

    def test_random_gaps_near_one_much_slower_than_uniform_positions(self):
        rng = random.Random(4)
        gap_t = [freeze_time(random_gaps(40, 0.5, 1.0, rng)) for _ in range(10)]
        pos_t = [freeze_time(random_positions(40, 20.0, rng)) for _ in range(10)]
        self.assertGreater(sum(gap_t) / len(gap_t), 3 * sum(pos_t) / len(pos_t))

    def test_multiplicity_profile_freezes_fast_despite_huge_n(self):
        # profile lũy thừa 2: n=65535 nhưng đóng băng trong <30 vòng
        x, mu = [], []
        for i in range(16):
            x.append(i * 0.9)
            mu.append(2 ** i)
        t, _ = simulate(x, mu)
        self.assertLess(t, 30)


class TestTension(unittest.TestCase):
    def test_tension_identity(self):
        rng = random.Random(5)
        x = sorted(random_gaps(12, 0.3, 0.9, rng))
        mu = [rng.randint(1, 5) for _ in x]
        F = tensions(x, mu)
        y = step_weighted(x, mu)
        for j in range(len(x)):
            sigma = sum(mu[k] for k in range(len(x))
                        if abs(x[k] - x[j]) <= 1 + 1e-12)
            lhs = (F[j] if j < len(F) else 0.0) - (F[j - 1] if j > 0 else 0.0)
            self.assertAlmostEqual(lhs, mu[j] * sigma * (y[j] - x[j]), places=9)

    def test_frozen_iff_clusters_more_than_one_apart(self):
        # hai cụm cách >1: không ai thấy cụm kia, mỗi cụm tự đồng thuận
        t, final = simulate([0.0, 0.1, 3.0, 3.2])
        self.assertEqual(len(clusters(final)), 2)
        self.assertGreater(final[2] - final[1], 1.0)


class TestCubicChain(unittest.TestCase):
    def test_builder_requires_square_q_plus_one(self):
        with self.assertRaises(ValueError):
            build_cubic_chain(10, 2)

    def test_initial_interaction_graph_is_a_chain(self):
        ch = build_cubic_chain(8, 3, C=5.0)
        x = ch["positions"]
        for i, v in enumerate(x):
            deg = sum(1 for u in x if abs(u - v) <= 1 + 1e-12) - 1
            self.assertLessEqual(deg, 2)
            if 0 < i < len(x) - 1:
                self.assertEqual(deg, 2)

    def test_cell_span_starts_just_above_one(self):
        ch = build_cubic_chain(15, 3, C=5.0)
        x = ch["positions"]
        for c in ch["cell_left"]:
            self.assertAlmostEqual(x[c + 2] - x[c], 1 + ch["d"] / 15, places=9)

    def test_symmetry_midpoint_fixed(self):
        ch = build_cubic_chain(8, 2, C=5.0)
        x, mu = ch["positions"], ch["masses"]
        mid = len(x) // 2
        y = step_weighted(x, mu)
        self.assertAlmostEqual(y[mid], x[mid], places=12)
        for a, b in zip(y, reversed(y)):
            self.assertAlmostEqual(a + b, 2 * x[mid], places=9)

    def test_cells_settle_in_order_with_long_gaps(self):
        res = simulate_chain(8, 3, C=5.0)
        settle = res["settle"]
        self.assertTrue(all(v is not None for v in settle))
        self.assertEqual(settle, sorted(settle))
        gaps = [b - a for a, b in zip(settle, settle[1:])]
        self.assertTrue(all(g > 1000 for g in gaps))
        self.assertGreater(res["freeze"], settle[-1])

    def test_endpoint_creep_matches_s(self):
        res = simulate_chain(8, 2, C=5.0)
        ratio = res["endpoint_step_mean"] / res["s"]
        self.assertGreater(ratio, 0.9)
        self.assertLess(ratio, 1.1)

    def test_large_C_breaks_mechanism_at_small_size(self):
        slow = simulate_chain(15, 3, C=5.0, stop_at_last_settle=True)
        fast = simulate_chain(15, 3, C=100.0, stop_at_last_settle=True)
        self.assertGreater(slow["settle"][-1], 10 * fast["settle"][-1])

    def test_freeze_grows_superlinearly_in_m(self):
        res = [simulate_chain(8, m, C=5.0) for m in (1, 2, 3)]
        slope = loglog_slope([r["n"] for r in res], [r["freeze"] for r in res])
        self.assertGreater(slope, 1.5)


if __name__ == "__main__":
    unittest.main()
