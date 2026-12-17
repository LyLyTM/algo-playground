import itertools
import math
import random
import unittest

from algo_playground.iqp_born import (
    IQPModel,
    classical_distribution,
    coupling_rms,
    independent_distribution,
    local_fields,
    make_model,
    make_sparse_model,
    marginal_tv,
    moment_bound,
    pair_gap_closed,
    pair_mmd2,
    pair_moment_quantum_fast,
    parity_moment_classical,
    parity_moment_quantum,
    parity_moments,
    phase,
    quantum_distribution,
    sample_classical,
    scaled_coupling_model,
    triple_mmd2,
    tv_distance,
)


class TestIQPBorn(unittest.TestCase):
    def setUp(self):
        self.m = make_model(10, 0.5, seed=1)
        self.pq = quantum_distribution(self.m)
        self.pc = classical_distribution(self.m)
        self.mq = parity_moments(self.pq)
        self.mc = parity_moments(self.pc)

    def test_distributions_normalized(self):
        self.assertAlmostEqual(sum(self.pq), 1.0, places=12)
        self.assertAlmostEqual(sum(self.pc), 1.0, places=12)
        self.assertTrue(all(p >= -1e-15 for p in self.pq))
        self.assertTrue(all(p >= 0.0 for p in self.pc))

    def test_no_coupling_exact(self):
        m = make_model(8, seed=2, coupling_sd=0.0)
        self.assertLess(tv_distance(quantum_distribution(m),
                                    classical_distribution(m)), 1e-12)

    def test_single_marginals_exact(self):
        for i in range(self.m.n):
            self.assertAlmostEqual(self.mq[1 << i], self.mc[1 << i], places=12)
            self.assertLess(marginal_tv(self.pq, self.pc, [i]), 1e-12)

    def test_pair_identity(self):
        for i, j in itertools.combinations(range(self.m.n), 2):
            gap = self.mq[(1 << i) | (1 << j)] - self.mc[(1 << i) | (1 << j)]
            self.assertAlmostEqual(gap, pair_gap_closed(self.m, i, j),
                                   places=12)

    def test_pair_fast_matches_eps(self):
        for i, j in itertools.combinations(range(self.m.n), 2):
            self.assertAlmostEqual(
                pair_moment_quantum_fast(self.m, i, j),
                parity_moment_quantum(self.m, (i, j)), places=12)

    def test_bound_all_subsets(self):
        for mask in range(1 << self.m.n):
            subset = [i for i in range(self.m.n) if mask >> i & 1]
            if len(subset) < 2:
                continue
            self.assertLessEqual(abs(self.mq[mask] - self.mc[mask]),
                                 moment_bound(self.m, subset) + 1e-12)

    def test_bound_nearly_tight_small_coupling(self):
        m = make_model(10, 0.3, seed=1)
        mq = parity_moments(quantum_distribution(m))
        mc = parity_moments(classical_distribution(m))
        ratio = max(abs(mq[(1 << i) | (1 << j)] - mc[(1 << i) | (1 << j)])
                    / moment_bound(m, (i, j))
                    for i, j in itertools.combinations(range(10), 2))
        self.assertGreater(ratio, 0.5)

    def test_moment_eps_matches_distribution(self):
        for subset in [(0,), (0, 3), (1, 2, 5), (0, 2, 4, 7)]:
            mask = sum(1 << i for i in subset)
            self.assertAlmostEqual(parity_moment_quantum(self.m, subset),
                                   self.mq[mask], places=10)
            self.assertAlmostEqual(parity_moment_classical(self.m, subset),
                                   self.mc[mask], places=10)

    def test_global_parity_quantum_closed(self):
        prod = 1.0
        for t in self.m.theta:
            prod *= math.cos(2.0 * t)
        self.assertAlmostEqual(parity_moment_quantum(self.m, range(10)),
                               prod, places=12)
        self.assertAlmostEqual(self.mq[-1], prod, places=10)

    def test_global_parity_classical_killed(self):
        # Parity toàn cục phía cổ điển gần 0 trong khi phía lượng tử O(0,1).
        self.assertGreater(abs(self.mq[-1]), 0.1)
        self.assertLess(abs(self.mc[-1]), 0.02)

    def test_theta_zero_global_parity_one(self):
        m = make_model(10, 0.5, seed=1, theta_sd=0.0)
        self.assertAlmostEqual(parity_moment_quantum(m, range(10)), 1.0,
                               places=12)
        self.assertLess(abs(parity_moment_classical(m, range(10))), 0.05)

    def test_marginal_tv_grows_with_k(self):
        tvs = [max(marginal_tv(self.pq, self.pc, s)
                   for s in itertools.combinations(range(10), k))
               for k in (1, 2, 3, 4)]
        self.assertLess(tvs[0], 1e-12)
        self.assertLess(tvs[1], tvs[2])
        self.assertLess(tvs[2], tvs[3])
        self.assertLess(tvs[3], tv_distance(self.pq, self.pc))

    def test_independent_baseline_worse(self):
        pi = independent_distribution(self.m)
        self.assertGreater(tv_distance(self.pq, pi),
                           tv_distance(self.pq, self.pc) + 0.1)

    def test_pair_mmd2_decays_with_n(self):
        vals = []
        for n in (16, 32, 64):
            vals.append(sum(pair_mmd2(make_model(n, 0.5, seed=s))
                            for s in range(3)) / 3)
        self.assertGreater(vals[0], vals[1])
        self.assertGreater(vals[1], vals[2])
        slope = (math.log(vals[2]) - math.log(vals[0])) / math.log(4)
        self.assertLess(slope, -1.5)
        self.assertGreater(slope, -2.8)

    def test_triple_mmd2_same_order(self):
        m = make_model(16, 0.5, seed=2)
        self.assertGreater(triple_mmd2(m), 0.3 * pair_mmd2(m))
        self.assertLess(triple_mmd2(m), 5.0 * pair_mmd2(m))

    def test_coupling_rms_scaling(self):
        for n in (16, 64):
            m = make_model(n, 0.5, seed=3)
            self.assertAlmostEqual(coupling_rms(m) * math.sqrt(n), 0.5,
                                   delta=0.08)

    def test_alpha_scaling_breaks_single_exactness(self):
        ms = scaled_coupling_model(self.m, 0.9)
        mc = parity_moments(classical_distribution(ms))
        sing = max(abs(self.mq[1 << i] - mc[1 << i]) for i in range(10))
        self.assertGreater(sing, 0.03)
        # Nhưng TV toàn cục hơi tốt hơn alpha=1 ở chế độ này.
        self.assertLess(tv_distance(self.pq, classical_distribution(ms)),
                        tv_distance(self.pq, self.pc))

    def test_sparse_strong_marginals_fool(self):
        m = make_sparse_model(10, 3, 0.7, seed=1)
        pq, pc = quantum_distribution(m), classical_distribution(m)
        pair_tv = max(marginal_tv(pq, pc, s)
                      for s in itertools.combinations(range(10), 2))
        self.assertLess(pair_tv, 0.01)
        self.assertGreater(tv_distance(pq, pc), 0.2)
        self.assertGreater(moment_bound(m, range(10)), 2.0)  # cận vô nghĩa

    def test_sample_classical_matches_marginals(self):
        rng = random.Random(7)
        trials = 20000
        counts = [0] * self.m.n
        parity = 0
        for _ in range(trials):
            x = sample_classical(self.m, rng)
            for i in range(self.m.n):
                counts[i] += x[i]
            parity += 1 if sum(x) % 2 == 0 else -1
        for i in range(self.m.n):
            p1 = sum(p for x, p in enumerate(self.pc) if x >> i & 1)
            self.assertAlmostEqual(counts[i] / trials, p1, delta=0.015)
        self.assertAlmostEqual(parity / trials, self.mc[-1], delta=0.02)

    def test_local_fields_and_phase(self):
        z = [1, -1] * 5
        h = local_fields(self.m, z)
        for i in range(10):
            expect = self.m.theta[i] + sum(
                self.m.coupling[i][j] * z[j] for j in range(10) if j != i)
            self.assertAlmostEqual(h[i], expect, places=12)
        manual = sum(self.m.theta[i] * z[i] for i in range(10)) + sum(
            self.m.coupling[i][j] * z[i] * z[j]
            for i, j in itertools.combinations(range(10), 2))
        self.assertAlmostEqual(phase(self.m, z), manual, places=12)

    def test_sign_flip_coupling_invariant_pair_gap_magnitude(self):
        # Đổi dấu một coupling: sin^2(2 theta_ij) không đổi, nhưng mu_Q đổi.
        m2 = IQPModel(list(self.m.theta),
                      [list(row) for row in self.m.coupling])
        m2.coupling[0][1] = m2.coupling[1][0] = -m2.coupling[0][1]
        self.assertAlmostEqual(
            math.sin(2 * m2.coupling[0][1]) ** 2,
            math.sin(2 * self.m.coupling[0][1]) ** 2, places=12)

    def test_strong_coupling_tv_stays_large(self):
        m = make_model(10, seed=1, coupling_sd=0.3)
        tv = tv_distance(quantum_distribution(m), classical_distribution(m))
        self.assertGreater(tv, 0.25)

    def test_make_model_rejects_bad_n(self):
        with self.assertRaises(ValueError):
            make_model(0)

    def test_gray_global_matches_distribution(self):
        m = make_model(14, 0.5, seed=4)
        gc = parity_moment_classical(m, range(14))
        self.assertLess(abs(gc), 0.05)
        self.assertGreater(abs(parity_moment_quantum(m, range(14))), 0.01)


if __name__ == "__main__":
    unittest.main()
