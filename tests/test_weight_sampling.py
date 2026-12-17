"""Test lấy mẫu không gian trọng số đối chiếu oracle dạng đóng."""

import math
import random
import unittest

from algo_playground.weight_sampling import (
    TENSORS,
    argmax,
    best_temperature,
    cycle_length,
    entropy,
    flip_probability,
    gaussian_top1_exact,
    greedy_sequence,
    joint_distribution_token,
    joint_jsd,
    jsd,
    logits,
    make_model,
    mutual_information,
    pass_at_k,
    perturb,
    position_marginals,
    sequence_probability_token,
    softmax,
    tensor_rms,
    token_sequences,
    top1_distribution_mc,
    weight_sequences,
)


class TestOracles(unittest.TestCase):
    def setUp(self):
        self.model = make_model(seed=7)
        self.z = logits(self.model, 3)

    def test_sigma_zero_is_greedy_exactly(self):
        noisy = perturb(self.model, 0.0, random.Random(0))
        self.assertEqual(logits(noisy, 3), self.z)
        self.assertEqual(greedy_sequence(noisy, 3, 24),
                         greedy_sequence(self.model, 3, 24))

    def test_perturb_does_not_mutate_original(self):
        before = [row[:] for row in self.model.B]
        perturb(self.model, 0.5, random.Random(0))
        self.assertEqual(self.model.B, before)

    def test_relative_noise_scale_per_tensor(self):
        rng = random.Random(0)
        diffs_gain, diffs_b = [], []
        for _ in range(300):
            noisy = perturb(self.model, 0.2, rng)
            diffs_gain += [a - b for a, b in zip(noisy.gain, self.model.gain)]
            diffs_b += [a - b for a, b in zip(noisy.b, self.model.b)]
        def std(xs):
            mu = sum(xs) / len(xs)
            return math.sqrt(sum((x - mu) ** 2 for x in xs) / len(xs))
        self.assertAlmostEqual(std(diffs_gain), 0.2 * tensor_rms(self.model, "gain"),
                               delta=0.01)
        self.assertAlmostEqual(std(diffs_b), 0.2 * tensor_rms(self.model, "b"),
                               delta=0.005)
        # tensor RMS nhỏ bị thang tương đối "tắt tiếng"
        self.assertLess(std(diffs_b), 0.1 * std(diffs_gain))

    def test_softmax_limits(self):
        cold = softmax(self.z, 1e-6)
        self.assertAlmostEqual(cold[argmax(self.z)], 1.0, places=9)
        hot = softmax(self.z, 1e6)
        for p in hot:
            self.assertAlmostEqual(p, 1.0 / len(self.z), delta=1e-5)
        self.assertAlmostEqual(sum(softmax(self.z, 0.7)), 1.0, places=12)

    def test_jsd_properties(self):
        p = softmax(self.z, 0.7)
        self.assertAlmostEqual(jsd(p, p), 0.0, places=12)
        self.assertAlmostEqual(jsd([1.0, 0.0], [0.0, 1.0]), math.log(2), places=12)
        q = softmax(self.z, 1.3)
        self.assertAlmostEqual(jsd(p, q), jsd(q, p), places=12)

    def test_gaussian_top1_exact_vs_mc(self):
        s = 0.7
        exact = gaussian_top1_exact(self.z, s)
        self.assertAlmostEqual(sum(exact), 1.0, places=9)
        rng = random.Random(0)
        counts = [0] * len(self.z)
        n = 30000
        for _ in range(n):
            counts[argmax([v + rng.gauss(0.0, s) for v in self.z])] += 1
        mc = [c / n for c in counts]
        self.assertLess(max(abs(a - b) for a, b in zip(exact, mc)), 0.01)

    def test_gaussian_top1_limits(self):
        cold = gaussian_top1_exact(self.z, 1e-9)
        self.assertEqual(cold[argmax(self.z)], 1.0)
        hot = gaussian_top1_exact(self.z, 100.0)
        for p in hot:
            self.assertAlmostEqual(p, 1.0 / len(self.z), delta=0.01)

    def test_gumbel_noise_is_softmax_exactly(self):
        rng = random.Random(0)
        counts = [0] * len(self.z)
        n = 30000
        for _ in range(n):
            counts[argmax([v - 0.66 * math.log(-math.log(rng.random()))
                           for v in self.z])] += 1
        mc = [c / n for c in counts]
        self.assertLess(max(abs(a - b) for a, b in zip(mc, softmax(self.z, 0.66))),
                        0.01)

    def test_flip_probability_tail_is_super_exponential(self):
        self.assertAlmostEqual(flip_probability(0.0, 0.5), 0.5, places=12)
        self.assertGreater(flip_probability(1.0, 0.5), flip_probability(2.0, 0.5))
        # khớp nhiệt độ ở gap nhỏ thì đuôi Gaussian mỏng hơn exp(-gap/T) rất nhiều
        self.assertLess(flip_probability(3.0, 0.5), 1e-4)
        self.assertGreater(math.exp(-3.0), 0.04)

    def test_best_temperature_recovers_softmax(self):
        p = softmax(self.z, 0.83)
        t, j = best_temperature(p, self.z)
        self.assertAlmostEqual(t, 0.83, delta=0.01)
        self.assertLess(j, 1e-9)

    def test_pass_at_k(self):
        self.assertAlmostEqual(pass_at_k(0.0, 16), 0.0)
        self.assertAlmostEqual(pass_at_k(1.0, 16), 1.0)
        self.assertAlmostEqual(pass_at_k(0.5, 2), 0.75)


class TestWeightSamplingBehaviour(unittest.TestCase):
    def setUp(self):
        self.model = make_model(seed=7)
        self.z = logits(self.model, 3)

    def test_temperature_equivalent_grows_with_sigma(self):
        temps = []
        for sigma in (0.1, 0.35, 0.8):
            p = top1_distribution_mc(self.model, 3, sigma, 3000, random.Random(1))
            t, j = best_temperature(p, self.z)
            temps.append(t)
            self.assertLess(j, 0.02)  # biên khớp nhiệt độ rất tốt
        self.assertLess(temps[0], temps[1])
        self.assertLess(temps[1], temps[2])

    def test_small_sigma_keeps_greedy_token(self):
        p = top1_distribution_mc(self.model, 3, 0.02, 2000, random.Random(1))
        self.assertGreater(p[argmax(self.z)], 0.95)

    def test_gain_only_recovers_much_of_diversity(self):
        full = top1_distribution_mc(self.model, 3, 0.2, 3000, random.Random(2))
        gain = top1_distribution_mc(self.model, 3, 0.2, 3000, random.Random(2),
                                    tensors=("gain",))
        self.assertGreater(entropy(gain), 0.4 * entropy(full))
        self.assertLess(self.model.param_count(("gain",)) / self.model.param_count(),
                        0.03)

    def test_small_rms_tensor_alone_does_nothing_relative(self):
        p = top1_distribution_mc(self.model, 3, 0.2, 1000, random.Random(2),
                                 tensors=("b",))
        self.assertGreater(p[argmax(self.z)], 0.99)

    def test_absolute_mode_is_hotter_than_relative(self):
        rel = top1_distribution_mc(self.model, 3, 0.1, 2000, random.Random(5),
                                   mode="relative")
        absol = top1_distribution_mc(self.model, 3, 0.1, 2000, random.Random(5),
                                     mode="absolute")
        self.assertGreater(entropy(absol), entropy(rel) + 0.15)

    def test_fixed_model_sequence_is_deterministic_and_cycles(self):
        a = weight_sequences(self.model, 3, 48, 0.35, 5, random.Random(3))
        b = weight_sequences(self.model, 3, 48, 0.35, 5, random.Random(3))
        self.assertEqual(a, b)
        for seq in a:
            self.assertGreater(cycle_length(seq), 0)
            self.assertLessEqual(cycle_length(seq), self.model.vocab)

    def test_resampling_breaks_coherence(self):
        fixed = weight_sequences(self.model, 3, 24, 0.35, 300, random.Random(3))
        resampled = weight_sequences(self.model, 3, 24, 0.35, 300,
                                     random.Random(3), resample=True)
        self.assertLess(len(set(fixed)), len(set(resampled)))
        self.assertGreater(
            mutual_information(fixed, 0, 12, self.model.vocab),
            mutual_information(resampled, 0, 12, self.model.vocab) + 0.2)

    def test_marginals_match_but_joint_does_not(self):
        small = make_model(seed=11, vocab=6, dim=8, hidden=16)
        seqs = weight_sequences(small, 1, 4, 0.35, 12000, random.Random(4))
        counts = {}
        for seq in seqs:
            counts[seq] = counts.get(seq, 0) + 1
        p_weight = {k: v / len(seqs) for k, v in counts.items()}
        t, marginal_jsd = best_temperature(position_marginals(seqs, 6)[0],
                                           logits(small, 1))
        p_token = joint_distribution_token(small, 1, 4, t)
        self.assertLess(marginal_jsd, 0.02)
        self.assertGreater(joint_jsd(p_weight, p_token), 0.2)
        self.assertLess(len(p_weight), len(p_token) // 2)

    def test_greedy_sequence_preserved_far_better_than_token_sampling(self):
        target = greedy_sequence(self.model, 3, 8)
        seqs = weight_sequences(self.model, 3, 8, 0.35, 2000, random.Random(6))
        frac = sum(1 for s in seqs if s == target) / len(seqs)
        token_prob = sequence_probability_token(self.model, 3, target, 0.66)
        self.assertGreater(frac, 10 * token_prob)

    def test_incoherent_target_unreachable_by_weight_sampling(self):
        target = (0, 1, 2, 3, 4, 5, 6, 7)
        seqs = weight_sequences(self.model, 3, 8, 0.35, 2000, random.Random(6))
        self.assertEqual(sum(1 for s in seqs if s == target), 0)
        self.assertGreater(
            sequence_probability_token(self.model, 3, target, 0.66), 0.0)

    def test_sequence_probability_token_single_step(self):
        p = softmax(self.z, 0.66)
        for tok in range(self.model.vocab):
            self.assertAlmostEqual(
                sequence_probability_token(self.model, 3, (tok,), 0.66), p[tok])


if __name__ == "__main__":
    unittest.main()
