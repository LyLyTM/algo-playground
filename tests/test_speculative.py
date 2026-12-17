"""Test giải mã suy đoán: phân phối đầu ra chính xác, oracle greedy, FLy."""

import math
import random
import unittest

from algo_playground.speculative import (
    acceptance_rate,
    argmax,
    entropy,
    expected_tokens_per_round,
    make_markov,
    make_noisy_context_model,
    normalized_entropy,
    perturb_distribution,
    random_distribution,
    residual_distribution,
    simulate_greedy,
    simulate_greedy_fn,
    simulate_sampling_iid,
    speculative_output_distribution,
    speculative_round_iid,
    speedup,
    tv_distance,
)


class TestDistributions(unittest.TestCase):
    def test_entropy_known_values(self):
        self.assertAlmostEqual(entropy([1.0, 0.0, 0.0]), 0.0)
        self.assertAlmostEqual(entropy([0.25] * 4), math.log(4))
        self.assertAlmostEqual(normalized_entropy([0.25] * 4), 1.0)
        self.assertAlmostEqual(normalized_entropy([1.0, 0.0]), 0.0)

    def test_acceptance_is_one_minus_tv(self):
        rng = random.Random(3)
        for _ in range(200):
            p = random_distribution(16, rng.uniform(0.3, 2.0), rng)
            q = perturb_distribution(p, rng.uniform(0.0, 2.0), rng)
            self.assertAlmostEqual(
                acceptance_rate(p, q), 1.0 - tv_distance(p, q), places=9
            )
            self.assertTrue(0.0 <= acceptance_rate(p, q) <= 1.0)

    def test_acceptance_extremes(self):
        p = [0.2, 0.3, 0.5]
        self.assertAlmostEqual(acceptance_rate(p, p), 1.0)
        self.assertAlmostEqual(acceptance_rate([1.0, 0.0], [0.0, 1.0]), 0.0)

    def test_residual_distribution(self):
        p, q = [0.5, 0.3, 0.2], [0.2, 0.3, 0.5]
        r = residual_distribution(p, q)
        self.assertAlmostEqual(sum(r), 1.0)
        self.assertAlmostEqual(r[0], 1.0)  # chỉ token 0 thừa xác suất
        self.assertAlmostEqual(r[1], 0.0)
        self.assertAlmostEqual(r[2], 0.0)

    def test_output_distribution_equals_target_exactly(self):
        # Tính chất cốt lõi: liệt kê giải tích, không Monte Carlo.
        rng = random.Random(11)
        for _ in range(300):
            vocab = rng.randint(2, 40)
            p = random_distribution(vocab, rng.uniform(0.2, 3.0), rng)
            q = perturb_distribution(p, rng.uniform(0.0, 3.0), rng)
            out = speculative_output_distribution(p, q)
            for a, b in zip(out, p):
                self.assertAlmostEqual(a, b, places=9)

    def test_output_distribution_disjoint_draft(self):
        p = [0.7, 0.3, 0.0]
        q = [0.0, 0.0, 1.0]  # draft luôn đề xuất token target cấm
        out = speculative_output_distribution(p, q)
        for a, b in zip(out, p):
            self.assertAlmostEqual(a, b, places=12)

    def test_expected_tokens_formula(self):
        self.assertEqual(expected_tokens_per_round(1.0, 8), 9.0)
        self.assertEqual(expected_tokens_per_round(0.0, 8), 1.0)
        self.assertAlmostEqual(expected_tokens_per_round(0.5, 1), 1.5)
        # Đơn điệu theo gamma, chặn trên 1/(1-alpha).
        vals = [expected_tokens_per_round(0.8, g) for g in (1, 2, 4, 8, 16, 64)]
        self.assertEqual(vals, sorted(vals))
        self.assertLess(vals[-1], 1.0 / 0.2 + 1e-9)
        with self.assertRaises(ValueError):
            expected_tokens_per_round(1.5, 4)

    def test_speedup(self):
        self.assertAlmostEqual(speedup(9.0, 8, 0.0), 9.0)
        self.assertAlmostEqual(speedup(9.0, 8, 0.125), 4.5)
        # Draft đắt + gamma lớn có thể chậm hơn tự hồi quy.
        self.assertLess(speedup(1.4, 16, 0.1), 1.0)


class TestSamplingRounds(unittest.TestCase):
    def test_perfect_draft_always_full_block_plus_bonus(self):
        rng = random.Random(5)
        p = random_distribution(32, 0.7, rng)
        for gamma in (1, 4, 8):
            for _ in range(200):
                res = speculative_round_iid(p, list(p), gamma, rng)
                self.assertEqual(len(res.tokens), gamma + 1)
                self.assertTrue(res.bonus)
                self.assertFalse(res.rejected)

    def test_disjoint_draft_rejected_immediately(self):
        p = [0.7, 0.3, 0.0]
        q = [0.0, 0.0, 1.0]
        rng = random.Random(5)
        for _ in range(200):
            res = speculative_round_iid(p, q, 8, rng)
            self.assertEqual(len(res.tokens), 1)
            self.assertTrue(res.rejected)
            self.assertIn(res.tokens[0], (0, 1))  # lấy mẫu lại từ p

    def test_tokens_per_round_matches_theory(self):
        rng = random.Random(42)
        p = random_distribution(64, 0.7, rng)
        q = perturb_distribution(p, 0.7, random.Random(1))
        alpha = acceptance_rate(p, q)
        for gamma in (1, 4, 8):
            stats = simulate_sampling_iid(p, q, gamma, rounds=6000, seed=7)
            self.assertAlmostEqual(
                stats.tokens_per_round,
                expected_tokens_per_round(alpha, gamma),
                delta=0.08,
            )
            self.assertAlmostEqual(stats.draft_accept_rate, alpha, delta=0.03)

    def test_output_frequency_converges_to_target(self):
        rng = random.Random(42)
        p = random_distribution(16, 0.7, rng)
        q = perturb_distribution(p, 1.5, random.Random(2))  # draft tệ
        stats = simulate_sampling_iid(p, q, gamma=4, rounds=20000, seed=9)
        # Draft tệ nhưng đầu ra vẫn là p (sai số chỉ là nhiễu lấy mẫu).
        self.assertLess(stats.output_tv, 0.03)
        self.assertGreater(tv_distance(p, q), 0.3)


class TestGreedyExact(unittest.TestCase):
    def test_exact_greedy_equals_target_rollout_markov(self):
        for seed in range(20):
            rng = random.Random(seed)
            target, draft = make_markov(16, 0.8, 1.0, rng)
            stats = simulate_greedy(target, draft, start=seed % 16, n_tokens=200, gamma=8)
            # Oracle: rollout greedy thuần của target.
            expected, prev = [], seed % 16
            for _ in range(200):
                prev = argmax(target[prev])
                expected.append(prev)
            self.assertEqual(stats.tokens, expected)
            self.assertEqual(stats.off_target_rate, 0.0)
            self.assertEqual(stats.mean_regret, 0.0)

    def test_exact_greedy_equals_target_rollout_noisy_context(self):
        target_fn, draft_fn = make_noisy_context_model(
            32, temperature=0.8, sigma_draft=1.2, sigma_context=0.7, seed=3
        )
        stats = simulate_greedy_fn(target_fn, draft_fn, start=0, n_tokens=300, gamma=8)
        expected, prefix = [], (0,)
        for _ in range(300):
            nxt = argmax(target_fn(prefix))
            expected.append(nxt)
            prefix = (*prefix, nxt)
        self.assertEqual(stats.tokens, expected)

    def test_fly_disabled_equals_exact(self):
        target_fn, draft_fn = make_noisy_context_model(
            32, temperature=0.8, sigma_draft=0.7, sigma_context=0.7, seed=4
        )
        exact = simulate_greedy_fn(target_fn, draft_fn, 0, 300, gamma=8)
        # Ngưỡng entropy > 1: không lệch nào được tạm chấp nhận.
        gated = simulate_greedy_fn(
            target_fn, draft_fn, 0, 300, gamma=8,
            fly_window=4, fly_entropy_threshold=1.1,
        )
        self.assertEqual(gated.tokens, exact.tokens)
        self.assertEqual(gated.tentative_accepted, 0)


class TestFly(unittest.TestCase):
    def _hand_chain(self, second_mismatch: bool):
        """Vocab 3. Từ 0: target nhọn về 1 nhưng draft chọn 2 (entropy
        target cao nhờ đuôi phẳng? dựng tay: p=[0.34,0.36,0.30] argmax 1,
        entropy chuẩn hóa ~0,998). Sau 2: draft và target cùng chọn 0
        (khớp) hoặc draft chọn 1 còn target chọn 0 (lệch thứ hai)."""
        target = [
            [0.34, 0.36, 0.30],   # từ 0: argmax 1, entropy cao
            [0.90, 0.05, 0.05],   # từ 1: argmax 0
            [0.90, 0.05, 0.05],   # từ 2: argmax 0
        ]
        draft = [
            [0.30, 0.34, 0.36],   # từ 0: draft chọn 2 (lệch)
            [0.90, 0.05, 0.05],   # từ 1: chọn 0
            [0.05, 0.90, 0.05] if second_mismatch else [0.90, 0.05, 0.05],
        ]
        return target, draft

    def test_tentative_mismatch_becomes_permanent_without_second(self):
        target, draft = self._hand_chain(second_mismatch=False)
        stats = simulate_greedy(
            target, draft, start=0, n_tokens=3, gamma=2,
            fly_window=2, fly_entropy_threshold=0.5,
        )
        # Vòng 1: draft [2, 0] — 2 lệch tạm, 0 khớp, thưởng argmax từ 0 = 1.
        self.assertEqual(stats.tokens, [2, 0, 1])
        self.assertEqual(stats.tentative_accepted, 1)
        self.assertEqual(stats.permanent_mismatches, 1)
        self.assertEqual(stats.rollbacks, 0)
        self.assertGreater(stats.off_target_rate, 0.0)
        self.assertGreater(stats.mean_regret, 0.0)

    def test_second_mismatch_in_window_rolls_back(self):
        target, draft = self._hand_chain(second_mismatch=True)
        stats = simulate_greedy(
            target, draft, start=0, n_tokens=1, gamma=2,
            fly_window=2, fly_entropy_threshold=0.5,
        )
        # Draft [2, 1]: lệch tạm ở 2, lệch thứ hai ngay sau -> rollback,
        # phát argmax của target tại vị trí đầu = 1.
        self.assertEqual(stats.tokens, [1])
        self.assertEqual(stats.rollbacks, 1)
        self.assertEqual(stats.permanent_mismatches, 0)
        self.assertEqual(stats.off_target_rate, 0.0)

    def test_low_entropy_mismatch_not_tentatively_accepted(self):
        # Target chắc chắn (entropy thấp): lệch bị chặn ngay dù có FLy.
        target = [[0.01, 0.98, 0.01], [0.9, 0.05, 0.05], [0.9, 0.05, 0.05]]
        draft = [[0.01, 0.02, 0.97], [0.9, 0.05, 0.05], [0.9, 0.05, 0.05]]
        stats = simulate_greedy(
            target, draft, start=0, n_tokens=1, gamma=2,
            fly_window=4, fly_entropy_threshold=0.5,
        )
        self.assertEqual(stats.tokens, [1])
        self.assertEqual(stats.tentative_accepted, 0)

    def test_fly_tradeoff_direction(self):
        # Trung bình trên nhiều mô hình: W nhỏ -> nhanh hơn nhưng lệch
        # nhiều hơn; W lớn -> gần chính xác hơn nhưng chậm lại.
        results = {}
        for window in (0, 1, 4):
            tprs, offs = [], []
            for seed in range(6):
                target_fn, draft_fn = make_noisy_context_model(
                    32, temperature=0.8, sigma_draft=0.7,
                    sigma_context=0.7, seed=100 + seed,
                )
                s = simulate_greedy_fn(
                    target_fn, draft_fn, seed % 32, 600, gamma=8,
                    fly_window=window, fly_entropy_threshold=0.5,
                )
                tprs.append(s.tokens_per_round)
                offs.append(s.off_target_rate)
            results[window] = (sum(tprs) / len(tprs), sum(offs) / len(offs))
        self.assertGreater(results[1][0], results[4][0])
        self.assertGreater(results[4][0], results[0][0])
        self.assertGreater(results[1][1], results[4][1])
        self.assertEqual(results[0][1], 0.0)


class TestValidation(unittest.TestCase):
    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            acceptance_rate([0.5, 0.5], [1.0])
        with self.assertRaises(ValueError):
            entropy([])
        with self.assertRaises(ValueError):
            speculative_round_iid([0.5, 0.5], [0.5, 0.5], 0, random.Random(0))
        with self.assertRaises(ValueError):
            simulate_greedy([[0.5, 0.5]], [[0.5, 0.5]], 0, 10)
        with self.assertRaises(ValueError):
            make_noisy_context_model(1, 0.8, 0.7, 0.7)


if __name__ == "__main__":
    unittest.main()
