import random
import unittest

from algo_playground.csd_quant import (
    csd_value,
    csd_weight,
    is_canonical,
    metrics,
    quantize_digit_budget,
    quantize_power_of_two,
    quantize_ternary,
    quantize_uniform,
    to_csd,
)


def make_weights(rows=48, cols=48, seed=7, outliers=0.01):
    rng = random.Random(seed)
    w = [[rng.gauss(0, 1) for _ in range(cols)] for _ in range(rows)]
    for _ in range(int(rows * cols * outliers)):
        w[rng.randrange(rows)][rng.randrange(cols)] *= 6
    return w


class TestCSD(unittest.TestCase):
    def test_roundtrip_and_canonical(self):
        for n in range(-5000, 5001):
            digits = to_csd(n)
            self.assertEqual(csd_value(digits), n)
            self.assertTrue(is_canonical(digits), n)
            self.assertTrue(all(d in (-1, 0, 1) for d in digits))

    def test_minimal_weight_bruteforce(self):
        # oracle: duyệt mọi biểu diễn signed-digit tới 2^9 cho |n| nhỏ
        def brute_min_weight(n):
            best = 99
            for mask in range(3 ** 8):
                x, total, weight = mask, 0, 0
                for i in range(8):
                    d = x % 3 - 1
                    x //= 3
                    total += d * (1 << i)
                    weight += d != 0
                if total == n:
                    best = min(best, weight)
            return best

        for n in range(-100, 101):
            self.assertEqual(csd_weight(n), brute_min_weight(n), n)

    def test_known_values(self):
        self.assertEqual(csd_weight(0), 0)
        self.assertEqual(csd_weight(7), 2)    # 8 - 1
        self.assertEqual(csd_weight(127), 2)  # 128 - 1
        self.assertEqual(csd_weight(85), 4)   # 1010101
        self.assertLessEqual(
            max(csd_weight(n) for n in range(-127, 128)), 4
        )


class TestQuantize(unittest.TestCase):
    def setUp(self):
        self.w = make_weights()

    def test_lambda_zero_equals_uniform_int8(self):
        a = quantize_uniform(self.w, bits=8)
        b = quantize_digit_budget(self.w, lam=0.0)
        self.assertEqual(a.levels, b.levels)
        self.assertEqual(a.scales, b.scales)

    def test_lambda_trades_digits_for_mse_monotonically(self):
        prev_digits, prev_mse = float("inf"), -1.0
        for lam in (0.0, 0.01, 0.05, 0.2, 1.0, 5.0, 50.0):
            m = metrics(self.w, quantize_digit_budget(self.w, lam=lam))
            self.assertLessEqual(m.digits_per_weight, prev_digits + 1e-9)
            self.assertGreaterEqual(m.mse, prev_mse - 1e-12)
            prev_digits, prev_mse = m.digits_per_weight, m.mse

    def test_huge_lambda_collapses_to_at_most_one_digit(self):
        m = metrics(self.w, quantize_digit_budget(self.w, lam=1e6))
        self.assertLessEqual(m.digits_per_weight, 1.0)

    def test_digit_budget_beats_int4_at_similar_digits(self):
        # quét lambda, lấy điểm digit gần int4 nhất: MSE phải thấp hơn int4
        int4 = metrics(self.w, quantize_uniform(self.w, bits=4))
        best = None
        for lam in (0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5):
            m = metrics(self.w, quantize_digit_budget(self.w, lam=lam))
            if best is None or abs(m.digits_per_weight - int4.digits_per_weight) < abs(
                best.digits_per_weight - int4.digits_per_weight
            ):
                best = m
        self.assertLess(best.mse, int4.mse)

    def test_sensitivity_protects_important_columns(self):
        # nửa cột đầu nhạy cảm gấp 100 lần: ở cùng lambda, sai số có
        # trọng số độ nhạy phải thấp hơn bản không biết độ nhạy
        cols = len(self.w[0])
        sens = [100.0 if j < cols // 2 else 1.0 for j in range(cols)]
        plain = quantize_digit_budget(self.w, lam=0.2)
        aware = quantize_digit_budget(self.w, lam=0.2, col_sensitivity=sens)
        self.assertLess(
            metrics(self.w, aware, sens).mse,
            metrics(self.w, plain, sens).mse,
        )
        # cột nhạy cảm giữ nhiều digit hơn cột thường
        def avg_digits(res, js):
            vals = [csd_weight(res.levels[i][j]) for i in range(len(self.w)) for j in js]
            return sum(vals) / len(vals)

        self.assertGreater(
            avg_digits(aware, range(cols // 2)),
            avg_digits(aware, range(cols // 2, cols)),
        )

    def test_extremes_have_at_most_one_digit(self):
        for res in (quantize_ternary(self.w), quantize_power_of_two(self.w)):
            m = metrics(self.w, res)
            self.assertLessEqual(m.digits_per_weight, 1.0)
            self.assertEqual(m.add_ops_per_weight, 0.0)

    def test_int8_digits_below_binary_popcount(self):
        # CSD không bao giờ tệ hơn popcount nhị phân của |q|
        res = quantize_uniform(self.w, bits=8)
        csd = sum(csd_weight(q) for row in res.levels for q in row)
        pop = sum(bin(abs(q)).count("1") for row in res.levels for q in row)
        self.assertLess(csd, pop)

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            quantize_digit_budget(self.w, lam=-1)
        with self.assertRaises(ValueError):
            quantize_digit_budget(self.w, lam=0.1, col_sensitivity=[1.0])
        with self.assertRaises(ValueError):
            quantize_uniform(self.w, bits=1)
        with self.assertRaises(ValueError):
            csd_value([2])


if __name__ == "__main__":
    unittest.main()
