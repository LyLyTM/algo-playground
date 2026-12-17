import math
import random
import unittest

from algo_playground.delta_memory import (
    MatrixMemory,
    SlotMemory,
    cosine,
    evaluate,
    generate_stream,
    sharpen,
)


def basis(dim, i):
    v = [0.0] * dim
    v[i] = 1.0
    return v


class TestMatrixMemory(unittest.TestCase):
    def test_delta_overwrite_exact_on_orthogonal_keys(self):
        m = MatrixMemory(4, rule="delta")
        m.write(basis(4, 0), 1.0)
        m.write(basis(4, 1), -1.0)
        m.write(basis(4, 0), -1.0)  # ghi đè: bản cũ bị xóa chọn lọc
        self.assertAlmostEqual(m.query(basis(4, 0)), -1.0)
        self.assertAlmostEqual(m.query(basis(4, 1)), -1.0)
        self.assertAlmostEqual(m.query(basis(4, 2)), 0.0)

    def test_additive_overwrite_cancels(self):
        m = MatrixMemory(4, rule="additive")
        m.write(basis(4, 0), 1.0)
        m.write(basis(4, 0), -1.0)
        # Hai bản trái dấu triệt tiêu: đáp án 0, không phải bản mới.
        self.assertAlmostEqual(m.query(basis(4, 0)), 0.0)

    def test_delta_beta_partial_step(self):
        m = MatrixMemory(2, rule="delta", beta=0.5)
        m.write(basis(2, 0), 1.0)
        self.assertAlmostEqual(m.query(basis(2, 0)), 0.5)
        m.write(basis(2, 0), 1.0)
        self.assertAlmostEqual(m.query(basis(2, 0)), 0.75)

    def test_decay_forgets_geometrically(self):
        m = MatrixMemory(2, rule="decay", gamma=0.5)
        m.write(basis(2, 0), 1.0)
        for _ in range(3):
            m.write(basis(2, 1), 1.0)
        self.assertAlmostEqual(m.query(basis(2, 0)), 0.125)

    def test_state_size_constant(self):
        m = MatrixMemory(8, rule="delta")
        rng = random.Random(0)
        for _ in range(1000):
            k = [rng.gauss(0, 1) for _ in range(8)]
            n = math.sqrt(sum(x * x for x in k))
            m.write([x / n for x in k], 1.0)
        self.assertEqual(m.state_floats, 8)
        self.assertEqual(len(m.state), 8)

    def test_invalid_rule(self):
        with self.assertRaises(ValueError):
            MatrixMemory(4, rule="nope")


class TestSharpen(unittest.TestCase):
    def test_power_one_is_identity(self):
        k = [0.6, -0.8, 0.0]
        for a, b in zip(sharpen(k, 1.0), k):
            self.assertAlmostEqual(a, b)

    def test_unit_norm_and_sign_preserved(self):
        rng = random.Random(3)
        for _ in range(50):
            k = [rng.gauss(0, 1) for _ in range(16)]
            n = math.sqrt(sum(x * x for x in k))
            k = [x / n for x in k]
            s = sharpen(k, 5.0)
            self.assertAlmostEqual(math.sqrt(sum(x * x for x in s)), 1.0)
            for a, b in zip(s, k):
                self.assertEqual(a > 0, b > 0)

    def test_sharpen_shrinks_random_cosine(self):
        # Kernel sắc: cosine điển hình giữa khóa độc lập bị đẩy về 0.
        rng = random.Random(7)
        raw, sharp = [], []
        for _ in range(200):
            pair = []
            for _ in range(2):
                k = [rng.gauss(0, 1) for _ in range(64)]
                n = math.sqrt(sum(x * x for x in k))
                pair.append([x / n for x in k])
            raw.append(abs(cosine(pair[0], pair[1])))
            sharp.append(abs(cosine(sharpen(pair[0], 5.0), sharpen(pair[1], 5.0))))
        self.assertLess(sum(sharp) / len(sharp), sum(raw) / len(raw))


class TestSlotMemory(unittest.TestCase):
    def test_overwrite_same_key_and_miss(self):
        m = SlotMemory(2, tau=0.9)
        m.write(basis(3, 0), 1.0)
        m.write(basis(3, 0), -1.0)
        self.assertEqual(m.query(basis(3, 0)), -1.0)
        self.assertEqual(m.overwrites, 1)
        self.assertEqual(m.query(basis(3, 1)), 0.0)  # miss tường minh

    def test_lru_eviction(self):
        m = SlotMemory(2, tau=0.9)
        m.write(basis(3, 0), 1.0)
        m.write(basis(3, 1), 1.0)
        m.query(basis(3, 0))  # chạm khóa 0 -> khóa 1 thành ít dùng nhất
        m.write(basis(3, 2), -1.0)
        self.assertEqual(m.query(basis(3, 1)), 0.0)
        self.assertEqual(m.query(basis(3, 0)), 1.0)
        self.assertEqual(m.evictions, 1)

    def test_tau_merges_or_separates_twins(self):
        parent = basis(2, 0)
        twin = [0.94, math.sqrt(1 - 0.94**2)]  # cos = 0,94
        merged = SlotMemory(4, tau=0.9)
        merged.write(parent, 1.0)
        merged.write(twin, -1.0)  # cos >= tau: ghi đè nhầm slot của gốc
        self.assertEqual(merged.query(parent), -1.0)
        separate = SlotMemory(4, tau=0.99)
        separate.write(parent, 1.0)
        separate.write(twin, -1.0)
        self.assertEqual(separate.query(parent), 1.0)
        self.assertEqual(separate.query(twin), -1.0)


class TestStream(unittest.TestCase):
    def test_deterministic_and_truth_is_last_write(self):
        a = generate_stream(n_keys=64, dim=32, seed=5)
        b = generate_stream(n_keys=64, dim=32, seed=5)
        self.assertEqual(a.writes, b.writes)
        last = {}
        for kid, value in a.writes:
            if kid >= 0:
                last[kid] = value
        self.assertEqual(last, a.truth)
        self.assertEqual(set(a.category), set(a.truth))

    def test_twin_close_and_opposite(self):
        s = generate_stream(n_keys=64, dim=64, twin_noise=0.35, seed=1)
        self.assertTrue(s.twin_of)
        for kid, parent in s.twin_of.items():
            c = cosine(s.keys[kid], s.keys[parent])
            self.assertGreater(c, 0.8)
            self.assertLess(c, 1.0)

    def test_filler_not_queried(self):
        s = generate_stream(n_keys=32, dim=16, filler_writes=100, seed=2)
        self.assertEqual(len(s.truth), 32)
        self.assertTrue(all(kid >= 0 for kid in s.truth))
        self.assertEqual(sum(1 for kid, _ in s.writes if kid < 0), 100)

    def test_slot_oracle_capacity_covers_all(self):
        # Đủ slot + tau cao tách twin: bộ nhớ slot là oracle chính xác.
        s = generate_stream(n_keys=64, dim=64, seed=1)
        report = evaluate(SlotMemory(64, tau=0.99), s)
        self.assertEqual(report.overall, 1.0)

    def test_delta_beats_additive_on_overwritten(self):
        # Tính chất trung tâm, trung bình 10 seed: xóa chọn lọc thắng cộng dồn
        # ở nhóm ghi đè, nhưng trả giá ở nhóm bền vững.
        def mean_acc(rule, **kw):
            acc = {"overwritten": [], "persistent": []}
            for seed in range(1, 11):
                s = generate_stream(n_keys=64, dim=64, seed=seed)
                r = evaluate(MatrixMemory(64, rule=rule, **kw), s)
                for cat in acc:
                    acc[cat].append(r.accuracy[cat])
            return {c: sum(v) / len(v) for c, v in acc.items()}

        additive = mean_acc("additive")
        delta = mean_acc("delta")
        self.assertGreater(delta["overwritten"], additive["overwritten"] + 0.2)
        self.assertLess(delta["persistent"], additive["persistent"])


if __name__ == "__main__":
    unittest.main()
