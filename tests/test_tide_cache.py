"""Test TideCache (arXiv:2612.26137): oracle hợp thành quay, dạng đóng lỗi
pha, rephase chính xác khi không trôi nội dung, hỗ trợ trôi hữu hạn."""

import math
import random
import unittest

from algo_playground.tide_cache import (
    Edit, Scene, apply_edit, make_insert, phase_error_sq, repeated_rephase_error,
    rope_thetas, rotate,
)


def small(**kw):
    kw.setdefault("n", 32)
    kw.setdefault("dim", 16)
    return Scene(**kw)


class TestRoPEAlgebra(unittest.TestCase):
    def test_thetas_standard(self):
        th = rope_thetas(32, 10000.0)
        self.assertEqual(th[0], 1.0)
        self.assertAlmostEqual(th[-1], 10000.0 ** (-30 / 32), places=12)
        self.assertTrue(all(a > b for a, b in zip(th, th[1:])))

    def test_odd_dim_rejected(self):
        with self.assertRaises(ValueError):
            rope_thetas(15)

    def test_rephase_composition_identity(self):
        # R_{p+d} k = R_d (R_p k): quay lại pha cache khớp quay trực tiếp
        rng = random.Random(1)
        th = rope_thetas(32)
        k = [rng.gauss(0, 1) for _ in range(32)]
        for p, d in [(0, 1), (17, 4), (63, -3), (5, 12)]:
            direct = rotate(k, p + d, th)
            via = rotate(rotate(k, p, th), d, th)
            err = max(abs(a - b) for a, b in zip(direct, via))
            self.assertLess(err, 1e-12)

    def test_zero_delta_identity(self):
        th = rope_thetas(16)
        k = [float(i) for i in range(16)]
        self.assertEqual(rotate(k, 0, th), k)

    def test_rotate_preserves_norm(self):
        rng = random.Random(2)
        th = rope_thetas(32)
        k = [rng.gauss(0, 1) for _ in range(32)]
        r = rotate(k, 37, th)
        self.assertAlmostEqual(sum(v * v for v in k),
                               sum(v * v for v in r), places=10)

    def test_phase_error_closed_form(self):
        rng = random.Random(3)
        th = rope_thetas(32)
        k = [rng.gauss(0, 1) for _ in range(32)]
        for d in (1, 3, 6, -4, 12):
            num = sum((a - b) ** 2 for a, b in zip(rotate(k, d, th), k))
            self.assertAlmostEqual(num, phase_error_sq(k, d, th), places=10)

    def test_phase_error_aliasing(self):
        # cặp tần số cao nhất theta=1: lỗi ~|sin(d/2)|, đỉnh d=3, hõm d=6
        th = [1.0]
        k = [1.0, 0.0]
        errs = [math.sqrt(phase_error_sq(k, d, th)) for d in range(1, 14)]
        self.assertEqual(max(range(1, 14), key=lambda d: errs[d - 1]), 3)
        self.assertLess(errs[5], 0.3)          # d=6 gần 2*pi
        self.assertGreater(errs[2], 1.99)      # d=3 gần pi: lỗi ~2|k|

    def test_relative_position_invariance(self):
        # logit RoPE chỉ phụ thuộc hiệu vị trí khi nội dung cố định
        rng = random.Random(4)
        th = rope_thetas(32)
        q = [rng.gauss(0, 1) for _ in range(32)]
        k = [rng.gauss(0, 1) for _ in range(32)]
        for i, j, shift in [(10, 3, 5), (40, 40, 7), (3, 10, 2)]:
            a = sum(u * v for u, v in zip(rotate(q, i, th), rotate(k, j, th)))
            b = sum(u * v for u, v in
                    zip(rotate(q, i + shift, th), rotate(k, j + shift, th)))
            self.assertAlmostEqual(a, b, places=10)


class TestPolicies(unittest.TestCase):
    def test_rephase_exact_without_drift(self):
        sc = small(gamma=0.0)
        for m in (1, 4, 12):
            r = apply_edit(sc, make_insert(sc, 16, m), "rephase")
            self.assertLess(r["out_rms"], 1e-12)
            self.assertLess(r["key_rms"], 1e-12)

    def test_rephase_exact_deletion_without_drift(self):
        sc = small(gamma=0.0)
        r = apply_edit(sc, Edit(16, -4), "rephase")
        self.assertLess(r["out_rms"], 1e-12)

    def test_stale_wrong_without_drift(self):
        sc = small(gamma=0.0)
        r = apply_edit(sc, make_insert(sc, 16, 4), "stale")
        self.assertGreater(r["key_rms"], 0.2)
        self.assertGreater(r["out_rms"], 0.03)

    def test_append_only_stale_is_exact_without_drift(self):
        # sửa ở cuối chuỗi: không token nào dịch vị trí, cache chuẩn đúng
        sc = small(gamma=0.0)
        r = apply_edit(sc, make_insert(sc, 32, 4), "stale")
        self.assertLess(r["out_rms"], 1e-12)

    def test_edit_at_start_shifts_everything(self):
        sc = small(gamma=0.0)
        start = apply_edit(sc, make_insert(sc, 0, 4), "stale")["key_rms"]
        mid = apply_edit(sc, make_insert(sc, 16, 4), "stale")["key_rms"]
        self.assertGreater(start, mid)

    def test_value_has_no_phase(self):
        # V không mang RoPE: lỗi V của stale = lỗi V của rephase (thuần trôi)
        sc = small(gamma=0.5)
        e = make_insert(sc, 16, 4)
        self.assertAlmostEqual(apply_edit(sc, e, "stale")["val_rms"],
                               apply_edit(sc, e, "rephase")["val_rms"],
                               places=12)
        self.assertGreater(apply_edit(sc, e, "stale")["key_rms"],
                           5 * apply_edit(sc, e, "rephase")["key_rms"])

    def test_drift_floor_grows_with_gamma(self):
        outs = []
        for g in (0.0, 0.25, 0.5, 1.0, 2.0):
            sc = small(gamma=g)
            outs.append(apply_edit(sc, make_insert(sc, 16, 4),
                                   "rephase")["out_rms"])
        self.assertTrue(all(a < b for a, b in zip(outs, outs[1:])))

    def test_wrong_delta_hat(self):
        # ước lượng dịch sai 1 = không sửa; sai dấu = tệ hơn stale
        sc = small(gamma=0.0)
        e = make_insert(sc, 16, 1)
        stale = apply_edit(sc, e, "stale")["key_rms"]
        over = apply_edit(sc, e, "rephase", delta_hat=2)["key_rms"]
        neg = apply_edit(sc, e, "rephase", delta_hat=-1)["key_rms"]
        self.assertAlmostEqual(over, stale, places=9)
        self.assertGreater(neg, stale)

    def test_full_policy_is_oracle(self):
        sc = small(gamma=0.5)
        r = apply_edit(sc, make_insert(sc, 16, 4), "full")
        self.assertEqual(r["out_rms"], 0.0)
        self.assertEqual(r["flops"], r["full_flops"])

    def test_rephase_cheaper_than_full(self):
        sc = Scene(gamma=0.5)
        r = apply_edit(sc, make_insert(sc, 32, 4), "rephase")
        self.assertGreater(r["full_flops"] / r["flops"], 10)


class TestRefresh(unittest.TestCase):
    def test_drift_support_is_finite(self):
        # trôi chỉ chạm token trong bán kính R quanh điểm sửa, hai phía
        sc = Scene(gamma=0.5, radius=4)
        e = make_insert(sc, 32, 4)
        new_seq = sc.x[:32] + e.new_tokens + sc.x[32:]
        old_h, new_h = sc.representations(sc.x), sc.representations(new_seq)
        for i in range(68):
            if 32 <= i < 36:
                continue
            old_i = i if i < 32 else i - 4
            drift = max(abs(new_h[i][t] - old_h[old_i][t]) for t in range(32))
            if 28 <= i < 40:
                self.assertGreater(drift, 0)
            else:
                self.assertEqual(drift, 0.0)

    def test_refresh_drift_ranking_reaches_exact(self):
        sc = Scene(gamma=0.5, radius=4)
        e = make_insert(sc, 32, 4)
        r = apply_edit(sc, e, "rephase", refresh_frac=0.15,
                       refresh_mode="drift")
        self.assertLess(r["out_rms"], 1e-12)

    def test_refresh_near_beats_random(self):
        sc = Scene(gamma=0.5, radius=4)
        outs = {}
        for mode in ("drift", "near", "random"):
            vals = [apply_edit(sc, make_insert(sc, p, 4, seed=10 + s),
                               "rephase", refresh_frac=0.1,
                               refresh_mode=mode, seed=s)["out_rms"]
                    for p in (16, 32, 48) for s in range(2)]
            outs[mode] = sum(vals) / len(vals)
        self.assertLess(outs["drift"], outs["near"])
        self.assertLess(outs["near"], outs["random"])

    def test_global_context_defeats_refresh(self):
        # ngữ cảnh toàn cục: mọi token trôi, refresh 25% không cứu nổi
        sc = Scene(gamma=0.5, radius=64)
        e = make_insert(sc, 32, 4)
        base = apply_edit(sc, e, "rephase")["out_rms"]
        r = apply_edit(sc, e, "rephase", refresh_frac=0.25,
                       refresh_mode="drift")["out_rms"]
        self.assertGreater(r, 0.5 * base)


class TestRepeatedRephase(unittest.TestCase):
    def test_float_rephase_accumulates_nothing(self):
        self.assertLess(repeated_rephase_error(steps=200), 1e-12)

    def test_requantize_accumulates_catastrophically(self):
        req = repeated_rephase_error(steps=200, quantize_bits=8,
                                     requantize=True)
        master = repeated_rephase_error(steps=200, quantize_bits=8,
                                        requantize=False)
        self.assertGreater(req, 20 * master)

    def test_master_copy_error_bounded_by_quantization(self):
        e1 = repeated_rephase_error(steps=1, quantize_bits=8, requantize=False)
        e200 = repeated_rephase_error(steps=200, quantize_bits=8,
                                      requantize=False)
        self.assertLess(e200, 3 * e1)


if __name__ == "__main__":
    unittest.main()
