"""Test micro-saccadic forensics (arXiv:2612.26024): oracle đẳng thức đạo hàm bậc hai."""

import math
import random
import unittest

from algo_playground.saccade_forensics import (
    BOX_KERNEL,
    DEFAULT_TEX,
    GAUSS_KERNEL,
    IDENTITY_KERNEL,
    aligned_disagreement,
    apply_edit,
    auc,
    best_f1,
    collect_scores,
    conv2d_wrap,
    deviation_scores,
    disagreement_from_field,
    encode,
    f1_at,
    feature_field,
    gauss_blur,
    make_texture,
    natural_reference,
    second_difference,
    shift_image,
    sinusoid,
    sinusoid_response_factor,
    window_stats,
)

RECT = (16, 16, 48, 48)


def max_abs(field):
    return max(abs(v) for row in field for v in row)


def field_err(a, b):
    return max(abs(a[y][x] - b[y][x])
               for y in range(len(a)) for x in range(len(a[0])))


class TestIdentity(unittest.TestCase):
    def test_aligned_response_is_second_derivative(self):
        img = make_texture(seed=1)
        g = feature_field(img)
        _, Ds = disagreement_from_field(g)
        for d, direction in enumerate(((0, 1), (1, 0))):
            self.assertLess(field_err(Ds[d], second_difference(g, direction)),
                            1e-12)

    def test_fast_path_matches_shift_and_encode(self):
        img = make_texture(seed=2)
        for kernel in (IDENTITY_KERNEL, GAUSS_KERNEL):
            _, fast = disagreement_from_field(feature_field(img, kernel))
            _, ref = aligned_disagreement(img, kernel)
            for d in range(2):
                self.assertLess(field_err(fast[d], ref[d]), 1e-12)

    def test_sinusoid_factor(self):
        kx, ky = 2 * math.pi * 7 / 64, -2 * math.pi * 4 / 64  # tuần hoàn trên lưới
        img = sinusoid(64, 64, kx, ky, amp=2.0, phase=0.3)
        f0, Ds = disagreement_from_field(feature_field(img))
        for y in range(32):
            for x in range(32):
                self.assertAlmostEqual(
                    Ds[0][y][x], sinusoid_response_factor(kx) * f0[y][x],
                    places=10)
                self.assertAlmostEqual(
                    Ds[1][y][x], sinusoid_response_factor(ky) * f0[y][x],
                    places=10)

    def test_even_shift_and_stride1_are_blind(self):
        img = make_texture(seed=3)
        g = feature_field(img)
        for shift in (0, 2, 4):
            _, Ds = disagreement_from_field(g, shift=shift)
            self.assertLess(max_abs(Ds[0]), 1e-12)
        _, Ds = disagreement_from_field(g, stride=1)
        self.assertLess(max_abs(Ds[0]), 1e-12)

    def test_odd_shifts_identical_at_stride2(self):
        img = make_texture(seed=4)
        g = feature_field(img)
        _, d1 = disagreement_from_field(g, shift=1)
        _, d3 = disagreement_from_field(g, shift=3)
        self.assertLess(field_err(d1[0], d3[0]), 1e-12)
        self.assertGreater(max_abs(d1[0]), 0.1)

    def test_one_sided_three_frames_equal_symmetric(self):
        # Chỉ dịch +x rồi nội suy hai ô lưới kề = trung bình ±x (encoder tuyến tính)
        img = make_texture(seed=5)
        f0 = encode(img, IDENTITY_KERNEL, 2, 0, 0)
        fp = encode(img, IDENTITY_KERNEL, 2, 0, 1)
        _, Ds = disagreement_from_field(feature_field(img))
        for y in range(32):
            for x in range(32):
                one_sided = f0[y][x] - (fp[y][x] + fp[y][(x + 1) % 32]) / 2.0
                self.assertAlmostEqual(one_sided, Ds[0][y][x], places=12)

    def test_diagonal_response(self):
        # Căn chỉnh chéo nội suy song tuyến trung bình 4 góc chéo của g,
        # không phải hiệu bậc hai chéo: hệ số sinusoid 1-cos kx*cos ky.
        kx, ky = 2 * math.pi * 7 / 64, 2 * math.pi * 5 / 64
        img = sinusoid(64, 64, kx, ky, amp=1.3, phase=0.1)
        f0, Ds = disagreement_from_field(feature_field(img),
                                         directions=((1, 1),))
        factor = 1.0 - math.cos(kx) * math.cos(ky)
        for y in range(32):
            for x in range(32):
                self.assertAlmostEqual(Ds[0][y][x], factor * f0[y][x],
                                       places=10)
        g = feature_field(make_texture(seed=6))
        _, Ds = disagreement_from_field(g, directions=((1, 1),))
        self.assertGreater(field_err(Ds[0], second_difference(g, (1, 1))),
                           0.01)

    def test_activation_breaks_identity(self):
        img = make_texture(seed=7)
        g_lin = feature_field(img)
        _, d_lin = disagreement_from_field(g_lin)
        g_act = feature_field(img, activation=math.tanh)
        _, d_act = disagreement_from_field(g_act)
        # Đáp ứng tanh không còn là hiệu bậc hai của trường tuyến tính
        self.assertGreater(field_err(d_act[0], d_lin[0]), 0.01)
        # nhưng vẫn là hiệu bậc hai của trường đã kích hoạt (kích hoạt điểm)
        self.assertLess(
            field_err(d_act[0], second_difference(g_act, (0, 1))), 1e-12)

    def test_kernel_scaling_invariance(self):
        img = make_texture(seed=8)
        scaled = [[3.0 * v for v in row] for row in GAUSS_KERNEL]
        a = window_stats(img, kernel=GAUSS_KERNEL)
        b = window_stats(img, kernel=scaled)
        for k in ("R", "AL", "Rg", "RES", "R2"):
            self.assertLess(field_err(a[k], b[k]), 1e-9)
        self.assertAlmostEqual(b["E"][10][10] / a["E"][10][10], 3.0, places=9)

    def test_box_kernel_null(self):
        # Kernel hộp 3 có điểm không phổ tại k=2pi/3: sóng đó bị xóa khỏi g
        img = sinusoid(63, 63, 2.0 * math.pi / 3.0, 0.0)
        g = feature_field(img, BOX_KERNEL)
        self.assertLess(max_abs(g), 1e-9)


class TestStatsOracles(unittest.TestCase):
    def test_sinusoid_stats_closed_form(self):
        kx, ky = 0.6, 0.45
        img = sinusoid(128, 128, kx, ky, amp=1.7, phase=0.2)
        st = window_stats(img, radius=6)
        fx, fy = sinusoid_response_factor(kx), sinusoid_response_factor(ky)
        # điểm giữa cửa sổ lớn: AL=(fx+fy)/2, R=sqrt(fx^2+fy^2),
        # Rg^2=(fx^2+fy^2)/(sin^2 kx+sin^2 ky), RES=|fx-fy|/2... qua hồi quy
        y = x = 32
        self.assertAlmostEqual(st["AL"][y][x], (fx + fy) / 2.0, delta=0.01)
        self.assertAlmostEqual(st["R"][y][x], math.hypot(fx, fy), delta=0.01)
        self.assertAlmostEqual(
            st["Rg"][y][x],
            math.hypot(fx, fy) / math.hypot(math.sin(kx), math.sin(ky)),
            delta=0.01)

    def test_white_noise_stats(self):
        rng = random.Random(11)
        img = [[rng.gauss(0.0, 1.0) for _ in range(128)] for _ in range(128)]
        st = window_stats(img, radius=6)
        vals = {k: [st[k][y][x] for y in range(10, 54) for x in range(10, 54)]
                for k in ("R", "AL", "Rg", "RES")}
        med = {k: sorted(v)[len(v) // 2] for k, v in vals.items()}
        # nhiễu trắng: R=Rg=sqrt(3), AL=1, RES=1 (kỳ vọng giải tích)
        self.assertAlmostEqual(med["R"], math.sqrt(3.0), delta=0.08)
        self.assertAlmostEqual(med["Rg"], math.sqrt(3.0), delta=0.08)
        self.assertAlmostEqual(med["AL"], 1.0, delta=0.08)
        self.assertAlmostEqual(med["RES"], 1.0, delta=0.08)

    def test_stripes_blind_direction(self):
        # Sóng chỉ biến thiên theo x: bất đồng hướng y đúng bằng 0
        img = sinusoid(64, 64, 0.8, 0.0)
        _, Ds = disagreement_from_field(feature_field(img))
        self.assertGreater(max_abs(Ds[0]), 0.1)
        self.assertLess(max_abs(Ds[1]), 1e-12)

    def test_checkerboard_invisible_static(self):
        # Thành phần Nyquist cos(pi x): lưới stride 2 lấy mẫu hằng số,
        # khung tĩnh không thấy, bất đồng probing cực đại
        img = [[math.cos(math.pi * x) for x in range(64)] for _ in range(64)]
        f0, Ds = disagreement_from_field(feature_field(img))
        self.assertLess(max(max(row) - min(row) for row in f0), 1e-12)
        self.assertAlmostEqual(max_abs(Ds[0]), 2.0, places=10)


class TestEdits(unittest.TestCase):
    def test_edit_only_inside_rect(self):
        img = make_texture(seed=12)
        for kind in ("blur", "noise", "quantize", "contrast", "phase"):
            ed = apply_edit(img, kind, RECT, seed=1)
            for y in range(64):
                for x in range(64):
                    if not (RECT[0] <= y < RECT[2] and RECT[1] <= x < RECT[3]):
                        self.assertEqual(ed[y][x], img[y][x])

    def test_quantize_levels_and_pixelate_blocks(self):
        img = make_texture(seed=13)
        ed = apply_edit(img, "quantize", RECT, step=0.8)
        for y in range(RECT[0], RECT[2]):
            for x in range(RECT[1], RECT[3]):
                self.assertAlmostEqual(ed[y][x] / 0.8, round(ed[y][x] / 0.8),
                                       places=9)
        ed = apply_edit(img, "pixelate", RECT, factor=2)
        self.assertEqual(ed[20][20], ed[21][21])
        self.assertEqual(ed[20][20], img[20][20])

    def test_contrast_and_phase_preserve_curvature_stats(self):
        # Trong lòng vùng sửa, R/AL/Rg bất biến dưới contrast và dịch pha
        img = make_texture(seed=14)
        base = window_stats(img)
        st = window_stats(apply_edit(img, "contrast", RECT))
        for k in ("R", "AL", "Rg"):
            self.assertLess(abs(st[k][16][16] - base[k][16][16]), 1e-9, k)
        # Dịch pha đúng một ô lưới (2px): trường thống kê dịch theo nguyên ô
        st = window_stats(apply_edit(img, "phase", RECT, dy=2))
        for k in ("R", "AL", "Rg"):
            self.assertLess(abs(st[k][16][16] - base[k][15][16]), 1e-9, k)

    def test_blur_lowers_alpha_noise_raises_r(self):
        img = make_texture(seed=15)
        base = window_stats(img)
        blur = window_stats(apply_edit(img, "blur", RECT))
        noise = window_stats(apply_edit(img, "noise", RECT, seed=2))
        self.assertLess(blur["AL"][16][16], base["AL"][16][16])
        self.assertGreater(noise["R"][16][16], base["R"][16][16])

    def test_unknown_edit_rejected(self):
        with self.assertRaises(ValueError):
            apply_edit(make_texture(seed=16), "magic", RECT)


class TestScoring(unittest.TestCase):
    def test_auc_oracles(self):
        self.assertEqual(auc([3, 2, 1, 0], [1, 1, 0, 0]), 1.0)
        self.assertEqual(auc([0, 1, 2, 3], [1, 1, 0, 0]), 0.0)
        self.assertEqual(auc([1, 1, 1, 1], [1, 1, 0, 0]), 0.5)

    def test_best_f1_matches_brute(self):
        rng = random.Random(17)
        scores = [rng.random() for _ in range(200)]
        labels = [1 if rng.random() < 0.3 else 0 for _ in range(200)]
        f, thr = best_f1(scores, labels)
        brute = max(f1_at(scores, labels, t) for t in set(scores))
        self.assertAlmostEqual(f, brute, places=12)
        self.assertAlmostEqual(f1_at(scores, labels, thr), f, places=12)

    def test_natural_reference_reproducible(self):
        a = natural_reference(nimg=2)
        b = natural_reference(nimg=2)
        self.assertEqual(a, b)
        for center, scale in a.values():
            self.assertGreater(scale, 0.0)

    def test_deviation_scores_composition(self):
        ref = natural_reference(nimg=2)
        dev = deviation_scores(window_stats(make_texture(seed=18)), ref)
        y, x = 10, 12
        self.assertAlmostEqual(
            dev["PROBE"][y][x], dev["R"][y][x] + dev["AL"][y][x]
            + dev["Rg"][y][x], places=12)
        self.assertAlmostEqual(
            dev["COMBINED"][y][x], dev["PROBE"][y][x] + dev["STATIC"][y][x],
            places=12)

    def test_collect_labels_and_signal(self):
        ref = natural_reference()
        for kind in ("blur", "noise", "pixelate"):
            S, lab = collect_scores(kind, ref, nimg=8, patch=32, margin=7)
            self.assertGreater(sum(lab), 0)
            self.assertGreater(len(lab) - sum(lab), sum(lab))
            self.assertGreater(auc(S["PROBE"], lab), 0.75, kind)

    def test_static_blind_to_noise_probe_sees(self):
        ref = natural_reference()
        S, lab = collect_scores("noise", ref, nimg=8, patch=32, margin=7)
        self.assertGreater(auc(S["PROBE"], lab), auc(S["STATIC"], lab) + 0.3)

    def test_transfer_threshold(self):
        # Ngưỡng hiệu chuẩn trên blur: STATIC sụp ở noise, PROBE chuyển giao
        ref = natural_reference()
        Sb, lab_b = collect_scores("blur", ref, nimg=10, patch=32, margin=7)
        Sn, lab_n = collect_scores("noise", ref, nimg=10, patch=32, margin=7)
        _, thr_s = best_f1(Sb["STATIC"], lab_b)
        _, thr_p = best_f1(Sb["PROBE"], lab_b)
        self.assertLess(f1_at(Sn["STATIC"], lab_n, thr_s), 0.1)
        self.assertGreater(f1_at(Sn["PROBE"], lab_n, thr_p), 0.3)

    def test_texture_deterministic_and_rms(self):
        a = make_texture(seed=19)
        self.assertEqual(a, make_texture(seed=19))
        rms = math.sqrt(sum(v * v for row in a for v in row) / 4096)
        self.assertAlmostEqual(rms, 1.0, places=9)
        self.assertEqual(shift_image(a, 0, 0), a)
        self.assertLess(field_err(conv2d_wrap(a, IDENTITY_KERNEL), a), 1e-12)
        blurred = gauss_blur(a, 1.5)
        self.assertLess(max_abs(blurred), max_abs(a))


if __name__ == "__main__":
    unittest.main()
