"""Test cắt thành phần đàn hồi: oracle vét cạn, tính chất adapter, lịch ngân sách."""

import math
import unittest

from algo_playground.elastic_pruning import (
    Denoiser,
    Unit,
    endpoint_mse,
    exhaustive_best_subset,
    fit_adapter,
    jacobian_scores,
    make_contexts,
    make_denoiser,
    prefix_set,
    rank_by_backward_elimination,
    rank_by_jacobian,
    rank_by_magnitude,
    rank_by_position,
    rank_by_sensitivity,
    rank_random,
    schedule_mse,
    sensitivity_scores,
)


class TestNestedOrder(unittest.TestCase):
    def test_prefix_sets_are_nested(self):
        model = make_denoiser(seed=1, n_units=20, dim=8)
        order = rank_by_magnitude(model)
        previous = frozenset()
        for keep in range(model.n_units + 1):
            current = prefix_set(order, keep)
            self.assertEqual(len(current), keep)
            self.assertTrue(previous <= current)
            previous = current

    def test_dense_keep_all_zero_error_keep_none_positive(self):
        model = make_denoiser(seed=2, n_units=16, dim=8)
        contexts = make_contexts(3, 24)
        order = rank_by_magnitude(model)
        self.assertEqual(
            endpoint_mse(model, contexts, prefix_set(order, 16)), 0.0
        )
        self.assertGreater(
            endpoint_mse(model, contexts, prefix_set(order, 0)), 0.0
        )

    def test_rankings_are_permutations(self):
        model = make_denoiser(seed=4, n_units=18, dim=8)
        contexts = make_contexts(5, 16)
        for order in (
            rank_by_magnitude(model),
            rank_by_position(model),
            rank_by_position(model, late_first=False),
            rank_random(model, seed=6),
            rank_by_sensitivity(model, contexts),
            rank_by_jacobian(model, contexts),
        ):
            self.assertEqual(sorted(order), list(range(18)))

    def test_invalid_inputs_raise(self):
        model = make_denoiser(seed=7, n_units=8, dim=4)
        contexts = make_contexts(8, 4)
        with self.assertRaises(ValueError):
            prefix_set(rank_by_magnitude(model), 9)
        with self.assertRaises(ValueError):
            endpoint_mse(model, [], frozenset())
        with self.assertRaises(ValueError):
            schedule_mse(model, contexts, list(range(8)), [4] * 7)
        with self.assertRaises(ValueError):
            schedule_mse(model, contexts, [0] * 8, [4] * 8)
        with self.assertRaises(ValueError):
            fit_adapter(model, contexts, frozenset({0}), kind="mlp")
        with self.assertRaises(ValueError):
            exhaustive_best_subset(model, contexts, 9)


class TestSensitivityAndJacobian(unittest.TestCase):
    def test_linear_model_sensitivity_is_contribution_norm(self):
        # Không tanh: bỏ unit i dịch endpoint đúng bằng đóng góp của nó.
        model = make_denoiser(seed=11, n_units=14, dim=8, nonlinear=False)
        contexts = make_contexts(12, 20)
        scores = sensitivity_scores(model, contexts)
        for i in range(model.n_units):
            expected = sum(
                sum(v * v for v in model.contributions(c)[i]) / model.dim
                for c in contexts
            ) / len(contexts)
            self.assertAlmostEqual(scores[i], expected, places=12)

    def test_linear_model_jacobian_proxy_is_exact(self):
        model = make_denoiser(seed=13, n_units=14, dim=8, nonlinear=False)
        contexts = make_contexts(14, 20)
        for exact, proxy in zip(
            sensitivity_scores(model, contexts), jacobian_scores(model, contexts)
        ):
            self.assertAlmostEqual(exact, proxy, places=12)

    def test_jacobian_proxy_tracks_sensitivity_ranking(self):
        # Mô hình phi tuyến: proxy một lượt phải gần thứ tự leave-one-out
        # hơn hẳn thứ tự độ lớn trọng số (vị trí chi phối độ nhạy).
        model = make_denoiser(seed=0, n_units=48, dim=16)
        contexts = make_contexts(1, 64)
        sens_order = rank_by_sensitivity(model, contexts)
        jac_order = rank_by_jacobian(model, contexts)
        mag_order = rank_by_magnitude(model)
        keep = 19
        jac_overlap = len(set(jac_order[:keep]) & set(sens_order[:keep]))
        mag_overlap = len(set(mag_order[:keep]) & set(sens_order[:keep]))
        self.assertGreaterEqual(jac_overlap, keep - 3)
        self.assertLess(mag_overlap, jac_overlap)

    def test_sensitivity_beats_magnitude_and_random_on_held_out(self):
        model = make_denoiser(seed=0, n_units=48, dim=16)
        cal = make_contexts(1, 64)
        test = make_contexts(2, 128)
        keep = 19  # cắt ~60%
        sens = endpoint_mse(
            model, test, prefix_set(rank_by_sensitivity(model, cal), keep)
        )
        mag = endpoint_mse(model, test, prefix_set(rank_by_magnitude(model), keep))
        rand = endpoint_mse(
            model, test, prefix_set(rank_random(model, seed=3), keep)
        )
        self.assertLess(sens, mag)
        self.assertLess(sens, rand)

    def test_late_units_dominate_early_units(self):
        # Bão hòa tanh: giữ nửa cuối chuỗi gần dense hơn giữ nửa đầu rất nhiều.
        model = make_denoiser(seed=0, n_units=48, dim=16)
        test = make_contexts(2, 128)
        late = endpoint_mse(
            model, test, prefix_set(rank_by_position(model, late_first=True), 24)
        )
        early = endpoint_mse(
            model, test, prefix_set(rank_by_position(model, late_first=False), 24)
        )
        self.assertLess(late, early / 5)


class TestOracleAndBackwardElimination(unittest.TestCase):
    def test_exhaustive_oracle_is_floor_for_every_ranking(self):
        model = make_denoiser(seed=21, n_units=14, dim=8)
        contexts = make_contexts(22, 24)
        keep = 6
        _, oracle_mse = exhaustive_best_subset(model, contexts, keep)
        for order in (
            rank_by_magnitude(model),
            rank_by_position(model),
            rank_random(model, seed=23),
            rank_by_sensitivity(model, contexts),
            rank_by_jacobian(model, contexts),
            rank_by_backward_elimination(model, contexts),
        ):
            mse = endpoint_mse(model, contexts, prefix_set(order, keep))
            self.assertLessEqual(oracle_mse, mse + 1e-12)

    def test_backward_elimination_not_worse_than_loo_on_calibration(self):
        # Loại bỏ tham lam tối ưu trực tiếp trên tập hiệu chuẩn từng bước;
        # ở mức giữ cuối cùng của quá trình loại, nó không tệ hơn LOO một lần
        # trên chính tập đó (kiểm ở vài mức giữ, mô hình nhỏ).
        model = make_denoiser(seed=24, n_units=16, dim=8)
        contexts = make_contexts(25, 32)
        backward = rank_by_backward_elimination(model, contexts)
        loo = rank_by_sensitivity(model, contexts)
        for keep in (4, 8, 12):
            self.assertLessEqual(
                endpoint_mse(model, contexts, prefix_set(backward, keep)),
                endpoint_mse(model, contexts, prefix_set(loo, keep)) + 1e-9,
            )


class TestAdapter(unittest.TestCase):
    def test_adapter_never_hurts_on_calibration(self):
        model = make_denoiser(seed=31, n_units=32, dim=12)
        cal = make_contexts(32, 64)
        active = prefix_set(rank_by_sensitivity(model, cal), 13)
        raw = endpoint_mse(model, cal, active)
        bias = endpoint_mse(
            model, cal, active, fit_adapter(model, cal, active, kind="bias")
        )
        affine = endpoint_mse(
            model, cal, active, fit_adapter(model, cal, active, kind="affine")
        )
        self.assertLessEqual(affine, bias + 1e-12)
        self.assertLessEqual(bias, raw + 1e-12)

    def test_affine_adapter_helps_held_out_bias_barely_does(self):
        # Ngữ cảnh đối xứng: phần dư trung bình ~0 nên bias thuần gần như vô
        # ích; hệ số co giãn mới sửa được sai lệch hệ thống do bão hòa.
        model = make_denoiser(seed=0, n_units=48, dim=16)
        cal = make_contexts(1, 64)
        test = make_contexts(2, 128)
        active = prefix_set(rank_by_sensitivity(model, cal), 19)
        raw = endpoint_mse(model, test, active)
        bias = endpoint_mse(
            model, test, active, fit_adapter(model, cal, active, kind="bias")
        )
        affine = endpoint_mse(
            model, test, active, fit_adapter(model, cal, active, kind="affine")
        )
        self.assertLess(affine, raw * 0.9)
        self.assertGreater(bias, raw * 0.95)

    def test_adapter_exact_when_residual_constant(self):
        # Một ngữ cảnh duy nhất, mô hình tuyến tính: bias khớp đúng phần dư.
        model = make_denoiser(seed=33, n_units=10, dim=6, nonlinear=False)
        contexts = make_contexts(34, 1)
        active = frozenset({0, 3, 7})
        adapter = fit_adapter(model, contexts, active, kind="bias")
        self.assertAlmostEqual(
            endpoint_mse(model, contexts, active, adapter), 0.0, places=12
        )
        self.assertEqual(adapter.n_params, 12)


class TestSchedule(unittest.TestCase):
    def test_constant_schedule_equals_static_prefix(self):
        model = make_denoiser(seed=41, n_units=24, dim=10)
        contexts = make_contexts(42, 32)
        order = rank_by_jacobian(model, contexts)
        mse, active = schedule_mse(model, contexts, order, [10] * 24)
        self.assertAlmostEqual(
            mse, endpoint_mse(model, contexts, prefix_set(order, 10)), places=12
        )
        self.assertEqual(active, 10.0)

    def test_schedule_compute_accounting_exact(self):
        model = make_denoiser(seed=43, n_units=20, dim=8)
        contexts = make_contexts(44, 8)
        order = rank_by_position(model)  # hạng = đảo vị trí
        _, active = schedule_mse(model, contexts, order, [20] * 10 + [0] * 10)
        # Nửa đầu chuỗi: mọi unit hoạt động (10); nửa sau: không unit nào.
        self.assertEqual(active, 10.0)
        _, active_full = schedule_mse(model, contexts, order, [20] * 20)
        self.assertEqual(active_full, 20.0)

    def test_late_dense_beats_early_dense_same_average_budget(self):
        model = make_denoiser(seed=0, n_units=48, dim=16)
        cal = make_contexts(1, 64)
        test = make_contexts(2, 128)
        order = rank_by_sensitivity(model, cal)
        early_dense, active_e = schedule_mse(
            model, test, order, [36] * 24 + [12] * 24
        )
        late_dense, active_l = schedule_mse(
            model, test, order, [12] * 24 + [36] * 24
        )
        constant, active_c = schedule_mse(model, test, order, [24] * 48)
        # Ngân sách trung bình bằng nhau nhưng compute thật tiêu khác nhau
        # chút ít vì hạng và vị trí tương quan; vẫn phải cùng cỡ.
        for active in (active_e, active_l, active_c):
            self.assertTrue(18 <= active <= 30)
        self.assertLess(late_dense, early_dense / 2)
        self.assertLess(constant, early_dense / 2)


class TestHandcrafted(unittest.TestCase):
    def test_zero_contribution_unit_still_shrinks_state(self):
        # Unit đóng góp 0 vẫn áp tanh lên trạng thái tích lũy: cắt nó đổi
        # độ sâu phi tuyến của chuỗi, không miễn phí — khác block residual.
        units = (
            Unit((1.0, 0.0), (1.0,), 0.8),
            Unit((0.0, 1.0), (1.0,), 0.0),
            Unit((0.6, 0.8), (1.0,), 0.5),
        )
        model = Denoiser(units)
        contexts = [(0.7,), (-1.2,), (2.0,)]
        scores = sensitivity_scores(model, contexts)
        self.assertGreater(scores[1], 0.0)
        self.assertGreater(scores[0], scores[1])

    def test_duplicate_units_each_look_cheap_alone(self):
        # Hai unit giống hệt nhau ở cuối chuỗi bão hòa: bỏ một cái gần như
        # không đổi endpoint (cái còn lại đẩy vào cùng vùng bão hòa), bỏ cả
        # hai mới mất thật — leave-one-out đánh giá thấp cặp dư thừa.
        dup = Unit((1.0, 0.0), (3.0,), 2.5)
        units = (Unit((0.0, 1.0), (1.0,), 0.4), dup, dup)
        model = Denoiser(units)
        contexts = [(1.0,), (0.8,), (1.3,)]
        scores = sensitivity_scores(model, contexts)
        both = endpoint_mse(model, contexts, frozenset({0}))
        self.assertLess(scores[1], both / 5)
        self.assertAlmostEqual(scores[1], scores[2], places=12)
        self.assertTrue(math.isfinite(both))


if __name__ == "__main__":
    unittest.main()
