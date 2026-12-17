"""Test prior latent thích ứng theo quan sát (mô phỏng ADAPT-M)."""

import math
import random
import unittest

from algo_playground.adapt_m import (
    Prior,
    adaptive_diag_prior,
    adaptive_prior,
    evaluate_kl,
    expected_kl_adaptive_diag,
    expected_kl_adaptive_iso,
    expected_kl_fixed,
    expected_kl_mean_only,
    expected_kl_var_only,
    fit_learned_prior,
    fixed_prior,
    kl_gaussian,
    make_scene,
    mean_only_prior,
    noncentral_chi2_cdf,
    optimal_iso_var,
    optimal_shrinkage,
    posterior_mean,
    posterior_success_rate,
    sample_obs,
    shrunk_prior,
    specified_mode_success_analytic,
    style_mutual_information,
    success_rate,
    true_mean,
    var_only_prior,
)


class TestKLClosedForms(unittest.TestCase):
    def test_kl_same_distribution_zero(self):
        self.assertAlmostEqual(
            kl_gaussian([1.0, -2.0], 0.3, [1.0, -2.0], [0.3, 0.3]), 0.0
        )

    def test_kl_matches_monte_carlo_log_ratio(self):
        scene = make_scene()
        rng = random.Random(0)
        x = sample_obs(scene, rng)
        q_mean = posterior_mean(scene, x, 1)
        prior = adaptive_diag_prior(scene)
        p_mean = prior.mean_fn(x)
        exact = kl_gaussian(q_mean, scene.sigma_q**2, p_mean, prior.var)
        total = 0.0
        n = 60000
        for _ in range(n):
            z = [rng.gauss(q_mean[i], scene.sigma_q) for i in range(scene.latent_dim)]
            log_q = sum(
                -0.5 * ((z[i] - q_mean[i]) / scene.sigma_q) ** 2
                - math.log(scene.sigma_q)
                for i in range(scene.latent_dim)
            )
            log_p = sum(
                -0.5 * (z[i] - p_mean[i]) ** 2 / prior.var[i]
                - 0.5 * math.log(prior.var[i])
                for i in range(scene.latent_dim)
            )
            total += log_q - log_p
        self.assertAlmostEqual(total / n, exact, delta=0.05)

    def test_expected_kl_closed_forms_match_mc(self):
        scene = make_scene()
        cases = [
            (fixed_prior(scene), expected_kl_fixed(scene)),
            (adaptive_prior(scene), expected_kl_adaptive_iso(scene)),
            (adaptive_diag_prior(scene), expected_kl_adaptive_diag(scene)),
            (mean_only_prior(scene), expected_kl_mean_only(scene)),
            (var_only_prior(scene), expected_kl_var_only(scene)),
        ]
        for prior, exact in cases:
            self.assertAlmostEqual(
                evaluate_kl(scene, prior, n_eval=20000), exact, delta=0.06,
                msg=prior.name,
            )

    def test_adaptive_never_worse_than_fixed(self):
        # Họ thích ứng chứa prior cố định (alpha=0 / tau=0) nên KL tối ưu
        # của nó không bao giờ cao hơn, mọi tham số cảnh.
        for tau in (0.0, 0.5, 1.0, 2.0):
            for style_norm in (0.0, 0.8, 1.7):
                scene = make_scene(tau=tau, style_norm=style_norm)
                self.assertLessEqual(
                    expected_kl_adaptive_diag(scene), expected_kl_fixed(scene) + 1e-12
                )
                self.assertLessEqual(
                    expected_kl_adaptive_iso(scene), expected_kl_fixed(scene) + 1e-12
                )

    def test_tau_zero_fixed_equals_mean_only(self):
        scene = make_scene(tau=0.0)
        self.assertAlmostEqual(
            expected_kl_fixed(scene), expected_kl_mean_only(scene), places=12
        )

    def test_mean_only_gap_is_context_information(self):
        # mean_only - adaptive_diag không phụ thuộc tau; fixed - mean_only
        # đúng bằng 0,5 * L * tau^2 (thông tin quan sát bị prior cố định tính phí).
        for tau in (0.5, 1.0, 1.5):
            scene = make_scene(tau=tau)
            self.assertAlmostEqual(
                expected_kl_fixed(scene) - expected_kl_mean_only(scene),
                0.5 * scene.latent_dim * tau**2,
                places=10,
            )

    def test_optimal_iso_var_minimizes_kl(self):
        scene = make_scene()
        best = expected_kl_adaptive_iso(scene)
        for scale in (0.5, 0.8, 1.25, 2.0):
            self.assertLess(
                best, expected_kl_adaptive_iso(scene, var=optimal_iso_var(scene) * scale)
            )

    def test_diag_beats_iso_unless_style_uniform(self):
        scene = make_scene()
        self.assertLess(
            expected_kl_adaptive_diag(scene), expected_kl_adaptive_iso(scene)
        )


class TestStyleInformation(unittest.TestCase):
    def test_zero_style_zero_information(self):
        self.assertEqual(style_mutual_information(make_scene(style_norm=0.0)), 0.0)

    def test_information_bounded_by_ln2_and_monotone(self):
        values = [
            style_mutual_information(make_scene(style_norm=s))
            for s in (0.1, 0.3, 0.6, 1.0, 2.0)
        ]
        for v in values:
            self.assertGreaterEqual(v, 0.0)
            self.assertLessEqual(v, math.log(2) + 1e-9)
        self.assertEqual(values, sorted(values))

    def test_information_saturates_but_gaussian_kl_grows(self):
        # Phong cách tách xa: I -> ln 2 (một bit) nhưng KL của prior
        # Gaussian khớp moment vẫn tăng log — giá của xấp xỉ một mode.
        small = make_scene(style_norm=1.0)
        large = make_scene(style_norm=4.0)
        self.assertAlmostEqual(
            style_mutual_information(large), math.log(2), delta=1e-6
        )
        self.assertGreater(
            expected_kl_adaptive_diag(large) - style_mutual_information(large),
            expected_kl_adaptive_diag(small) - style_mutual_information(small) + 1.0,
        )

    def test_decomposition_approx_term_nonnegative(self):
        # E KL(q||p_adaptive) = I(z;m|x) + E KL(qbar||p) >= I(z;m|x).
        for style_norm in (0.3, 0.8, 1.7):
            scene = make_scene(style_norm=style_norm)
            self.assertGreaterEqual(
                expected_kl_adaptive_diag(scene) + 1e-9,
                style_mutual_information(scene),
            )


class TestSuccess(unittest.TestCase):
    def test_adaptive_beats_fixed(self):
        scene = make_scene()
        self.assertGreater(
            success_rate(scene, adaptive_diag_prior(scene), n_eval=20000),
            success_rate(scene, fixed_prior(scene), n_eval=20000) + 0.2,
        )

    def test_deterministic_mean_falls_between_modes(self):
        # Cắm z = trung bình thích ứng: cách cả hai tâm đúng ||v|| > r.
        scene = make_scene()
        self.assertGreater(scene.style_norm, 1.5)
        self.assertEqual(
            success_rate(
                scene, adaptive_diag_prior(scene), n_eval=2000,
                deterministic_mean=True,
            ),
            0.0,
        )
        # Bán kính lớn hơn ||v|| thì cắm trung bình lại thành công tuyệt đối.
        self.assertEqual(
            success_rate(
                scene, adaptive_diag_prior(scene), radius=1.8, n_eval=2000,
                deterministic_mean=True,
            ),
            1.0,
        )

    def test_sampling_beats_mean_when_modes_separated(self):
        scene = make_scene()
        prior = adaptive_diag_prior(scene)
        self.assertGreater(success_rate(scene, prior, n_eval=20000), 0.3)

    def test_posterior_is_ceiling(self):
        scene = make_scene()
        self.assertGreater(posterior_success_rate(scene, n_eval=20000), 0.95)
        self.assertGreater(
            posterior_success_rate(scene, n_eval=20000),
            success_rate(scene, adaptive_diag_prior(scene), n_eval=20000),
        )

    def test_specified_mode_analytic_matches_mc(self):
        scene = make_scene()
        analytic = specified_mode_success_analytic(
            scene, scene.style_norm**2, optimal_iso_var(scene)
        )
        mc = success_rate(
            scene, adaptive_prior(scene), n_eval=40000, specified_mode=True
        )
        self.assertAlmostEqual(analytic, mc, delta=0.01)

    def test_noncentral_chi2_central_limit(self):
        # lambda=0 phải về chi-square trung tâm: df=2 là hàm mũ.
        self.assertAlmostEqual(
            noncentral_chi2_cdf(3.0, 2, 0.0), 1.0 - math.exp(-1.5), places=9
        )
        self.assertEqual(noncentral_chi2_cdf(0.0, 4, 1.0), 0.0)

    def test_obs_noise_eventually_kills_adaptive(self):
        scene = make_scene()
        clean = success_rate(scene, adaptive_diag_prior(scene), n_eval=20000)
        noisy = success_rate(
            scene, adaptive_diag_prior(scene), n_eval=20000, obs_noise=3.0
        )
        fixed = success_rate(scene, fixed_prior(scene), n_eval=20000)
        self.assertGreater(clean, fixed)
        self.assertLess(noisy, fixed)


class TestLearnedPrior(unittest.TestCase):
    def test_learned_approaches_oracle_diag(self):
        scene = make_scene()
        learned = fit_learned_prior(scene, 10000)
        self.assertAlmostEqual(
            evaluate_kl(scene, learned, n_eval=20000),
            expected_kl_adaptive_diag(scene),
            delta=0.05,
        )

    def test_more_data_better_kl_worse_deterministic_mean(self):
        # Sai số ước lượng trung bình nằm dọc hướng phong cách (nhãn huấn
        # luyện nhiễu đúng m*v) nên cắm thẳng trung bình của prior học từ
        # ít demo vô tình chọn một mode; nhiều dữ liệu hơn trung bình tiến
        # về điểm giữa hai mode và thành công cắm-thẳng sụp về 0, trong khi
        # KL vẫn cải thiện đơn điệu.
        scene = make_scene()
        few = fit_learned_prior(scene, 20)
        many = fit_learned_prior(scene, 10000)
        self.assertLess(
            evaluate_kl(scene, many, n_eval=20000),
            evaluate_kl(scene, few, n_eval=20000),
        )
        self.assertGreater(
            success_rate(scene, few, n_eval=20000, deterministic_mean=True), 0.5
        )
        self.assertLess(
            success_rate(scene, many, n_eval=20000, deterministic_mean=True), 0.05
        )
        # Lấy mẫu thì ngược lại: nhiều dữ liệu không hại.
        self.assertGreaterEqual(
            success_rate(scene, many, n_eval=20000),
            success_rate(scene, few, n_eval=20000) - 0.05,
        )

    def test_learned_mean_error_along_style(self):
        scene = make_scene()
        prior = fit_learned_prior(scene, 50)
        rng = random.Random(5)
        unit = [t / scene.style_norm for t in scene.style]
        par = perp = 0.0
        n = 4000
        for _ in range(n):
            x = sample_obs(scene, rng)
            err = [
                prior.mean_fn(x)[i] - true_mean(scene, x)[i]
                for i in range(scene.latent_dim)
            ]
            g = sum(err[i] * unit[i] for i in range(scene.latent_dim))
            par += g * g
            perp += sum(e * e for e in err) - g * g
        self.assertGreater(par / n, 5.0 * perp / n)

    def test_shrinkage_optimum_formula(self):
        scene = make_scene()
        for est_noise in (0.5, 1.0, 2.0):
            alpha_star = optimal_shrinkage(scene, est_noise)
            best = evaluate_kl(
                scene, shrunk_prior(scene, alpha_star, est_noise), n_eval=20000
            )
            for alpha in (0.0, 0.5, 1.0):
                if abs(alpha - alpha_star) > 0.1:
                    self.assertLess(
                        best,
                        evaluate_kl(
                            scene, shrunk_prior(scene, alpha, est_noise),
                            n_eval=20000,
                        ),
                    )

    def test_shrunk_alpha_zero_is_var_only_mean(self):
        scene = make_scene()
        prior = shrunk_prior(scene, 0.0, 1.0)
        x = sample_obs(scene, random.Random(1))
        self.assertEqual(prior.mean_fn(x), [0.0] * scene.latent_dim)

    def test_var_scale_success_optimum_below_kl_optimum(self):
        # Phương sai tối ưu cho KL (khớp moment) lấy mẫu quá tản cho bán
        # kính thành công: co phương sai còn ~1/5 tăng thành công dù KL tệ đi.
        scene = make_scene()
        base = optimal_iso_var(scene)
        kl_opt = Prior("kl", lambda x: true_mean(scene, x), [base] * scene.latent_dim)
        shrunk = Prior(
            "shrunk", lambda x: true_mean(scene, x), [base * 0.2] * scene.latent_dim
        )
        self.assertGreater(
            success_rate(scene, shrunk, n_eval=30000),
            success_rate(scene, kl_opt, n_eval=30000) + 0.05,
        )
        self.assertGreater(
            expected_kl_adaptive_iso(scene, var=base * 0.2),
            expected_kl_adaptive_iso(scene),
        )


if __name__ == "__main__":
    unittest.main()
