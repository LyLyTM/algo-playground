"""Benchmark prior latent thích ứng (mô phỏng ADAPT-M, arXiv:2612.25728).

Chạy: python benchmarks/bench_adapt_m.py
"""

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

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
    make_scene,
    mean_only_prior,
    optimal_iso_var,
    optimal_shrinkage,
    posterior_success_rate,
    shrunk_prior,
    style_mutual_information,
    success_rate,
    true_mean,
    var_only_prior,
)

N = 20000


def section1_main() -> None:
    scene = make_scene()
    print("== 1. Prior cố định vs thích ứng (L=4, tau=1, ||v||=1,7, sigma_q=0,4, r=1,5) ==")
    print(f"{'prior':<16}{'E KL':>8}{'thành công lấy mẫu':>22}{'cắm trung bình':>16}")
    rows = [
        (fixed_prior(scene), expected_kl_fixed(scene)),
        (var_only_prior(scene), expected_kl_var_only(scene)),
        (mean_only_prior(scene), expected_kl_mean_only(scene)),
        (adaptive_prior(scene), expected_kl_adaptive_iso(scene)),
        (adaptive_diag_prior(scene), expected_kl_adaptive_diag(scene)),
        (fit_learned_prior(scene, 2000), None),
    ]
    for prior, kl in rows:
        if kl is None:
            kl = evaluate_kl(scene, prior, n_eval=8000)
        succ = success_rate(scene, prior, n_eval=N)
        succ_mean = success_rate(scene, prior, n_eval=N, deterministic_mean=True)
        print(f"{prior.name:<16}{kl:>8.3f}{succ:>22.3f}{succ_mean:>16.3f}")
    print(f"trần posterior (thấy hành động): thành công {posterior_success_rate(scene, n_eval=N):.3f}")
    print(f"I(z; phong cách | quan sát) = {style_mutual_information(scene):.4f} nats (ln2 = {math.log(2):.4f})")


def section2_decomposition() -> None:
    print("\n== 2. Phân rã KL: thông tin phong cách bão hòa ln2, giá xấp xỉ Gaussian vẫn tăng ==")
    print(f"{'||v||':>6}{'I(z;m|x)':>12}{'KL diag':>10}{'giá xấp xỉ':>12}{'KL iso':>10}")
    for style_norm in (0.0, 0.3, 0.6, 1.0, 1.7, 2.5, 4.0):
        scene = make_scene(style_norm=style_norm)
        info = style_mutual_information(scene)
        diag = expected_kl_adaptive_diag(scene)
        print(
            f"{style_norm:>6.1f}{info:>12.4f}{diag:>10.3f}{diag - info:>12.3f}"
            f"{expected_kl_adaptive_iso(scene):>10.3f}"
        )
    print("-- tau (thông tin quan sát) tăng: KL fixed tăng 0,5*L*tau^2, adaptive đứng yên --")
    for tau in (0.0, 0.5, 1.0, 1.5, 2.0):
        scene = make_scene(tau=tau)
        print(
            f"tau={tau:.1f}  KL fixed {expected_kl_fixed(scene):.3f}  "
            f"KL diag {expected_kl_adaptive_diag(scene):.3f}  "
            f"thành công fixed {success_rate(scene, fixed_prior(scene), n_eval=N):.3f}  "
            f"diag {success_rate(scene, adaptive_diag_prior(scene), n_eval=N):.3f}"
        )


def section3_learned() -> None:
    scene = make_scene()
    print("\n== 3. Prior học bằng ridge: nhiều demo hơn tốt KL nhưng giết cắm-trung-bình ==")
    print(f"{'n_train':>8}{'E KL':>8}{'lấy mẫu':>10}{'cắm trung bình':>16}")
    for n_train in (20, 50, 100, 500, 2000, 10000):
        prior = fit_learned_prior(scene, n_train)
        print(
            f"{n_train:>8}{evaluate_kl(scene, prior, n_eval=8000):>8.3f}"
            f"{success_rate(scene, prior, n_eval=N):>10.3f}"
            f"{success_rate(scene, prior, n_eval=N, deterministic_mean=True):>16.3f}"
        )
    print("(sai số trung bình học được nằm dọc hướng phong cách nên ít demo vô tình chọn mode)")


def section4_noise() -> None:
    scene = make_scene()
    print("\n== 4. Nhiễu quan sát + co trung bình ước lượng nhiễu ==")
    for noise in (0.0, 0.5, 1.0, 1.5, 2.0, 3.0):
        print(
            f"obs_noise={noise:.1f}  thành công diag "
            f"{success_rate(scene, adaptive_diag_prior(scene), n_eval=N, obs_noise=noise):.3f}"
            f"  fixed {success_rate(scene, fixed_prior(scene), n_eval=N):.3f}"
        )
    for est_noise in (0.5, 1.0, 2.0):
        alpha_star = optimal_shrinkage(scene, est_noise)
        cells = "  ".join(
            f"a={a}: {evaluate_kl(scene, shrunk_prior(scene, a, est_noise), n_eval=8000):.3f}"
            for a in (0.0, 0.25, 0.5, 0.75, 1.0)
        )
        print(f"est_noise={est_noise:.1f} alpha*={alpha_star:.2f}  KL theo alpha: {cells}")


def section5_var_scale() -> None:
    scene = make_scene()
    base = optimal_iso_var(scene)
    print("\n== 5. Phương sai prior: tối ưu KL khác tối ưu thành công ==")
    print(f"{'scale':>7}{'E KL':>9}{'thành công':>12}")
    for scale in (0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0, 4.0):
        prior = Prior("v", lambda x: true_mean(scene, x), [base * scale] * scene.latent_dim)
        print(
            f"{scale:>7.2f}{expected_kl_adaptive_iso(scene, var=base * scale):>9.3f}"
            f"{success_rate(scene, prior, n_eval=N):>12.3f}"
        )


def section6_latent_dim() -> None:
    print("\n== 6. Chiều latent tăng: prior cố định sụp, thích ứng thoái hóa chậm hơn ==")
    print(f"{'L':>4}{'KL fixed':>10}{'KL diag':>10}{'succ fixed':>12}{'succ diag':>11}{'succ cắm mean fixed':>20}")
    for latent_dim in (2, 4, 8, 16):
        scene = make_scene(latent_dim=latent_dim)
        print(
            f"{latent_dim:>4}{expected_kl_fixed(scene):>10.3f}"
            f"{expected_kl_adaptive_diag(scene):>10.3f}"
            f"{success_rate(scene, fixed_prior(scene), n_eval=N):>12.3f}"
            f"{success_rate(scene, adaptive_diag_prior(scene), n_eval=N):>11.3f}"
            f"{success_rate(scene, fixed_prior(scene), n_eval=N, deterministic_mean=True):>20.3f}"
        )


if __name__ == "__main__":
    section1_main()
    section2_decomposition()
    section3_learned()
    section4_noise()
    section5_var_scale()
    section6_latent_dim()
