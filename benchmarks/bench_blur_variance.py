"""Benchmark blurring-diffusion variance (mô phỏng arXiv:2612.25401).

Chạy: python benchmarks/bench_blur_variance.py
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from algo_playground.blur_variance import (
    MixtureScene, Scene, posterior_cov_2mode, posterior_var, power_grid,
    propagate_variance, simulate, total_deficit, uniform_grid,
)

sc = Scene()
true = sum(sc.spectrum(i) for i in range(32))
print(f"Tổng phương sai thật 32 tần số: {true:.4f}\n")

print("== 1. Thâm hụt theo số bước (lưới đều) ==")
for n in (1, 2, 5, 10, 20, 50, 400):
    d = total_deficit(sc, uniform_grid(n))
    dc = total_deficit(sc, uniform_grid(n), correction=1.0)
    print(f"  N={n:>3}: ngây thơ hụt {d:.4f} ({d/true:.1%}), sửa hụt {dc:.2e}")

print("\n== 2. Lưới không đều N=10, t=(1-k/N)^p ==")
for p in (0.5, 1.0, 2.0, 3.0):
    print(f"  p={p}: hụt {total_deficit(sc, power_grid(10, p)):.4f}")

print("\n== 3. Thâm hụt theo dải tần số (N=10) và W tại t=1 ==")
vs = propagate_variance(sc, uniform_grid(10))
defs = [sc.spectrum(i) - vs[i] for i in range(32)]
for a, b in ((0, 4), (4, 8), (8, 16), (16, 32)):
    print(f"  tần số {a:>2}-{b-1:>2}: hụt {sum(defs[a:b]):.4f}")
for i in (0, 4, 6, 8, 16, 31):
    print(f"  i={i:>2}: P={sc.spectrum(i):.4f} a(1)={sc.blur(1.0, i):.4f} "
          f"W/P={posterior_var(sc, 1.0, i)/sc.spectrum(i):.3f}")

print("\n== 4. Bắt đầu từ nhiễu thuần (thiếu a_T^2 P), bản sửa ==")
for n in (1, 2, 5, 20, 50):
    d = total_deficit(sc, uniform_grid(n), correction=1.0, start="pure_noise")
    print(f"  N={n:>2}: hụt còn {d:.4f}")

print("\n== 5. Sai phổ / denoiser co rút (N=10, có sửa) ==")
for c in (0.25, 0.5, 0.8, 1.25, 2.0, 4.0):
    d = total_deficit(sc, uniform_grid(10), correction=1.0, p_hat_factor=c)
    print(f"  chỉ W sai x{c}: hụt {d:+.4f}")
for c in (0.5, 2.0):
    d = total_deficit(sc, uniform_grid(10), correction=1.0,
                      p_hat_factor=c, gain_p_hat_factor=c)
    print(f"  cả gain+W sai x{c}: hụt {d:+.4f}")
for k in (0.8, 0.9, 0.95, 1.02, 1.05):
    d = total_deficit(sc, uniform_grid(10), correction=1.0, shrink=k)
    print(f"  shrink kappa={k}: hụt {d:+.4f}")
for e in (0.0, 0.5, 1.0):
    d = total_deficit(sc, uniform_grid(10), correction=1.0, eta=e)
    print(f"  eta={e}: hụt {d:+.4f}")

print("\n== 6. Giá paired (Monte Carlo N=5, 6000 quỹ đạo) ==")
for corr in (0.0, 1.0):
    sim = simulate(sc, uniform_grid(5), corr, n=6000, seed=2)
    print(f"  correction={corr}: var tổng {sum(sim['var']):.4f}, "
          f"paired MSE/tần số {sim['paired_mse']:.4f}")

print("\n== 7. Ngoài mô hình: tương quan + hỗn hợp ==")
for rho in (0.0, 0.5, 0.9):
    pc = posterior_cov_2mode(rho, 0.9, 0.3, 0.4)
    print(f"  rho={rho}: Cov hậu nghiệm ngoài đường chéo {pc[0][1]:.4f} "
          f"(sửa đường chéo bỏ sót), diag {pc[0][0]:.4f}/{pc[1][1]:.4f}")
mix = MixtureScene()
mo = mix.moments()
print(f"  hỗn hợp: W(0)={mix.posterior(0.0)[1]:.4f} W(2)={mix.posterior(2.0)[1]:.4f} "
      f"E[W]={mo['expected_w']:.4f} sd(W)={mo['sd_w']:.4f}")
print(f"  sửa hằng số: var {mo['var_const_corrected']:.4f} (thật {mix.var_x:.4f}), "
      f"kurtosis {mo['kurtosis_const_corrected']:.3f} (thật {mix.kurtosis_x:.3f}), "
      f"W1 {mix.wasserstein1_const():.4f}")
