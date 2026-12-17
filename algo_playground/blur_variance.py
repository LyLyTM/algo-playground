"""Blurring diffusion: sampler tổ tiên thiếu phương sai dạng đóng
(mô phỏng arXiv:2612.25401).

Trong blurring diffusion, quá trình thuận làm mờ ảnh dần (toán tử suy
giảm H_t) cộng nhiễu, và sampler tổ tiên (ancestral) đi ngược bằng cách
thay ảnh sạch chưa biết bằng kỳ vọng hậu nghiệm của denoiser rồi cộng
nhiễu tươi. Bài báo gốc chỉ ra ngay cả denoiser hoàn hảo vẫn hụt phương
sai: phần hụt tại mỗi tần số DCT là dạng đóng, và cộng đúng phần đó vào
phương sai bước làm chuyển đổi ngược chính xác trên mọi lưới thời gian,
không gọi mạng thêm, không huấn luyện, không tham số thêm; ngoài mô hình
Gaussian độc lập, hạng tử sửa là cận trên (số liệu/nhận định của tác giả,
chưa tự tái lập trên ảnh thật).

Mô phỏng này dựng đồ chơi phổ tần số có oracle dạng đóng:

- Mỗi tần số i độc lập: hệ số sạch ``X_i ~ N(0, P_i)`` với phổ suy giảm
  ``P_i = 1/(1+(i/4)^2)``, quan sát suy giảm ``Y_t = a_i(t) X_i +
  sigma_t Z`` với hệ số mờ ``a_i(t) = exp(-t (i/6)^2)`` (tần số cao bị
  mờ trước) và ``sigma_t = 0,4 t``.
- Denoiser hoàn hảo là kỳ vọng hậu nghiệm ``E[X|Y] = g Y`` với
  ``g = aP/(a^2 P + sigma^2)`` và phương sai hậu nghiệm dạng đóng
  ``W = P sigma^2/(a^2 P + sigma^2)`` — phần thông tin đã mất.
- Một bước tổ tiên t -> s: ``Y_s = a_s * x_hat + sigma_s Z'``. Phương sai
  biên của nó hụt đúng ``a_s^2 W_t`` so với biên thật; cộng nhiễu độc lập
  phương sai ``a_s^2 W_t`` (bản ``corrected``) làm bước chuyển trùng
  phân phối điều kiện thật ``Y_s | Y_t`` chính xác, vì trong mô hình này
  ``Var(Y_s|Y_t) = a_s^2 W_t + sigma_s^2``.
- Truyền phương sai giải tích qua lưới bất kỳ (đều, không đều, 1 bước
  tới 400 bước) để đo thâm hụt tích lũy; đối chiếu Monte Carlo.
- Ba cách phá giả thiết: phổ ước lượng sai ``P_hat = c P`` (sửa thừa/
  thiếu), denoiser co rút ``kappa * E[X|Y]`` (mạng quá mượt), và hai
  mode tương quan (sửa đường chéo khớp phương sai biên từng mode nhưng
  hụt hiệp phương sai hậu nghiệm).
- Prior hỗn hợp hai Gaussian: phương sai hậu nghiệm ``W(y)`` phụ thuộc
  quan sát; sửa hằng số bằng ``E[W(Y)]`` khớp phương sai biên chính xác
  nhưng sai phương sai điều kiện và hình dạng phân phối (kurtosis,
  Wasserstein-1) — khớp một moment không phải khớp phân phối.
- Giá paired: mẫu hậu nghiệm đúng phân phối có MSE từng mẫu so với X
  thật gấp đôi ước lượng trung bình hậu nghiệm. Sửa phương sai mua đúng
  phân phối bằng tiền paired error — cùng cảnh báo như Draft the Gap.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass


# ----------------------------------------------------------------------
# Cảnh phổ tần số và dạng đóng hậu nghiệm
# ----------------------------------------------------------------------

@dataclass(frozen=True)
class Scene:
    """Phổ 32 tần số: mờ exp theo (i/blur_scale)^2, nhiễu sigma_max*t."""

    n_freq: int = 32
    sigma_max: float = 0.4
    blur_scale: float = 6.0
    spec_scale: float = 4.0

    def spectrum(self, i: int) -> float:
        return 1.0 / (1.0 + (i / self.spec_scale) ** 2)

    def blur(self, t: float, i: int) -> float:
        return math.exp(-t * (i / self.blur_scale) ** 2)

    def sigma(self, t: float) -> float:
        return self.sigma_max * t

    def marginal_var(self, t: float, i: int) -> float:
        a, s = self.blur(t, i), self.sigma(t)
        return a * a * self.spectrum(i) + s * s


def posterior_var(scene: Scene, t: float, i: int, p_hat: float | None = None) -> float:
    """W = P sigma^2/(a^2 P + sigma^2): phương sai hậu nghiệm dạng đóng."""
    a, s = scene.blur(t, i), scene.sigma(t)
    p = scene.spectrum(i) if p_hat is None else p_hat
    den = a * a * p + s * s
    return p * s * s / den if den > 0 else 0.0


def denoiser_gain(scene: Scene, t: float, i: int, p_hat: float | None = None) -> float:
    """g = aP/(a^2 P + sigma^2) sao cho E[X|Y] = g*Y."""
    a, s = scene.blur(t, i), scene.sigma(t)
    p = scene.spectrum(i) if p_hat is None else p_hat
    den = a * a * p + s * s
    return a * p / den if den > 0 else 0.0


def snr(scene: Scene, t: float, i: int) -> float:
    """r = a^2 P/sigma^2; W/P = 1/(1+r)."""
    s = scene.sigma(t)
    if s == 0:
        return math.inf
    a = scene.blur(t, i)
    return a * a * scene.spectrum(i) / (s * s)


# ----------------------------------------------------------------------
# Truyền phương sai giải tích qua lưới thời gian
# ----------------------------------------------------------------------

def uniform_grid(n_steps: int) -> list[float]:
    return [1.0 - k / n_steps for k in range(n_steps + 1)]


def power_grid(n_steps: int, p: float) -> list[float]:
    """t = (1-k/n)^p: p>1 dồn bước gần t=0, p<1 dồn gần t=1."""
    return [(1.0 - k / n_steps) ** p for k in range(n_steps + 1)]


def propagate_variance(
    scene: Scene,
    ts: list[float],
    correction: float = 0.0,
    start: str = "exact",
    shrink: float = 1.0,
    p_hat_factor: float = 1.0,
    gain_p_hat_factor: float | None = None,
    eta: float = 1.0,
) -> list[float]:
    """Phương sai biên cuối (t=ts[-1]) từng tần số, truyền giải tích.

    Mỗi bước t->s: V_s = (a_s*kappa*g)^2 V_t + (eta*sigma_s)^2
    + correction * a_s^2 * W_hat(t), với W_hat tính theo phổ giả định
    p_hat_factor*P; gain denoiser dùng phổ thật trừ khi
    gain_p_hat_factor được đặt (denoiser cũng sai phổ). correction=0 là sampler tổ tiên ngây thơ, =1 là bản
    sửa của paper. start="pure_noise" bắt đầu từ V=sigma_T^2 (thiếu
    a_T^2 P của biên thật).
    """
    out = []
    for i in range(scene.n_freq):
        p = scene.spectrum(i)
        p_hat = p_hat_factor * p
        if start == "exact":
            v = scene.marginal_var(ts[0], i)
        elif start == "pure_noise":
            v = scene.sigma(ts[0]) ** 2
        else:
            raise ValueError(start)
        for t, s in zip(ts, ts[1:]):
            a_s = scene.blur(s, i)
            g = denoiser_gain(scene, t, i,
                              p if gain_p_hat_factor is None
                              else gain_p_hat_factor * p)
            w_hat = posterior_var(scene, t, i, p_hat)
            v = (a_s * shrink * g) ** 2 * v + (eta * scene.sigma(s)) ** 2 \
                + correction * a_s * a_s * w_hat
        out.append(v)
    return out


def total_deficit(scene: Scene, ts: list[float], **kw) -> float:
    """Tổng thâm hụt phương sai so với biên thật tại t=ts[-1] (âm = thừa)."""
    vs = propagate_variance(scene, ts, **kw)
    return sum(scene.marginal_var(ts[-1], i) - vs[i] for i in range(scene.n_freq))


def deficit_recursion_step(scene: Scene, t: float, s: float, i: int, d_t: float) -> float:
    """D_s = a_s^2 W_t + (a_s g_t)^2 D_t cho sampler ngây thơ (dạng đóng)."""
    a_s = scene.blur(s, i)
    g = denoiser_gain(scene, t, i)
    return a_s * a_s * posterior_var(scene, t, i) + (a_s * g) ** 2 * d_t


# ----------------------------------------------------------------------
# Monte Carlo đối chiếu + giá paired
# ----------------------------------------------------------------------

def simulate(scene: Scene, ts: list[float], correction: float,
             n: int = 20000, seed: int = 0) -> dict:
    """Mô phỏng quỹ đạo đầy đủ; trả phương sai cuối từng tần số (gộp) và
    paired MSE so với X thật tại t=0 (chỉ khi lưới kết thúc ở 0)."""
    rng = random.Random(seed)
    sum_sq = [0.0] * scene.n_freq
    paired = 0.0
    for _ in range(n):
        for i in range(scene.n_freq):
            p = scene.spectrum(i)
            x = rng.gauss(0.0, math.sqrt(p))
            a_t = scene.blur(ts[0], i)
            y = a_t * x + scene.sigma(ts[0]) * rng.gauss(0.0, 1.0)
            for t, s in zip(ts, ts[1:]):
                a_s = scene.blur(s, i)
                g = denoiser_gain(scene, t, i)
                extra = correction * a_s * a_s * posterior_var(scene, t, i)
                y = a_s * g * y + scene.sigma(s) * rng.gauss(0.0, 1.0) \
                    + math.sqrt(extra) * rng.gauss(0.0, 1.0)
            sum_sq[i] += y * y
            paired += (y - x) ** 2
    return {
        "var": [v / n for v in sum_sq],
        "paired_mse": paired / (n * scene.n_freq),
    }


# ----------------------------------------------------------------------
# Hai mode tương quan: sửa đường chéo hụt hiệp phương sai
# ----------------------------------------------------------------------

def posterior_cov_2mode(rho: float, a1: float, a2: float, sigma: float,
                        p: float = 1.0) -> list[list[float]]:
    """Cov(X|Y) chính xác cho Sigma=[[p,rho p],[rho p,p]], A=diag(a1,a2)."""
    s = [[p, rho * p], [rho * p, p]]
    m = [[a1 * a1 * p + sigma ** 2, a1 * a2 * rho * p],
         [a1 * a2 * rho * p, a2 * a2 * p + sigma ** 2]]
    det = m[0][0] * m[1][1] - m[0][1] ** 2
    minv = [[m[1][1] / det, -m[0][1] / det], [-m[0][1] / det, m[0][0] / det]]
    sa = [[p * a1, rho * p * a2], [rho * p * a1, p * a2]]      # Sigma A^T
    as_ = [[a1 * p, a1 * rho * p], [a2 * rho * p, a2 * p]]    # A Sigma
    tmp = [[sum(sa[i][k] * minv[k][j] for k in range(2)) for j in range(2)]
           for i in range(2)]
    return [[s[i][j] - sum(tmp[i][k] * as_[k][j] for k in range(2))
             for j in range(2)] for i in range(2)]


# ----------------------------------------------------------------------
# Prior hỗn hợp: W(y) phụ thuộc quan sát, sửa hằng số chỉ khớp moment
# ----------------------------------------------------------------------

@dataclass(frozen=True)
class MixtureScene:
    """X ~ 0,5 N(+m, v0) + 0,5 N(-m, v0); Y = a X + sigma Z, một bước về 0."""

    m: float = 1.5
    v0: float = 0.25
    a: float = 0.7
    sigma: float = 0.4

    @property
    def var_x(self) -> float:
        return self.m ** 2 + self.v0

    @property
    def kurtosis_x(self) -> float:
        return (self.m ** 4 + 6 * self.m ** 2 * self.v0 + 3 * self.v0 ** 2) \
            / self.var_x ** 2

    def posterior(self, y: float) -> tuple[float, float]:
        """(E[X|y], Var(X|y)) chính xác của hỗn hợp."""
        den = self.a ** 2 * self.v0 + self.sigma ** 2
        vc = self.v0 * self.sigma ** 2 / den
        ll = [-0.5 * (y - self.a * mu) ** 2 / den for mu in (self.m, -self.m)]
        mx = max(ll)
        w = [math.exp(x - mx) for x in ll]
        sw = sum(w)
        w = [x / sw for x in w]
        means = [(self.a * self.v0 * y + self.sigma ** 2 * mu) / den
                 for mu in (self.m, -self.m)]
        mean = sum(wi * mi for wi, mi in zip(w, means))
        var = vc + sum(wi * (mi - mean) ** 2 for wi, mi in zip(w, means))
        return mean, var

    def _y_pdf(self, y: float) -> float:
        den = self.a ** 2 * self.v0 + self.sigma ** 2
        return sum(math.exp(-0.5 * (y - self.a * mu) ** 2 / den)
                   for mu in (self.m, -self.m)) / (2 * math.sqrt(2 * math.pi * den))

    def moments(self, n_grid: int = 2001, lo: float = -7.0, hi: float = 7.0) -> dict:
        """Tích phân số trên y: E[W(Y)], Var(E[X|Y]), E[(W-EW)^2],
        kurtosis của mẫu sửa hằng số S = E[X|Y] + sqrt(EW) Z."""
        h = (hi - lo) / (n_grid - 1)
        ew = var_mean = e_mean4 = var_w = 0.0
        rows = []
        for k in range(n_grid):
            y = lo + k * h
            coef = h * (0.5 if k in (0, n_grid - 1) else 1.0)
            pdf = self._y_pdf(y)
            mean, var = self.posterior(y)
            rows.append((coef * pdf, mean, var))
            ew += coef * pdf * var
            var_mean += coef * pdf * mean ** 2
            e_mean4 += coef * pdf * mean ** 4
        for weight, _mean, var in rows:
            var_w += weight * (var - ew) ** 2
        var_s = var_mean + ew
        e_s4 = e_mean4 + 6 * ew * var_mean + 3 * ew ** 2
        return {
            "expected_w": ew,
            "var_posterior_mean": var_mean,
            "sd_w": math.sqrt(var_w),
            "var_const_corrected": var_s,
            "kurtosis_const_corrected": e_s4 / var_s ** 2,
        }

    def wasserstein1_const(self, n_grid: int = 401, lo: float = -7.0,
                           hi: float = 7.0) -> float:
        """W1 giữa mẫu sửa hằng số và X thật, qua CDF tích phân số."""
        ew = self.moments()["expected_w"]
        sd = math.sqrt(ew)
        h = (hi - lo) / (n_grid - 1)
        ys = [lo + k * h for k in range(n_grid)]
        weights = []
        means = []
        for k, y in enumerate(ys):
            coef = h * (0.5 if k in (0, n_grid - 1) else 1.0)
            weights.append(coef * self._y_pdf(y))
            means.append(self.posterior(y)[0])
        total = 0.0
        for k in range(n_grid):
            s = lo + k * h
            coef = h * (0.5 if k in (0, n_grid - 1) else 1.0)
            cdf_s = sum(w * 0.5 * (1 + math.erf((s - mu) / (sd * math.sqrt(2))))
                        for w, mu in zip(weights, means))
            cdf_x = sum(0.5 * 0.5 * (1 + math.erf((s - mu) / math.sqrt(2 * self.v0)))
                        for mu in (self.m, -self.m))
            total += coef * abs(cdf_s - cdf_x)
        return total
