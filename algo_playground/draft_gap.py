"""Draft the Gap: draft head nghe draw của sampler (mô phỏng arXiv:2612.26392).

Tăng tốc diffusion bằng cách tái sử dụng ước lượng sạch (clean estimate)
của bước trước có một lỗ hổng cơ chế: sampler tự tiêm một draw nhiễu mới
vào trạng thái kế tiếp, và denoiser đầy đủ sẽ *phản ứng* với chính draw
đó — còn bản tái sử dụng thì mù hoàn toàn trước nó. Bài báo gốc học một
Draft Head: tổ hợp tuyến tính có trọng số của các ước lượng sạch đã cache,
lấy draw của sampler làm đầu vào, để dự đoán phản ứng ấy mà không gọi
denoiser. Tác giả báo conditional energy distance giảm 42,9% so với draw
độc lập trên DDPM và thắng head không-draw ở 122/128 tiền tố lớp chưa thấy
trên DiT-XL/2 (số liệu tác giả công bố, chưa tự tái lập), đồng thời nhấn
mạnh paired error một mình không đủ chứng minh cải thiện phân phối.

Mô phỏng này dựng đồ chơi 1D có oracle dạng đóng:

- Dữ liệu ``x0`` là hỗn hợp hai Gaussian ``±m`` (phương sai thành phần
  ``s0^2``); ``m = 0, s0 = 1`` thoái hóa thành Gaussian đơn. Denoiser tối
  ưu ``D(x, sigma) = E[x0 | x0 + sigma*eps = x]`` tính chính xác bằng
  posterior của hỗn hợp — đây là "gọi đầy đủ".
- Một bước sampler: ước lượng sạch đã cache ``h = D(x_prev, sigma_prev)``,
  sampler tiêm draw ``z ~ N(0, 1)`` mà nó tự biết, trạng thái kế tiếp
  ``x_next = h + sigma_next * z``, và đích là phản ứng đầy đủ
  ``y = D(x_next, sigma_next)``. Câu hỏi: dự đoán ``y`` rẻ tới đâu?
- Bốn bộ dự đoán cùng ngân sách gọi (không gọi thêm denoiser):
  ``reuse`` lấy nguyên ``h``; ``no_draw`` hồi quy tuyến tính chỉ trên
  ``h`` (và ``h_old`` của bước trước nữa ở biến thể ``draft_old``);
  ``draft`` hồi quy trên ``[h, z]`` — nghe được draw; đối chứng
  ``indep_draw`` cho draft một draw độc lập thay vì draw thật, lợi thế
  phải biến mất nếu cơ chế đúng là "nghe draw của chính sampler".
- Trường hợp Gaussian đơn mọi thứ dạng đóng: ``y`` tuyến tính chính xác
  theo ``(h, z)`` nên draft khôi phục tuyệt đối, còn MSE của reuse /
  no_draw / indep_draw tính giải tích được để đối chiếu Monte Carlo.
- Đo cả hai mặt: paired MSE so với ``y`` từng mẫu, và phân phối của đầu
  ra (energy distance 1D tính chính xác qua CDF, tỉ lệ phương sai,
  energy distance có điều kiện theo bin của ``h``). Bộ dự đoán tối ưu
  paired MSE là kỳ vọng có điều kiện nên phương sai của nó *nhỏ hơn*
  đích đúng bằng MSE dư — thắng paired mà vẫn hẹp phân phối; draft ngẫu
  nhiên cộng nhiễu dư khôi phục phương sai nhưng trả giá paired, và
  phóng thang (scale) để khớp phương sai cũng vậy. Đây là phiên bản đo
  được của cảnh báo "paired error không đủ" trong paper.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass


# ----------------------------------------------------------------------
# Cảnh và denoiser tối ưu dạng đóng
# ----------------------------------------------------------------------

@dataclass(frozen=True)
class Scene:
    """Hỗn hợp hai Gaussian ±mean_sep, hai mức nhiễu của bước sampler."""

    mean_sep: float = 1.5
    comp_sd: float = 0.5
    sigma_prev: float = 1.0
    sigma_next: float = 0.7

    @property
    def sigma_old(self) -> float:
        """Mức nhiễu của ước lượng sạch cũ hơn (hai bước trước)."""
        return 2.0 * self.sigma_prev

    @property
    def is_gaussian(self) -> bool:
        return self.mean_sep == 0.0 and self.comp_sd == 1.0


def denoiser(x: float, sigma: float, scene: Scene) -> float:
    """E[x0 | x] chính xác cho hỗn hợp ±m (m=0, s0=1 cho x/(1+sigma^2))."""
    if sigma <= 0.0:
        return x
    m, s0 = scene.mean_sep, scene.comp_sd
    var_post = 1.0 / (1.0 / (s0 * s0) + 1.0 / (sigma * sigma))
    total_var = s0 * s0 + sigma * sigma
    # log trọng số posterior của hai thành phần (bỏ hằng số chung)
    lp = -0.5 * (x - m) ** 2 / total_var
    lm = -0.5 * (x + m) ** 2 / total_var
    top = max(lp, lm)
    wp = math.exp(lp - top)
    wm = math.exp(lm - top)
    mean_p = var_post * (m / (s0 * s0) + x / (sigma * sigma))
    mean_m = var_post * (-m / (s0 * s0) + x / (sigma * sigma))
    return (wp * mean_p + wm * mean_m) / (wp + wm)


@dataclass
class Sample:
    x0: float
    component: int  # +1 / -1 (Gaussian đơn: luôn +1)
    h_old: float
    h: float
    z: float
    x_next: float
    y: float
    sigma_next: float = 0.7


def generate(n: int, scene: Scene, seed: int = 0) -> list[Sample]:
    """n quỹ đạo một bước: cache h, tiêm draw z, đích y = gọi đầy đủ."""
    rng = random.Random(seed)
    out: list[Sample] = []
    for _ in range(n):
        comp = 1 if rng.random() < 0.5 else -1
        x0 = comp * scene.mean_sep + scene.comp_sd * rng.gauss(0.0, 1.0)
        h_old = denoiser(
            x0 + scene.sigma_old * rng.gauss(0.0, 1.0), scene.sigma_old, scene
        )
        h = denoiser(
            x0 + scene.sigma_prev * rng.gauss(0.0, 1.0), scene.sigma_prev, scene
        )
        z = rng.gauss(0.0, 1.0)
        x_next = h + scene.sigma_next * z
        y = denoiser(x_next, scene.sigma_next, scene)
        out.append(Sample(x0, comp, h_old, h, z, x_next, y, scene.sigma_next))
    return out


# ----------------------------------------------------------------------
# Bộ dự đoán: reuse / no_draw / draft (+ biến thể)
# ----------------------------------------------------------------------

MODES = ("reuse", "no_draw", "draft", "draft_old", "draft_quad", "draft_tanh")


def features(sample: Sample, mode: str, z_override: float | None = None) -> list[float]:
    z = sample.z if z_override is None else z_override
    if mode == "reuse":
        return [sample.h]
    if mode == "no_draw":
        return [1.0, sample.h]
    if mode == "draft":
        return [1.0, sample.h, z]
    if mode == "draft_old":
        return [1.0, sample.h_old, sample.h, z]
    if mode == "draft_quad":
        return [1.0, sample.h, z, sample.h * z, z * z - 1.0]
    if mode == "draft_tanh":
        # Head phi tuyến rẻ: tanh giữ hình hai mode mà tổ hợp tuyến tính
        # lấp mất. u = h + sigma_next*z là trạng thái sampler đã biết;
        # khi z bị thay độc lập, u dựng lại từ h và z_override.
        u = sample.x_next if z_override is None else sample.h + sample.sigma_next * z
        return [1.0, u, math.tanh(u)]
    raise ValueError(f"mode không biết: {mode}")


def _solve(a: list[list[float]], b: list[float]) -> list[float]:
    """Khử Gauss với pivot từng phần cho hệ nhỏ."""
    n = len(b)
    m = [row[:] + [b[i]] for i, row in enumerate(a)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(m[r][col]))
        if abs(m[piv][col]) < 1e-14:
            raise ValueError("hệ suy biến")
        m[col], m[piv] = m[piv], m[col]
        for r in range(n):
            if r != col:
                f = m[r][col] / m[col][col]
                for c in range(col, n + 1):
                    m[r][c] -= f * m[col][c]
    return [m[i][n] / m[i][i] for i in range(n)]


def fit_ridge(samples: list[Sample], mode: str, lam: float = 1e-8) -> list[float]:
    """Hồi quy ridge dự đoán y từ features(mode); reuse không học."""
    if mode == "reuse":
        return [1.0]
    xs = [features(s, mode) for s in samples]
    d = len(xs[0])
    ata = [[0.0] * d for _ in range(d)]
    aty = [0.0] * d
    for x, s in zip(xs, samples):
        for i in range(d):
            aty[i] += x[i] * s.y
            for j in range(d):
                ata[i][j] += x[i] * x[j]
    for i in range(d):
        ata[i][i] += lam
    return _solve(ata, aty)


def predict(
    samples: list[Sample],
    mode: str,
    coeffs: list[float],
    z_overrides: list[float] | None = None,
) -> list[float]:
    out = []
    for i, s in enumerate(samples):
        zo = None if z_overrides is None else z_overrides[i]
        f = features(s, mode, zo)
        out.append(sum(c * v for c, v in zip(coeffs, f)))
    return out


# ----------------------------------------------------------------------
# Dạng đóng trường hợp Gaussian đơn (oracle)
# ----------------------------------------------------------------------

def exact_draft_coeffs(scene: Scene) -> list[float]:
    """Gaussian đơn: y = (h + sigma_next z) / (1 + sigma_next^2) chính xác."""
    sn = scene.sigma_next
    return [0.0, 1.0 / (1.0 + sn * sn), sn / (1.0 + sn * sn)]


def reuse_mse_closed(scene: Scene) -> float:
    """E[(y-h)^2] Gaussian: y-h = (sn z - sn^2 h)/(1+sn^2), Var(h)=1/(1+sp^2)."""
    sp, sn = scene.sigma_prev, scene.sigma_next
    return (sn * sn + sn**4 / (1.0 + sp * sp)) / (1.0 + sn * sn) ** 2


def no_draw_mse_closed(scene: Scene) -> float:
    """Hệ số h tối ưu trùng hệ số draft; phần dư là sn z/(1+sn^2)."""
    sn = scene.sigma_next
    return sn * sn / (1.0 + sn * sn) ** 2


def indep_draw_mse_closed(scene: Scene) -> float:
    """Draft hệ số đúng nhưng nghe draw độc lập z': dư sn(z-z')/(1+sn^2)."""
    return 2.0 * no_draw_mse_closed(scene)


# ----------------------------------------------------------------------
# Đo lường: paired MSE và phân phối
# ----------------------------------------------------------------------

def mse(pred: list[float], target: list[float]) -> float:
    return sum((p - t) ** 2 for p, t in zip(pred, target)) / len(target)


def mean(xs: list[float]) -> float:
    return sum(xs) / len(xs)


def variance(xs: list[float]) -> float:
    mu = mean(xs)
    return sum((x - mu) ** 2 for x in xs) / len(xs)


def energy_distance(a: list[float], b: list[float]) -> float:
    """Energy distance 1D = 2 * integral (F_a - F_b)^2 dx, tính chính xác.

    Tích phân từng đoạn giữa các điểm mẫu đã sắp xếp: CDF là hằng số
    trên mỗi đoạn nên tổng hữu hạn này là giá trị đúng của định nghĩa
    2E|X-Y| - E|X-X'| - E|Y-Y'| cho hai phân phối thực nghiệm.
    """
    sa, sb = sorted(a), sorted(b)
    ia = ib = 0
    prev: float | None = None
    total = 0.0
    # duyệt hợp của hai dãy đã sắp xếp
    points = sorted(set(sa) | set(sb))
    for x in points:
        if prev is not None and x > prev:
            fa = ia / len(sa)
            fb = ib / len(sb)
            total += (fa - fb) ** 2 * (x - prev)
        while ia < len(sa) and sa[ia] == x:
            ia += 1
        while ib < len(sb) and sb[ib] == x:
            ib += 1
        prev = x
    return 2.0 * total


def conditional_energy(
    pred: list[float], samples: list[Sample], bins: int = 8
) -> float:
    """Energy distance trong từng bin phân vị của h, trung bình có trọng số."""
    order = sorted(range(len(samples)), key=lambda i: samples[i].h)
    total = 0.0
    per = len(samples) // bins
    for k in range(bins):
        idx = order[k * per : (k + 1) * per if k < bins - 1 else len(samples)]
        total += len(idx) * energy_distance(
            [pred[i] for i in idx], [samples[i].y for i in idx]
        )
    return total / len(samples)


@dataclass
class Eval:
    mode: str
    coeffs: list[float]
    mse: float
    var_ratio: float  # Var(pred) / Var(y)
    energy: float
    cond_energy: float


def evaluate(
    scene: Scene,
    mode: str,
    n_train: int = 4000,
    n_test: int = 4000,
    seed: int = 0,
    indep_draw: bool = False,
) -> Eval:
    """Huấn luyện trên seed, đánh giá trên seed+1000 (không chồng lấn)."""
    train = generate(n_train, scene, seed)
    test = generate(n_test, scene, seed + 1000)
    coeffs = fit_ridge(train, mode)
    overrides = None
    if indep_draw:
        rng = random.Random(seed + 2000)
        overrides = [rng.gauss(0.0, 1.0) for _ in test]
    pred = predict(test, mode, coeffs, overrides)
    ys = [s.y for s in test]
    return Eval(
        mode=mode + ("+indep" if indep_draw else ""),
        coeffs=coeffs,
        mse=mse(pred, ys),
        var_ratio=variance(pred) / variance(ys),
        energy=energy_distance(pred, ys),
        cond_energy=conditional_energy(pred, test),
    )


# ----------------------------------------------------------------------
# Sửa phân phối: phóng thang và draft ngẫu nhiên
# ----------------------------------------------------------------------

def scale_to_match_variance(pred: list[float], target_var: float) -> list[float]:
    """Phóng pred quanh trung bình của nó để Var khớp target_var."""
    mu = mean(pred)
    t = math.sqrt(target_var / variance(pred))
    return [mu + t * (p - mu) for p in pred]


def stochastic_draft(
    pred: list[float], resid_sd: float, seed: int = 0
) -> list[float]:
    """Cộng nhiễu dư độc lập: khôi phục phương sai, trả giá paired MSE."""
    rng = random.Random(seed)
    return [p + resid_sd * rng.gauss(0.0, 1.0) for p in pred]


def break_even_trajectories(
    n_train: int, gaps_per_trajectory: int = 1, saving_per_gap: float = 1.0
) -> float:
    """Số quỹ đạo triển khai để tiết kiệm gọi denoiser bù chi phí huấn luyện.

    Huấn luyện tốn n_train lần gọi đầy đủ để lấy nhãn y; mỗi quỹ đạo
    triển khai tiết kiệm saving_per_gap lần gọi cho mỗi gap dùng draft.
    """
    return n_train / (gaps_per_trajectory * saving_per_gap)
