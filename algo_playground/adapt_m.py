"""Prior latent thích ứng theo quan sát cho action chunking (ADAPT-M).

Bối cảnh: ADAPT-M (arXiv:2612.25728v1, nộp 2026-12-16) chỉ ra lệch
train-inference trong action head kiểu ACT/CVAE: lúc huấn luyện posterior
``q(z | a, o)`` nhìn thấy hành động thật ``a``, lúc suy luận phải lấy mẫu từ
prior. Prior cố định ``N(0, I)`` không phụ thuộc quan sát ``o`` nên toàn bộ
thông tin quan sát mang về latent bị tính vào KL và mẫu prior thường rơi
xa vùng hành động đúng. ADAPT-M thay bằng prior thích ứng ``p(z | o)`` dự
đoán thống kê latent từ quan sát, triển khai được lúc suy luận; tác giả
chứng minh KL kỳ vọng tách thành hạng thông tin có điều kiện không khử
được + hạng xấp xỉ prior khử được, và mọi họ prior thích ứng chứa prior cố
định đều có KL không lớn hơn. Chỉ đổi prior, tác giả báo SFT thành công
trung bình LIBERO 94,8% -> 97,5%, RoboTwin 2.0 58,3% -> 65,8% (số liệu tác
giả công bố, chưa tự tái lập).

Mô hình đồ chơi giữ đúng cơ chế quyết định, mọi thứ dạng đóng hoặc kiểm
chứng được bằng Monte Carlo:

- Quan sát ``x ~ N(0, I_d)`` quyết định trung bình latent thật
  ``mu(x) = A x`` với ``A`` tỉ lệ sao cho mỗi chiều latent có phương sai
  ``tau^2`` qua các quan sát. Hành động còn một *phong cách* ẩn
  ``m in {+1, -1}`` không nhìn thấy trong quan sát: posterior (encoder thấy
  hành động) là ``q(z | x, m) = N(mu(x) + m v, sigma_q^2 I)``.
- Decoder là phép quay trực giao nên w.l.o.g. hành động = latent; thành
  công khi mẫu prior nằm trong bán kính ``r`` quanh một trong hai tâm
  phong cách ``mu(x) +/- v`` (cả hai đều là demo hợp lệ), hoặc quanh đúng
  tâm ``mu(x) + m v`` khi phong cách bị chỉ định ẩn.
- Prior đối chứng: ``fixed`` N(0, I); ``adaptive`` oracle trung bình
  ``mu(x)`` + phương sai đẳng hướng tối ưu ``sigma_q^2 + ||v||^2 / L``;
  ``adaptive_diag`` phương sai từng chiều ``sigma_q^2 + v_i^2``;
  ``mean_only`` trung bình thích ứng nhưng phương sai 1; ``var_only``
  trung bình 0 nhưng phương sai khớp biên; ``learned`` hồi quy ridge từ
  quan sát tới trung bình posterior trên demo huấn luyện (phương sai từ
  phần dư); ``shrunk`` co trung bình ước lượng nhiễu theo hệ số alpha;
  lấy mẫu so với cắm thẳng trung bình prior (``z = mean``) như nhiều bản
  triển khai ACT làm với z = 0.
- Phân rã KL kỳ vọng qua (x, m):
  ``E KL(q || p) = I(z; m | x) + E_x KL(qbar_x || p_x)`` với
  ``qbar_x`` là hỗn hợp hai phong cách. Hạng đầu là thông tin phong cách
  posterior mang mà không prior nào theo quan sát khử được: bị chặn bởi
  ``ln 2``, tính số 1D dọc hướng ``v``. Hạng sau là giá xấp xỉ prior:
  prior Gaussian khớp moment vẫn trả thêm khi hai phong cách tách xa,
  vì hỗn hợp hai mode không phải Gaussian.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass


@dataclass
class Scene:
    latent_dim: int
    obs_dim: int
    tau: float
    sigma_q: float
    style: list[float]  # v
    matrix: list[list[float]]  # A, latent_dim x obs_dim

    @property
    def style_norm(self) -> float:
        return math.sqrt(sum(t * t for t in self.style))


def make_scene(
    seed: int = 1,
    latent_dim: int = 4,
    obs_dim: int = 6,
    tau: float = 1.0,
    sigma_q: float = 0.4,
    style_norm: float = 1.7,
) -> Scene:
    rng = random.Random(seed)
    raw = [[rng.gauss(0.0, 1.0) for _ in range(obs_dim)] for _ in range(latent_dim)]
    # Scale each row so Var(mu_i) = tau^2 exactly for x ~ N(0, I).
    matrix = []
    for row in raw:
        norm = math.sqrt(sum(t * t for t in row))
        matrix.append([tau * t / norm for t in row])
    style_raw = [rng.gauss(0.0, 1.0) for _ in range(latent_dim)]
    snorm = math.sqrt(sum(t * t for t in style_raw))
    style = [style_norm * t / snorm for t in style_raw]
    return Scene(latent_dim, obs_dim, tau, sigma_q, style, matrix)


def sample_obs(scene: Scene, rng: random.Random) -> list[float]:
    return [rng.gauss(0.0, 1.0) for _ in range(scene.obs_dim)]


def true_mean(scene: Scene, x: list[float]) -> list[float]:
    return [sum(a * t for a, t in zip(row, x)) for row in scene.matrix]


def posterior_mean(scene: Scene, x: list[float], mode: int) -> list[float]:
    mu = true_mean(scene, x)
    return [mu[i] + mode * scene.style[i] for i in range(scene.latent_dim)]


# ---------------------------------------------------------------- KL terms

def kl_gaussian(
    q_mean: list[float], q_var: float, p_mean: list[float], p_var: list[float]
) -> float:
    """KL(N(q_mean, q_var I) || N(p_mean, diag(p_var))), dạng đóng."""
    total = 0.0
    for i in range(len(q_mean)):
        total += (
            math.log(p_var[i] / q_var)
            + (q_var + (q_mean[i] - p_mean[i]) ** 2) / p_var[i]
            - 1.0
        )
    return 0.5 * total


def expected_kl_fixed(scene: Scene) -> float:
    """E_{x,m} KL(q || N(0, I)) dạng đóng (E||mu||^2 = L tau^2)."""
    L = scene.latent_dim
    sq2 = scene.sigma_q**2
    return 0.5 * (
        L * (sq2 - 1.0 - math.log(sq2)) + L * scene.tau**2 + scene.style_norm**2
    )


def optimal_iso_var(scene: Scene) -> float:
    return scene.sigma_q**2 + scene.style_norm**2 / scene.latent_dim


def expected_kl_adaptive_iso(scene: Scene, var: float | None = None) -> float:
    """Prior N(mu(x), var I): chỉ còn phong cách + lệch phương sai."""
    L = scene.latent_dim
    sq2 = scene.sigma_q**2
    s2 = optimal_iso_var(scene) if var is None else var
    return 0.5 * (L * (sq2 / s2 - 1.0 - math.log(sq2 / s2)) + scene.style_norm**2 / s2)


def expected_kl_adaptive_diag(scene: Scene) -> float:
    sq2 = scene.sigma_q**2
    return 0.5 * sum(math.log(1.0 + v * v / sq2) for v in scene.style)


def expected_kl_mean_only(scene: Scene) -> float:
    """Trung bình thích ứng, phương sai giữ 1 như prior cố định."""
    L = scene.latent_dim
    sq2 = scene.sigma_q**2
    return 0.5 * (L * (sq2 - 1.0 - math.log(sq2)) + scene.style_norm**2)


def expected_kl_var_only(scene: Scene) -> float:
    """Trung bình 0, phương sai đẳng hướng khớp biên của qbar."""
    L = scene.latent_dim
    sq2 = scene.sigma_q**2
    s2 = sq2 + scene.tau**2 + scene.style_norm**2 / L
    return 0.5 * (
        L * (sq2 / s2 - 1.0 - math.log(sq2 / s2))
        + (L * scene.tau**2 + scene.style_norm**2) / s2
    )


def style_mutual_information(scene: Scene, panels: int = 4000) -> float:
    """I(z; m | x) tính số: chỉ tọa độ dọc v mang thông tin phong cách.

    z_parallel | m ~ N(m ||v||, sigma_q^2); các chiều còn lại giống hệt
    nhau ở hai mode nên triệt tiêu. I = h(hỗn hợp) - 0,5 ln(2 pi e sigma_q^2),
    tích phân Simpson trên lưới đủ rộng.
    """
    a = scene.style_norm
    s = scene.sigma_q
    if a == 0.0:
        return 0.0
    lo, hi = -a - 10.0 * s, a + 10.0 * s
    if panels % 2:
        panels += 1
    h = (hi - lo) / panels
    norm = 1.0 / (s * math.sqrt(2.0 * math.pi))

    def mix(t: float) -> float:
        return 0.5 * norm * (
            math.exp(-0.5 * ((t - a) / s) ** 2) + math.exp(-0.5 * ((t + a) / s) ** 2)
        )

    total = 0.0
    for i in range(panels + 1):
        t = lo + i * h
        p = mix(t)
        f = -p * math.log(p) if p > 0.0 else 0.0
        w = 1.0 if i in (0, panels) else (4.0 if i % 2 else 2.0)
        total += w * f
    entropy = total * h / 3.0
    return entropy - 0.5 * math.log(2.0 * math.pi * math.e * s * s)


# ------------------------------------------------------------------- priors

@dataclass
class Prior:
    """Prior Gaussian theo quan sát: mean(x) + phương sai từng chiều."""

    name: str
    mean_fn: object  # Callable[[list[float]], list[float]]
    var: list[float]


def fixed_prior(scene: Scene) -> Prior:
    return Prior("fixed", lambda x: [0.0] * scene.latent_dim, [1.0] * scene.latent_dim)


def adaptive_prior(scene: Scene) -> Prior:
    s2 = optimal_iso_var(scene)
    return Prior("adaptive", lambda x: true_mean(scene, x), [s2] * scene.latent_dim)


def adaptive_diag_prior(scene: Scene) -> Prior:
    sq2 = scene.sigma_q**2
    return Prior(
        "adaptive_diag",
        lambda x: true_mean(scene, x),
        [sq2 + v * v for v in scene.style],
    )


def mean_only_prior(scene: Scene) -> Prior:
    return Prior("mean_only", lambda x: true_mean(scene, x), [1.0] * scene.latent_dim)


def var_only_prior(scene: Scene) -> Prior:
    s2 = scene.sigma_q**2 + scene.tau**2 + scene.style_norm**2 / scene.latent_dim
    return Prior("var_only", lambda x: [0.0] * scene.latent_dim, [s2] * scene.latent_dim)


def shrunk_prior(scene: Scene, alpha: float, est_noise: float, seed: int = 7) -> Prior:
    """Trung bình ước lượng = alpha * (mu(x) + eps), eps ~ N(0, est_noise^2 I)
    cố định theo từng quan sát qua hash của x làm tròn — dùng cho quét alpha
    với cùng nhiễu ước lượng (common random numbers)."""
    rng = random.Random(seed)
    cache: dict[tuple, list[float]] = {}

    def mean_fn(x: list[float]) -> list[float]:
        key = tuple(round(t, 6) for t in x)
        if key not in cache:
            cache[key] = [rng.gauss(0.0, est_noise) for _ in range(scene.latent_dim)]
        mu = true_mean(scene, x)
        eps = cache[key]
        return [alpha * (mu[i] + eps[i]) for i in range(scene.latent_dim)]

    s2 = optimal_iso_var(scene)
    return Prior(f"shrunk_a{alpha}", mean_fn, [s2] * scene.latent_dim)


def optimal_shrinkage(scene: Scene, est_noise: float) -> float:
    """alpha* tối thiểu E||mu - alpha(mu+eps)||^2 theo từng chiều."""
    return scene.tau**2 / (scene.tau**2 + est_noise**2)


# ------------------------------------------------------------- learned prior

def _solve(matrix: list[list[float]], rhs: list[float]) -> list[float]:
    """Gaussian elimination with partial pivoting (hệ nhỏ)."""
    n = len(rhs)
    aug = [row[:] + [rhs[i]] for i, row in enumerate(matrix)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(aug[r][col]))
        aug[col], aug[piv] = aug[piv], aug[col]
        d = aug[col][col]
        for r in range(n):
            if r != col and aug[r][col] != 0.0:
                f = aug[r][col] / d
                for c in range(col, n + 1):
                    aug[r][c] -= f * aug[col][c]
    return [aug[i][n] / aug[i][i] for i in range(n)]


def fit_learned_prior(
    scene: Scene, n_train: int, seed: int = 3, ridge: float = 1.0
) -> Prior:
    """Ridge regression quan sát -> trung bình posterior trên demo huấn luyện.

    Nhãn huấn luyện chứa phong cách m v nên phần dư không bao giờ xuống
    dưới ||v||^2; phương sai prior lấy từ phần dư từng chiều.
    """
    rng = random.Random(seed)
    d = scene.obs_dim
    L = scene.latent_dim
    xtx = [[0.0] * d for _ in range(d)]
    xty = [[0.0] * L for _ in range(d)]
    samples = []
    for _ in range(n_train):
        x = sample_obs(scene, rng)
        mode = 1 if rng.random() < 0.5 else -1
        y = posterior_mean(scene, x, mode)
        samples.append((x, y))
        for i in range(d):
            for j in range(d):
                xtx[i][j] += x[i] * x[j]
            for k in range(L):
                xty[i][k] += x[i] * y[k]
    for i in range(d):
        xtx[i][i] += ridge
    weights = [_solve(xtx, [xty[i][k] for i in range(d)]) for k in range(L)]

    def mean_fn(x: list[float]) -> list[float]:
        return [sum(w * t for w, t in zip(weights[k], x)) for k in range(L)]

    resid = [0.0] * L
    for x, y in samples:
        pred = mean_fn(x)
        for k in range(L):
            resid[k] += (y[k] - pred[k]) ** 2
    var = [scene.sigma_q**2 + resid[k] / max(n_train, 1) for k in range(L)]
    return Prior(f"learned_n{n_train}", mean_fn, var)


# ---------------------------------------------------------------- evaluation

def evaluate_kl(scene: Scene, prior: Prior, n_eval: int = 4000, seed: int = 11) -> float:
    """E_{x,m} KL(q || prior) bằng trung bình Monte Carlo trên x (KL từng
    mẫu dạng đóng, m lấy cả hai mode để khử nhiễu phong cách)."""
    rng = random.Random(seed)
    total = 0.0
    for _ in range(n_eval):
        x = sample_obs(scene, rng)
        p_mean = prior.mean_fn(x)
        for mode in (1, -1):
            total += kl_gaussian(
                posterior_mean(scene, x, mode), scene.sigma_q**2, p_mean, prior.var
            )
    return total / (2 * n_eval)


def success_rate(
    scene: Scene,
    prior: Prior,
    radius: float = 1.5,
    n_eval: int = 4000,
    seed: int = 13,
    deterministic_mean: bool = False,
    specified_mode: bool = False,
    obs_noise: float = 0.0,
) -> float:
    """Tỉ lệ mẫu prior rơi trong bán kính quanh tâm phong cách hợp lệ.

    ``obs_noise``: prior chỉ nhìn thấy x + nhiễu (cảm biến mờ) trong khi
    tâm thật vẫn theo x sạch.
    """
    rng = random.Random(seed)
    hits = 0
    for _ in range(n_eval):
        x = sample_obs(scene, rng)
        mode = 1 if rng.random() < 0.5 else -1
        x_seen = (
            [t + rng.gauss(0.0, obs_noise) for t in x] if obs_noise > 0 else x
        )
        p_mean = prior.mean_fn(x_seen)
        if deterministic_mean:
            z = p_mean[:]
        else:
            z = [
                p_mean[i] + rng.gauss(0.0, math.sqrt(prior.var[i]))
                for i in range(scene.latent_dim)
            ]
        mu = true_mean(scene, x)
        centers = [mode] if specified_mode else [1, -1]
        best = min(
            sum((z[i] - (mu[i] + c * scene.style[i])) ** 2 for i in range(scene.latent_dim))
            for c in centers
        )
        if best <= radius * radius:
            hits += 1
    return hits / n_eval


def posterior_success_rate(
    scene: Scene, radius: float = 1.5, n_eval: int = 4000, seed: int = 17
) -> float:
    """Trần huấn luyện: lấy mẫu từ posterior (thấy hành động thật)."""
    rng = random.Random(seed)
    hits = 0
    for _ in range(n_eval):
        x = sample_obs(scene, rng)
        mode = 1 if rng.random() < 0.5 else -1
        center = posterior_mean(scene, x, mode)
        dist2 = sum(rng.gauss(0.0, scene.sigma_q) ** 2 for _ in range(scene.latent_dim))
        if dist2 <= radius * radius:
            hits += 1
    return hits / n_eval


def noncentral_chi2_cdf(x: float, df: int, noncentrality: float) -> float:
    """CDF chi-square không trung tâm qua hỗn hợp Poisson của chi-square
    trung tâm (chuỗi hội tụ nhanh ở tham số đồ chơi)."""
    if x <= 0:
        return 0.0
    lam = noncentrality / 2.0
    weight = math.exp(-lam)
    total = weight * _central_chi2_cdf(x, df)
    cum_weight = weight
    j = 1
    while cum_weight < 1.0 - 1e-12 and j < 10000:
        weight *= lam / j
        cum_weight += weight
        total += weight * _central_chi2_cdf(x, df + 2 * j)
        j += 1
    return total


def _central_chi2_cdf(x: float, df: int) -> float:
    """Gamma chính quy hóa dưới P(df/2, x/2) bằng chuỗi."""
    a = df / 2.0
    t = x / 2.0
    term = 1.0 / a
    total = term
    n = 1
    while n < 10000:
        term *= t / (a + n)
        total += term
        if term < 1e-15 * total:
            break
        n += 1
    return total * math.exp(-t + a * math.log(t) - math.lgamma(a))


def specified_mode_success_analytic(
    scene: Scene, prior_mean_offset2: float, var: float, radius: float = 1.5
) -> float:
    """P(thành công | mode chỉ định) khi z ~ N(tâm + offset, var I):
    ||z - tâm||^2 / var ~ chi-square không trung tâm."""
    return noncentral_chi2_cdf(
        radius * radius / var, scene.latent_dim, prior_mean_offset2 / var
    )
