"""Masking tập trung theo prior (mô phỏng Focused Diffusion / FoDi, arXiv:2612.27166).

Ý tưởng gốc: diffusion VLM rời rạc chỉ nhận loss trên token bị mask, mà phần
lớn token đa phương thức không cần thông tin chéo modality nên tín hiệu căn
chỉnh rất thưa. FoDi dùng prior của model autoregressive đa phương thức để
chấm điểm mọi token trong corpus rồi tăng xác suất mask cho token quan trọng
về mặt đa phương thức, chuyển VLM autoregressive thành diffusion VLM. Tác giả
báo thắng nhất quán masking đều ở nhiều ngân sách suy luận (số liệu tác giả
công bố, chưa tự tái lập ở đây).

Mô phỏng thu nhỏ, giải tích được: mỗi token i có độ quan trọng a_i (giá trị
căn chỉnh chéo modality tối đa học được) và thang học tau_i; mask kỳ vọng
m_i lần cho lợi ích lõm a_i * (1 - exp(-m_i / tau_i)). Ngân sách mask tổng
B = rho * n không đổi, xác suất mask mỗi token bị chặn ở 1 (cap). Các chính
sách phân bổ cùng một ngân sách:

- uniform: masking đều (baseline diffusion chuẩn);
- proportional: m_i tỉ lệ score_i**gamma, chặn cap rồi phân bổ lại phần tràn
  (đây là dạng FoDi thu nhỏ; gamma là núm tập trung);
- topk: chỉ mask token điểm cao nhất, mỗi token đủ 1 (gamma -> vô cực);
- clip_lose: tỉ lệ rồi cắt ở 1 và *mất* phần ngân sách tràn (lỗi cài đặt);
- oracle: water-filling KKT tối ưu đúng hàm lợi ích, biết cả a_i lẫn tau_i
  (trần mọi chính sách cùng ngân sách);
- mixture: trộn phân bổ tập trung với uniform theo hệ số sàn eps (bảo hiểm
  khi prior lệch phân phối).

Prior có thể nhiễu (score = a * exp(sigma * z)), lệch phân phối (một phần q
token quan trọng bị prior hạ điểm xuống mức filler và ngược lại), hoặc chỉ
biết loại token chứ không biết độ lớn a trong nhóm quan trọng. Qua nhiều
epoch, phân bổ tĩnh lặp lại cùng xác suất mask, còn bản thích ứng theo phần
dư chấm lại score theo lợi ích biên còn lại a_i * exp(-cum_i / tau_i).

Đây là mô phỏng cơ chế, không phải tái lập huấn luyện VLM thật: đường cong
học lõm dạng mũ và phân phối độ quan trọng hai nhóm là giả định mô hình,
được nêu rõ để mọi kết luận đọc kèm giả định đó.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass


@dataclass(frozen=True)
class Population:
    """Quần thể token: độ quan trọng, thang học và nhãn nhóm quan trọng."""

    importance: tuple[float, ...]
    tau: tuple[float, ...]
    important: tuple[bool, ...]

    def __len__(self) -> int:
        return len(self.importance)


def make_population(
    n: int = 2000,
    p_important: float = 0.1,
    seed: int = 0,
    sigma_importance: float = 0.7,
    filler_importance: float = 0.02,
    sigma_tau: float = 0.0,
) -> Population:
    """Sinh quần thể hai nhóm: token quan trọng (a ~ lognormal trung vị 1)
    và token filler (a quanh ``filler_importance``). ``sigma_tau`` > 0 cho
    thang học tau lognormal độc lập với a (prior không nhìn thấy tau)."""
    if n <= 0:
        raise ValueError("n phải dương")
    if not 0.0 <= p_important <= 1.0:
        raise ValueError("p_important phải thuộc [0, 1]")
    rng = random.Random(seed)
    n_important = round(n * p_important)
    importance: list[float] = []
    tau: list[float] = []
    important: list[bool] = []
    for i in range(n):
        is_important = i < n_important
        if is_important:
            a = math.exp(rng.gauss(0.0, sigma_importance))
        else:
            a = filler_importance * math.exp(rng.gauss(0.0, 0.3))
        importance.append(a)
        tau.append(math.exp(sigma_tau * rng.gauss(0.0, 1.0)) if sigma_tau else 1.0)
        important.append(is_important)
    order = list(range(n))
    rng.shuffle(order)
    return Population(
        importance=tuple(importance[i] for i in order),
        tau=tuple(tau[i] for i in order),
        important=tuple(important[i] for i in order),
    )


def total_gain(pop: Population, masks: list[float]) -> float:
    """Tổng lợi ích sum a_i (1 - exp(-m_i / tau_i))."""
    return sum(
        a * (1.0 - math.exp(-m / t))
        for a, t, m in zip(pop.importance, pop.tau, masks)
    )


def gain_by_group(pop: Population, masks: list[float]) -> tuple[float, float]:
    """(lợi ích nhóm quan trọng, lợi ích nhóm filler)."""
    imp = fil = 0.0
    for a, t, m, flag in zip(pop.importance, pop.tau, masks, pop.important):
        g = a * (1.0 - math.exp(-m / t))
        if flag:
            imp += g
        else:
            fil += g
    return imp, fil


def marginal_gain(pop: Population, masks: list[float]) -> list[float]:
    """Lợi ích biên d(gain)/d(m_i) = (a_i / tau_i) exp(-m_i / tau_i)."""
    return [
        (a / t) * math.exp(-m / t)
        for a, t, m in zip(pop.importance, pop.tau, masks)
    ]


def _check_budget(n: int, budget: float, cap: float) -> None:
    if budget < 0.0 or budget > cap * n + 1e-9:
        raise ValueError("ngân sách phải thuộc [0, cap * n]")


def allocate_uniform(n: int, budget: float) -> list[float]:
    """Masking đều: mọi token cùng xác suất budget / n."""
    _check_budget(n, budget, 1.0)
    return [budget / n] * n


def allocate_proportional(
    scores: list[float] | tuple[float, ...],
    budget: float,
    gamma: float = 1.0,
    cap: float = 1.0,
) -> list[float]:
    """m_i = min(cap, c * score_i**gamma), hằng số c chọn để tổng đúng ngân
    sách (phần tràn cap được phân bổ lại cho token chưa chạm cap).
    gamma = 0 cho đúng phân bổ đều."""
    n = len(scores)
    _check_budget(n, budget, cap)
    if gamma < 0.0:
        raise ValueError("gamma không âm")
    weights = [max(s, 0.0) ** gamma for s in scores]
    if sum(weights) <= 0.0:
        return allocate_uniform(n, budget) if cap >= budget / n else [cap] * n

    def total(c: float) -> float:
        return sum(min(cap, c * w) for w in weights)

    lo, hi = 0.0, 1.0
    while total(hi) < budget:
        hi *= 2.0
    for _ in range(70):
        mid = 0.5 * (lo + hi)
        if total(mid) < budget:
            lo = mid
        else:
            hi = mid
    return [min(cap, hi * w) for w in weights]


def allocate_clip_lose(
    scores: list[float] | tuple[float, ...], rho: float, gamma: float = 1.0
) -> list[float]:
    """Bản cài đặt ngây thơ: xác suất tỉ lệ score**gamma chuẩn hóa theo trung
    bình rồi cắt ở 1; phần ngân sách tràn qua cap bị mất, không phân bổ lại."""
    n = len(scores)
    weights = [max(s, 0.0) ** gamma for s in scores]
    mean_w = sum(weights) / n
    if mean_w <= 0.0:
        return [rho] * n
    return [min(1.0, rho * w / mean_w) for w in weights]


def allocate_topk(
    scores: list[float] | tuple[float, ...], budget: float, cap: float = 1.0
) -> list[float]:
    """Chỉ mask token điểm cao nhất, mỗi token đủ cap (tập trung cực đoan)."""
    n = len(scores)
    _check_budget(n, budget, cap)
    masks = [0.0] * n
    left = budget
    for i in sorted(range(n), key=lambda i: -scores[i]):
        take = min(cap, left)
        masks[i] = take
        left -= take
        if left <= 1e-12:
            break
    return masks


def allocate_oracle(pop: Population, budget: float, cap: float = 1.0) -> list[float]:
    """Water-filling KKT: tối đa hóa tổng lợi ích lõm dưới ngân sách và cap.
    Token nội bộ (0 < m_i < cap) có lợi ích biên bằng nhau lambda."""
    n = len(pop)
    _check_budget(n, budget, cap)

    def masks_at(lam: float) -> list[float]:
        out = []
        for a, t in zip(pop.importance, pop.tau):
            if a <= t * lam:
                out.append(0.0)
            else:
                out.append(min(cap, t * math.log(a / (t * lam))))
        return out

    lo, hi = 1e-15, 1e6
    for _ in range(90):
        mid = math.sqrt(lo * hi)
        if sum(masks_at(mid)) > budget:
            lo = mid
        else:
            hi = mid
    return masks_at(hi)


def mix_allocations(
    focused: list[float], uniform: list[float], eps: float
) -> list[float]:
    """Trộn sàn bảo hiểm: (1 - eps) * focused + eps * uniform.
    eps = 0 là tập trung thuần, eps = 1 là masking đều."""
    if not 0.0 <= eps <= 1.0:
        raise ValueError("eps phải thuộc [0, 1]")
    return [(1.0 - eps) * f + eps * u for f, u in zip(focused, uniform)]


def noisy_prior(pop: Population, sigma: float, seed: int = 0) -> list[float]:
    """Score prior nhiễu nhân lognormal: a_i * exp(sigma * z_i)."""
    rng = random.Random(seed)
    return [a * math.exp(sigma * rng.gauss(0.0, 1.0)) for a in pop.importance]


def shifted_prior(pop: Population, q: float, seed: int = 0) -> list[float]:
    """Prior lệch phân phối: một phần q token quan trọng bị hạ điểm xuống
    mức filler (0,02) và cùng số token filler bị nâng điểm lên 1,0 — prior
    học từ phân phối cũ nơi hai nhóm đã hoán đổi một phần."""
    if not 0.0 <= q <= 1.0:
        raise ValueError("q phải thuộc [0, 1]")
    rng = random.Random(seed)
    scores = list(pop.importance)
    imp_idx = [i for i, f in enumerate(pop.important) if f]
    fil_idx = [i for i, f in enumerate(pop.important) if not f]
    rng.shuffle(imp_idx)
    rng.shuffle(fil_idx)
    k = int(q * len(imp_idx))
    for i in imp_idx[:k]:
        scores[i] = 0.02
    for i in fil_idx[:k]:
        scores[i] = 1.0
    return scores


def type_only_prior(pop: Population) -> list[float]:
    """Prior chỉ biết loại token (quan trọng/filler), không biết độ lớn a."""
    return [1.0 if f else 0.02 for f in pop.important]


def run_epochs(
    pop: Population,
    epochs: int,
    rho: float,
    policy: str,
    gamma: float = 1.0,
) -> list[float]:
    """Mask tích lũy sau ``epochs`` epoch, mỗi epoch ngân sách rho * n.

    - ``uniform``: đều mọi epoch;
    - ``static``: cùng một phân bổ theo prior hoàn hảo lặp lại (FoDi tĩnh);
    - ``adaptive``: mỗi epoch chấm lại score theo phần dư a_i exp(-cum/tau_i)
      rồi phân bổ tỉ lệ — lan dần sang token chưa bão hòa;
    - ``oracle``: water-filling trên tổng ngân sách epochs * rho * n với
      cap = epochs (trần tích lũy)."""
    n = len(pop)
    budget = rho * n
    if policy == "uniform":
        return [epochs * rho] * n
    if policy == "static":
        per_epoch = allocate_proportional(list(pop.importance), budget, gamma)
        return [epochs * m for m in per_epoch]
    if policy == "adaptive":
        cum = [0.0] * n
        for _ in range(epochs):
            scores = [
                a * math.exp(-c / t)
                for a, t, c in zip(pop.importance, pop.tau, cum)
            ]
            step = allocate_proportional(scores, budget, gamma)
            cum = [c + s for c, s in zip(cum, step)]
        return cum
    if policy == "oracle":
        return allocate_oracle(pop, epochs * budget, cap=float(epochs))
    raise ValueError(f"policy không biết: {policy}")
