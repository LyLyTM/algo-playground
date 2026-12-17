"""Khám phá có kiểm toán độc lập (mô phỏng Audited Discovery).

Bối cảnh: agent khoa học tự test hàng trăm giả thuyết trên dữ liệu rồi tự
báo cáo phát hiện — chọn lọc trên cùng dữ liệu đã dùng để test khiến một
phần lớn claim là sai. Audited Discovery (arXiv:2612.23740, 2026-12-15)
tách khám phá khỏi báo cáo: agent khám phá trên một phần dữ liệu và đăng
ký claim ứng viên, một audit độc lập test các claim đó trên holdout và
chọn báo cáo dưới kiểm soát FDR (false discovery rate). Tác giả báo
18–66% claim tự báo cáo là sai trên 5 hệ agent synthetic/semi-synthetic,
sau audit FDR quan sát tối đa 1,3%, và ở cùng mức FDR audit báo nhiều
phát hiện đúng hơn correction ngay trên dữ liệu khám phá (số liệu tác giả
công bố, chưa tự tái lập ở đây).

Mô hình đồ chơi giữ đúng cơ chế quyết định:

- ``m`` giả thuyết, tỉ lệ ``pi1`` là hiệu ứng thật với độ lớn ``delta``
  (noncentrality nếu dùng toàn bộ dữ liệu). Dữ liệu chia: khám phá chiếm
  tỉ lệ ``f``, holdout audit chiếm ``1 - f``. Thống kê z một phía:
  ``z_disc ~ N(delta*sqrt(f), 1)`` cho giả thuyết thật, ``N(0, 1)`` cho
  null; ``z_audit`` tương tự với ``sqrt(1 - f)``, độc lập với khám phá.
- **Peeking / forking paths**: agent thử ``tries`` phân tích cho mỗi giả
  thuyết trên dữ liệu khám phá và giữ p nhỏ nhất. Null p khám phá khi đó
  có phân phối Beta(1, tries) thay vì đều — tự báo cáo phình claim sai,
  nhưng p audit của claim null vẫn đều và độc lập với việc chọn claim,
  nên audit không cần biết agent đã peek bao nhiêu. Đây là tính chất
  "protocol không phụ thuộc loại agent" của paper, kiểm chứng được.
- Chiến lược báo cáo:
  - ``self``: báo mọi claim ``p_disc < alpha`` (tự báo cáo).
  - ``bh_disc``: Benjamini–Hochberg mức ``q`` trên mọi p khám phá
    (correction trên dữ liệu đã peek — tries > 1 làm BH mất bảo đảm).
  - ``audit``: đăng ký claim ``p_disc < claim_alpha``, BH mức ``q`` trên
    p audit của riêng các claim.
  - ``audit_bonf``: như audit nhưng Bonferroni trên claim (FWER thay FDR).
  - ``audit_all``: BH mức ``q`` trên p audit của mọi giả thuyết, không
    lọc claim — đo giá trị của bước đăng ký claim.
  - ``bh_full``: BH mức ``q`` trên z gộp toàn dữ liệu — trần "không peek,
    không chia dữ liệu" mà protocol thật không đạt được sau khi agent đã
    nhìn dữ liệu khám phá.

Oracle: nhãn thật của từng giả thuyết cho FDP (false discovery
proportion) chính xác từng lần chạy; dạng đóng cho kỳ vọng số claim sai
khi tự báo cáo (``m0 * (1 - (1-alpha)**tries)``) và cho power khám phá;
BH trên toàn null có FDR đúng bằng q (độc lập, p liên tục). Winner's
curse đo bằng z khám phá trung bình của claim null so với z audit của
chính chúng (hồi về 0).
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass


# ---------------------------------------------------------------------------
# Xác suất cơ bản
# ---------------------------------------------------------------------------


def norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def p_from_z(z: float) -> float:
    """p một phía cho H1: hiệu ứng dương."""
    return 1.0 - norm_cdf(z)


def power_at(delta: float, frac: float, alpha: float) -> float:
    """Power dạng đóng của test z một phía mức alpha trên tỉ lệ frac dữ liệu.

    Ngưỡng z_alpha giải bằng bisection trên norm_cdf (không cần bảng).
    """
    lo, hi = -10.0, 10.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if p_from_z(mid) > alpha:
            lo = mid
        else:
            hi = mid
    z_alpha = 0.5 * (lo + hi)
    return norm_cdf(delta * math.sqrt(frac) - z_alpha)


def expected_false_claims(m0: int, alpha: float, tries: int) -> float:
    """E[số claim null] khi agent giữ p nhỏ nhất trong ``tries`` lần thử."""
    return m0 * (1.0 - (1.0 - alpha) ** tries)


# ---------------------------------------------------------------------------
# Benjamini–Hochberg / Bonferroni
# ---------------------------------------------------------------------------


def bh_reject(pvalues: list[float], q: float) -> list[bool]:
    """BH step-up: bác bỏ p_(1..k) với k lớn nhất thỏa p_(k) <= q*k/n."""
    n = len(pvalues)
    order = sorted(range(n), key=lambda i: pvalues[i])
    k_max = 0
    for rank, idx in enumerate(order, start=1):
        if pvalues[idx] <= q * rank / n:
            k_max = rank
    reject = [False] * n
    for rank, idx in enumerate(order, start=1):
        if rank <= k_max:
            reject[idx] = True
    return reject


def bonferroni_reject(pvalues: list[float], alpha: float) -> list[bool]:
    n = len(pvalues)
    if n == 0:
        return []
    return [p <= alpha / n for p in pvalues]


# ---------------------------------------------------------------------------
# Mô phỏng một lần chạy
# ---------------------------------------------------------------------------


@dataclass
class Scene:
    truth: list[bool]          # True = hiệu ứng thật
    p_disc: list[float]        # p khám phá (đã gồm peeking: min của tries)
    z_disc_best: list[float]   # z của lần thử tốt nhất (winner's curse)
    p_audit: list[float]       # p holdout, độc lập với khám phá
    z_audit: list[float]
    p_full: list[float]        # p gộp toàn dữ liệu (trần không-peek)


def make_scene(
    m: int = 500,
    pi1: float = 0.1,
    delta: float = 3.0,
    frac: float = 0.5,
    tries: int = 1,
    seed: int = 0,
) -> Scene:
    rng = random.Random(seed)
    m1 = round(m * pi1)
    truth = [True] * m1 + [False] * (m - m1)
    rng.shuffle(truth)
    mu_disc = delta * math.sqrt(frac)
    mu_audit = delta * math.sqrt(1.0 - frac)
    p_disc, z_disc_best, p_audit, z_audit, p_full = [], [], [], [], []
    for is_true in truth:
        # Agent thử `tries` phân tích trên dữ liệu khám phá, giữ z lớn nhất.
        # Lần thử đầu là phân tích "thật" (mang hiệu ứng); các lần thử thêm
        # là biến thể phân tích — với null chúng vẫn là N(0,1) độc lập,
        # với hiệu ứng thật cũng mang tín hiệu (đơn giản hóa ghi rõ: peek
        # không phá tín hiệu thật, chỉ thổi phồng null).
        best_z = max(
            rng.gauss(mu_disc if is_true else 0.0, 1.0) for _ in range(tries)
        )
        za = rng.gauss(mu_audit if is_true else 0.0, 1.0)
        z_disc_best.append(best_z)
        p_disc.append(p_from_z(best_z))
        z_audit.append(za)
        p_audit.append(p_from_z(za))
        # z gộp dùng lần thử đầu tiên về mặt ý tưởng; ở đây xấp xỉ bằng
        # z khám phá tốt nhất khi tries=1 (trần chỉ dùng ở tries=1).
        z_full = math.sqrt(frac) * best_z + math.sqrt(1.0 - frac) * za
        p_full.append(p_from_z(z_full))
    return Scene(truth, p_disc, z_disc_best, p_audit, z_audit, p_full)


@dataclass
class Report:
    strategy: str
    reported: int
    true_found: int
    false_found: int
    fdp: float               # false / reported (0 khi không báo gì)
    claims: int              # số claim đăng ký (audit) hoặc m


def _score(strategy: str, scene: Scene, keep: list[bool], claims: int) -> Report:
    true_found = sum(1 for t, k in zip(scene.truth, keep) if k and t)
    false_found = sum(1 for t, k in zip(scene.truth, keep) if k and not t)
    reported = true_found + false_found
    return Report(
        strategy=strategy,
        reported=reported,
        true_found=true_found,
        false_found=false_found,
        fdp=false_found / reported if reported else 0.0,
        claims=claims,
    )


def evaluate(
    scene: Scene,
    alpha: float = 0.05,
    q: float = 0.05,
    claim_alpha: float = 0.05,
) -> dict[str, Report]:
    m = len(scene.truth)
    out: dict[str, Report] = {}

    keep_self = [p < alpha for p in scene.p_disc]
    out["self"] = _score("self", scene, keep_self, sum(keep_self))

    out["bh_disc"] = _score("bh_disc", scene, bh_reject(scene.p_disc, q), m)

    claim_idx = [i for i, p in enumerate(scene.p_disc) if p < claim_alpha]
    claim_p_audit = [scene.p_audit[i] for i in claim_idx]
    for name, reject in (
        ("audit", bh_reject(claim_p_audit, q)),
        ("audit_bonf", bonferroni_reject(claim_p_audit, q)),
    ):
        keep = [False] * m
        for idx, r in zip(claim_idx, reject):
            keep[idx] = r
        out[name] = _score(name, scene, keep, len(claim_idx))

    out["audit_all"] = _score(
        "audit_all", scene, bh_reject(scene.p_audit, q), m
    )
    out["bh_full"] = _score("bh_full", scene, bh_reject(scene.p_full, q), m)
    return out


def run_average(
    seeds: range | list[int],
    m: int = 500,
    pi1: float = 0.1,
    delta: float = 3.0,
    frac: float = 0.5,
    tries: int = 1,
    alpha: float = 0.05,
    q: float = 0.05,
    claim_alpha: float = 0.05,
) -> dict[str, dict[str, float]]:
    """Trung bình qua nhiều seed: fdr = E[FDP], kèm true/false/claims."""
    totals: dict[str, dict[str, float]] = {}
    n = 0
    for seed in seeds:
        scene = make_scene(m, pi1, delta, frac, tries, seed)
        for name, rep in evaluate(scene, alpha, q, claim_alpha).items():
            acc = totals.setdefault(
                name,
                {"fdr": 0.0, "true": 0.0, "false": 0.0,
                 "reported": 0.0, "claims": 0.0},
            )
            acc["fdr"] += rep.fdp
            acc["true"] += rep.true_found
            acc["false"] += rep.false_found
            acc["reported"] += rep.reported
            acc["claims"] += rep.claims
        n += 1
    for acc in totals.values():
        for key in acc:
            acc[key] /= n
    return totals


def winners_curse(scene: Scene, alpha: float = 0.05) -> dict[str, float]:
    """z khám phá vs z audit trung bình của claim null và claim thật."""
    out = {}
    for label, want_true in (("null", False), ("true", True)):
        idx = [
            i for i in range(len(scene.truth))
            if scene.truth[i] is want_true and scene.p_disc[i] < alpha
        ]
        out[f"{label}_claims"] = float(len(idx))
        out[f"{label}_z_disc"] = (
            sum(scene.z_disc_best[i] for i in idx) / len(idx) if idx else 0.0
        )
        out[f"{label}_z_audit"] = (
            sum(scene.z_audit[i] for i in idx) / len(idx) if idx else 0.0
        )
    return out
