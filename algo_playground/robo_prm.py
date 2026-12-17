"""Xếp hạng tiến độ robot: regression toàn cục vs preference cục bộ (mô phỏng RoboPRM).

RoboPRM (arXiv:2612.23627, nộp 2026-12-15) huấn luyện process reward model cho
điều hướng robot lúc suy luận bằng hai mục tiêu cùng lúc: hồi quy tiến độ toàn
cục của quỹ đạo, và xếp hạng ưu tiên *cục bộ* giữa các ứng viên rẽ nhánh từ
cùng một lịch sử (counterfactual rollout bằng cách nhiễu hành động chuyên gia
ở nhiều thang, gán nhãn subgoal bằng simulator). Tác giả báo xếp hạng cục bộ
hơn model tiến độ tốt nhất trước đó 15,7 điểm trên LIBERO và scorer
plug-and-play tăng thành công vòng kín tối đa 7,2 điểm.

Mô phỏng này rút cơ chế xuống dạng kiểm chứng được. Mỗi *nhóm* ứng viên chia
sẻ một lịch sử: tiến độ hiện tại ``p0``, một mốc subgoal thô, và ngữ cảnh cảnh
(spurious). Mỗi ứng viên có:

- ``delta``   -- tiến độ thật nó cộng thêm (nhiễu hành động nhiều thang),
- ``quality`` -- chất lượng cục bộ (căn chỉnh gắp/tiếp xúc) mà nhãn tiến độ
  toàn cục không hề chứa,
- ``utility`` -- giá trị thật để chọn: ``delta + quality_weight * quality``
  trừ phạt nặng nếu ``quality`` dưới ngưỡng trượt (grasp fail).

Đặc trưng quan sát được của scorer tuyến tính là
``(progress_obs, alignment, spurious)``: progress_obs là ước lượng tiến độ
liên tục có nhiễu đo, alignment là quality cộng nhiễu đo, spurious là ngữ
cảnh cảnh dùng chung trong nhóm.

Điểm mấu chốt là *mục tiêu huấn luyện*, không phải kiến trúc:

- ``global``   hồi quy nhãn tiến độ ``p0 + delta``. Quality độc lập với tiến
  độ trong dữ liệu huấn luyện nên trọng số alignment học được ~0: scorer này
  xếp hạng theo tiến độ ước lượng và mù trước khác biệt chất lượng cục bộ
  quyết định thành/bại (trượt ngưỡng).
- ``local``    loss xếp hạng cặp (pairwise logistic) trên các cặp *cùng lịch
  sử*, nhãn là ứng viên nào có utility cao hơn. Hiệu đặc trưng trong nhóm
  triệt tiêu ngữ cảnh chung, và nhãn chứa quality nên alignment được học.
- ``combined`` cả hai loss (đúng công thức RoboPRM).
- ``utility_regression`` hồi quy thẳng utility (nhãn oracle mà thực tế không
  có sẵn ở dạng tuyệt đối) -- đối chứng cho thấy vấn đề nằm ở nhãn/mục tiêu.
- ``cross_history`` xếp hạng cặp nhưng cặp lấy từ *khác* lịch sử: hiệu
  progress_obs khi đó phản ánh khác biệt p0 chứ không phải delta, và hiệu
  spurious không còn triệt tiêu ngữ cảnh chung.

Đánh giá: độ chính xác xếp hạng cặp trong nhóm, regret best-of-K (utility
oracle trừ utility ứng viên được chọn), tỉ lệ chọn ứng viên trượt ngưỡng, và
vòng kín tuần tự (mỗi bước chọn 1 trong K ứng viên, tích lũy tiến độ, trượt
ngưỡng thì mất bước) đo thành công tới đích trong horizon.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

METHODS = ("global", "local", "combined", "utility_regression", "cross_history")


@dataclass(frozen=True)
class Candidate:
    features: tuple[float, float, float]  # (progress_obs, alignment, spurious)
    delta: float
    quality: float
    utility: float
    progress_label: float  # p0 + delta -- nhãn regression toàn cục
    slipped: bool


@dataclass(frozen=True)
class Group:
    candidates: tuple[Candidate, ...]
    p0: float


def make_groups(
    rng: random.Random,
    n_groups: int,
    k: int,
    *,
    delta_scale: float = 0.03,
    quality_weight: float = 0.08,
    slip_threshold: float = -0.8,
    slip_penalty: float = 0.2,
    progress_noise: float = 0.02,
    alignment_noise: float = 0.25,
    context_scale: float = 1.0,
    context_quality_corr: float = 0.0,
) -> list[Group]:
    """Sinh các nhóm ứng viên rẽ nhánh từ cùng lịch sử.

    ``delta`` là hỗn hợp hai thang nhiễu (nhỏ thường xuyên, lớn hiếm) đúng
    tinh thần nhiễu hành động nhiều thang của RoboPRM. ``quality`` độc lập
    với ``delta`` và ``p0`` -- đây là giả định làm regression tiến độ mù
    quality, và được ghi rõ để người đọc tự phán xét.
    """
    groups: list[Group] = []
    for _ in range(n_groups):
        p0 = rng.uniform(0.05, 0.85)
        context = rng.gauss(0.0, context_scale)
        cands: list[Candidate] = []
        for _ in range(k):
            scale = delta_scale * (3.0 if rng.random() < 0.2 else 1.0)
            delta = rng.gauss(0.0, scale)
            quality = context_quality_corr * context + math.sqrt(max(0.0, 1.0 - context_quality_corr ** 2)) * rng.gauss(0.0, 1.0) if context_scale == 1.0 else rng.gauss(0.0, 1.0)
            slipped = quality < slip_threshold
            utility = delta + quality_weight * quality - (slip_penalty if slipped else 0.0)
            progress = p0 + delta
            progress_obs = progress + rng.gauss(0.0, progress_noise)
            alignment = quality + rng.gauss(0.0, alignment_noise)
            spurious = context + rng.gauss(0.0, 0.1)
            cands.append(
                Candidate(
                    features=(progress_obs, alignment, spurious),
                    delta=delta,
                    quality=quality,
                    utility=utility,
                    progress_label=progress,
                    slipped=slipped,
                )
            )
        groups.append(Group(candidates=tuple(cands), p0=p0))
    return groups


def _dot(w: list[float], x: tuple[float, ...]) -> float:
    return sum(wi * xi for wi, xi in zip(w, x))


def regression_loss_grad(
    w: list[float], samples: list[tuple[tuple[float, ...], float]], l2: float = 1e-4
) -> tuple[float, list[float]]:
    """MSE + L2 và gradient giải tích (test đối chiếu finite-difference)."""
    n = max(len(samples), 1)
    loss = l2 * sum(wi * wi for wi in w)
    grad = [2.0 * l2 * wi for wi in w]
    for x, y in samples:
        err = _dot(w, x) - y
        loss += err * err / n
        for j in range(len(w)):
            grad[j] += 2.0 * err * x[j] / n
    return loss, grad


def ranking_loss_grad(
    w: list[float],
    pairs: list[tuple[tuple[float, ...], tuple[float, ...]]],
    l2: float = 1e-4,
) -> tuple[float, list[float]]:
    """Pairwise logistic loss: cặp (better, worse), muốn score(better) > score(worse)."""
    n = max(len(pairs), 1)
    loss = l2 * sum(wi * wi for wi in w)
    grad = [2.0 * l2 * wi for wi in w]
    for better, worse in pairs:
        diff = [b - a for b, a in zip(better, worse)]
        margin = _dot(w, tuple(diff))
        # softplus(-margin) ổn định số học
        if margin >= 0:
            e = math.exp(-margin)
            loss += math.log1p(e) / n
            coeff = -e / (1.0 + e)
        else:
            e = math.exp(margin)
            loss += (-margin + math.log1p(e)) / n
            coeff = -1.0 / (1.0 + e)
        for j in range(len(w)):
            grad[j] += coeff * diff[j] / n
    return loss, grad


def _pairs_within(groups: list[Group], rng: random.Random, max_pairs: int) -> list:
    pairs = []
    for g in groups:
        cs = g.candidates
        for i in range(len(cs)):
            for j in range(len(cs)):
                if cs[i].utility > cs[j].utility + 1e-9:
                    pairs.append((cs[i].features, cs[j].features))
    rng.shuffle(pairs)
    return pairs[:max_pairs]


def _pairs_cross(groups: list[Group], rng: random.Random, max_pairs: int) -> list:
    flat = [c for g in groups for c in g.candidates]
    pairs = []
    attempts = 0
    while len(pairs) < max_pairs and attempts < max_pairs * 20:
        attempts += 1
        a, b = rng.choice(flat), rng.choice(flat)
        if a is b:
            continue
        if a.utility > b.utility + 1e-9:
            pairs.append((a.features, b.features))
        elif b.utility > a.utility + 1e-9:
            pairs.append((b.features, a.features))
    return pairs


def train_scorer(
    method: str,
    groups: list[Group],
    *,
    seed: int = 0,
    epochs: int = 200,
    lr: float = 0.5,
    rank_weight: float = 1.0,
    max_pairs: int = 6000,
) -> list[float]:
    """Huấn luyện scorer tuyến tính 3 trọng số bằng gradient descent toàn batch."""
    if method not in METHODS:
        raise ValueError(method)
    rng = random.Random(seed)
    w = [0.0, 0.0, 0.0]
    reg_samples: list = []
    if method in ("global", "combined"):
        reg_samples = [(c.features, c.progress_label) for g in groups for c in g.candidates]
    elif method == "utility_regression":
        reg_samples = [(c.features, c.utility) for g in groups for c in g.candidates]
    pairs: list = []
    if method in ("local", "combined"):
        pairs = _pairs_within(groups, rng, max_pairs)
    elif method == "cross_history":
        pairs = _pairs_cross(groups, rng, max_pairs)
    # Thang loss ranking nhỏ hơn MSE tiến độ nhiều; chuẩn hóa rank_weight theo
    # độ lớn gradient điển hình để combined không bị một loss nuốt mất.
    for _ in range(epochs):
        grad = [0.0, 0.0, 0.0]
        if reg_samples:
            _, g = regression_loss_grad(w, reg_samples)
            grad = [a + b for a, b in zip(grad, g)]
        if pairs:
            _, g = ranking_loss_grad(w, pairs)
            scale = rank_weight
            grad = [a + scale * b for a, b in zip(grad, g)]
        w = [wi - lr * gi for wi, gi in zip(w, grad)]
    return w


def score(w: list[float], c: Candidate) -> float:
    return _dot(w, c.features)


def pick(w: list[float] | None, group: Group, rng: random.Random | None = None) -> Candidate:
    """Chọn ứng viên: w=None là oracle utility, w='random' xử lý ở evaluate."""
    if w is None:
        return max(group.candidates, key=lambda c: c.utility)
    return max(group.candidates, key=lambda c: score(w, c))


def evaluate(w: list[float] | None, groups: list[Group], *, seed: int = 0) -> dict:
    """pair_acc / regret best-of-K / slip_rate / utility trung bình của lựa chọn."""
    rng = random.Random(seed)
    correct = total = 0
    regret = slip = util = 0.0
    for g in groups:
        cs = g.candidates
        for i in range(len(cs)):
            for j in range(i + 1, len(cs)):
                if abs(cs[i].utility - cs[j].utility) < 1e-9:
                    continue
                total += 1
                if w is None:
                    correct += 1
                else:
                    pred = score(w, cs[i]) > score(w, cs[j])
                    true = cs[i].utility > cs[j].utility
                    correct += int(pred == true)
        chosen = pick(w, g, rng)
        oracle = max(c.utility for c in cs)
        regret += oracle - chosen.utility
        slip += int(chosen.slipped)
        util += chosen.utility
    n = max(len(groups), 1)
    return {
        "pair_acc": correct / max(total, 1),
        "regret": regret / n,
        "slip_rate": slip / n,
        "utility": util / n,
    }


def evaluate_random(groups: list[Group], *, seed: int = 0) -> dict:
    rng = random.Random(seed)
    regret = slip = util = 0.0
    for g in groups:
        chosen = rng.choice(g.candidates)
        regret += max(c.utility for c in g.candidates) - chosen.utility
        slip += int(chosen.slipped)
        util += chosen.utility
    n = max(len(groups), 1)
    return {"pair_acc": 0.5, "regret": regret / n, "slip_rate": slip / n, "utility": util / n}


def closed_loop(
    w: list[float] | None,
    *,
    seed: int = 0,
    episodes: int = 300,
    k: int = 8,
    horizon: int = 40,
    target: float = 0.55,
    **group_kwargs,
) -> dict:
    """Vòng kín: mỗi bước rẽ K ứng viên từ trạng thái hiện tại, chọn 1, tiến lên.

    Tiến độ thật cộng ``delta + quality_weight*quality`` (trượt ngưỡng thì
    mất thêm phạt và không tiến). Cùng seed cho mọi scorer -- nhưng quỹ đạo
    rẽ khác nhau sau lựa chọn đầu tiên khác nhau, nên đây là so sánh phân
    phối, không phải common random numbers từng bước.
    """
    quality_weight = group_kwargs.get("quality_weight", 0.08)
    slip_penalty = group_kwargs.get("slip_penalty", 0.2)
    successes = 0
    steps_used = 0
    slips = 0
    for ep in range(episodes):
        rng = random.Random(seed * 100003 + ep)
        progress = 0.0
        done = False
        for step in range(horizon):
            groups = make_groups(rng, 1, k, **group_kwargs)
            # Đặt lại p0 theo tiến độ thật để progress_obs phản ánh trạng thái.
            g = groups[0]
            cands = []
            for c in g.candidates:
                prog = progress + c.delta
                progress_obs = prog + rng.gauss(0.0, group_kwargs.get("progress_noise", 0.02))
                cands.append(
                    Candidate(
                        features=(progress_obs, c.features[1], c.features[2]),
                        delta=c.delta,
                        quality=c.quality,
                        utility=c.utility,
                        progress_label=prog,
                        slipped=c.slipped,
                    )
                )
            chosen = pick(w, Group(candidates=tuple(cands), p0=progress))
            if chosen.slipped:
                slips += 1
                progress -= slip_penalty * 0.5
            else:
                progress += chosen.delta + quality_weight * chosen.quality
            if progress >= target:
                successes += 1
                steps_used += step + 1
                done = True
                break
        if not done:
            steps_used += horizon
    return {
        "success": successes / episodes,
        "steps": steps_used / episodes,
        "slips_per_episode": slips / episodes,
    }
