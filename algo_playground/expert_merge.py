"""Hợp nhất nhiều expert RL: drift siêu cộng tính và selective reversion.

Bối cảnh: Merging RL Experts (arXiv:2612.24751v1, nộp 2026-12-15) cộng
cập nhật trọng số của nhiều expert RL huấn luyện độc lập. Năng lực chuyên
biệt giữ được, nhưng độ lệch phân phối trên miền tổng quát tăng *siêu cộng
tính* — KL của bản hợp nhất bằng 1,21-1,97 lần tổng KL của từng expert —
và phần lệch tập trung ở một tập nhỏ tọa độ nhạy dùng chung mà mọi expert
cùng đẩy theo một hướng (kiểu trôi định dạng/phong cách của RL). Selective
reversion đưa riêng các tọa độ nhạy đó về trọng số gốc, giữ nguyên phần
còn lại: tác giả báo giảm drift 60-80%, vượt uniform scaling ở cùng độ
dịch chuyển tham số (số liệu tác giả công bố, chưa tự tái lập).

Mô hình đồ chơi giữ đúng cơ chế quyết định:

- Không gian tham số ``dim`` tọa độ. Mỗi expert k có cập nhật ``Delta_k``
  gồm: tín hiệu kỹ năng trên khối tọa độ riêng rời nhau của nó, một cú đẩy
  trên tập nhỏ tọa độ *nhạy dùng chung* ``S`` (tương quan ``rho`` giữa các
  expert: ``h_k = sqrt(rho) h_chung + sqrt(1-rho) h_rieng``), và nhiễu nhỏ
  ở mọi nơi còn lại.
- Drift miền tổng quát là dạng toàn phương Fisher (xấp xỉ KL bậc hai):
  ``D(delta) = 0.5 * sum_i f_i delta_i^2`` với ``f_i`` lớn trên ``S``.
  Vì cú đẩy trên ``S`` cùng hướng, ``D(sum Delta_k)`` chứa số hạng chéo
  dương: tỉ số siêu cộng tính kỳ vọng
  ``1 + share_sens * (K-1) * rho`` trong đó ``share_sens`` là phần drift
  của một expert nằm trên ``S``. Kỹ năng riêng rời nhau thì cộng tính
  đúng; siêu cộng tính sinh ra hoàn toàn từ tọa độ dùng chung.
- Retention của expert k: ``1 - L_k(delta)/L_k(0)`` với
  ``L_k(delta) = 0.5 * sum_i w_ki (delta_i - Delta_ki)^2``, ``w=1`` trên
  khối riêng và ``w=overlap_w`` trên ``S``. ``skill_on_sensitive`` cộng
  thêm tín hiệu kỹ năng thật của từng expert lên ``S`` để đo cái giá của
  reversion khi kỹ năng thật sự nằm trên tọa độ nhạy.
- Cách hợp nhất đối chứng:
  - ``sum`` / ``average``: cộng trực tiếp / trung bình (task arithmetic).
  - ``uniform``: ``alpha * sum`` — co mọi tọa độ như nhau.
  - ``ties``: cắt mỗi expert giữ top ``keep`` theo ``|Delta|``, bầu dấu,
    trung bình rời trên các expert còn sống (Yadav et al.).
  - ``dare``: bỏ ngẫu nhiên tỉ lệ ``drop`` của mỗi expert, phóng đại
    ``1/(1-drop)`` rồi trung bình (Yu et al.) — không thiên lệch theo kỳ
    vọng nhưng phương sai thổi drift kỳ vọng lên một lượng dạng đóng.
  - ``revert_*``: lấy ``sum`` rồi đưa ``m`` tọa độ về 0 (về gốc), chọn
    theo độ nhạy thuần ``f_i`` (``sensitivity`` — nhận diện tọa độ nhạy
    như paper), theo điểm tham drift ``f_i delta_i^2`` (``fisher``), theo
    ``|delta_i|`` thuần túy, ngẫu nhiên, hoặc oracle biết đúng tập ``S``.
    Fisher có thể nhiễu lognormal (``fisher_noise``) như khi ước lượng từ
    ít mẫu. Điểm tham ``f_i delta_i^2`` tối ưu drift từng bước nhưng cắn
    cả tọa độ kỹ năng có ``|delta|`` lớn; điểm độ nhạy thuần bảo vệ kỹ
    năng vì nó không nhìn vào độ lớn cập nhật.
- So sánh công bằng hai kiểu: cùng độ dịch chuyển L2 (phóng đại mọi bản
  hợp nhất về cùng ``||delta||`` như paper) và cùng drift (đọc retention
  còn lại). Uniform scaling trả giá retention trên mọi tọa độ kỹ năng;
  reversion chỉ trả giá trên tọa độ nó chạm vào.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass


@dataclass
class Scene:
    dim: int
    fisher: list[float]
    experts: list[list[float]]
    private_blocks: list[list[int]]
    sensitive: list[int]
    retention_weights: list[list[float]]


def make_scene(
    seed: int = 1,
    n_experts: int = 4,
    dim: int = 384,
    n_sensitive: int = 24,
    private_size: int = 48,
    skill_scale: float = 0.10,
    push_scale: float = 0.03,
    rho: float = 0.5,
    noise_scale: float = 0.01,
    fisher_sensitive: float = 8.0,
    fisher_private: float = 0.4,
    fisher_rest: float = 0.15,
    fisher_spread: float = 0.5,
    overlap_w: float = 0.2,
    skill_on_sensitive: float = 0.0,
) -> Scene:
    """Dựng cảnh: khối riêng rời nhau + tập nhạy dùng chung ở đầu tọa độ."""
    if n_sensitive + n_experts * private_size > dim:
        raise ValueError("dim không đủ cho tập nhạy + các khối riêng")
    rng = random.Random(seed)
    sensitive = list(range(n_sensitive))
    blocks = [
        list(range(n_sensitive + k * private_size,
                   n_sensitive + (k + 1) * private_size))
        for k in range(n_experts)
    ]
    owner = {}
    for k, block in enumerate(blocks):
        for i in block:
            owner[i] = k

    def lognormal(median: float) -> float:
        return median * math.exp(fisher_spread * rng.gauss(0.0, 1.0))

    fisher = []
    for i in range(dim):
        if i < n_sensitive:
            fisher.append(lognormal(fisher_sensitive))
        elif i in owner:
            fisher.append(lognormal(fisher_private))
        else:
            fisher.append(lognormal(fisher_rest))

    h_common = [rng.gauss(0.0, 1.0) for _ in sensitive]
    experts: list[list[float]] = []
    weights: list[list[float]] = []
    for k in range(n_experts):
        delta = [noise_scale * rng.gauss(0.0, 1.0) for _ in range(dim)]
        for i in blocks[k]:
            delta[i] += skill_scale * rng.gauss(0.0, 1.0)
        for j, i in enumerate(sensitive):
            h = math.sqrt(rho) * h_common[j] + math.sqrt(1.0 - rho) * rng.gauss(0.0, 1.0)
            delta[i] += push_scale * h
            if skill_on_sensitive:
                delta[i] += skill_on_sensitive * rng.gauss(0.0, 1.0)
        experts.append(delta)
        w = [0.0] * dim
        for i in blocks[k]:
            w[i] = 1.0
        for i in sensitive:
            w[i] = overlap_w
        weights.append(w)
    return Scene(dim, fisher, experts, blocks, sensitive, weights)


def drift(scene: Scene, delta: list[float]) -> float:
    """D(delta) = 0.5 * sum f_i delta_i^2 (xấp xỉ KL bậc hai)."""
    return 0.5 * sum(f * d * d for f, d in zip(scene.fisher, delta))


def retention(scene: Scene, delta: list[float]) -> tuple[float, float]:
    """(trung bình, min) của 1 - L_k(delta)/L_k(0) trên các expert."""
    vals = []
    for target, w in zip(scene.experts, scene.retention_weights):
        loss = 0.5 * sum(wi * (d - t) ** 2 for wi, d, t in zip(w, delta, target))
        base = 0.5 * sum(wi * t * t for wi, t in zip(w, target))
        vals.append(1.0 - loss / base if base > 0 else 1.0)
    return sum(vals) / len(vals), min(vals)


def evaluate(scene: Scene, delta: list[float]) -> dict:
    mean_ret, min_ret = retention(scene, delta)
    total = drift(scene, delta)
    sens = 0.5 * sum(scene.fisher[i] * delta[i] ** 2 for i in scene.sensitive)
    return {
        "drift": total,
        "retention": mean_ret,
        "retention_min": min_ret,
        "l2": math.sqrt(sum(d * d for d in delta)),
        "sensitive_share": sens / total if total > 0 else 0.0,
    }


def superadditivity(scene: Scene) -> float:
    """D(sum Delta_k) / sum_k D(Delta_k); >1 là siêu cộng tính."""
    merged = merge_sum(scene)
    denom = sum(drift(scene, e) for e in scene.experts)
    return drift(scene, merged) / denom if denom > 0 else 1.0


def expected_superadditivity(n_experts: int, rho: float, sensitive_share: float) -> float:
    """Dạng đóng kỳ vọng: 1 + share_sens * (K-1) * rho.

    Phần riêng/nhiễu cộng tính (số hạng chéo kỳ vọng 0); phần nhạy nhân
    ``1 + (K-1) rho`` vì cú đẩy tương quan rho giữa từng cặp expert.
    """
    return 1.0 + sensitive_share * (n_experts - 1) * rho


def merge_sum(scene: Scene) -> list[float]:
    return [sum(e[i] for e in scene.experts) for i in range(scene.dim)]


def merge_average(scene: Scene) -> list[float]:
    k = len(scene.experts)
    return [d / k for d in merge_sum(scene)]


def merge_uniform(scene: Scene, alpha: float) -> list[float]:
    return [alpha * d for d in merge_sum(scene)]


def merge_ties(scene: Scene, keep: float = 0.2) -> list[float]:
    """TIES: cắt top-keep mỗi expert, bầu dấu, trung bình rời."""
    dim = scene.dim
    m = max(1, round(keep * dim))
    trimmed: list[list[float]] = []
    for e in scene.experts:
        top = set(sorted(range(dim), key=lambda i: -abs(e[i]))[:m])
        trimmed.append([e[i] if i in top else 0.0 for i in range(dim)])
    out = [0.0] * dim
    for i in range(dim):
        vals = [t[i] for t in trimmed if t[i] != 0.0]
        if not vals:
            continue
        sign = 1.0 if sum(vals) >= 0 else -1.0
        kept = [v for v in vals if (v > 0) == (sign > 0)]
        out[i] = sum(kept) / len(kept)
    return out


def merge_dare(scene: Scene, drop: float = 0.9, seed: int = 0) -> list[float]:
    """DARE: bỏ ngẫu nhiên ``drop``, phóng đại 1/(1-drop), trung bình."""
    rng = random.Random(seed)
    k = len(scene.experts)
    out = [0.0] * scene.dim
    for e in scene.experts:
        for i in range(scene.dim):
            if rng.random() >= drop:
                out[i] += e[i] / (1.0 - drop)
    return [d / k for d in out]


def dare_expected_drift(scene: Scene, drop: float) -> float:
    """E[D(dare)] dạng đóng: D(average) + thuế phương sai của việc bỏ.

    Mỗi tọa độ giữ lại với xác suất 1-drop và phóng đại 1/(1-drop) nên
    phương sai cộng thêm ``drop/(1-drop) * Delta_ki^2``; trung bình K
    expert chia phương sai cho K^2.
    """
    k = len(scene.experts)
    base = drift(scene, merge_average(scene))
    var = sum(
        scene.fisher[i] * e[i] ** 2
        for e in scene.experts
        for i in range(scene.dim)
    )
    return base + 0.5 * (drop / (1.0 - drop)) * var / (k * k)


def revert(scene: Scene, delta: list[float], coords: list[int]) -> list[float]:
    """Đưa các tọa độ ``coords`` về 0 (trọng số gốc), giữ nguyên còn lại."""
    out = list(delta)
    for i in coords:
        out[i] = 0.0
    return out


def merge_revert(
    scene: Scene,
    m: int,
    score: str = "fisher",
    fisher_noise: float = 0.0,
    seed: int = 0,
) -> list[float]:
    """Sum rồi revert ``m`` tọa độ điểm cao nhất.

    ``score``: ``sensitivity`` (f_i thuần túy), ``fisher`` (f_i delta_i^2,
    Fisher có thể nhiễu lognormal ``fisher_noise``), ``magnitude``
    (|delta_i|), ``random``, ``oracle`` (đúng tập nhạy, cắt/lấy thêm theo
    f_i delta_i^2 nếu m lệch |S|).
    """
    delta = merge_sum(scene)
    rng = random.Random(seed)
    if score in ("sensitivity", "fisher") and fisher_noise > 0:
        f_hat = [f * math.exp(fisher_noise * rng.gauss(0.0, 1.0)) for f in scene.fisher]
    else:
        f_hat = scene.fisher
    if score == "sensitivity":
        coords = sorted(range(scene.dim), key=lambda i: -f_hat[i])[:m]
    elif score == "oracle":
        ranked = sorted(scene.sensitive, key=lambda i: -scene.fisher[i] * delta[i] ** 2)
        rest = sorted(
            (i for i in range(scene.dim) if i not in set(scene.sensitive)),
            key=lambda i: -scene.fisher[i] * delta[i] ** 2,
        )
        coords = (ranked + rest)[:m]
    elif score == "random":
        coords = rng.sample(range(scene.dim), m)
    elif score == "magnitude":
        coords = sorted(range(scene.dim), key=lambda i: -abs(delta[i]))[:m]
    elif score == "fisher":
        coords = sorted(range(scene.dim), key=lambda i: -f_hat[i] * delta[i] ** 2)[:m]
    else:
        raise ValueError(f"score không biết: {score}")
    return revert(scene, delta, coords)


def scale_to_l2(delta: list[float], target_l2: float) -> list[float]:
    """Phóng đại delta về đúng ||delta||_2 = target_l2 (so cùng dịch chuyển)."""
    norm = math.sqrt(sum(d * d for d in delta))
    if norm == 0:
        return list(delta)
    return [d * target_l2 / norm for d in delta]


def run_average(scenes: list[Scene], methods: dict) -> dict:
    """Trung bình evaluate() của từng method trên nhiều cảnh (seed)."""
    out: dict[str, dict] = {}
    for name, fn in methods.items():
        rows = [evaluate(scene, fn(scene)) for scene in scenes]
        out[name] = {key: sum(r[key] for r in rows) / len(rows) for key in rows[0]}
    return out
