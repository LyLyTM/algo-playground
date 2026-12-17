"""Quyết định trực tuyến cho metric không phân rã được: gốc Dinkelbach (mô phỏng arXiv:2612.26310).

Bài toán: một dòng mẫu (p_t, y_t) đến tuần tự, p_t = P(y_t = 1) đã biết
(score đã hiệu chuẩn), phải dự đoán 0/1 ngay, không sửa lại được, và toàn bộ
dòng được chấm bằng F1 (hoặc Jaccard) — metric toàn cục trên confusion
matrix, không phân rã thành tổng loss từng mẫu. Ngưỡng 0,5 tối ưu accuracy
thường rất tệ cho F1 khi lớp dương hiếm.

Lý thuyết Dinkelbach: F1 quần thể của một chính sách ngưỡng là tỉ số
2*E[TP] / (E[dự đoán dương] + E[dương thật]). Giá trị tối ưu lambda* là
nghiệm duy nhất của

    h(lambda) = E[max(0, 2p - lambda)] - lambda * E[p] = 0,

và chính sách tối ưu dự đoán dương khi p > lambda*/2 (kết quả cổ điển:
ngưỡng F1 tối ưu bằng một nửa F1 tối ưu). Với Jaccard, ngưỡng tối ưu là
J*/(1+J*) = F1*/2 — cùng một quyết định, vì F1 = 2J/(1+J).

Bản trực tuyến (stochastic Dinkelbach-root): duy trì ước lượng lambda_t,
dự đoán p_t > lambda_t/2, rồi cập nhật lambda bằng Robbins-Monro trên mẫu
subgradient g_t = max(0, 2p_t - lambda_t) - lambda_t * y_t (E[g_t] = h(lambda_t)
khi p hiệu chuẩn). Không cần lưu lịch sử, O(1) bộ nhớ. Đối chứng: oracle
quần thể, ngưỡng cố định 0,5, plug-in lưu toàn bộ p quá khứ rồi giải lại
gốc chính xác, plug-in cửa sổ trượt (quên), ngưỡng chỉnh trên pilot rồi
đóng băng, và các baseline dự đoán tất cả/không gì.

Phân phối của p là hỗn hợp Beta rời rạc hóa trên lưới đều, nên mọi đại
lượng quần thể (lambda*, F1*, h) tính chính xác bằng tổng hữu hạn — oracle
thật, không xấp xỉ Monte Carlo.
"""

from __future__ import annotations

import bisect
import math
import random
from dataclasses import dataclass


# --------------------------------------------------------------------------
# Phân phối score: hỗn hợp Beta trên lưới
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class ScoreDist:
    """Phân phối rời rạc của p = P(y=1): support + trọng số (tổng 1)."""

    support: tuple[float, ...]
    weights: tuple[float, ...]

    def __post_init__(self) -> None:
        if len(self.support) != len(self.weights) or not self.support:
            raise ValueError("support/weights phải cùng độ dài, khác rỗng")
        if any(not 0.0 <= p <= 1.0 for p in self.support):
            raise ValueError("p phải nằm trong [0, 1]")
        if any(w < 0.0 for w in self.weights) or sum(self.weights) <= 0.0:
            raise ValueError("trọng số phải không âm, tổng dương")

    @property
    def pi(self) -> float:
        """Tỉ lệ lớp dương quần thể E[p]."""
        return sum(w * p for p, w in zip(self.support, self.weights))

    def sample_p(self, rng: random.Random, cum: list[float] | None = None) -> float:
        if cum is None:
            cum = self.cumulative()
        u = rng.random() * cum[-1]
        return self.support[bisect.bisect_left(cum, u)]

    def cumulative(self) -> list[float]:
        out, acc = [], 0.0
        for w in self.weights:
            acc += w
            out.append(acc)
        return out


def beta_mixture_dist(
    components: list[tuple[float, float, float]], grid: int = 400
) -> ScoreDist:
    """Hỗn hợp Beta rời rạc hóa: components = [(trọng số, alpha, beta), ...]."""
    support, weights = [], []
    for i in range(grid):
        p = (i + 0.5) / grid
        dens = 0.0
        for w, a, b in components:
            log_norm = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
            dens += w * math.exp(
                log_norm + (a - 1.0) * math.log(p) + (b - 1.0) * math.log1p(-p)
            )
        support.append(p)
        weights.append(dens / grid)
    total = sum(weights)
    return ScoreDist(tuple(support), tuple(w / total for w in weights))


def point_dist(pairs: list[tuple[float, float]]) -> ScoreDist:
    """Phân phối điểm khối từ [(p, trọng số), ...] — cho test dựng tay."""
    total = sum(w for _, w in pairs)
    return ScoreDist(
        tuple(p for p, _ in pairs), tuple(w / total for _, w in pairs)
    )


# --------------------------------------------------------------------------
# Lý thuyết quần thể: h(lambda), gốc Dinkelbach, F1 của chính sách ngưỡng
# --------------------------------------------------------------------------

def h_value(dist: ScoreDist, lam: float) -> float:
    """h(lambda) = E[max(0, 2p - lambda)] - lambda*E[p]; giảm, gốc là F1*."""
    return (
        sum(w * max(0.0, 2.0 * p - lam) for p, w in zip(dist.support, dist.weights))
        - lam * dist.pi
    )


def dinkelbach_root(dist: ScoreDist, tol: float = 1e-13) -> float:
    """Giải h(lambda) = 0 bằng chia đôi trên [0, 1] (h(0) = E[p] >= 0,
    h(1) = E[max(0, 2p-1)] - E[p] <= 0)."""
    if dist.pi == 0.0:
        return 0.0
    lo, hi = 0.0, 1.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if h_value(dist, mid) > 0.0:
            lo = mid
        else:
            hi = mid
        if hi - lo < tol:
            break
    return 0.5 * (lo + hi)


def threshold_stats(dist: ScoreDist, tau: float) -> dict:
    """Confusion kỳ vọng (theo tỉ lệ) + F1/Jaccard quần thể của ngưỡng tau
    (dự đoán dương khi p > tau)."""
    tp = sum(w * p for p, w in zip(dist.support, dist.weights) if p > tau)
    fp = sum(w * (1.0 - p) for p, w in zip(dist.support, dist.weights) if p > tau)
    fn = dist.pi - tp
    pred = tp + fp
    f1 = 2.0 * tp / (pred + dist.pi) if pred + dist.pi > 0 else 0.0
    jac = tp / (tp + fp + fn) if tp + fp + fn > 0 else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "pred_rate": pred, "f1": f1, "jaccard": jac}


def best_threshold_grid(dist: ScoreDist) -> tuple[float, float]:
    """Oracle quét mọi ngưỡng ứng viên (điểm giữa các support kề nhau):
    trả (tau tốt nhất, F1 tốt nhất). Đối chứng độc lập cho gốc Dinkelbach."""
    pts = sorted(set(dist.support))
    cands = [-1e-9] + [0.5 * (a + b) for a, b in zip(pts, pts[1:])] + [1.0]
    best_tau, best_f1 = cands[0], -1.0
    for tau in cands:
        f1 = threshold_stats(dist, tau)["f1"]
        if f1 > best_f1:
            best_tau, best_f1 = tau, f1
    return best_tau, best_f1


def hindsight_best(ps: list[float], ys: list[int]) -> tuple[float, float]:
    """Ngưỡng tốt nhất nhìn lại trên dòng đã realized + F1 của nó (quét sắp xếp)."""
    pairs = sorted(zip(ps, ys), reverse=True)
    total_pos = sum(ys)
    tp = fp = 0
    best_tau, best_f1 = 1.0, 0.0
    i = 0
    while i < len(pairs):
        j = i
        while j < len(pairs) and pairs[j][0] == pairs[i][0]:
            if pairs[j][1]:
                tp += 1
            else:
                fp += 1
            j += 1
        denom = (tp + fp) + total_pos
        f1 = 2.0 * tp / denom if denom > 0 else 0.0
        if f1 > best_f1:
            best_f1, best_tau = f1, pairs[i][0]
        i = j
    return best_tau, best_f1


def realized_f1(tp: int, fp: int, fn: int) -> float:
    denom = 2 * tp + fp + fn
    return 2.0 * tp / denom if denom > 0 else 0.0


# --------------------------------------------------------------------------
# Chính sách trực tuyến
# --------------------------------------------------------------------------

class FixedThreshold:
    def __init__(self, tau: float) -> None:
        self.tau = tau

    def predict(self, p: float) -> int:
        return 1 if p > self.tau else 0

    def observe(self, p: float, y: int) -> None:
        pass


class DinkelbachRoot:
    """Robbins-Monro trên gốc Dinkelbach: dự đoán p > lambda/2,
    lambda += eta_t * (max(0, 2p - lambda) - lambda*y), kẹp [0, 1].

    step: "inv" eta = c/(t+t0); "sqrt" eta = c/sqrt(t+t0); "const" eta = c.
    use_y=False thay y bằng p trong số hạng lambda*y (biết p chính xác thì
    phương sai thấp hơn; nhưng nếu score lệch hiệu chuẩn, bản dùng y mới
    nhắm đúng F1 thật — xem benchmark phần lệch hiệu chuẩn).
    """

    def __init__(
        self,
        lam0: float = 0.5,
        c: float = 1.0,
        step: str = "inv",
        t0: float = 10.0,
        use_y: bool = True,
    ) -> None:
        if step not in ("inv", "sqrt", "const"):
            raise ValueError("step phải là inv/sqrt/const")
        self.lam = lam0
        self.c, self.step, self.t0, self.use_y = c, step, t0, use_y
        self.t = 0

    @property
    def tau(self) -> float:
        return self.lam / 2.0

    def predict(self, p: float) -> int:
        return 1 if p > self.tau else 0

    def observe(self, p: float, y: int) -> None:
        self.t += 1
        if self.step == "inv":
            eta = self.c / (self.t + self.t0)
        elif self.step == "sqrt":
            eta = self.c / math.sqrt(self.t + self.t0)
        else:
            eta = self.c
        target = y if self.use_y else p
        g = max(0.0, 2.0 * p - self.lam) - self.lam * target
        self.lam = min(1.0, max(0.0, self.lam + eta * g))


class PluginRoot:
    """Lưu p quá khứ (toàn bộ hoặc cửa sổ W gần nhất), định kỳ giải lại gốc
    Dinkelbach chính xác trên phân phối thực nghiệm. Bộ nhớ O(W)."""

    def __init__(self, window: int | None = None, refresh: int = 25,
                 lam0: float = 0.5) -> None:
        self.window, self.refresh = window, refresh
        self.lam = lam0
        self.history: list[float] = []
        self.t = 0

    @property
    def tau(self) -> float:
        return self.lam / 2.0

    def predict(self, p: float) -> int:
        return 1 if p > self.tau else 0

    def observe(self, p: float, y: int) -> None:
        self.t += 1
        self.history.append(p)
        if self.window is not None and len(self.history) > self.window:
            self.history = self.history[-self.window:]
        if self.t % self.refresh == 0 and self.history:
            # gộp đếm theo giá trị p phân biệt (lưới score hữu hạn) để giải
            # gốc không phải quét toàn bộ lịch sử mỗi vòng chia đôi
            counts: dict[float, int] = {}
            for p in self.history:
                counts[p] = counts.get(p, 0) + 1
            n = len(self.history)
            emp = ScoreDist(
                tuple(counts.keys()), tuple(c / n for c in counts.values())
            )
            self.lam = dinkelbach_root(emp)


class PilotThreshold:
    """Chỉnh ngưỡng trên m mẫu đầu (có nhãn, nhìn lại), rồi đóng băng.
    Trong pilot dự đoán bằng ngưỡng 0,5."""

    def __init__(self, m: int = 500) -> None:
        self.m = m
        self.tau = 0.5
        self._ps: list[float] = []
        self._ys: list[int] = []

    def predict(self, p: float) -> int:
        return 1 if p > self.tau else 0

    def observe(self, p: float, y: int) -> None:
        if len(self._ps) < self.m:
            self._ps.append(p)
            self._ys.append(y)
            if len(self._ps) == self.m:
                tau, _ = hindsight_best(self._ps, self._ys)
                # hindsight_best trả p biên; ngưỡng đặt ngay dưới nó
                self.tau = tau - 1e-9


# --------------------------------------------------------------------------
# Chạy dòng
# --------------------------------------------------------------------------

def run_stream(
    policy,
    dists: list[tuple[ScoreDist, int]],
    seed: int = 0,
    score_transform=None,
    checkpoints: tuple[int, ...] = (),
) -> dict:
    """Chạy policy qua các đoạn (phân phối, độ dài). score_transform q = f(p)
    là score policy nhìn thấy (lệch hiệu chuẩn); nhãn vẫn sinh từ p thật.
    Trả confusion tích lũy, F1 realized, và lambda tại các checkpoint."""
    rng = random.Random(seed)
    tp = fp = fn = tn = 0
    lam_path: dict[int, float] = {}
    t = 0
    for dist, length in dists:
        cum = dist.cumulative()
        for _ in range(length):
            t += 1
            p = dist.sample_p(rng, cum)
            y = 1 if rng.random() < p else 0
            q = score_transform(p) if score_transform else p
            pred = policy.predict(q)
            if pred and y:
                tp += 1
            elif pred:
                fp += 1
            elif y:
                fn += 1
            else:
                tn += 1
            policy.observe(q, y)
            if t in checkpoints and hasattr(policy, "lam"):
                lam_path[t] = policy.lam
    return {
        "tp": tp, "fp": fp, "fn": fn, "tn": tn, "n": t,
        "f1": realized_f1(tp, fp, fn),
        "jaccard": tp / (tp + fp + fn) if tp + fp + fn > 0 else 0.0,
        "pred_rate": (tp + fp) / t if t else 0.0,
        "lam_path": lam_path,
        "lam_final": getattr(policy, "lam", None),
    }
