"""Bộ nhớ ngoài tự chưng cất nguyên tắc: log thô vs nguyên tắc trừu tượng.

Mô phỏng cơ chế của DiME (arXiv:2612.24873v1, 2026-12-15,
https://arxiv.org/abs/2612.24873v1): bộ nhớ ngoài tự chưng cất *nguyên tắc
phương pháp* cho agent khoa học từ kinh nghiệm của chính nó, không nhãn
đúng, không huấn luyện lại; tác giả báo cáo BioMysteryBench Claude Opus 5.5
đạt 85,6%, DeepSeek V4.1 Flash tăng 67,8 -> 76,7%, và bộ nhớ chuyển được
giữa các agent (số liệu tác giả công bố, chưa tái lập ở đây).

Ở đây cơ chế được rút về bài toán chọn phương pháp đo được chính xác. Mỗi
episode là một nhiệm vụ thuộc một *chế độ* (regime) ẩn; mỗi chế độ có một
phương pháp tốt nhất (thành công 0,9, phương pháp khác 0,4). Agent không
thấy chế độ thật mà thấy một *gợi ý* (cue) đúng với xác suất cue_accuracy,
cộng một bề mặt (surface) gồm dấu vết của họ nhiệm vụ (family) và tín hiệu
gợi ý. Phản hồi thành công/thất bại có thể bị *đầu độc* hệ thống: với xác
suất poison_rate, phản hồi luôn khen một phương pháp sai cố định và chê mọi
phương pháp còn lại, bất kể kết quả thật. Bốn họ bộ nhớ:

- ``GlobalBandit``: không bộ nhớ theo ngữ cảnh, chỉ đếm thành công toàn cục
  theo phương pháp (epsilon-greedy trên trung bình hậu nghiệm).
- ``RawLogMemory``: lưu nguyên văn mọi episode (bề mặt, phương pháp, phản
  hồi), chọn phương pháp theo k láng giềng gần nhất trên bề mặt. Bộ nhớ và
  chi phí truy xuất đều tăng tuyến tính theo số episode.
- ``DistilledMemory``: chưng cất kinh nghiệm thành bảng nguyên tắc
  (gợi ý, phương pháp) -> (thành công, thất bại) có suy giảm (decay) tùy
  chọn; nguyên tắc "được nhận" khi đủ hỗ trợ (min_support) và thắng phương
  pháp nhì một khoảng margin. Kích thước bị chặn ở n_regimes x n_methods.
  Bản ``gated=True`` chỉ hành động theo nguyên tắc đã nhận, chưa nhận thì
  quay về bandit toàn cục; bản không cổng dùng thẳng argmax hậu nghiệm.
- ``OraclePolicy``: biết phương pháp tốt nhất của chế độ thật (trần).

Dòng nhiệm vụ chia pha: pha 1 các họ nhiệm vụ đã thấy, pha 2 họ nhiệm vụ
*hoàn toàn mới* nhưng cùng chế độ (đo chuyển giao), tùy chọn trôi nguyên
tắc (drift: ánh xạ chế độ -> phương pháp tốt nhất quay vòng giữa dòng).
Mọi chính sách chạy trên cùng một dòng nhiệm vụ và cùng các số ngẫu nhiên
thành công/đầu độc theo từng episode (common random numbers) nên so sánh
công bằng; chỉ lựa chọn phương pháp khác nhau.
"""

from __future__ import annotations

import heapq
import math
import random
from dataclasses import dataclass, field

N_REGIMES = 4
N_METHODS = 4
BEST_P = 0.9
OTHER_P = 0.4
# Phân phối chế độ lệch: bandit toàn cục vẫn học được chút gì đó (phương
# pháp của chế độ phổ biến nhất) thay vì ngang ngẫu nhiên.
REGIME_WEIGHTS = (0.4, 0.3, 0.2, 0.1)
SURFACE_DIM = 8


@dataclass(frozen=True)
class Task:
    regime: int          # chế độ thật (ẩn với agent, trừ oracle)
    cue: int             # gợi ý quan sát được
    family: int          # họ nhiệm vụ (bề mặt)
    surface: tuple       # vector bề mặt quan sát được
    phase: int           # 1 = họ đã thấy, 2 = họ mới (chuyển giao)
    u_success: float     # số ngẫu nhiên chung: thành công nếu u < p
    poisoned: bool       # episode này phản hồi bị đầu độc?


def success_prob(regime: int, method: int, best: tuple) -> float:
    return BEST_P if method == best[regime] else OTHER_P


def _family_embedding(family: int, seed: int) -> tuple:
    rng = random.Random(seed * 1_000_003 + family)
    vec = [rng.gauss(0.0, 1.0) for _ in range(SURFACE_DIM)]
    norm = math.sqrt(sum(x * x for x in vec)) or 1.0
    return tuple(x / norm for x in vec)


def generate_stream(
    n_phase1: int = 1600,
    n_phase2: int = 800,
    n_families: int = 40,
    cue_accuracy: float = 0.85,
    poison_rate: float = 0.0,
    surface_scale: float = 1.0,
    regime_signal: float = 1.0,
    seed: int = 1,
) -> list:
    """Sinh dòng nhiệm vụ hai pha; pha 2 dùng họ nhiệm vụ chưa từng thấy."""
    if not 0.0 <= cue_accuracy <= 1.0:
        raise ValueError("cue_accuracy phải trong [0, 1]")
    if not 0.0 <= poison_rate <= 1.0:
        raise ValueError("poison_rate phải trong [0, 1]")
    if n_phase1 < 0 or n_phase2 < 0 or n_families <= 0:
        raise ValueError("số episode/họ nhiệm vụ không hợp lệ")
    rng = random.Random(seed)
    tasks = []
    for phase, count in ((1, n_phase1), (2, n_phase2)):
        for _ in range(count):
            regime = rng.choices(range(N_REGIMES), weights=REGIME_WEIGHTS)[0]
            if rng.random() < cue_accuracy:
                cue = regime
            else:
                cue = rng.choice([r for r in range(N_REGIMES) if r != regime])
            family = rng.randrange(n_families) + (0 if phase == 1 else n_families)
            emb = _family_embedding(family, seed)
            surface = tuple(x * surface_scale for x in emb) + tuple(
                regime_signal if r == cue else 0.0 for r in range(N_REGIMES)
            )
            tasks.append(
                Task(
                    regime=regime,
                    cue=cue,
                    family=family,
                    surface=surface,
                    phase=phase,
                    u_success=rng.random(),
                    poisoned=rng.random() < poison_rate,
                )
            )
    return tasks


class GlobalBandit:
    """Không bộ nhớ ngữ cảnh: đếm toàn cục theo phương pháp."""

    def __init__(self, epsilon: float = 0.05):
        self.epsilon = epsilon
        self.counts = [[0.0, 0.0] for _ in range(N_METHODS)]  # [thành công, thất bại]

    def _mean(self, method: int) -> float:
        s, f = self.counts[method]
        return (s + 1.0) / (s + f + 2.0)

    def choose(self, task: Task, rng: random.Random) -> int:
        if rng.random() < self.epsilon:
            return rng.randrange(N_METHODS)
        return max(range(N_METHODS), key=self._mean)

    def observe(self, task: Task, method: int, feedback: bool) -> None:
        self.counts[method][0 if feedback else 1] += 1.0

    def memory_size(self) -> int:
        return N_METHODS


class RawLogMemory:
    """Log nguyên văn mọi episode; chọn theo k láng giềng trên bề mặt."""

    def __init__(self, k: int = 25, epsilon: float = 0.05):
        if k <= 0:
            raise ValueError("k phải dương")
        self.k = k
        self.epsilon = epsilon
        self.log = []  # (surface, method, feedback)
        self.distance_evals = 0

    def choose(self, task: Task, rng: random.Random) -> int:
        if not self.log or rng.random() < self.epsilon:
            return rng.randrange(N_METHODS)
        surf = task.surface

        def dist(entry):
            self.distance_evals += 1
            return math.dist(surf, entry[0])

        scored = [(dist(entry), entry) for entry in self.log]
        neighbours = heapq.nsmallest(min(self.k, len(scored)), scored, key=lambda t: t[0])
        score = [1.0] * N_METHODS   # Laplace prior: 1 thành công giả
        weight = [2.0] * N_METHODS  # ... trên tổng trọng số giả 2
        for d, entry in neighbours:
            w = 1.0 / (1.0 + d)
            weight[entry[1]] += w
            if entry[2]:
                score[entry[1]] += w
        return max(range(N_METHODS), key=lambda m: score[m] / weight[m])

    def observe(self, task: Task, method: int, feedback: bool) -> None:
        self.log.append((task.surface, method, feedback))

    def memory_size(self) -> int:
        return len(self.log)


class DistilledMemory:
    """Bảng nguyên tắc (gợi ý, phương pháp) chưng cất từ phản hồi.

    decay < 1 làm mọi đếm suy giảm mỗi episode (quên dần, chống trôi nguyên
    tắc). gated=True: chỉ dùng nguyên tắc đã đủ hỗ trợ + margin, còn lại
    theo bandit toàn cục đi kèm.
    """

    def __init__(
        self,
        epsilon: float = 0.05,
        decay: float = 1.0,
        min_support: float = 20.0,
        margin: float = 0.15,
        gated: bool = False,
        gated_fallback: str = "least_tried",
    ):
        if not 0.0 < decay <= 1.0:
            raise ValueError("decay phải trong (0, 1]")
        self.epsilon = epsilon
        self.decay = decay
        self.min_support = min_support
        self.margin = margin
        if gated_fallback not in ("least_tried", "global"):
            raise ValueError("gated_fallback phải là 'least_tried' hoặc 'global'")
        self.gated = gated
        self.gated_fallback = gated_fallback
        self.counts = {
            (r, m): [0.0, 0.0] for r in range(N_REGIMES) for m in range(N_METHODS)
        }
        self.global_bandit = GlobalBandit(epsilon=0.0)

    def _mean(self, cue: int, method: int) -> float:
        s, f = self.counts[(cue, method)]
        return (s + 1.0) / (s + f + 2.0)

    def principle(self, cue: int):
        """Phương pháp nguyên tắc đã nhận cho gợi ý này, hoặc None."""
        ranked = sorted(range(N_METHODS), key=lambda m: self._mean(cue, m), reverse=True)
        best, second = ranked[0], ranked[1]
        support = sum(self.counts[(cue, best)])
        if support >= self.min_support and (
            self._mean(cue, best) - self._mean(cue, second) >= self.margin
        ):
            return best
        return None

    def principles(self) -> dict:
        return {r: self.principle(r) for r in range(N_REGIMES)}

    def choose(self, task: Task, rng: random.Random) -> int:
        if rng.random() < self.epsilon:
            return rng.randrange(N_METHODS)
        if self.gated:
            adopted = self.principle(task.cue)
            if adopted is not None:
                return adopted
            if self.gated_fallback == "global":
                return self.global_bandit.choose(task, rng)
            # Chưa có nguyên tắc: thử phương pháp ít bằng chứng nhất cho
            # gợi ý này, nếu không cổng hỗ trợ không bao giờ mở được cho
            # phương pháp khác phương pháp toàn cục phổ biến.
            return min(
                range(N_METHODS),
                key=lambda m: sum(self.counts[(task.cue, m)]),
            )
        return max(range(N_METHODS), key=lambda m: self._mean(task.cue, m))

    def observe(self, task: Task, method: int, feedback: bool) -> None:
        if self.decay < 1.0:
            for cell in self.counts.values():
                cell[0] *= self.decay
                cell[1] *= self.decay
        self.counts[(task.cue, method)][0 if feedback else 1] += 1.0
        self.global_bandit.observe(task, method, feedback)

    def memory_size(self) -> int:
        return len(self.counts) + self.global_bandit.memory_size()


class OraclePolicy:
    """Biết ánh xạ chế độ -> phương pháp tốt nhất hiện hành."""

    def __init__(self):
        self.best = tuple(range(N_REGIMES))

    def choose(self, task: Task, rng: random.Random) -> int:
        return self.best[task.regime]

    def observe(self, task: Task, method: int, feedback: bool) -> None:
        pass

    def memory_size(self) -> int:
        return 0


@dataclass
class RunReport:
    success_by_phase: dict = field(default_factory=dict)  # phase -> tỉ lệ
    overall: float = 0.0
    memory_size: int = 0
    wrong_principles: int = 0   # nguyên tắc đã nhận nhưng sai (cuối dòng)
    adopted_principles: int = 0
    distance_evals: int = 0     # chỉ RawLogMemory


def run_stream(policy, tasks: list, seed: int = 1, drift_at: int = None) -> RunReport:
    """Chạy một chính sách trên dòng nhiệm vụ.

    drift_at: chỉ số episode mà ánh xạ chế độ -> phương pháp tốt nhất quay
    vòng một nấc (nguyên tắc cũ thành sai). Phương pháp bị đầu độc khen là
    phương pháp kế tiếp phương pháp tốt nhất hiện hành.
    """
    rng = random.Random(seed * 7919 + 13)
    best = tuple(range(N_REGIMES))
    if isinstance(policy, OraclePolicy):
        policy.best = best
    wins = {}
    totals = {}
    for i, task in enumerate(tasks):
        if drift_at is not None and i == drift_at:
            best = tuple((b + 1) % N_METHODS for b in best)
            if isinstance(policy, OraclePolicy):
                policy.best = best
        method = policy.choose(task, rng)
        success = task.u_success < success_prob(task.regime, method, best)
        if task.poisoned:
            feedback = method == (best[task.regime] + 1) % N_METHODS
        else:
            feedback = success
        policy.observe(task, method, feedback)
        wins[task.phase] = wins.get(task.phase, 0) + success
        totals[task.phase] = totals.get(task.phase, 0) + 1
    report = RunReport(
        success_by_phase={p: wins[p] / totals[p] for p in sorted(totals)},
        overall=sum(wins.values()) / max(1, sum(totals.values())),
        memory_size=policy.memory_size(),
        distance_evals=getattr(policy, "distance_evals", 0),
    )
    if isinstance(policy, DistilledMemory):
        principles = policy.principles()
        report.adopted_principles = sum(1 for v in principles.values() if v is not None)
        report.wrong_principles = sum(
            1 for cue, m in principles.items() if m is not None and m != best[cue]
        )
    return report
