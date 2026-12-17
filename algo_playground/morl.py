"""Huấn luyện RL trên pool nhiều orchestration (mô phỏng MORL / D-MORL).

Bối cảnh: MORL (arXiv:2612.24687, 2026-12-15) huấn luyện một policy RL
trên một pool nhiều orchestration (ReAct, plan-search, plan-verify, ...)
thay vì một orchestration cố định, với các nhóm GRPO độc lập theo từng
orchestration. D-MORL dùng Discounted-UCB phân bổ lại ngân sách rollout
giữa các orchestration, vì giá trị của một orchestration trôi theo năng
lực policy: orchestration đơn giản thắng sớm nhưng chặn trần, orchestration
phức tạp chỉ có ích khi policy đủ giỏi, và một orchestration từng bị đánh
giá thấp phải có cơ hội hồi sinh. Tác giả báo hơn baseline một-orchestration
cùng ngân sách rollout trung bình 5,3 điểm EM trên 7 benchmark Search QA,
OOD multi-hop +7,8 Bamboogle / +5,7 MuSiQue (số liệu tác giả công bố,
chưa tự tái lập ở đây).

Mô hình đồ chơi giữ đúng cơ chế quyết định:

- Policy có một kỹ năng ẩn ``s`` trong [0, 1]. Orchestration ``k`` có
  ngưỡng độ khó ``theta``, độ dốc ``a``, trần reward ``ceil`` và trần kỹ
  năng nó dạy được ``cap``: xác suất thành công
  ``p_k(s) = ceil / (1 + exp(-a (s - theta)))``.
- Mỗi vòng, ngân sách ``groups`` nhóm GRPO (mỗi nhóm ``G`` rollout cùng
  một prompt) được phân bổ cho các orchestration. Advantage GRPO chuẩn
  hóa trong nhóm: nhóm mà mọi rollout cùng thành công hoặc cùng thất
  bại ("nhóm chết") cho advantage bằng 0 — không có tín hiệu học. Tín
  hiệu học của một nhóm tỉ lệ với phương sai reward trong nhóm nhân
  khoảng trống kỹ năng còn dạy được:
  ``signal = p(1-p) * max(0, cap - s)`` (ước lượng không chệch từ nhóm,
  nhân ``G/(G-1)``). Tín hiệu cực đại ở ``p = 0.5``, chết ở cả hai cực
  ``p -> 0`` (quá khó) và ``s -> cap`` (orchestration hết thứ để dạy).
- Bộ phân bổ (allocator) chỉ quan sát reward trung bình của orchestration
  được cấp nhóm; ước lượng của orchestration bị bỏ rơi đóng băng ở giá
  trị cũ trong khi kỹ năng policy đã trôi đi — đây là chỗ discount phát
  huy tác dụng: số đếm hiệu dụng phai theo ``gamma`` mỗi vòng nên bonus
  khám phá của orchestration bị bỏ rơi tự lớn lại.
  - ``single``: toàn bộ ngân sách cho một orchestration cố định.
  - ``uniform``: chia đều (MORL không phân bổ thích ứng).
  - ``greedy`` / ``ucb`` / ``ducb``: bandit theo reward (D-MORL là
    ``ducb``); ``ducb`` với ``gamma = 1`` thoái hóa thành UCB thường.
  - ``sig_greedy`` / ``sig_ucb`` / ``sig_ducb`` (tự thêm): bandit theo
    tín hiệu học ước lượng ``p_hat (1 - p_hat)`` thay vì reward — vì
    reward cao nhất và tín hiệu học cao nhất nằm ở hai orchestration
    khác nhau.
  - ``softmax_sig`` / ``softmax_rew`` (tự thêm): phân bổ tỉ lệ softmax
    kèm sàn khám phá, mọi orchestration luôn được lấy mẫu nên ước lượng
    không bao giờ đóng băng hẳn.
  - ``oracle_signal``: biết ``p_k(s)`` và ``cap`` thật, dồn ngân sách
    vào tín hiệu kỳ vọng lớn nhất (oracle tham lam từng vòng).

Oracle: quy hoạch động (DP) trên lưới kỹ năng với động lực kỳ vọng cho
trần kỹ năng cuối khi biết trước toàn bộ lịch trôi; dạng đóng cho xác
suất nhóm chết ``p^G + (1-p)^G``, advantage của một thành công đơn độc
trong nhóm ``sqrt(G-1)``, và trần kỹ năng tiệm cận ``cap`` khi huấn
luyện một orchestration duy nhất. Mọi bộ phân bổ dùng đúng cùng tổng số
rollout (rollout-matched). Tùy chọn: ``drift(t, k)`` nhân xác suất thành
công (sự cố công cụ sụp rồi hồi phục), ``prompt_sigma`` cho độ khó prompt
lệch ngẫu nhiên theo nhóm.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field


# ---------------------------------------------------------------------------
# Orchestration và tín hiệu học
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Orchestration:
    name: str
    theta: float  # ngưỡng kỹ năng để bắt đầu thành công
    steepness: float  # độ dốc logistic
    ceiling: float  # trần xác suất thành công
    cap: float  # trần kỹ năng orchestration này dạy được


def success_prob(orch: Orchestration, skill: float, prompt_offset: float = 0.0) -> float:
    return orch.ceiling / (1.0 + math.exp(-orch.steepness * (skill - orch.theta - prompt_offset)))


def expected_signal(orch: Orchestration, skill: float) -> float:
    """Tín hiệu học kỳ vọng mỗi nhóm: p(1-p) nhân khoảng trống tới cap."""
    p = success_prob(orch, skill)
    return p * (1.0 - p) * max(0.0, orch.cap - skill)


def dead_group_prob(p: float, group_size: int) -> float:
    """Xác suất nhóm GRPO chết (mọi rollout cùng kết quả): advantage = 0."""
    return p**group_size + (1.0 - p) ** group_size


def group_advantages(rewards: list[float]) -> list[float]:
    """Advantage GRPO chuẩn hóa trong nhóm; nhóm chết cho toàn 0."""
    n = len(rewards)
    mean = sum(rewards) / n
    var = sum((r - mean) ** 2 for r in rewards) / n
    if var == 0.0:
        return [0.0] * n
    std = math.sqrt(var)
    return [(r - mean) / std for r in rewards]


def lone_success_advantage(group_size: int) -> float:
    """Advantage của rollout thành công duy nhất trong nhóm G: sqrt(G-1)."""
    return math.sqrt(group_size - 1)


def ladder_pool() -> list[Orchestration]:
    """Pool 5 orchestration bậc thang: đơn giản dạy sớm chặn trần thấp,
    phức tạp trần cao nhưng chỉ mở khóa khi kỹ năng đủ lớn."""
    return [
        Orchestration("react-simple", 0.05, 14.0, 0.62, 0.38),
        Orchestration("react-search", 0.28, 14.0, 0.74, 0.58),
        Orchestration("plan-search", 0.48, 14.0, 0.84, 0.76),
        Orchestration("plan-verify", 0.66, 14.0, 0.92, 0.90),
        Orchestration("deep-research", 0.82, 14.0, 0.97, 1.00),
    ]


def make_pool(kind: str = "ladder") -> list[Orchestration]:
    ladder = ladder_pool()
    if kind == "ladder":
        return ladder
    if kind == "bridge":  # bỏ hai bậc trung gian, còn một cầu nối
        return [ladder[0], ladder[2], ladder[4]]
    if kind == "gap":  # không cầu nối: đơn giản + sâu nhất
        return [ladder[0], ladder[4]]
    raise ValueError(f"pool không rõ: {kind!r}")


# ---------------------------------------------------------------------------
# Bộ phân bổ ngân sách rollout
# ---------------------------------------------------------------------------


def _split_evenly(groups: int, n: int, offset: int = 0) -> list[int]:
    base, rem = divmod(groups, n)
    counts = [base] * n
    for i in range(rem):
        counts[(offset + i) % n] += 1
    return counts


class Allocator:
    """Giao diện: reset -> (choose -> update) mỗi vòng."""

    name = "base"

    def reset(self, n_arms: int) -> None:
        self.n_arms = n_arms

    def choose(self, t: int, groups: int, skill: float, pool: list[Orchestration]) -> list[int]:
        raise NotImplementedError

    def update(self, obs: list[tuple[int, float, int]]) -> None:
        """obs: (chỉ số orchestration, reward trung bình, số nhóm)."""


class SingleAllocator(Allocator):
    name = "single"

    def __init__(self, arm: int = 0):
        self.arm = arm

    def choose(self, t, groups, skill, pool):
        counts = [0] * self.n_arms
        counts[self.arm] = groups
        return counts


class UniformAllocator(Allocator):
    name = "uniform"

    def choose(self, t, groups, skill, pool):
        # xoay phần dư theo vòng để không thiên vị orchestration đầu
        return _split_evenly(groups, self.n_arms, offset=t)


class BanditAllocator(Allocator):
    """Bandit phân bổ từng nhóm một (số đếm ảo tăng trong vòng).

    objective: 'reward' (D-MORL) hoặc 'signal' (p_hat(1-p_hat), tự thêm).
    mode: 'greedy' | 'ucb' | 'ducb'. Với 'ducb', số đếm và tổng reward
    phai theo gamma mỗi vòng trước khi cộng quan sát mới; gamma=1 cho
    đúng UCB thường (bonus dùng 1/sqrt(n) thay log(t)/n — xem ghi chú
    trong choose).
    """

    def __init__(
        self,
        objective: str = "reward",
        mode: str = "ducb",
        c: float = 0.5,
        gamma: float = 0.90,
    ):
        self.objective = objective
        self.mode = mode
        self.c = c
        self.gamma = gamma
        self.name = f"{'sig_' if objective == 'signal' else ''}{mode}"

    def reset(self, n_arms: int) -> None:
        super().reset(n_arms)
        self.counts = [0.0] * n_arms  # số nhóm hiệu dụng (có thể đã phai)
        self.reward_sum = [0.0] * n_arms

    def _base_value(self, k: int) -> float:
        if self.counts[k] <= 0:
            return 0.0
        p_hat = self.reward_sum[k] / self.counts[k]
        return p_hat * (1.0 - p_hat) if self.objective == "signal" else p_hat

    def _bonus(self, t: int, virtual_count: float) -> float:
        if self.mode == "greedy":
            return 0.0
        if self.mode == "ucb":
            return self.c * math.sqrt(math.log(t + 2) / max(virtual_count, 1e-9))
        # ducb: số đếm đã phai nên bonus tự lớn lại khi bị bỏ rơi;
        # không cần log(t) nữa.
        return self.c * math.sqrt(1.0 / max(virtual_count, 1e-9))

    def choose(self, t, groups, skill, pool):
        if t == 0:
            return _split_evenly(groups, self.n_arms)
        counts = [0] * self.n_arms
        virtual = self.counts[:]
        for _ in range(groups):
            scores = [
                self._base_value(k) + self._bonus(t, virtual[k])
                for k in range(self.n_arms)
            ]
            best = max(range(self.n_arms), key=lambda k: scores[k])
            counts[best] += 1
            virtual[best] += 1
        return counts

    def update(self, obs):
        if self.mode == "ducb":
            for k in range(self.n_arms):
                self.counts[k] *= self.gamma
                self.reward_sum[k] *= self.gamma
        for k, mean_reward, n_groups in obs:
            self.counts[k] += n_groups
            self.reward_sum[k] += mean_reward * n_groups


class SoftmaxAllocator(Allocator):
    """Phân bổ tỉ lệ softmax trên giá trị ước lượng + sàn khám phá.

    Ước lượng dùng thống kê phai theo gamma như D-UCB, nhưng mọi
    orchestration luôn nhận ít nhất ``floor`` phần ngân sách nên ước
    lượng không đóng băng hẳn.
    """

    def __init__(
        self,
        objective: str = "signal",
        temperature: float = 0.03,
        gamma: float = 0.93,
        floor: float = 0.02,
    ):
        self.objective = objective
        self.temperature = temperature
        self.gamma = gamma
        self.floor = floor
        self.name = f"softmax_{'sig' if objective == 'signal' else 'rew'}"

    def reset(self, n_arms: int) -> None:
        super().reset(n_arms)
        self.counts = [0.0] * n_arms
        self.reward_sum = [0.0] * n_arms

    def choose(self, t, groups, skill, pool):
        if t == 0:
            return _split_evenly(groups, self.n_arms)
        values = []
        for k in range(self.n_arms):
            p_hat = self.reward_sum[k] / self.counts[k] if self.counts[k] > 0 else 0.0
            values.append(p_hat * (1.0 - p_hat) if self.objective == "signal" else p_hat)
        top = max(values)
        weights = [math.exp((v - top) / self.temperature) for v in values]
        total = sum(weights)
        weights = [
            (1.0 - self.floor * self.n_arms) * w / total + self.floor for w in weights
        ]
        raw = [w * groups for w in weights]
        counts = [int(x) for x in raw]
        remainder = groups - sum(counts)
        order = sorted(range(self.n_arms), key=lambda k: -(raw[k] - counts[k]))
        for i in range(remainder):
            counts[order[i]] += 1
        return counts

    def update(self, obs):
        for k in range(self.n_arms):
            self.counts[k] *= self.gamma
            self.reward_sum[k] *= self.gamma
        for k, mean_reward, n_groups in obs:
            self.counts[k] += n_groups
            self.reward_sum[k] += mean_reward * n_groups


class OracleSignalAllocator(Allocator):
    """Biết p_k(s) và cap thật: dồn hết vào tín hiệu kỳ vọng lớn nhất."""

    name = "oracle_signal"

    def choose(self, t, groups, skill, pool):
        signals = [expected_signal(o, skill) for o in pool]
        best = max(range(self.n_arms), key=lambda k: signals[k])
        counts = [0] * self.n_arms
        counts[best] = groups
        return counts


def make_allocator(name: str, **kwargs) -> Allocator:
    if name == "single":
        return SingleAllocator(**kwargs)
    if name == "uniform":
        return UniformAllocator()
    if name == "greedy":
        return BanditAllocator("reward", "greedy", **kwargs)
    if name == "ucb":
        return BanditAllocator("reward", "ucb", **kwargs)
    if name == "ducb":
        return BanditAllocator("reward", "ducb", **kwargs)
    if name == "sig_greedy":
        return BanditAllocator("signal", "greedy", **kwargs)
    if name == "sig_ucb":
        return BanditAllocator("signal", "ucb", **kwargs)
    if name == "sig_ducb":
        return BanditAllocator("signal", "ducb", **kwargs)
    if name == "softmax_sig":
        return SoftmaxAllocator("signal", **kwargs)
    if name == "softmax_rew":
        return SoftmaxAllocator("reward", **kwargs)
    if name == "oracle_signal":
        return OracleSignalAllocator()
    raise ValueError(f"allocator không rõ: {name!r}")


# ---------------------------------------------------------------------------
# Mô phỏng huấn luyện
# ---------------------------------------------------------------------------


@dataclass
class Result:
    skill: float
    best_reward: float  # max_k p_k(skill cuối)
    mean_reward: float  # trung bình p_k(skill cuối) trên pool
    train_reward: float  # reward trung bình mọi rollout huấn luyện
    dead_frac: float  # tỉ lệ nhóm chết
    alloc_share: list[float]  # phần nhóm cho từng orchestration
    skill_path: list[float] = field(default_factory=list)
    alloc_hist: list[list[int]] = field(default_factory=list)


def simulate(
    pool: list[Orchestration],
    allocator: Allocator,
    rounds: int = 60,
    groups: int = 16,
    group_size: int = 8,
    lr: float = 0.55,
    skill0: float = 0.05,
    seed: int = 0,
    drift=None,
    prompt_sigma: float = 0.0,
) -> Result:
    """Một lần huấn luyện. drift(t, k) nhân p_k (sự cố/hồi phục)."""
    rng = random.Random(seed)
    allocator.reset(len(pool))
    skill = skill0
    total_reward = 0
    dead = 0
    total_groups = 0
    alloc_totals = [0] * len(pool)
    skill_path = [skill]
    alloc_hist = []
    var_norm = group_size / (group_size - 1) if group_size > 1 else 1.0
    for t in range(rounds):
        counts = allocator.choose(t, groups, skill, pool)
        assert sum(counts) == groups, "phân bổ phải đúng ngân sách nhóm"
        alloc_hist.append(counts[:])
        ds = 0.0
        obs = []
        for k, c in enumerate(counts):
            if c == 0:
                continue
            alloc_totals[k] += c
            orch = pool[k]
            mult = drift(t, k) if drift else 1.0
            successes = 0
            for _ in range(c):
                offset = rng.gauss(0.0, prompt_sigma) if prompt_sigma else 0.0
                p = success_prob(orch, skill, offset) * mult
                hits = sum(1 for _ in range(group_size) if rng.random() < p)
                successes += hits
                total_groups += 1
                if hits == 0 or hits == group_size:
                    dead += 1
                p_hat = hits / group_size
                ds += p_hat * (1.0 - p_hat) * var_norm * max(0.0, orch.cap - skill)
            obs.append((k, successes / (c * group_size), c))
            total_reward += successes
        skill = min(1.0, skill + lr * ds / groups)
        skill_path.append(skill)
        allocator.update(obs)
    return Result(
        skill=skill,
        best_reward=max(success_prob(o, skill) for o in pool),
        mean_reward=sum(success_prob(o, skill) for o in pool) / len(pool),
        train_reward=total_reward / (rounds * groups * group_size),
        dead_frac=dead / total_groups if total_groups else 0.0,
        alloc_share=[a / (rounds * groups) for a in alloc_totals],
        skill_path=skill_path,
        alloc_hist=alloc_hist,
    )


def run_average(
    pool: list[Orchestration],
    factories: dict,
    seeds=range(40),
    **kwargs,
) -> dict:
    """factories: tên -> callable tạo allocator mới mỗi seed."""
    out = {}
    for name, factory in factories.items():
        results = [simulate(pool, factory(), seed=s, **kwargs) for s in seeds]
        n = len(results)
        out[name] = {
            "skill": sum(r.skill for r in results) / n,
            "best_reward": sum(r.best_reward for r in results) / n,
            "mean_reward": sum(r.mean_reward for r in results) / n,
            "train_reward": sum(r.train_reward for r in results) / n,
            "dead_frac": sum(r.dead_frac for r in results) / n,
            "alloc_share": [
                sum(r.alloc_share[k] for r in results) / n for k in range(len(pool))
            ],
        }
    return out


# ---------------------------------------------------------------------------
# Oracle quy hoạch động (động lực kỳ vọng, biết trước mọi thứ)
# ---------------------------------------------------------------------------


def oracle_dp(
    pool: list[Orchestration],
    rounds: int = 60,
    lr: float = 0.55,
    skill0: float = 0.05,
    grid: int = 500,
) -> tuple[float, list[int]]:
    """Trần kỹ năng cuối: mỗi vòng dồn hết ngân sách vào một orchestration,
    chuyển trạng thái theo tín hiệu kỳ vọng, DP ngược trên lưới kỹ năng.
    Trả (kỹ năng cuối tối ưu từ skill0, lịch orchestration tối ưu)."""
    step = 1.0 / grid

    def snap(s: float) -> int:
        return min(grid, max(0, round(s / step)))

    # value[t][i]: kỹ năng cuối tối ưu từ vòng t ở lưới i
    value = [i * step for i in range(grid + 1)]
    policy: list[list[int]] = []
    for _ in range(rounds):
        new_value = [0.0] * (grid + 1)
        choice = [0] * (grid + 1)
        for i in range(grid + 1):
            s = i * step
            best_v, best_k = -1.0, 0
            for k, orch in enumerate(pool):
                s_next = min(1.0, s + lr * expected_signal(orch, s))
                # nội suy tuyến tính giá trị tại s_next
                x = s_next / step
                lo = min(grid - 1, int(x))
                frac = x - lo
                v = value[lo] * (1 - frac) + value[lo + 1] * frac
                if v > best_v:
                    best_v, best_k = v, k
            new_value[i] = best_v
            choice[i] = best_k
        value = new_value
        policy.append(choice)
    policy.reverse()
    # chạy xuôi theo policy từ skill0
    s = skill0
    path = []
    for t in range(rounds):
        k = policy[t][snap(s)]
        path.append(k)
        s = min(1.0, s + lr * expected_signal(pool[k], s))
    return s, path


def oracle_signal_expected(
    pool: list[Orchestration],
    rounds: int = 60,
    lr: float = 0.55,
    skill0: float = 0.05,
) -> tuple[float, list[int]]:
    """Oracle tham lam theo tín hiệu, động lực kỳ vọng (không nhiễu)."""
    s = skill0
    path = []
    for _ in range(rounds):
        signals = [expected_signal(o, s) for o in pool]
        k = max(range(len(pool)), key=lambda i: signals[i])
        path.append(k)
        s = min(1.0, s + lr * signals[k])
    return s, path
