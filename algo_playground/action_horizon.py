"""Độ dài chunk hành động thích ứng (action-chunk horizon) cho policy robot.

Mô phỏng thu nhỏ ý tưởng WM-Horizon (arXiv:2612.24268v1, 2026-12-15):
policy robot thường sinh một *chunk* gồm H hành động rồi thực thi open-loop
cả chunk mới quan sát lại và gọi policy. Chunk dài tiết kiệm số lần gọi
policy (đắt) nhưng mù trước nhiễu/gió/vật cản xuất hiện giữa chừng; chunk
ngắn phản ứng nhanh nhưng gọi policy liên tục. WM-Horizon để robot tự quyết
định dừng chunk sớm bằng một tín hiệu nội bộ (log-ratio attention giữa token
đã quan sát và token tưởng tượng) — không huấn luyện thêm. Tác giả báo cáo
RoboTwin 80,53 -> 89,22% và giảm 29,5% số lần gọi policy so với Fixed-16
(số liệu tác giả công bố, chưa tái lập ở đây).

Module này rút cơ chế về dạng đo được bằng Python thuần:

* Môi trường 2D liên tục: agent đi từ (0, 0) tới đích (distance, 0), mỗi
  bước tối đa ``step_size``. Kế hoạch (plan) là đường thẳng tới đích tính
  từ vị trí lúc gọi policy; thực thi open-loop nghĩa là cứ đi theo các
  vector hành động đã chốt, không sửa theo độ trôi.
* Nhiễu: Gaussian mỗi bước + *cơn gió* (gust) kéo dài nhiều bước theo một
  hướng cố định + trượt (slip: hành động bị thu nhỏ). Toàn bộ dòng nhiễu
  của một episode được sinh trước (common random numbers) nên mọi policy
  đối đầu trên *cùng* một môi trường — khác biệt đo được là do policy,
  không do may rủi lấy mẫu.
* Tín hiệu lệch (divergence signal): khoảng cách giữa vị trí thật và vị
  trí "tưởng tượng" trong kế hoạch, cộng nhiễu đo ``signal_noise``. Đây là
  proxy cho tín hiệu attention của WM-Horizon: rẻ (không phải một lần gọi
  policy) nhưng không hoàn hảo. Policy thích ứng gọi lại policy khi tín
  hiệu vượt ngưỡng, có trần ``max_chunk``.
* Đối chứng: chunk cố định k = 1/2/4/8/16, và *oracle* dùng độ lệch thật
  không nhiễu — trần trên của mọi tín hiệu đo.

Câu hỏi đo được: ngưỡng nào mua được độ tin cậy của chunk ngắn với số lần
gọi của chunk dài, và tín hiệu phải sạch tới đâu thì cơ chế còn đáng?
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass


# --------------------------------------------------------------------------
# Cấu hình môi trường và policy
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class EpisodeConfig:
    """Môi trường một episode. Đơn vị độ dài tùy ý nhưng nhất quán."""

    distance: float = 3.0        # đích ở (distance, 0), xuất phát (0, 0)
    step_size: float = 0.1       # độ dài hành động tối đa mỗi bước
    max_steps: int = 60
    success_radius: float = 0.08
    noise_sigma: float = 0.01    # nhiễu Gaussian mỗi bước, mỗi trục
    gust_prob: float = 0.0       # xác suất bắt đầu một cơn gió mỗi bước rảnh
    gust_magnitude: float = 0.06 # độ lớn vector gió mỗi bước trong cơn
    gust_duration: int = 6       # số bước một cơn gió kéo dài
    slip_prob: float = 0.0       # xác suất hành động bị thu nhỏ
    slip_factor: float = 0.3     # hệ số còn lại khi trượt

    def __post_init__(self) -> None:
        if self.distance <= 0 or self.step_size <= 0:
            raise ValueError("distance/step_size phải dương")
        if self.max_steps < 1 or self.gust_duration < 1:
            raise ValueError("max_steps/gust_duration phải >= 1")
        if self.success_radius < 0 or self.noise_sigma < 0:
            raise ValueError("success_radius/noise_sigma không được âm")
        for name in ("gust_prob", "slip_prob"):
            if not 0.0 <= getattr(self, name) <= 1.0:
                raise ValueError(f"{name} phải nằm trong [0, 1]")
        if not 0.0 <= self.slip_factor <= 1.0:
            raise ValueError("slip_factor phải nằm trong [0, 1]")
        if self.gust_magnitude < 0:
            raise ValueError("gust_magnitude không được âm")


@dataclass(frozen=True)
class Policy:
    """Cách quyết định khi nào gọi lại policy (replan).

    kind="fixed":    replan đều mỗi ``chunk`` bước.
    kind="adaptive": replan khi tín hiệu lệch (có nhiễu đo) vượt
                     ``threshold``, hoặc khi chunk chạm ``max_chunk``.
    kind="oracle":   như adaptive nhưng tín hiệu là độ lệch thật, không
                     nhiễu — trần trên của tín hiệu đo.
    """

    kind: str = "fixed"
    chunk: int = 16
    threshold: float = 0.1
    max_chunk: int = 16
    signal_noise: float = 0.0    # sigma nhiễu đo cộng vào độ lệch thật
    signal_scale: float = 1.0    # hệ số hiệu chuẩn: <1 tín hiệu báo thiếu

    def __post_init__(self) -> None:
        if self.kind not in ("fixed", "adaptive", "oracle"):
            raise ValueError(f"kind không hợp lệ: {self.kind!r}")
        if self.chunk < 1 or self.max_chunk < 1:
            raise ValueError("chunk/max_chunk phải >= 1")
        if self.threshold < 0 or self.signal_noise < 0:
            raise ValueError("threshold/signal_noise không được âm")
        if self.signal_scale < 0:
            raise ValueError("signal_scale không được âm")


@dataclass(frozen=True)
class Disturbance:
    """Nhiễu của một bước: vector cộng thêm + hệ số trượt của hành động."""

    dx: float
    dy: float
    slip: float = 1.0


@dataclass(frozen=True)
class EpisodeResult:
    success: bool
    steps: int
    policy_calls: int
    final_distance: float
    mean_divergence: float   # độ lệch thật trung bình so với kế hoạch
    max_divergence: float


@dataclass(frozen=True)
class Aggregate:
    episodes: int
    success_rate: float
    mean_steps: float
    mean_policy_calls: float
    mean_final_distance: float
    mean_divergence: float


# --------------------------------------------------------------------------
# Sinh nhiễu (common random numbers)
# --------------------------------------------------------------------------

def generate_disturbances(
    config: EpisodeConfig, rng: random.Random
) -> list[Disturbance]:
    """Sinh trước toàn bộ dòng nhiễu của một episode.

    Sinh trước (thay vì rút trong lúc chạy) để mọi policy chạy trên cùng
    một môi trường: policy replan nhiều hay ít không làm lệch dòng nhiễu.
    Cơn gió: khi đang rảnh, mỗi bước bắt đầu cơn mới với xác suất
    ``gust_prob``; cơn kéo dài ``gust_duration`` bước với cùng một vector.
    """
    out: list[Disturbance] = []
    gust_left = 0
    gust = (0.0, 0.0)
    for _ in range(config.max_steps):
        if gust_left == 0 and rng.random() < config.gust_prob:
            angle = rng.uniform(0.0, 2.0 * math.pi)
            gust = (
                config.gust_magnitude * math.cos(angle),
                config.gust_magnitude * math.sin(angle),
            )
            gust_left = config.gust_duration
        gx, gy = gust if gust_left > 0 else (0.0, 0.0)
        if gust_left > 0:
            gust_left -= 1
        dx = rng.gauss(0.0, config.noise_sigma) + gx
        dy = rng.gauss(0.0, config.noise_sigma) + gy
        slip = config.slip_factor if rng.random() < config.slip_prob else 1.0
        out.append(Disturbance(dx, dy, slip))
    return out


# --------------------------------------------------------------------------
# Chạy một episode
# --------------------------------------------------------------------------

def _plan_actions(
    pos: tuple[float, float], config: EpisodeConfig, horizon: int
) -> list[tuple[float, float]]:
    """Kế hoạch open-loop: đi thẳng tới đích, tối đa horizon hành động."""
    x, y = pos
    actions = []
    for _ in range(horizon):
        vx, vy = config.distance - x, -y
        dist = math.hypot(vx, vy)
        if dist <= 1e-12:
            actions.append((0.0, 0.0))
            continue
        step = min(config.step_size, dist)
        ax, ay = vx / dist * step, vy / dist * step
        actions.append((ax, ay))
        x, y = x + ax, y + ay
    return actions


def should_replan(
    policy: Policy, steps_since_plan: int, signal: float
) -> bool:
    """Quyết định dừng chunk trước bước tiếp theo (hàm thuần, dễ test)."""
    if steps_since_plan < 1:
        return False
    if policy.kind == "fixed":
        return steps_since_plan >= policy.chunk
    if steps_since_plan >= policy.max_chunk:
        return True
    return signal > policy.threshold


def run_episode(
    config: EpisodeConfig,
    policy: Policy,
    disturbances: list[Disturbance],
    signal_rng: random.Random | None = None,
) -> EpisodeResult:
    """Chạy một episode trên dòng nhiễu cho sẵn.

    ``signal_rng`` rút nhiễu đo cho tín hiệu lệch; tách riêng khỏi dòng
    nhiễu môi trường để so sánh công bằng. Oracle bỏ qua nhiễu đo.
    """
    if len(disturbances) < config.max_steps:
        raise ValueError("dòng nhiễu ngắn hơn max_steps")
    if signal_rng is None:
        signal_rng = random.Random(0)

    horizon = policy.chunk if policy.kind == "fixed" else policy.max_chunk
    pos = (0.0, 0.0)
    imagined = pos                     # vị trí theo kế hoạch hiện tại
    actions: list[tuple[float, float]] = []
    steps_since_plan = 0
    policy_calls = 0
    divergence_sum = 0.0
    divergence_max = 0.0

    for t in range(config.max_steps):
        divergence = math.hypot(pos[0] - imagined[0], pos[1] - imagined[1])
        if policy.kind == "oracle":
            signal = divergence
        elif policy.signal_noise == 0.0:
            signal = policy.signal_scale * divergence
        else:
            signal = max(
                0.0,
                policy.signal_scale * divergence
                + signal_rng.gauss(0.0, policy.signal_noise),
            )
        if not actions or should_replan(policy, steps_since_plan, signal):
            actions = _plan_actions(pos, config, horizon)
            imagined = pos
            steps_since_plan = 0
            policy_calls += 1
        ax, ay = actions[steps_since_plan]
        d = disturbances[t]
        pos = (pos[0] + ax * d.slip + d.dx, pos[1] + ay * d.slip + d.dy)
        imagined = (imagined[0] + ax, imagined[1] + ay)
        steps_since_plan += 1
        divergence = math.hypot(pos[0] - imagined[0], pos[1] - imagined[1])
        divergence_sum += divergence
        divergence_max = max(divergence_max, divergence)
        if math.hypot(config.distance - pos[0], pos[1]) <= config.success_radius:
            steps = t + 1
            return EpisodeResult(
                True, steps, policy_calls,
                math.hypot(config.distance - pos[0], pos[1]),
                divergence_sum / steps, divergence_max,
            )
    return EpisodeResult(
        False, config.max_steps, policy_calls,
        math.hypot(config.distance - pos[0], pos[1]),
        divergence_sum / config.max_steps, divergence_max,
    )


def simulate(
    config: EpisodeConfig,
    policy: Policy,
    episodes: int = 400,
    seed: int = 0,
) -> Aggregate:
    """Chạy nhiều episode; cùng ``seed`` => cùng tập môi trường cho mọi policy."""
    if episodes < 1:
        raise ValueError("episodes phải >= 1")
    successes = steps = calls = 0
    final_dist = divergence = 0.0
    for ep in range(episodes):
        env_rng = random.Random(seed * 1_000_003 + ep)
        disturbances = generate_disturbances(config, env_rng)
        signal_rng = random.Random(seed * 999_983 + ep)
        r = run_episode(config, policy, disturbances, signal_rng)
        successes += r.success
        steps += r.steps
        calls += r.policy_calls
        final_dist += r.final_distance
        divergence += r.mean_divergence
    return Aggregate(
        episodes=episodes,
        success_rate=successes / episodes,
        mean_steps=steps / episodes,
        mean_policy_calls=calls / episodes,
        mean_final_distance=final_dist / episodes,
        mean_divergence=divergence / episodes,
    )


def pareto_frontier(
    points: list[tuple[str, Aggregate]],
) -> list[str]:
    """Tên các policy không bị trội: không policy nào khác vừa ít lần gọi
    hơn (hoặc bằng) vừa thành công hơn (hoặc bằng), với ít nhất một bất
    đẳng thức nghiêm ngặt."""
    frontier = []
    for name, agg in points:
        dominated = any(
            other is not agg
            and other.mean_policy_calls <= agg.mean_policy_calls
            and other.success_rate >= agg.success_rate
            and (other.mean_policy_calls < agg.mean_policy_calls
                 or other.success_rate > agg.success_rate)
            for _, other in points
        )
        if not dominated:
            frontier.append(name)
    return frontier


# Tên rõ nghĩa khi xuất ra package (tránh trùng simulate của cache).
simulate_horizon = simulate
