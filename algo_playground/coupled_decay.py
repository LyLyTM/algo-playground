"""Coupled weight decay trong Adam làm quên catastrophic (mô phỏng arXiv:2612.24452).

Bài báo gốc chỉ ra một cơ chế dễ bị bỏ qua: khi weight decay được cộng vào
gradient trước bước chuẩn hóa của Adam (``g <- g + lambda * w``, kiểu L2
trong loss với ``torch.optim.Adam(weight_decay=lambda)``), một tham số
"im lặng" — gradient dữ liệu bằng 0, ví dụ hàng output của task cũ trong
continual learning — không suy giảm theo tốc độ ``lr * lambda`` như trực
giác SGD. Vì Adam chia cho căn bậc hai của moment thứ hai, độ lớn gradient
bị chuẩn hóa mất: bước cập nhật xấp xỉ ``lr * sign(w)`` mỗi bước, gần như
không phụ thuộc ``lambda``. AdamW (decoupled, ``w <- w - lr*lambda*w``)
thì suy giảm hàm mũ với half-life ``ln2 / (lr * lambda)``.

Mô phỏng này tách cơ chế thành các mảnh kiểm chứng được:

- Tham số vô hướng im lặng với trạng thái Adam tươi: quỹ đạo coupled gần
  như không đổi khi ``lambda`` quét qua nhiều bậc độ lớn; half-life tỉ lệ
  với ``|w0| / lr`` (tuyến tính theo độ lớn ban đầu) thay vì không đổi
  như AdamW. Bộ nhớ moment thứ hai (``beta2`` lớn) hãm đuôi suy giảm:
  ``v`` còn nhớ gradient lớn trong quá khứ nên bước nhỏ dần khi ``w``
  tiến về 0.
- Khiên trạng thái (state shield): nếu ``v`` mang theo từ giai đoạn huấn
  luyện trước có thang gradient ``G >> lambda*|w|``, bước coupled bị nén
  theo tỉ lệ ``lambda*|w| / G`` cho tới khi ``v`` phai theo ``beta2``.
  Đây là nơi ``lambda`` thật sự quan trọng: ngưỡng so với thang gradient
  lịch sử, không phải tốc độ suy giảm tiệm cận. Ngược lại, nếu gradient
  cuối giai đoạn trước đã nhỏ (model tự tin) thì ``v`` mang theo nhỏ hơn
  ``(lambda*w)^2`` và bước coupled bị khuếch đại vượt ``lr`` — giữ trạng
  thái optimizer khi chuyển task có thể quên nhanh hơn reset.
- Vùng ``eps``: khi ``lambda*|w|`` comparable ``eps``, bước coupled
  chuyển sang ``lr * lambda*w / eps`` và tính bất biến theo ``lambda``
  vỡ.
- Gradient nhiễu nhỏ: trôi trung bình xấp xỉ
  ``lr * lambda*w / sqrt(sigma^2 + (lambda*w)^2)`` — nhiễu gradient lớn
  hơn ``lambda*|w|`` lại bảo vệ tham số im lặng.
- Cân bằng trên bài toán toàn phương: coupled hội tụ đúng điểm co
  ``a*w*/(a+lambda)`` (gradient tổng bằng 0), AdamW không có điểm cố định
  tương tự vì bước chuẩn hóa không triệt tiêu tại cực tiểu.
- Continual learning đồ chơi: đầu phân loại tuyến tính 10 lớp, học 5 lớp
  cũ rồi 5 lớp mới với softmax bị mask về lớp mới (hàng lớp cũ im lặng
  đúng nghĩa) hoặc không mask (softmax vẫn đẩy hàng cũ), có/không replay,
  reset hay giữ trạng thái optimizer.

Mọi số liệu là của mô phỏng đồ chơi này; số liệu bài báo gốc (Split
CIFAR-100, ViT đóng băng) do tác giả công bố, không tái lập tại đây.
"""

from __future__ import annotations

import copy
import math
import random
from dataclasses import dataclass

MODES = ("coupled", "decoupled", "none")


@dataclass
class AdamState:
    """Trạng thái Adam cho một vector tham số (moment 1, moment 2, bước)."""

    m: list[float]
    v: list[float]
    t: int = 0

    @classmethod
    def fresh(cls, n: int) -> "AdamState":
        return cls([0.0] * n, [0.0] * n, 0)

    def clone(self) -> "AdamState":
        return AdamState(list(self.m), list(self.v), self.t)


@dataclass
class Adam:
    """Adam/AdamW tối giản trên list float.

    ``mode``:
    - ``"coupled"``: ``g += weight_decay * w`` trước chuẩn hóa (L2/Adam).
    - ``"decoupled"``: ``w -= lr * weight_decay * w`` cộng bước Adam (AdamW).
    - ``"none"``: không weight decay.

    ``grad=None`` mô hình hóa tham số bị loại khỏi optimizer (grad=None /
    requires_grad=False): không cập nhật gì cả, kể cả decay. Gradient 0
    tường minh thì vẫn bị decay theo mode — khác biệt này là một phần của
    cơ chế bài báo gốc nhấn mạnh.
    """

    lr: float = 1e-3
    weight_decay: float = 0.01
    mode: str = "coupled"
    beta1: float = 0.9
    beta2: float = 0.999
    eps: float = 1e-8

    def __post_init__(self) -> None:
        if self.mode not in MODES:
            raise ValueError(f"mode phải thuộc {MODES}, nhận {self.mode!r}")
        if self.lr <= 0:
            raise ValueError("lr phải dương")
        if not (0.0 <= self.beta1 < 1.0 and 0.0 <= self.beta2 < 1.0):
            raise ValueError("beta1, beta2 phải thuộc [0, 1)")

    def step(
        self,
        w: list[float],
        grad: list[float] | None,
        state: AdamState,
        lr: float | None = None,
    ) -> list[float]:
        """Một bước cập nhật; trả vector mới, sửa ``state`` tại chỗ."""
        if grad is None:
            return list(w)
        if len(grad) != len(w) or len(state.m) != len(w):
            raise ValueError("kích thước w/grad/state không khớp")
        rate = self.lr if lr is None else lr
        state.t += 1
        b1, b2 = self.beta1, self.beta2
        corr1 = 1.0 - b1**state.t
        corr2 = 1.0 - b2**state.t
        out = []
        for i, wi in enumerate(w):
            g = grad[i]
            if self.mode == "coupled":
                g += self.weight_decay * wi
            state.m[i] = b1 * state.m[i] + (1.0 - b1) * g
            state.v[i] = b2 * state.v[i] + (1.0 - b2) * g * g
            m_hat = state.m[i] / corr1
            v_hat = state.v[i] / corr2
            step = rate * m_hat / (math.sqrt(v_hat) + self.eps)
            if self.mode == "decoupled":
                step += rate * self.weight_decay * wi
            out.append(wi - step)
        return out


def simulate_silent(
    w0: float,
    steps: int,
    *,
    lr: float = 1e-3,
    weight_decay: float = 0.01,
    mode: str = "coupled",
    beta1: float = 0.9,
    beta2: float = 0.999,
    eps: float = 1e-8,
    initial_m: float = 0.0,
    initial_v: float = 0.0,
    initial_t: int = 0,
    lr_schedule: list[float] | None = None,
) -> list[float]:
    """Quỹ đạo tham số vô hướng gradient dữ liệu = 0 (kèm w0 ở đầu)."""
    opt = Adam(lr=lr, weight_decay=weight_decay, mode=mode,
               beta1=beta1, beta2=beta2, eps=eps)
    state = AdamState([initial_m], [initial_v], initial_t)
    w = [w0]
    traj = [w0]
    for s in range(steps):
        rate = lr_schedule[s] if lr_schedule is not None else None
        w = opt.step(w, [0.0], state, lr=rate)
        traj.append(w[0])
    return traj


def half_life(traj: list[float], w0: float | None = None) -> int | None:
    """Bước đầu tiên |w| <= |w0|/2, hoặc None nếu chưa đạt trong quỹ đạo."""
    start = abs(traj[0] if w0 is None else w0)
    for i, w in enumerate(traj):
        if abs(w) <= start / 2.0:
            return i
    return None


def adamw_closed_form(w0: float, steps: int, lr: float, weight_decay: float) -> float:
    """AdamW im lặng: nhân (1 - lr*lambda) mỗi bước, dạng đóng chính xác."""
    return w0 * (1.0 - lr * weight_decay) ** steps


def adamw_half_life(lr: float, weight_decay: float) -> float:
    """Half-life AdamW xấp xỉ ln2/(lr*lambda) (chính xác khi lr*lambda nhỏ)."""
    return math.log(2.0) / (lr * weight_decay)


def coupled_step_first(lr: float, weight_decay: float, w: float, eps: float = 1e-8) -> float:
    """Bước coupled đầu tiên từ trạng thái tươi: lr*lambda*w/(|lambda*w|+eps)."""
    g = weight_decay * w
    return lr * g / (abs(g) + eps)


def noisy_drift_approx(lr: float, weight_decay: float, w: float, sigma: float) -> float:
    """Trôi trung bình mỗi bước khi gradient là nhiễu N(0, sigma^2).

    Xấp xỉ moment: E[m] = lambda*w, E[v] = sigma^2 + (lambda*w)^2, và
    thay tỉ lệ bằng tỉ lệ của kỳ vọng. Kiểm chứng bằng Monte Carlo trong
    test/benchmark; sai số vài phần trăm do tương quan m-v.
    """
    lw = weight_decay * w
    return lr * lw / math.sqrt(sigma * sigma + lw * lw)


def simulate_noisy_silent(
    w0: float,
    steps: int,
    sigma: float,
    *,
    seed: int = 0,
    lr: float = 1e-3,
    weight_decay: float = 0.01,
    mode: str = "coupled",
    beta1: float = 0.9,
    beta2: float = 0.999,
    eps: float = 1e-8,
) -> list[float]:
    """Tham số im lặng về kỳ vọng nhưng gradient nhiễu sigma mỗi bước."""
    opt = Adam(lr=lr, weight_decay=weight_decay, mode=mode,
               beta1=beta1, beta2=beta2, eps=eps)
    state = AdamState.fresh(1)
    rng = random.Random(seed)
    w = [w0]
    traj = [w0]
    for _ in range(steps):
        w = opt.step(w, [rng.gauss(0.0, sigma)], state)
        traj.append(w[0])
    return traj


def simulate_quadratic(
    w0: float,
    steps: int,
    *,
    curvature: float = 1.0,
    optimum: float = 1.0,
    lr: float = 1e-3,
    weight_decay: float = 0.1,
    mode: str = "coupled",
    beta1: float = 0.9,
    beta2: float = 0.999,
    eps: float = 1e-8,
) -> list[float]:
    """Loss 0.5*a*(w-w*)^2: coupled cân bằng tại a*w*/(a+lambda)."""
    opt = Adam(lr=lr, weight_decay=weight_decay, mode=mode,
               beta1=beta1, beta2=beta2, eps=eps)
    state = AdamState.fresh(1)
    w = [w0]
    traj = [w0]
    for _ in range(steps):
        grad = [curvature * (w[0] - optimum)]
        w = opt.step(w, grad, state)
        traj.append(w[0])
    return traj


def quadratic_coupled_equilibrium(curvature: float, optimum: float,
                                  weight_decay: float) -> float:
    """Điểm gradient tổng bằng 0: a*(w-w*) + lambda*w = 0."""
    return curvature * optimum / (curvature + weight_decay)


# ---------------------------------------------------------------------------
# Continual learning đồ chơi: đầu phân loại tuyến tính hai task.
# ---------------------------------------------------------------------------


@dataclass
class ContinualScene:
    dim: int
    n_classes: int
    prototypes: list[list[float]]
    old_train: list[tuple[list[float], int]]
    new_train: list[tuple[list[float], int]]
    old_test: list[tuple[list[float], int]]
    new_test: list[tuple[list[float], int]]
    split: int = 5


def make_scene(dim: int = 20, n_classes: int = 10, split: int = 5,
               noise: float = 0.35, seed: int = 7) -> ContinualScene:
    """Prototype lớp ngẫu nhiên trên mặt cầu; mẫu = prototype + nhiễu."""
    rng = random.Random(seed)
    protos = []
    for _ in range(n_classes):
        v = [rng.gauss(0.0, 1.0) for _ in range(dim)]
        n = math.sqrt(sum(x * x for x in v))
        protos.append([x / n for x in v])

    def make_data(classes: list[int], count: int, data_seed: int):
        r = random.Random(data_seed)
        data = []
        for i in range(count):
            c = classes[i % len(classes)]
            x = [protos[c][j] + r.gauss(0.0, noise / math.sqrt(dim))
                 for j in range(dim)]
            data.append((x, c))
        r.shuffle(data)
        return data

    old = list(range(split))
    new = list(range(split, n_classes))
    return ContinualScene(
        dim=dim, n_classes=n_classes, prototypes=protos,
        old_train=make_data(old, 500, seed + 4),
        new_train=make_data(new, 500, seed + 5),
        old_test=make_data(old, 500, seed + 14),
        new_test=make_data(new, 500, seed + 15),
        split=split,
    )


@dataclass
class ClassifierState:
    """Trạng thái Adam theo từng phần tử của ma trận trọng số."""

    m: list[list[float]]
    v: list[list[float]]
    t: int = 0

    @classmethod
    def fresh(cls, rows: int, cols: int) -> "ClassifierState":
        return cls([[0.0] * cols for _ in range(rows)],
                   [[0.0] * cols for _ in range(rows)], 0)

    def clone(self) -> "ClassifierState":
        return ClassifierState(copy.deepcopy(self.m), copy.deepcopy(self.v), self.t)


def train_classifier(
    weights: list[list[float]],
    data: list[tuple[list[float], int]],
    steps: int,
    *,
    lr: float = 0.003,
    weight_decay: float = 0.01,
    mode: str = "coupled",
    active_classes: list[int] | None = None,
    state: ClassifierState | None = None,
    replay: list[tuple[list[float], int]] | None = None,
    replay_frac: float = 0.0,
    frozen_classes: frozenset[int] = frozenset(),
    seed: int = 3,
    beta1: float = 0.9,
    beta2: float = 0.999,
    eps: float = 1e-8,
) -> ClassifierState:
    """Huấn luyện SGD từng mẫu (softmax CE) với Adam/AdamW theo phần tử.

    ``active_classes`` giới hạn softmax: lớp ngoài tập có gradient dữ liệu
    đúng bằng 0 (im lặng) nhưng vẫn chịu weight decay theo ``mode``.
    ``frozen_classes`` mô hình hóa grad=None: hàng không đổi chút nào.
    Sửa ``weights`` tại chỗ, trả trạng thái optimizer để dùng tiếp.
    """
    if mode not in MODES:
        raise ValueError(f"mode phải thuộc {MODES}, nhận {mode!r}")
    rows = len(weights)
    cols = len(weights[0])
    if state is None:
        state = ClassifierState.fresh(rows, cols)
    rng = random.Random(seed)
    for _ in range(steps):
        state.t += 1
        if replay and rng.random() < replay_frac:
            x, y = replay[rng.randrange(len(replay))]
            active = list(range(rows))
        else:
            x, y = data[rng.randrange(len(data))]
            active = active_classes if active_classes is not None else list(range(rows))
        logits = [sum(weights[c][j] * x[j] for j in range(cols)) for c in range(rows)]
        mx = max(logits[c] for c in active)
        ex = {c: math.exp(logits[c] - mx) for c in active}
        z = sum(ex.values())
        corr1 = 1.0 - beta1 ** state.t
        corr2 = 1.0 - beta2 ** state.t
        for c in range(rows):
            if c in frozen_classes:
                continue
            coeff = (ex[c] / z - (1.0 if c == y else 0.0)) if c in ex else 0.0
            for j in range(cols):
                g = coeff * x[j]
                if mode == "coupled":
                    g += weight_decay * weights[c][j]
                state.m[c][j] = beta1 * state.m[c][j] + (1.0 - beta1) * g
                state.v[c][j] = beta2 * state.v[c][j] + (1.0 - beta2) * g * g
                m_hat = state.m[c][j] / corr1
                v_hat = state.v[c][j] / corr2
                step = lr * m_hat / (math.sqrt(v_hat) + eps)
                if mode == "decoupled":
                    step += lr * weight_decay * weights[c][j]
                weights[c][j] -= step
    return state


def accuracy(weights: list[list[float]],
             data: list[tuple[list[float], int]],
             classes: list[int] | None = None) -> float:
    cols = len(weights[0])
    cand = classes if classes is not None else list(range(len(weights)))
    ok = 0
    for x, y in data:
        logits = [sum(weights[c][j] * x[j] for j in range(cols))
                  for c in range(len(weights))]
        pred = max(cand, key=lambda c: logits[c])
        ok += pred == y
    return ok / len(data)


def mean_row_norm(weights: list[list[float]], classes: list[int]) -> float:
    return sum(math.sqrt(sum(v * v for v in weights[c])) for c in classes) / len(classes)


@dataclass
class ContinualResult:
    mode: str
    weight_decay: float
    steps: int
    masked: bool
    replay_frac: float
    reset_state: bool
    old_acc_before: float
    old_acc: float
    old_only_acc: float
    new_acc: float
    old_row_norm_before: float
    old_row_norm: float


def continual_experiment(
    scene: ContinualScene,
    *,
    mode: str = "coupled",
    weight_decay: float = 0.01,
    steps: int = 1000,
    lr: float = 0.003,
    masked: bool = True,
    replay_frac: float = 0.0,
    reset_state: bool = False,
    phase1_steps: int = 3000,
    phase1_lr: float = 0.01,
) -> ContinualResult:
    """Học lớp cũ (AdamW, chung cho mọi mode) rồi học lớp mới theo ``mode``.

    Giai đoạn 1 dùng decoupled cho mọi nhánh để điểm xuất phát giống hệt
    nhau; khác biệt duy nhất là cách decay ở giai đoạn 2.
    """
    weights = [[0.0] * scene.dim for _ in range(scene.n_classes)]
    state = train_classifier(weights, scene.old_train, phase1_steps,
                             lr=phase1_lr, weight_decay=0.01, mode="decoupled",
                             active_classes=list(range(scene.split)))
    old_classes = list(range(scene.split))
    new_classes = list(range(scene.split, scene.n_classes))
    acc_before = accuracy(weights, scene.old_test)
    norm_before = mean_row_norm(weights, old_classes)
    train_classifier(
        weights, scene.new_train, steps, lr=lr, weight_decay=weight_decay,
        mode=mode,
        active_classes=new_classes if masked else None,
        state=None if reset_state else state,
        replay=scene.old_train if replay_frac > 0 else None,
        replay_frac=replay_frac,
    )
    return ContinualResult(
        mode=mode, weight_decay=weight_decay, steps=steps, masked=masked,
        replay_frac=replay_frac, reset_state=reset_state,
        old_acc_before=acc_before,
        old_acc=accuracy(weights, scene.old_test),
        old_only_acc=accuracy(weights, scene.old_test, old_classes),
        new_acc=accuracy(weights, scene.new_test),
        old_row_norm_before=norm_before,
        old_row_norm=mean_row_norm(weights, old_classes),
    )
