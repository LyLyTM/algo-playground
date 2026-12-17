"""Cắt thành phần đàn hồi (elastic pruning): một thứ tự cho mọi mức sparsity.

Bối cảnh: BanDiT (arXiv:2612.25139, nộp 2026-12-15) biến một Diffusion
Transformer đóng băng thành mô hình *đàn hồi*: xếp hạng các thành phần theo
ảnh hưởng lên mẫu cuối của quỹ đạo lấy mẫu, cắt theo một thứ tự lồng nhau
duy nhất cho mọi mức sparsity (đổi mức ngay giữa các bước sampling), cộng
một adapter nhỏ (~0,9% tham số) điều kiện theo mức sparsity. Tác giả báo
DiT-XL/2 cắt 40% compute vẫn gần dense trên ImageNet 256x256 (số liệu tác
giả công bố, chưa tự tái lập ở đây).

Mô hình đồ chơi ở đây rút cơ chế xuống mức kiểm chứng được bằng oracle:

- **Denoiser chuỗi unit**: ``n`` unit áp lần lượt lên trạng thái ``x`` (dim
  ``d``): ``x <- tanh(x + s_i * a_i(c) * u_i)`` với ``u_i`` hướng đơn vị,
  ``s_i`` độ lớn trọng số, ``a_i(c) = tanh(g_i . c / sqrt(ctx))`` cổng theo
  ngữ cảnh ``c``. Cắt một unit = bỏ qua bước của nó (kể cả phép co tanh
  của bước đó — như bỏ một lớp phi tuyến khỏi chuỗi, unit đóng góp 0 vẫn
  không phải phép đồng nhất). Điểm cuối (endpoint)
  của bản dense là đáp án tham chiếu; sai số là MSE endpoint bản cắt so
  với dense trên ngữ cảnh kiểm tra. Bão hòa tanh làm unit sớm bị suy giảm
  qua mọi unit sau nó — vị trí trong chuỗi là một phần của "độ quan trọng",
  điều mà độ lớn trọng số không nhìn thấy.
- **Xếp hạng lồng nhau**: một thứ tự duy nhất, giữ ``k`` unit đầu thứ tự
  cho mọi ``k`` — tập giữ ở mức sparsity cao là tập con của mức thấp.
  Đối đầu: độ nhạy leave-one-out (bỏ từng unit, đo MSE endpoint — ``n``
  lượt quỹ đạo mỗi ngữ cảnh hiệu chuẩn), proxy Jacobian bậc nhất (một lượt
  dense duy nhất: đóng góp của unit nhân với tích đạo hàm tanh của mọi
  unit sau nó), độ lớn trọng số, vị trí (sớm/muộn), ngẫu nhiên, và loại
  bỏ tham lam từng bước (backward elimination, tính lại độ nhạy sau mỗi
  lần loại — đắt nhất nhưng thấy tương tác/dư thừa).
- **Adapter theo mức sparsity**: hiệu chỉnh affine từng chiều
  ``y_j -> alpha_j * y_j + b_j`` khớp bình phương tối thiểu trên ngữ cảnh
  hiệu chuẩn, so với bias thuần và không adapter. Adapter là ``2d`` số cho
  mỗi mức — rẻ hơn một unit, nhưng chỉ sửa được sai lệch hệ thống, không
  sửa được thông tin đã mất theo từng ngữ cảnh.
- **Đổi sparsity giữa chừng**: ngân sách giữ ``k`` thay đổi theo vị trí
  trong chuỗi (đặc ở đầu/thưa ở cuối và ngược lại, hằng số, luân phiên)
  với cùng tổng compute trung bình — ngân sách nên dồn vào đoạn nào của
  quỹ đạo?

Giới hạn ghi rõ: unit là bước tanh vô hướng cổng theo ngữ cảnh, không phải
block DiT thật; "compute" đếm bằng số unit hoạt động; adapter affine từng
chiều là bản thu nhỏ của adapter điều kiện theo sparsity. Đây là mô phỏng
cơ chế xếp hạng/lồng nhau/adapter, không tái lập số liệu ImageNet.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from itertools import combinations


@dataclass(frozen=True)
class Unit:
    """Một thành phần cắt được: hướng, cổng ngữ cảnh, độ lớn trọng số."""

    direction: tuple[float, ...]
    gate: tuple[float, ...]
    strength: float


@dataclass(frozen=True)
class Denoiser:
    """Chuỗi unit áp lần lượt; ``nonlinear=False`` bỏ tanh (bản tuyến tính)."""

    units: tuple[Unit, ...]
    nonlinear: bool = True

    @property
    def n_units(self) -> int:
        return len(self.units)

    @property
    def dim(self) -> int:
        return len(self.units[0].direction) if self.units else 0

    def contributions(self, context: tuple[float, ...]) -> list[tuple[float, ...]]:
        """Đóng góp từng unit cho một ngữ cảnh (trước tanh của bước đó)."""
        out = []
        scale = math.sqrt(len(context)) if context else 1.0
        for unit in self.units:
            if len(unit.gate) != len(context):
                raise ValueError("context dimension does not match unit gate")
            gate = math.tanh(
                sum(g * c for g, c in zip(unit.gate, context)) / scale
            )
            out.append(tuple(unit.strength * gate * u for u in unit.direction))
        return out

    def endpoint(
        self,
        context: tuple[float, ...],
        active: frozenset[int] | set[int] | None = None,
    ) -> tuple[float, ...]:
        """Điểm cuối quỹ đạo; ``active=None`` là dense (mọi unit)."""
        return self._run(self.contributions(context), active)

    def _run(
        self,
        contribs: list[tuple[float, ...]],
        active: frozenset[int] | set[int] | None,
    ) -> tuple[float, ...]:
        x = [0.0] * self.dim
        tanh = math.tanh
        for i, contrib in enumerate(contribs):
            if active is not None and i not in active:
                continue
            if self.nonlinear:
                x = [tanh(xj + cj) for xj, cj in zip(x, contrib)]
            else:
                x = [xj + cj for xj, cj in zip(x, contrib)]
        return tuple(x)


def make_denoiser(
    seed: int = 0,
    n_units: int = 48,
    dim: int = 16,
    context_dim: int = 8,
    scale: float = 0.45,
    strength_spread: float = 0.7,
    nonlinear: bool = True,
) -> Denoiser:
    """Denoiser ngẫu nhiên tái lập được; độ lớn lognormal quanh ``scale``."""
    if n_units <= 0 or dim <= 0 or context_dim <= 0:
        raise ValueError("n_units, dim and context_dim must be positive")
    rng = random.Random(seed)
    units = []
    for _ in range(n_units):
        raw = [rng.gauss(0.0, 1.0) for _ in range(dim)]
        norm = math.sqrt(sum(v * v for v in raw)) or 1.0
        direction = tuple(v / norm for v in raw)
        gate = tuple(rng.gauss(0.0, 1.0) for _ in range(context_dim))
        strength = scale * math.exp(rng.gauss(0.0, strength_spread))
        units.append(Unit(direction, gate, strength))
    return Denoiser(tuple(units), nonlinear=nonlinear)


def make_contexts(
    seed: int,
    count: int,
    context_dim: int = 8,
    shift: float = 0.0,
) -> list[tuple[float, ...]]:
    """Ngữ cảnh Gaussian; ``shift`` dịch trung bình mọi chiều (trôi phân phối)."""
    if count <= 0:
        raise ValueError("count must be positive")
    rng = random.Random(seed)
    return [
        tuple(rng.gauss(shift, 1.0) for _ in range(context_dim))
        for _ in range(count)
    ]


def _check_order(model: Denoiser, order: list[int]) -> None:
    if sorted(order) != list(range(model.n_units)):
        raise ValueError("order must be a permutation of unit indices")


def prefix_set(order: list[int], keep: int) -> frozenset[int]:
    """Tập giữ lồng nhau: ``keep`` unit đầu thứ tự."""
    if not 0 <= keep <= len(order):
        raise ValueError("keep out of range")
    return frozenset(order[:keep])


def endpoint_mse(
    model: Denoiser,
    contexts: list[tuple[float, ...]],
    active: frozenset[int] | set[int] | None,
    adapter: "AffineAdapter | None" = None,
) -> float:
    """MSE endpoint bản cắt (kèm adapter nếu có) so với dense, trung bình ngữ cảnh."""
    if not contexts:
        raise ValueError("contexts must not be empty")
    total = 0.0
    for context in contexts:
        contribs = model.contributions(context)
        dense = model._run(contribs, None)
        pruned = model._run(contribs, active)
        if adapter is not None:
            pruned = adapter.apply(pruned)
        total += sum((a - b) ** 2 for a, b in zip(pruned, dense)) / model.dim
    return total / len(contexts)


# ---------------------------------------------------------------- xếp hạng


def rank_by_magnitude(model: Denoiser) -> list[int]:
    """Xếp theo độ lớn trọng số giảm dần — không nhìn vị trí/ngữ cảnh. Chi phí 0 lượt."""
    return sorted(range(model.n_units), key=lambda i: (-model.units[i].strength, i))


def rank_by_position(model: Denoiser, late_first: bool = True) -> list[int]:
    """Xếp theo vị trí: unit muộn trước (ít bị suy giảm) hoặc sớm trước."""
    order = list(range(model.n_units))
    return order[::-1] if late_first else order


def rank_random(model: Denoiser, seed: int = 0) -> list[int]:
    order = list(range(model.n_units))
    random.Random(seed).shuffle(order)
    return order


def _prepared(
    model: Denoiser, contexts: list[tuple[float, ...]]
) -> list[tuple[list[tuple[float, ...]], tuple[float, ...]]]:
    """Đóng góp + endpoint dense tiền tính một lần cho nhiều lần đánh giá."""
    prepared = []
    for context in contexts:
        contribs = model.contributions(context)
        prepared.append((contribs, model._run(contribs, None)))
    return prepared


def _mse_prepared(
    model: Denoiser,
    prepared: list[tuple[list[tuple[float, ...]], tuple[float, ...]]],
    active: frozenset[int] | set[int],
) -> float:
    total = 0.0
    for contribs, dense in prepared:
        pruned = model._run(contribs, active)
        total += sum((a - b) ** 2 for a, b in zip(pruned, dense)) / model.dim
    return total / len(prepared)


def sensitivity_scores(
    model: Denoiser, contexts: list[tuple[float, ...]]
) -> list[float]:
    """Độ nhạy leave-one-out: MSE endpoint khi bỏ riêng từng unit.

    Chi phí ``n`` lượt quỹ đạo cho mỗi ngữ cảnh hiệu chuẩn.
    """
    if not contexts:
        raise ValueError("contexts must not be empty")
    prepared = _prepared(model, contexts)
    full = frozenset(range(model.n_units))
    return [_mse_prepared(model, prepared, full - {i}) for i in range(model.n_units)]


def rank_by_sensitivity(
    model: Denoiser, contexts: list[tuple[float, ...]]
) -> list[int]:
    scores = sensitivity_scores(model, contexts)
    return sorted(range(model.n_units), key=lambda i: (-scores[i], i))


def jacobian_scores(
    model: Denoiser, contexts: list[tuple[float, ...]]
) -> list[float]:
    """Proxy độ nhạy bậc nhất từ MỘT lượt dense mỗi ngữ cảnh.

    Bỏ unit ``i`` dịch trạng thái tại bước ``i`` khoảng
    ``-tanh'(pre_i) * contrib_i``; dịch chuyển này truyền tới endpoint qua
    tích Jacobian đường chéo của mọi bước sau. Điểm là MSE dự đoán của
    dịch chuyển đó. Ở bản tuyến tính (không tanh) proxy là chính xác tuyệt
    đối: bằng bình phương chuẩn đóng góp.
    """
    if not contexts:
        raise ValueError("contexts must not be empty")
    scores = [0.0] * model.n_units
    for context in contexts:
        contribs = model.contributions(context)
        pres: list[list[float]] = []
        x = [0.0] * model.dim
        for contrib in contribs:
            pre = [xj + cj for xj, cj in zip(x, contrib)]
            pres.append(pre)
            x = [math.tanh(v) for v in pre] if model.nonlinear else pre
        suffix = [1.0] * model.dim  # tích đạo hàm các bước sau bước i
        for i in range(model.n_units - 1, -1, -1):
            if model.nonlinear:
                deriv = [1.0 - math.tanh(v) ** 2 for v in pres[i]]
            else:
                deriv = [1.0] * model.dim
            eff = [suffix[j] * deriv[j] * contribs[i][j] for j in range(model.dim)]
            scores[i] += sum(v * v for v in eff) / model.dim / len(contexts)
            suffix = [suffix[j] * deriv[j] for j in range(model.dim)]
    return scores


def rank_by_jacobian(
    model: Denoiser, contexts: list[tuple[float, ...]]
) -> list[int]:
    scores = jacobian_scores(model, contexts)
    return sorted(range(model.n_units), key=lambda i: (-scores[i], i))


def rank_by_backward_elimination(
    model: Denoiser, contexts: list[tuple[float, ...]]
) -> list[int]:
    """Loại bỏ tham lam: mỗi vòng bỏ unit làm MSE tăng ít nhất, tính lại từ đầu.

    Thứ tự giữ là đảo ngược thứ tự loại — vẫn lồng nhau, nhưng thấy tương
    tác giữa các unit (dư thừa, bù trừ) mà leave-one-out một lần không thấy.
    Chi phí ~n^2/2 lượt quỹ đạo mỗi ngữ cảnh: trần tham chiếu đắt đỏ.
    """
    if not contexts:
        raise ValueError("contexts must not be empty")
    prepared = _prepared(model, contexts)
    remaining = set(range(model.n_units))
    removal: list[int] = []
    while remaining:
        best_unit, best_mse = None, math.inf
        for i in sorted(remaining):
            mse = _mse_prepared(model, prepared, frozenset(remaining - {i}))
            if mse < best_mse:
                best_unit, best_mse = i, mse
        removal.append(best_unit)  # type: ignore[arg-type]
        remaining.discard(best_unit)  # type: ignore[arg-type]
    return removal[::-1]


def exhaustive_best_subset(
    model: Denoiser, contexts: list[tuple[float, ...]], keep: int
) -> tuple[frozenset[int], float]:
    """Oracle vét cạn: tập ``keep`` unit tốt nhất trên chính các ngữ cảnh đã cho.

    Không lồng nhau theo ``keep`` và nhìn thẳng đáp án — chỉ dùng làm trần
    cho mô hình nhỏ.
    """
    if not 0 <= keep <= model.n_units:
        raise ValueError("keep out of range")
    prepared = _prepared(model, contexts)
    best_set, best_mse = frozenset(), math.inf
    for combo in combinations(range(model.n_units), keep):
        mse = _mse_prepared(model, prepared, frozenset(combo))
        if mse < best_mse:
            best_set, best_mse = frozenset(combo), mse
    return best_set, best_mse


# ------------------------------------------------------------------ adapter


@dataclass(frozen=True)
class AffineAdapter:
    """Hiệu chỉnh từng chiều ``y_j -> alpha_j * y_j + bias_j`` cho một mức sparsity."""

    alpha: tuple[float, ...]
    bias: tuple[float, ...]

    @property
    def n_params(self) -> int:
        return len(self.alpha) + len(self.bias)

    def apply(self, y: tuple[float, ...]) -> tuple[float, ...]:
        if len(y) != len(self.alpha):
            raise ValueError("adapter dimension mismatch")
        return tuple(a * yj + b for a, b, yj in zip(self.alpha, self.bias, y))


def fit_adapter(
    model: Denoiser,
    contexts: list[tuple[float, ...]],
    active: frozenset[int] | set[int],
    kind: str = "affine",
) -> AffineAdapter:
    """Khớp adapter trên ngữ cảnh hiệu chuẩn (bình phương tối thiểu từng chiều).

    ``kind="bias"`` ép alpha=1 (chỉ dịch hằng số); ``kind="affine"`` khớp cả
    hệ số co giãn. Trên chính tập hiệu chuẩn, affine không bao giờ tệ hơn
    bias, và bias không bao giờ tệ hơn không adapter — đó là tính chất của
    bình phương tối thiểu, không phải của dữ liệu.
    """
    if kind not in ("affine", "bias"):
        raise ValueError("kind must be 'affine' or 'bias'")
    if not contexts:
        raise ValueError("contexts must not be empty")
    pruned, dense = [], []
    for context in contexts:
        contribs = model.contributions(context)
        pruned.append(model._run(contribs, active))
        dense.append(model._run(contribs, None))
    alphas, biases = [], []
    for j in range(model.dim):
        mean_p = sum(y[j] for y in pruned) / len(pruned)
        mean_d = sum(y[j] for y in dense) / len(dense)
        if kind == "bias":
            alpha = 1.0
        else:
            var = sum((y[j] - mean_p) ** 2 for y in pruned)
            cov = sum(
                (pruned[i][j] - mean_p) * (dense[i][j] - mean_d)
                for i in range(len(pruned))
            )
            alpha = cov / var if var > 0 else 1.0
        alphas.append(alpha)
        biases.append(mean_d - alpha * mean_p)
    return AffineAdapter(tuple(alphas), tuple(biases))


# ------------------------------------------------------- đổi sparsity giữa chừng


def schedule_mse(
    model: Denoiser,
    contexts: list[tuple[float, ...]],
    order: list[int],
    keeps: list[int],
) -> tuple[float, float]:
    """MSE khi ngân sách giữ thay đổi theo vị trí trong chuỗi.

    ``keeps[i]`` là ngân sách tại vị trí ``i``: unit ở vị trí đó hoạt động
    khi hạng của nó trong ``order`` nhỏ hơn ngân sách hiện tại. Trả về
    (MSE, số unit hoạt động trung bình) — compute thật đã tiêu, để so các
    lịch cùng ngân sách trung bình một cách công bằng.
    """
    _check_order(model, order)
    if len(keeps) != model.n_units:
        raise ValueError("keeps must have one budget per position")
    if any(not 0 <= k <= model.n_units for k in keeps):
        raise ValueError("budget out of range")
    if not contexts:
        raise ValueError("contexts must not be empty")
    rank = {unit: r for r, unit in enumerate(order)}
    active_count = sum(1 for i in range(model.n_units) if rank[i] < keeps[i])
    total = 0.0
    for context in contexts:
        contribs = model.contributions(context)
        dense = model._run(contribs, None)
        x = [0.0] * model.dim
        for i, contrib in enumerate(contribs):
            if rank[i] >= keeps[i]:
                continue
            if model.nonlinear:
                x = [math.tanh(xj + cj) for xj, cj in zip(x, contrib)]
            else:
                x = [xj + cj for xj, cj in zip(x, contrib)]
        total += sum((a - b) ** 2 for a, b in zip(x, dense)) / model.dim
    return total / len(contexts), float(active_count)
