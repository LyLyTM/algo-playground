"""Cập nhật residual trực giao trong looped transformer (mô phỏng OLT).

Nguồn cảm hứng: Orthogonal Looped Transformer / OLT (arXiv:2612.24410v1,
nộp 2026-12-15). Looped transformer tái dùng cùng một lớp nhiều vòng để tăng
độ sâu hiệu dụng, nhưng mỗi vòng tốn suy luận; OLT ép cập nhật của nhánh
attention/MLP trực giao với hidden state hiện tại (bỏ thành phần song song
trước khi cộng residual) để mỗi vòng tạo hướng mới thay vì khuếch đại hướng
cũ. Tác giả báo cáo cùng ngân sách token huấn luyện perplexity thấp hơn ở 4
và 8 vòng, OLT 4 vòng ngang baseline 8 vòng với throughput giải mã cao hơn
65-67% (số liệu tác giả công bố, chưa tự tái lập ở đây).

Module này không huấn luyện transformer. Nó cô lập cơ chế hình học của phép
chiếu trực giao và đo cả hai mặt của nó bằng các bài toán có oracle chính xác:

- mặt lợi: thành phần song song bị loại là đúng phần "đã biết" khi hidden
  state trải span của các thành phần cũ, nên cập nhật mang thành phần mới
  cộng nhiễm song song được khôi phục nguyên vẹn (bài toán novelty);
- mặt hại: chuẩn hidden state không bao giờ giảm được, cập nhật thuần song
  song bị xóa sạch, và việc sửa sai số độ lớn dọc hướng hiện tại là bất khả
  (bài toán target reaching / scaling);
- biến thể rescaled (khớp chuẩn cập nhật gốc) khôi phục độ lớn nhưng khuếch
  đại cả tín hiệu lẫn nhiễu theo 1/sin(theta) và làm lệch trọng số các
  thành phần tích lũy.

Bốn chế độ cập nhật dùng chung mọi bài toán: ``standard`` (cộng nguyên
delta), ``orthogonal`` (cộng delta bỏ thành phần song song với h),
``orthogonal_rescaled`` (phần trực giao được phóng lại cho bằng ||delta||),
và ``parallel`` (chỉ cộng thành phần song song, đối chứng ngược).
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field

MODES = ("standard", "orthogonal", "orthogonal_rescaled", "parallel")


def _check_same_length(a: list[float], b: list[float]) -> None:
    if len(a) != len(b):
        raise ValueError("hai vector phải cùng độ dài")


def dot(a: list[float], b: list[float]) -> float:
    _check_same_length(a, b)
    return sum(x * y for x, y in zip(a, b))


def norm(a: list[float]) -> float:
    return math.sqrt(dot(a, a))


def cosine(a: list[float], b: list[float]) -> float:
    """Cosine giữa hai vector; vector 0 cho 0.0 theo quy ước."""
    na, nb = norm(a), norm(b)
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot(a, b) / (na * nb)


def parallel_component(delta: list[float], h: list[float]) -> list[float]:
    """Thành phần của delta song song với h (0 nếu h = 0)."""
    _check_same_length(delta, h)
    hh = dot(h, h)
    if hh == 0.0:
        return [0.0] * len(delta)
    scale = dot(delta, h) / hh
    return [scale * x for x in h]


def orthogonal_component(delta: list[float], h: list[float]) -> list[float]:
    """Thành phần của delta trực giao với h (toàn bộ delta nếu h = 0)."""
    par = parallel_component(delta, h)
    return [d - p for d, p in zip(delta, par)]


def retained_fraction(delta: list[float], h: list[float]) -> float:
    """Tỉ lệ năng lượng của delta còn lại sau chiếu trực giao: sin^2(theta).

    theta là góc giữa delta và h. Delta bằng 0 cho 1.0 theo quy ước (không
    có gì để mất).
    """
    dd = dot(delta, delta)
    if dd == 0.0:
        return 1.0
    perp = orthogonal_component(delta, h)
    return dot(perp, perp) / dd


def apply_update(h: list[float], delta: list[float], mode: str = "orthogonal") -> list[float]:
    """Một vòng lặp residual: h' = h + f(delta, h) theo chế độ đã chọn."""
    if mode not in MODES:
        raise ValueError(f"mode phải thuộc {MODES}, nhận {mode!r}")
    _check_same_length(h, delta)
    if mode == "standard":
        step = list(delta)
    elif mode == "parallel":
        step = parallel_component(delta, h)
    else:
        step = orthogonal_component(delta, h)
        if mode == "orthogonal_rescaled":
            nd, ns = norm(delta), norm(step)
            if ns > 0.0:
                step = [x * nd / ns for x in step]
            # step = 0 (delta song song h): rescale không cứu được, giữ 0.
    return [x + s for x, s in zip(h, step)]


@dataclass
class LoopTrace:
    """Kết quả chạy một chuỗi cập nhật cố định qua các vòng lặp."""

    final: list[float]
    norms: list[float] = field(default_factory=list)  # ||h|| sau mỗi vòng
    cos_delta_h: list[float] = field(default_factory=list)
    retained: list[float] = field(default_factory=list)  # sin^2(theta) mỗi vòng
    steps: list[list[float]] = field(default_factory=list)  # bước thực cộng

    @property
    def successive_step_cosines(self) -> list[float]:
        return [cosine(a, b) for a, b in zip(self.steps, self.steps[1:])]

    @property
    def step_participation_ratio(self) -> float:
        """Độ đa dạng hướng của các bước: (sum lambda)^2 / sum lambda^2.

        lambda là trị riêng của ma trận hiệp phương sai không tâm của các
        bước; tỉ lệ tham gia bằng tr(C)^2 / ||C||_F^2 nên tính được chính
        xác không cần phân rã trị riêng. Bằng 1 khi mọi bước cùng một hướng,
        bằng số bước khi các bước trực giao và cùng chuẩn.
        """
        if not self.steps:
            return 0.0
        d = len(self.steps[0])
        cov = [[0.0] * d for _ in range(d)]
        for s in self.steps:
            for i in range(d):
                si = s[i]
                row = cov[i]
                for j in range(d):
                    row[j] += si * s[j]
        trace = sum(cov[i][i] for i in range(d))
        fro2 = sum(v * v for row in cov for v in row)
        if fro2 == 0.0:
            return 0.0
        return trace * trace / fro2


def run_loops(h0: list[float], deltas: list[list[float]], mode: str = "orthogonal") -> LoopTrace:
    """Áp lần lượt các delta cho trước lên h0 theo một chế độ cập nhật."""
    h = list(h0)
    trace = LoopTrace(final=h)
    for delta in deltas:
        trace.cos_delta_h.append(cosine(delta, h))
        trace.retained.append(retained_fraction(delta, h))
        new_h = apply_update(h, delta, mode)
        trace.steps.append([n - o for n, o in zip(new_h, h)])
        h = new_h
        trace.norms.append(norm(h))
    trace.final = h
    return trace


def orthonormal_basis(d: int, k: int, seed: int) -> list[list[float]]:
    """k vector trực chuẩn trong R^d bằng Gram-Schmidt trên Gaussian ngẫu nhiên."""
    if not 1 <= k <= d:
        raise ValueError("cần 1 <= k <= d")
    rng = random.Random(seed)
    basis: list[list[float]] = []
    while len(basis) < k:
        v = [rng.gauss(0.0, 1.0) for _ in range(d)]
        for b in basis:
            proj = dot(v, b)
            v = [x - proj * y for x, y in zip(v, b)]
        nv = norm(v)
        if nv > 1e-9:
            basis.append([x / nv for x in v])
    return basis


def novelty_task(
    d: int = 64,
    components: int = 8,
    beta: float = 1.0,
    mode: str = "orthogonal",
    seed: int = 0,
) -> dict:
    """Tích lũy thành phần mới khi mỗi cập nhật bị nhiễm hướng đã biết.

    h bắt đầu ở thành phần đầu tiên v_0. Vòng k đề xuất delta = v_k +
    beta * h/||h||: thành phần mới thật sự cộng một bản sao khuếch đại của
    hướng hiện tại (cơ chế "amplifying the old direction" mà OLT nhắm tới).
    Đích là tổng đều mọi thành phần. Oracle: chiếu trực giao khôi phục đúng
    v_k mỗi vòng vì v_k trực giao span của h còn số hạng beta song song h.
    """
    basis = orthonormal_basis(d, components, seed)
    target = [sum(basis[k][i] for k in range(components)) for i in range(d)]
    h = list(basis[0])
    deltas = []
    # Delta phụ thuộc h hiện tại nên phải sinh tuần tự theo từng chế độ.
    for k in range(1, components):
        nh = norm(h)
        delta = [basis[k][i] + beta * h[i] / nh for i in range(d)]
        deltas.append(delta)
        h = apply_update(h, delta, mode)
    coeffs = [dot(h, basis[k]) for k in range(components)]
    err = norm([a - b for a, b in zip(h, target)])
    return {
        "final": h,
        "target": target,
        "coefficients": coeffs,
        "error": err,
        "relative_error": err / norm(target),
        "cosine_to_target": cosine(h, target),
        "norm": norm(h),
    }


def target_reaching(
    h0: list[float],
    target: list[float],
    alpha: float = 0.5,
    mode: str = "orthogonal",
    steps: int = 32,
) -> dict:
    """Vòng lặp sửa sai lý tưởng delta = alpha * (target - h) mỗi vòng.

    Đây là cập nhật tốt nhất có thể theo hướng đích; bất kỳ thất bại nào ở
    đây là do chính phép chiếu, không do chất lượng delta. Standard hội tụ
    hình học với hệ số (1 - alpha) mỗi vòng. Orthogonal giữ ||h|| đơn điệu
    không giảm nên không bao giờ tới được đích có chuẩn nhỏ hơn ||h0||.
    """
    if not 0.0 < alpha <= 1.0:
        raise ValueError("alpha phải trong (0, 1]")
    h = list(h0)
    errors = [norm([a - b for a, b in zip(h, target)])]
    norms = [norm(h)]
    angles = [math.degrees(math.acos(max(-1.0, min(1.0, cosine(h, target)))))]
    for _ in range(steps):
        delta = [alpha * (t - x) for x, t in zip(h, target)]
        h = apply_update(h, delta, mode)
        errors.append(norm([a - b for a, b in zip(h, target)]))
        norms.append(norm(h))
        angles.append(math.degrees(math.acos(max(-1.0, min(1.0, cosine(h, target))))))
    return {"final": h, "errors": errors, "norms": norms, "angles_deg": angles}


def quadratic_descent(
    eigenvalues: list[float],
    h0: list[float],
    target: list[float],
    eta: float,
    mode: str = "orthogonal",
    steps: int = 64,
) -> dict:
    """Gradient descent trên 0.5 * sum lambda_i (h_i - t_i)^2, A chéo.

    delta = -eta * A (h - t). Trả về năng lượng sai số mỗi vòng; oracle là
    dạng đóng từng tọa độ của bản standard.
    """
    if len(eigenvalues) != len(h0) or len(h0) != len(target):
        raise ValueError("eigenvalues, h0, target phải cùng độ dài")
    h = list(h0)

    def energy(x: list[float]) -> float:
        return 0.5 * sum(lam * (xi - ti) ** 2 for lam, xi, ti in zip(eigenvalues, x, target))

    energies = [energy(h)]
    norms = [norm(h)]
    for _ in range(steps):
        delta = [-eta * lam * (xi - ti) for lam, xi, ti in zip(eigenvalues, h, target)]
        h = apply_update(h, delta, mode)
        energies.append(energy(h))
        norms.append(norm(h))
    return {"final": h, "energies": energies, "norms": norms}


def _layer_norm(h: list[float]) -> list[float]:
    d = len(h)
    mean = sum(h) / d
    var = sum((x - mean) ** 2 for x in h) / d
    denom = math.sqrt(var + 1e-9)
    return [(x - mean) / denom for x in h]


def random_block_loops(
    d: int = 64,
    loops: int = 8,
    mode: str = "orthogonal",
    seed: int = 0,
    gain: float = 1.0,
    bias_scale: float = 0.1,
) -> LoopTrace:
    """Một "lớp" ngẫu nhiên cố định delta = tanh(W LN(h) + b) lặp nhiều vòng.

    W, b, h0 sinh từ seed nên mọi chế độ thấy cùng một lớp và cùng điểm đầu
    (common random numbers); chỉ phép chiếu khác nhau. LayerNorm đầu vào mô
    phỏng pre-norm transformer: lớp thấy hướng của h, không thấy chuẩn.
    """
    rng = random.Random(seed)
    w = [[rng.gauss(0.0, gain / math.sqrt(d)) for _ in range(d)] for _ in range(d)]
    b = [rng.gauss(0.0, bias_scale) for _ in range(d)]
    h = [rng.gauss(0.0, 1.0 / math.sqrt(d)) for _ in range(d)]
    trace = LoopTrace(final=h)
    for _ in range(loops):
        x = _layer_norm(h)
        delta = [math.tanh(dot(row, x) + bi) for row, bi in zip(w, b)]
        trace.cos_delta_h.append(cosine(delta, h))
        trace.retained.append(retained_fraction(delta, h))
        new_h = apply_update(h, delta, mode)
        trace.steps.append([n - o for n, o in zip(new_h, h)])
        h = new_h
        trace.norms.append(norm(h))
    trace.final = h
    return trace
