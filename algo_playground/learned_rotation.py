"""Cơ sở trực giao học được cho nén activation/gradient (mô phỏng arXiv:2612.25732).

Bài toán: activation ``x`` ở biên pipeline-parallel phải truyền qua liên kết
băng thông thấp, nên bị lượng tử hóa mạnh theo từng tọa độ trong một cơ sở
trực giao ``Q``: gửi ``y = Q^T x`` với tổng ngân sách bit cố định (tọa độ
quan trọng nhiều bit, tọa độ còn lại ít bit), phía nhận khôi phục
``x_hat = Q y_hat``. Chọn ``Q`` thế nào quyết định gần như toàn bộ chất
lượng ở cùng ngân sách bit.

Mô hình đồ chơi, mọi đại lượng quần thể tính chính xác:

- Activation dị hướng ẩn: ``x = Q_act z``, ``z_i`` độc lập phương sai
  ``lam_i`` suy giảm hình học (chuẩn hóa trung bình 1). ``Q_act`` là cơ sở
  PCA thật; cơ sở đơn vị/ngẫu nhiên trải năng lượng đều ra mọi tọa độ.
- Đầu dự đoán token tiếp theo tuyến tính ``logits = W x`` với độ nhạy
  ``S = W^T W`` dị hướng theo cơ sở riêng ``Q_head`` (trị riêng ``sens_i``
  suy giảm hình học). ``Q_head`` có thể trùng, lệch một phần, hoặc độc lập
  với ``Q_act``; ``sens_reverse`` lật độ nhạy về phía đuôi activation.
- Lượng tử hóa vô hướng tối ưu Lloyd–Max cho Gaussian chuẩn theo từng tọa
  độ (thang = độ lệch chuẩn tọa độ), nên méo tọa độ ``i`` là
  ``d(b_i) * var_i`` với ``d(b)`` tính số chính xác. Méo logits kỳ vọng
  (xấp xỉ lỗi không tương quan) là ``sum_i d(b_i) * var_i * sens_i`` với
  ``var_i = q_i^T Sigma q_i``, ``sens_i = q_i^T S q_i``; mô phỏng mẫu kiểm
  chứng lại bằng MSE thật, KL softmax thật và tỉ lệ trùng argmax.
- Phân bổ bit tham lam theo lợi ích biên của ``a_i = var_i * sens_i``
  (hoặc ``var_i`` cho MSE thuần).
- Học ``Q`` bằng gradient descent trên đa tạp trực giao (chiếu gradient
  lên không gian tiếp tuyến, rút về đa tạp bằng Gram–Schmidt, backtracking
  bảo đảm mục tiêu giảm đơn điệu) trên mục tiêu logits hoặc MSE, nhiều
  khởi tạo: đơn vị, ngẫu nhiên, PCA, head-PCA, PCA + nhiễu.

Phát hiện trung tâm của mô phỏng: PCA là điểm dừng của mục tiêu logits
khi hai cơ sở trùng nhau nhưng chỉ là yên ngựa — học từ PCA kẹt cứng,
trong khi khởi tạo đơn vị/ngẫu nhiên trộn các hướng để tập trung tích
``var_i * sens_i`` vào ít tọa độ được cấp nhiều bit và hy sinh phần còn
lại, thắng PCA rõ rệt ở cùng ngân sách. Tối ưu MSE activation và tối ưu
logits là hai bài toán khác nhau: cơ sở học cho logits thường tệ hơn hẳn
về MSE, và ngược lại.
"""

from __future__ import annotations

import bisect
import math
import random
from dataclasses import dataclass
from functools import lru_cache

Matrix = list[list[float]]


# --------------------------------------------------------------------------
# Đại số tuyến tính tối thiểu (ma trận = list hàng; cột của Q là vector cơ sở)
# --------------------------------------------------------------------------

def transpose(a: Matrix) -> Matrix:
    return [list(row) for row in zip(*a)]


def matmul(a: Matrix, b: Matrix) -> Matrix:
    bt = transpose(b)
    return [[sum(x * y for x, y in zip(row, col)) for col in bt] for row in a]


def matvec(a: Matrix, v: list[float]) -> list[float]:
    return [sum(x * y for x, y in zip(row, v)) for row in a]


def identity(d: int) -> Matrix:
    return [[1.0 if i == j else 0.0 for j in range(d)] for i in range(d)]


def columns(q: Matrix) -> list[list[float]]:
    return transpose(q)


def from_columns(cols: list[list[float]]) -> Matrix:
    return transpose(cols)


def orthonormalize(cols: list[list[float]]) -> list[list[float]]:
    """Gram–Schmidt sửa đổi; dùng làm phép rút về đa tạp trực giao."""
    out: list[list[float]] = []
    for v in cols:
        v = list(v)
        for c in out:
            dot = sum(x * y for x, y in zip(v, c))
            v = [x - dot * y for x, y in zip(v, c)]
        n = math.sqrt(sum(x * x for x in v))
        if n < 1e-12:
            raise ValueError("cột suy biến, không trực chuẩn hóa được")
        out.append([x / n for x in v])
    return out


def random_basis(d: int, rng: random.Random) -> Matrix:
    return from_columns(
        orthonormalize([[rng.gauss(0.0, 1.0) for _ in range(d)] for _ in range(d)])
    )


def hadamard_basis(d: int) -> Matrix:
    """Ma trận Hadamard Sylvester chuẩn hóa (d phải là lũy thừa của 2)."""
    if d < 1 or d & (d - 1):
        raise ValueError("Hadamard cần d là lũy thừa của 2")
    h = [[1.0]]
    while len(h) < d:
        h = [row + row for row in h] + [row + [-x for x in row] for row in h]
    s = 1.0 / math.sqrt(d)
    return [[x * s for x in row] for row in h]


def orthogonality_error(q: Matrix) -> float:
    d = len(q)
    qtq = matmul(transpose(q), q)
    return max(abs(qtq[i][j] - (1.0 if i == j else 0.0)) for i in range(d) for j in range(d))


def _diag(vals: list[float]) -> Matrix:
    d = len(vals)
    return [[vals[i] if i == j else 0.0 for j in range(d)] for i in range(d)]


def _spectral(q: Matrix, vals: list[float]) -> Matrix:
    return matmul(matmul(q, _diag(vals)), transpose(q))


def quad_diag(q: Matrix, m: Matrix) -> list[float]:
    """Đường chéo của Q^T M Q: var/sens của từng tọa độ cơ sở."""
    mq = matmul(m, q)
    d = len(q)
    return [sum(q[i][j] * mq[i][j] for i in range(d)) for j in range(d)]


# --------------------------------------------------------------------------
# Cảnh: activation dị hướng + đầu dự đoán dị hướng
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class Scene:
    d: int
    q_act: Matrix          # cơ sở PCA của activation (cột = hướng chính)
    lam: tuple[float, ...]  # phương sai theo hướng chính, trung bình 1
    q_head: Matrix         # cơ sở độ nhạy của đầu dự đoán
    sens: tuple[float, ...]  # trị riêng của S = W^T W, trung bình 1
    sigma: Matrix
    s_mat: Matrix
    w_mat: Matrix          # logits = w_mat @ x (vocab = d)
    logit_scale: float = 1.0


def _geometric(d: int, decay: float) -> tuple[float, ...]:
    vals = [decay ** i for i in range(d)]
    mean = sum(vals) / d
    return tuple(v / mean for v in vals)


def make_scene(
    d: int = 16,
    decay: float = 0.6,
    sens_decay: float = 0.5,
    align: str = "indep",
    sens_reverse: bool = False,
    seed: int = 1,
    logit_scale: float = 1.0,
) -> Scene:
    """align: 'same' (Q_head=Q_act), 'partial' (xoay cặp cột 35°), 'indep'."""
    if align not in ("same", "partial", "indep"):
        raise ValueError(f"align không hợp lệ: {align}")
    rng = random.Random(seed)
    q_act = random_basis(d, rng)
    if align == "same":
        q_head = [row[:] for row in q_act]
    elif align == "indep":
        q_head = random_basis(d, random.Random(seed + 1000))
    else:
        cols = columns(q_act)
        th = math.radians(35.0)
        for i in range(0, d - 1, 2):
            a, b = cols[i], cols[i + 1]
            cols[i] = [math.cos(th) * x + math.sin(th) * y for x, y in zip(a, b)]
            cols[i + 1] = [-math.sin(th) * x + math.cos(th) * y for x, y in zip(a, b)]
        q_head = from_columns(cols)
    lam = _geometric(d, decay)
    sens = _geometric(d, sens_decay)
    if sens_reverse:
        sens = tuple(reversed(sens))
    sigma = _spectral(q_act, list(lam))
    s_mat = _spectral(q_head, list(sens))
    # W = diag(sqrt(sens)) Q_head^T  =>  W^T W = S chính xác.
    w_mat = [[math.sqrt(sens[i]) * q_head[j][i] for j in range(d)] for i in range(d)]
    return Scene(d, q_act, lam, q_head, sens, sigma, s_mat, w_mat, logit_scale)


def sample_activations(
    scene: Scene,
    n: int,
    seed: int = 0,
    spike_prob: float = 0.0,
    spike_scale: float = 8.0,
) -> list[list[float]]:
    """Mẫu x = Q_act z; spike_prob>0 thêm cú sốc hiếm dọc một hướng cố định."""
    rng = random.Random(seed)
    d = scene.d
    spike_dir = [rng.gauss(0.0, 1.0) for _ in range(d)]
    norm = math.sqrt(sum(v * v for v in spike_dir))
    spike_dir = [v / norm for v in spike_dir]
    out = []
    for _ in range(n):
        z = [rng.gauss(0.0, math.sqrt(scene.lam[i])) for i in range(d)]
        x = matvec(scene.q_act, z)
        if spike_prob > 0.0 and rng.random() < spike_prob:
            amp = rng.gauss(0.0, spike_scale)
            x = [xi + amp * si for xi, si in zip(x, spike_dir)]
        out.append(x)
    return out


def logits(scene: Scene, x: list[float]) -> list[float]:
    return [scene.logit_scale * v for v in matvec(scene.w_mat, x)]


# --------------------------------------------------------------------------
# Lượng tử hóa Lloyd–Max cho Gaussian chuẩn
# --------------------------------------------------------------------------

@lru_cache(maxsize=None)
def _lloyd(bits: int) -> tuple[tuple[float, ...], tuple[float, ...], float]:
    """(ngưỡng, tâm mức, hệ số méo d(b)) tối ưu cho N(0,1), tính bằng lưới."""
    if bits == 0:
        return (), (0.0,), 1.0
    levels = 2 ** bits
    lo, hi = -12.0, 12.0

    def mass(a: float, b: float) -> tuple[float, float]:
        # Tích phân chính xác của N(0,1): CDF qua erf, moment qua exp.
        p = 0.5 * (math.erf(b / math.sqrt(2.0)) - math.erf(a / math.sqrt(2.0)))
        mx = (math.exp(-0.5 * a * a) - math.exp(-0.5 * b * b)) / math.sqrt(2.0 * math.pi)
        return p, mx

    def quantile(prob: float) -> float:
        a, b = lo, hi
        for _ in range(80):
            mid = 0.5 * (a + b)
            if 0.5 * (1.0 + math.erf(mid / math.sqrt(2.0))) < prob:
                a = mid
            else:
                b = mid
        return 0.5 * (a + b)

    # Khởi tạo tâm theo phân vị đều của khối lượng.
    centers = [quantile((k + 0.5) / levels) for k in range(levels)]
    thresholds: list[float] = []
    for _ in range(200):
        thresholds = [0.5 * (centers[k] + centers[k + 1]) for k in range(levels - 1)]
        bounds = [lo] + thresholds + [hi]
        new_centers = []
        for k in range(levels):
            p, mx = mass(bounds[k], bounds[k + 1])
            new_centers.append(mx / p if p > 0 else centers[k])
        shift = max(abs(a - b) for a, b in zip(new_centers, centers))
        centers = new_centers
        if shift < 1e-10:
            break
    thresholds = [0.5 * (centers[k] + centers[k + 1]) for k in range(levels - 1)]
    bounds = [lo] + thresholds + [hi]
    distortion = 1.0
    for k in range(levels):
        p, _ = mass(bounds[k], bounds[k + 1])
        distortion -= p * centers[k] ** 2
    return tuple(thresholds), tuple(centers), max(distortion, 0.0)


def distortion_factor(bits: int) -> float:
    """d(b): tỉ lệ phương sai còn lại sau lượng tử hóa Lloyd–Max b bit."""
    if bits < 0:
        raise ValueError("bits âm")
    return _lloyd(bits)[2]


def quantize_scalar(y: float, sigma: float, bits: int) -> float:
    if bits == 0 or sigma <= 0.0:
        return 0.0
    thresholds, centers, _ = _lloyd(bits)
    idx = bisect.bisect_left(thresholds, y / sigma)
    return centers[idx] * sigma


# --------------------------------------------------------------------------
# Phân bổ bit và méo giải tích
# --------------------------------------------------------------------------

def allocate_bits(
    importance: list[float], total_bits: int, max_bits: int = 6
) -> list[int]:
    """Tham lam theo lợi ích biên a_i*(d(b)-d(b+1)); tổng đúng total_bits."""
    d = len(importance)
    if total_bits < 0 or total_bits > d * max_bits:
        raise ValueError("total_bits ngoài khả thi")
    bits = [0] * d
    for _ in range(total_bits):
        best_i, best_gain = -1, -1.0
        for i in range(d):
            if bits[i] >= max_bits:
                continue
            gain = importance[i] * (distortion_factor(bits[i]) - distortion_factor(bits[i] + 1))
            if gain > best_gain:
                best_i, best_gain = i, gain
        bits[best_i] += 1
    return bits


def coordinate_stats(q: Matrix, scene: Scene) -> tuple[list[float], list[float], list[float]]:
    """(var_i, sens_i, a_i=var_i*sens_i) của từng tọa độ cơ sở."""
    var = quad_diag(q, scene.sigma)
    sens = quad_diag(q, scene.s_mat)
    return var, sens, [v * s for v, s in zip(var, sens)]


def analytic_distortion(
    q: Matrix, scene: Scene, bits: list[int], weight: str = "logit"
) -> float:
    var, sens, imp = coordinate_stats(q, scene)
    base = imp if weight == "logit" else var
    return sum(distortion_factor(b) * a for b, a in zip(bits, base))


def energy_concentration(q: Matrix, scene: Scene, k: int) -> float:
    """Tỉ lệ năng lượng activation nằm trong k tọa độ lớn nhất của cơ sở."""
    var, _, _ = coordinate_stats(q, scene)
    return sum(sorted(var, reverse=True)[:k]) / sum(var)


def compression_ratio(d: int, total_bits: int, baseline_bits: int = 16) -> float:
    return baseline_bits * d / total_bits if total_bits > 0 else math.inf


def make_profile(d: int, total_bits: int, decay: float = 0.55) -> list[int]:
    """Hồ sơ bit cố định kiểu phần cứng: ít tọa độ nhiều bit, còn lại ít/0.

    Sinh bằng cách phân bổ tối ưu cho độ quan trọng tổng hợp suy giảm hình
    học ``decay**i``; decay nhỏ = hồ sơ tập trung mạnh. Mọi cơ sở dùng chung
    một hồ sơ (cột được hoán vị theo độ quan trọng), đúng tinh thần payload
    nén của bài báo gốc; chế độ phân bổ linh hoạt từng cơ sở là đối chứng.
    """
    return allocate_bits([decay ** i for i in range(d)], total_bits)


def permute_by_importance(q: Matrix, scene: Scene, weight: str = "logit") -> Matrix:
    var, sens, imp = coordinate_stats(q, scene)
    base = imp if weight == "logit" else var
    order = sorted(range(len(base)), key=lambda i: -base[i])
    cols = columns(q)
    return from_columns([cols[i] for i in order])


def analytic_fixed(q: Matrix, scene: Scene, profile: list[int], weight: str = "logit") -> float:
    """Méo giải tích khi dùng hồ sơ bit cố định (đã hoán vị cột tối ưu)."""
    var, sens, imp = coordinate_stats(q, scene)
    base = sorted(imp if weight == "logit" else var, reverse=True)
    return sum(distortion_factor(b) * a for b, a in zip(profile, base))


def evaluate_fixed(
    q: Matrix, scene: Scene, profile: list[int], samples: list[list[float]],
    weight: str = "logit",
) -> dict:
    """Như evaluate_basis nhưng bits = hồ sơ cố định sau hoán vị cột."""
    qp = permute_by_importance(q, scene, weight)
    var, sens, imp = coordinate_stats(qp, scene)
    sigmas = [math.sqrt(max(v, 0.0)) for v in var]
    mse = logit_mse = kl = agree = 0.0
    for x in samples:
        x_hat = quantize_vector(x, qp, profile, sigmas)
        mse += sum((a - b) ** 2 for a, b in zip(x, x_hat))
        lx, lh = logits(scene, x), logits(scene, x_hat)
        logit_mse += sum((a - b) ** 2 for a, b in zip(lx, lh))
        kl += _softmax_kl(lx, lh)
        agree += 1.0 if max(range(scene.d), key=lambda i: lx[i]) == max(
            range(scene.d), key=lambda i: lh[i]
        ) else 0.0
    n = len(samples)
    return {
        "bits": list(profile),
        "mse": mse / n,
        "logit_mse": logit_mse / n,
        "kl": kl / n,
        "top1_agree": agree / n,
        # Cùng thứ tự cột đã hoán vị: MSE giải tích dưới đúng phép gán bit này,
        # không phải phép gán tối ưu riêng cho MSE.
        "analytic_logit": sum(distortion_factor(b) * a for b, a in zip(profile, imp)),
        "analytic_mse": sum(distortion_factor(b) * v for b, v in zip(profile, var)),
    }


# --------------------------------------------------------------------------
# Đánh giá bằng mẫu: MSE, KL softmax, trùng argmax
# --------------------------------------------------------------------------

def quantize_vector(
    x: list[float], q: Matrix, bits: list[int], sigmas: list[float]
) -> list[float]:
    y = matvec(transpose(q), x)
    y_hat = [quantize_scalar(yi, si, bi) for yi, si, bi in zip(y, sigmas, bits)]
    return matvec(q, y_hat)


def _softmax_kl(p_logits: list[float], q_logits: list[float]) -> float:
    def log_softmax(v: list[float]) -> list[float]:
        m = max(v)
        lse = m + math.log(sum(math.exp(t - m) for t in v))
        return [t - lse for t in v]

    lp, lq = log_softmax(p_logits), log_softmax(q_logits)
    return sum(math.exp(a) * (a - b) for a, b in zip(lp, lq))


def evaluate_basis(
    q: Matrix,
    scene: Scene,
    total_bits: int,
    samples: list[list[float]],
    allocate_for: str = "logit",
) -> dict:
    var, sens, imp = coordinate_stats(q, scene)
    bits = allocate_bits(imp if allocate_for == "logit" else var, total_bits)
    sigmas = [math.sqrt(max(v, 0.0)) for v in var]
    mse = logit_mse = kl = agree = 0.0
    for x in samples:
        x_hat = quantize_vector(x, q, bits, sigmas)
        mse += sum((a - b) ** 2 for a, b in zip(x, x_hat))
        lx, lh = logits(scene, x), logits(scene, x_hat)
        logit_mse += sum((a - b) ** 2 for a, b in zip(lx, lh))
        kl += _softmax_kl(lx, lh)
        agree += 1.0 if max(range(scene.d), key=lambda i: lx[i]) == max(
            range(scene.d), key=lambda i: lh[i]
        ) else 0.0
    n = len(samples)
    return {
        "bits": bits,
        "mse": mse / n,
        "logit_mse": logit_mse / n,
        "kl": kl / n,
        "top1_agree": agree / n,
        "analytic_logit": analytic_distortion(q, scene, bits, "logit"),
        "analytic_mse": analytic_distortion(q, scene, bits, "mse"),
    }


# --------------------------------------------------------------------------
# Học cơ sở trực giao trên đa tạp
# --------------------------------------------------------------------------

def _objective(q: Matrix, sigma: Matrix, s_mat: Matrix, w: list[float]) -> float:
    var = quad_diag(q, sigma)
    sens = quad_diag(q, s_mat)
    return sum(wi * v * s for wi, v, s in zip(w, var, sens))


def learn_rotation(
    sigma: Matrix,
    s_mat: Matrix,
    bits_profile: list[int],
    init: Matrix,
    iters: int = 250,
    lr: float = 0.08,
) -> tuple[Matrix, list[float]]:
    """Gradient descent đa tạp cho sum_i d(b_i)*var_i*sens_i.

    bits_profile giảm dần theo chỉ số cột; cột khởi tạo được hoán vị theo
    độ quan trọng giảm dần trước. Backtracking bảo đảm lịch sử đơn điệu.
    Truyền s_mat = I để học cho MSE thuần.
    """
    d = len(init)
    w = [distortion_factor(b) for b in bits_profile]
    var = quad_diag(init, sigma)
    sens = quad_diag(init, s_mat)
    order = sorted(range(d), key=lambda i: -(var[i] * sens[i]))
    cols = columns(init)
    q = from_columns([cols[i] for i in order])
    cur = _objective(q, sigma, s_mat, w)
    history = [cur]
    step = lr
    for _ in range(iters):
        var = quad_diag(q, sigma)
        sens = quad_diag(q, s_mat)
        sig_q = matmul(sigma, q)
        s_q = matmul(s_mat, q)
        grad = [
            [2.0 * w[j] * (sens[j] * sig_q[i][j] + var[j] * s_q[i][j]) for j in range(d)]
            for i in range(d)
        ]
        qt_g = matmul(transpose(q), grad)
        sym = [[0.5 * (qt_g[i][j] + qt_g[j][i]) for j in range(d)] for i in range(d)]
        q_sym = matmul(q, sym)
        tangent = [[grad[i][j] - q_sym[i][j] for j in range(d)] for i in range(d)]
        norm = math.sqrt(sum(v * v for row in tangent for v in row))
        if norm < 1e-11:
            break
        scale = step / max(1.0, norm)
        improved = False
        for _bt in range(40):
            cand = from_columns(
                orthonormalize(
                    columns(
                        [[q[i][j] - scale * tangent[i][j] for j in range(d)] for i in range(d)]
                    )
                )
            )
            val = _objective(cand, sigma, s_mat, w)
            if val < cur - 1e-14:
                q, cur = cand, val
                step = min(scale * max(1.0, norm) * 1.3, 0.6)
                improved = True
                break
            scale *= 0.5
        history.append(cur)
        if not improved:
            break
    return q, history


def perturb_basis(q: Matrix, angle: float, rng: random.Random) -> Matrix:
    """Xoay ngẫu nhiên từng cặp cột một góc nhỏ — thoát điểm dừng yên ngựa."""
    cols = columns(q)
    d = len(cols)
    idx = list(range(d))
    rng.shuffle(idx)
    for a, b in zip(idx[::2], idx[1::2]):
        th = rng.gauss(0.0, angle)
        ca, cb = cols[a], cols[b]
        cols[a] = [math.cos(th) * x + math.sin(th) * y for x, y in zip(ca, cb)]
        cols[b] = [-math.sin(th) * x + math.cos(th) * y for x, y in zip(ca, cb)]
    return from_columns(cols)


def learn_multistart(
    scene: Scene,
    total_bits: int,
    objective: str = "logit",
    iters: int = 300,
    seed: int = 3,
    profile_decay: float = 0.55,
) -> tuple[Matrix, dict[str, float]]:
    """Học từ nhiều khởi tạo dưới hồ sơ bit cố định, giữ cơ sở tốt nhất.

    Trả về (Q tốt nhất, {tên khởi tạo: méo giải tích hồ sơ cố định}).
    Khởi tạo PCA/head có thể kẹt tại điểm dừng yên ngựa khi hai cơ sở
    trùng nhau; khởi tạo đơn vị/ngẫu nhiên/PCA+nhiễu thoát được.
    """
    d = scene.d
    profile = make_profile(d, total_bits, profile_decay)
    s_mat = scene.s_mat if objective == "logit" else identity(d)
    rng = random.Random(seed)
    inits = {
        "identity": identity(d),
        "random": random_basis(d, rng),
        "pca": scene.q_act,
        "head": scene.q_head,
        "pca_perturbed": perturb_basis(scene.q_act, 0.15, rng),
    }
    results: dict[str, float] = {}
    best_q, best_val = None, math.inf
    for name, init in inits.items():
        q, _hist = learn_rotation(scene.sigma, s_mat, profile, init, iters=iters)
        val = analytic_fixed(q, scene, profile, objective)
        results[name] = val
        if val < best_val:
            best_q, best_val = q, val
    assert best_q is not None
    return best_q, results


def empirical_sigma(samples: list[list[float]]) -> Matrix:
    d = len(samples[0])
    n = len(samples)
    mean = [sum(x[i] for x in samples) / n for i in range(d)]
    return [
        [
            sum((x[i] - mean[i]) * (x[j] - mean[j]) for x in samples) / n
            for j in range(d)
        ]
        for i in range(d)
    ]


def shifted_scene(scene: Scene, angle: float, seed: int = 5) -> Scene:
    """Cùng phổ nhưng cơ sở activation xoay đi — kiểm tra lệch phân phối."""
    rng = random.Random(seed)
    q_act = perturb_basis(scene.q_act, angle, rng)
    sigma = _spectral(q_act, list(scene.lam))
    return Scene(
        scene.d, q_act, scene.lam, scene.q_head, scene.sens,
        sigma, scene.s_mat, scene.w_mat, scene.logit_scale,
    )


def pipeline_quantize(
    x: list[float],
    bases: list[Matrix],
    bits_list: list[list[int]],
    sigmas_list: list[list[float]],
) -> list[float]:
    """Lượng tử hóa nối tiếp qua nhiều stage, mỗi stage một cơ sở."""
    cur = list(x)
    for q, bits, sigmas in zip(bases, bits_list, sigmas_list):
        cur = quantize_vector(cur, q, bits, sigmas)
    return cur
