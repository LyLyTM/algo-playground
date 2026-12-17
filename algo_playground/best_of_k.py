"""Học Best-of-k từ một bit reward (mô phỏng ý tưởng arXiv:2612.26595).

Bài báo "Alignment Modulo Prompt Baselines" chỉ ra Best-of-k chỉ cần chất
lượng *tương đối trong cùng prompt*: cộng hằng số vào reward của mọi response
của một prompt không đổi response được chọn. Vậy nên về nguyên tắc ta học được
selector từ dữ liệu rất nghèo — mỗi prompt một response kèm một bit reward —
bằng cách ghép response có nhãn với một mẫu không nhãn từ policy tham chiếu
đóng băng, xáo trộn thứ tự, và học score-difference logistic; khi triển khai
dùng Copeland round-robin trên slate giới hạn để chống overoptimization.
Tác giả báo độ phức tạp mẫu worst-case tăng từ Õ(d/ε) (hai nhãn/prompt) lên
Θ̃(d/ε²) (một bit).

Module này mô phỏng ý tưởng đó trên bài toán đồ chơi có oracle dạng đóng,
không tái lập thuật toán chính xác của bài báo:

- Prompt có offset ``c ~ N(0, sigma_c^2)`` cộng vào reward mọi response.
- Response ``x ~ N(0, I_d)``, reward thật ``r = w·x + c`` (``|w| = 1``),
  bit reward ``y = 1[r > 0]``.
- Selector tuyến tính ``s(x) = theta·x``; Best-of-k chọn argmax trong k mẫu.
  Chất lượng tương đối kỳ vọng có dạng đóng: ``E[w·x_chọn] = cos(theta, w)
  * E[max của k biến N(0,1)]`` — offset prompt triệt tiêu đúng như bài báo nói.

Các bộ học so sánh trên cùng ngân sách prompt:

- ``real_pair``: hai nhãn reward thật/prompt, hồi quy hiệu (trần thông tin).
- ``two_bit``: hai bit/prompt, chỉ giữ cặp khác bit (thứ tự suy ra chính xác,
  hòa bị loại) — nhãn preference không bao giờ sai, offset chỉ đổi tỉ lệ hòa.
- ``one_bit``: một bit/prompt ghép mẫu không nhãn, bit quyết định ai "thắng"
  (kiểu xây dựng của bài báo), Bradley–Terry logistic trên hiệu đặc trưng.
- ``tie_coin``: hai bit nhưng chỉ giữ so sánh đã xáo trộn, hòa thành đồng xu
  công bằng không cờ báo.
- ``absolute``: logistic tuyệt đối ``y ~ theta·x + b`` bỏ qua cấu trúc prompt
  (baseline ngây thơ).

Triển khai còn có ``copeland_pick`` (round-robin lấy mẫu từng cặp) và giới hạn
slate ``k0 <= k`` để đo overoptimization khi selector thừa cân một đặc trưng
"hack" gây hại ở cực trị.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass


# --------------------------------------------------------------------------
# Tiện ích vector / phân phối
# --------------------------------------------------------------------------

def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def norm(a):
    return math.sqrt(dot(a, a))


def cosine(a, b):
    na, nb = norm(a), norm(b)
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot(a, b) / (na * nb)


def sigmoid(z):
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


def norm_cdf(z):
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def norm_pdf(z):
    return math.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)


def expected_max_normal(k, steps=4000):
    """E[max của k biến N(0,1)] bằng tích phân số Simpson trên [-6, 8]."""
    if k < 1:
        raise ValueError("k >= 1")
    if k == 1:
        return 0.0
    lo, hi = -6.0, 8.0
    h = (hi - lo) / steps
    total = 0.0
    for i in range(steps + 1):
        z = lo + i * h
        f = z * k * norm_pdf(z) * (norm_cdf(z) ** (k - 1))
        w = 1.0 if i in (0, steps) else (4.0 if i % 2 else 2.0)
        total += w * f
    return total * h / 3.0


def tie_probability(sigma_c):
    """P(hai bit cùng prompt bằng nhau) dạng đóng.

    a_i = w·x_i + c là Gaussian hai chiều tương quan
    rho = sigma_c^2 / (1 + sigma_c^2); P(khác dấu) = arccos(rho)/pi.
    """
    rho = sigma_c * sigma_c / (1.0 + sigma_c * sigma_c)
    return 1.0 - math.acos(rho) / math.pi


# --------------------------------------------------------------------------
# Bài toán đồ chơi
# --------------------------------------------------------------------------

@dataclass
class Scene:
    w: list          # hướng reward thật, |w| = 1
    sigma_c: float   # độ lệch chuẩn offset prompt
    d: int


def make_scene(d=8, sigma_c=3.0, seed=0):
    rng = random.Random(seed)
    w = [rng.gauss(0.0, 1.0) for _ in range(d)]
    n = norm(w)
    return Scene(w=[x / n for x in w], sigma_c=sigma_c, d=d)


def sample_response(scene, rng):
    return [rng.gauss(0.0, 1.0) for _ in range(scene.d)]


def sample_prompt(scene, rng, n_resp=2):
    """Trả (offset c, [x...], [r...], [y...])."""
    c = rng.gauss(0.0, scene.sigma_c)
    xs = [sample_response(scene, rng) for _ in range(n_resp)]
    rs = [dot(scene.w, x) + c for x in xs]
    ys = [1 if r > 0 else 0 for r in rs]
    return c, xs, rs, ys


def bok_quality(theta, scene, k):
    """E[w·x_chọn] dạng đóng khi chọn argmax theta·x trong k mẫu."""
    return cosine(theta, scene.w) * expected_max_normal(k)


def bok_shortfall(theta, scene, k):
    """Chênh chất lượng so oracle theta = w."""
    return (1.0 - cosine(theta, scene.w)) * expected_max_normal(k)


def bok_pass_rate_mc(theta, scene, k, trials=4000, seed=1):
    """P(response được chọn có bit reward = 1) bằng Monte Carlo."""
    rng = random.Random(seed)
    hits = 0
    for _ in range(trials):
        c, xs, rs, ys = sample_prompt(scene, rng, n_resp=k)
        pick = max(range(k), key=lambda i: dot(theta, xs[i]))
        hits += ys[pick]
    return hits / trials


# --------------------------------------------------------------------------
# Bộ học: logistic ridge bằng Newton (IRLS), hồi quy hiệu bằng ridge
# --------------------------------------------------------------------------

def _solve(A, b):
    """Giải hệ tuyến tính nhỏ bằng khử Gauss có pivot."""
    n = len(b)
    M = [row[:] + [b[i]] for i, row in enumerate(A)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(M[r][col]))
        if abs(M[piv][col]) < 1e-12:
            M[piv][col] = 1e-12
        M[col], M[piv] = M[piv], M[col]
        pv = M[col][col]
        for r in range(n):
            if r != col and M[r][col] != 0.0:
                f = M[r][col] / pv
                for cc in range(col, n + 1):
                    M[r][cc] -= f * M[col][cc]
    return [M[i][n] / M[i][i] for i in range(n)]


def fit_logistic(features, labels, ridge=1e-3, iters=30):
    """Logistic ridge không hệ số chặn (features đã chứa cột 1 nếu cần)."""
    if not features:
        raise ValueError("không có dữ liệu")
    d = len(features[0])
    theta = [0.0] * d
    for _ in range(iters):
        grad = [ridge * t for t in theta]
        H = [[ridge if i == j else 0.0 for j in range(d)] for i in range(d)]
        for x, y in zip(features, labels):
            p = sigmoid(dot(theta, x))
            g = p - y
            wgt = max(p * (1.0 - p), 1e-9)
            for i in range(d):
                grad[i] += g * x[i]
                Hi = H[i]
                xi = x[i]
                for j in range(d):
                    Hi[j] += wgt * xi * x[j]
        step = _solve(H, grad)
        theta = [t - s for t, s in zip(theta, step)]
        if norm(step) < 1e-10:
            break
    return theta


def fit_ridge(features, targets, ridge=1e-6):
    d = len(features[0])
    A = [[ridge if i == j else 0.0 for j in range(d)] for i in range(d)]
    b = [0.0] * d
    for x, t in zip(features, targets):
        for i in range(d):
            b[i] += x[i] * t
            for j in range(d):
                A[i][j] += x[i] * x[j]
    return _solve(A, b)


def _diff(a, b):
    return [x - y for x, y in zip(a, b)]


def learn(scene, n_prompts, method, seed=0, flip=0.0, reward_noise=0.0):
    """Học theta từ n_prompts prompt theo method; trả (theta, info).

    flip: xác suất lật bit reward (nhiễu nhãn) áp cho mọi bit quan sát.
    reward_noise: độ lệch chuẩn nhiễu cộng vào nhãn reward thật (real_pair).
    info: số cặp preference dùng được / tỉ lệ hòa quan sát.
    """
    rng = random.Random(seed)
    feats, labels, targets = [], [], []
    ties = 0
    for _ in range(n_prompts):
        c, xs, rs, ys = sample_prompt(scene, rng, n_resp=2)
        if flip:
            ys = [1 - y if rng.random() < flip else y for y in ys]
        x1, x2 = xs
        if method == "real_pair":
            feats.append(_diff(x1, x2))
            noise = rng.gauss(0.0, reward_noise) if reward_noise else 0.0
            targets.append(rs[0] - rs[1] + noise)
        elif method == "two_bit":
            if ys[0] == ys[1]:
                ties += 1
                continue
            winner, loser = (x1, x2) if ys[0] > ys[1] else (x2, x1)
            feats.append(_diff(winner, loser))
            labels.append(1)
        elif method == "one_bit":
            # Chỉ biết bit của x1; x2 là mẫu không nhãn từ policy tham chiếu.
            # Bit quyết định ai được tuyên bố thắng, thứ tự đã xáo trộn.
            winner, loser = (x1, x2) if ys[0] == 1 else (x2, x1)
            feats.append(_diff(winner, loser))
            labels.append(1)
        elif method == "tie_coin":
            if ys[0] == ys[1]:
                ties += 1
                winner, loser = (x1, x2) if rng.random() < 0.5 else (x2, x1)
            else:
                winner, loser = (x1, x2) if ys[0] > ys[1] else (x2, x1)
            feats.append(_diff(winner, loser))
            labels.append(1)
        elif method == "absolute":
            feats.append(x1[:] + [1.0])
            labels.append(ys[0])
        else:
            raise ValueError(method)
    if method == "real_pair":
        theta = fit_ridge(feats, targets)
    elif method == "absolute":
        theta = fit_logistic(feats, labels)[:-1]
    else:
        if not feats:
            theta = [0.0] * scene.d
        else:
            theta = fit_logistic(feats, labels)
    info = {"pairs": len(feats), "tie_rate": ties / max(n_prompts, 1)}
    return theta, info


METHODS = ("real_pair", "two_bit", "one_bit", "tie_coin", "absolute")


def evaluate(scene, n_prompts, method, k=16, seeds=range(5), flip=0.0):
    """Trung bình cos(theta, w) và shortfall Best-of-k qua nhiều seed."""
    cosines, shortfalls, pairs = [], [], []
    for s in seeds:
        theta, info = learn(scene, n_prompts, method, seed=1000 + s, flip=flip)
        cosines.append(cosine(theta, scene.w))
        shortfalls.append(bok_shortfall(theta, scene, k))
        pairs.append(info["pairs"])
    n = len(cosines)
    return {
        "cos": sum(cosines) / n,
        "shortfall": sum(shortfalls) / n,
        "pairs": sum(pairs) / n,
    }


# --------------------------------------------------------------------------
# Triển khai: argmax, Copeland lấy mẫu, slate giới hạn, overoptimization
# --------------------------------------------------------------------------

def argmax_pick(theta, xs):
    return max(range(len(xs)), key=lambda i: dot(theta, xs[i]))


def copeland_pick(theta, xs, rng, slate=None):
    """Round-robin: mỗi cặp một lần tung xu Bradley–Terry sigma(theta·dx).

    slate: chỉ k0 ứng viên điểm cao nhất được vào vòng round-robin.
    Trả chỉ số trong xs gốc.
    """
    idx = list(range(len(xs)))
    if slate is not None and slate < len(idx):
        idx = sorted(idx, key=lambda i: -dot(theta, xs[i]))[:slate]
    wins = {i: 0 for i in idx}
    for a in range(len(idx)):
        for b in range(a + 1, len(idx)):
            i, j = idx[a], idx[b]
            p = sigmoid(dot(theta, _diff(xs[i], xs[j])))
            if rng.random() < p:
                wins[i] += 1
            else:
                wins[j] += 1
    return max(idx, key=lambda i: wins[i])


def hack_quality(x, scene, u, gamma=0.5, threshold=1.0):
    """Chất lượng thật khi đặc trưng hack u·x vượt ngưỡng thì gây hại."""
    excess = max(0.0, dot(u, x) - threshold)
    return dot(scene.w, x) - gamma * excess * excess


def deploy_quality(theta, scene, u, k, picker="argmax", slate=None,
                   trials=2000, seed=7, gamma=0.5, threshold=1.0):
    """Chất lượng thật trung bình của response được chọn trong k mẫu."""
    rng = random.Random(seed)
    total = 0.0
    for _ in range(trials):
        xs = [sample_response(scene, rng) for _ in range(k)]
        if picker == "argmax":
            pick = argmax_pick(theta, xs)
        elif picker == "copeland":
            pick = copeland_pick(theta, xs, rng, slate=slate)
        else:
            raise ValueError(picker)
        total += hack_quality(xs[pick], scene, u, gamma, threshold)
    return total / trials
