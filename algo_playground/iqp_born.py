"""IQP Born machine đã huấn luyện thì lấy mẫu cổ điển được (mô phỏng arXiv:2612.25784).

Mạch IQP: H^n D H^n |0>, D chéo với pha Phi(s) = sum_i theta_i s_i +
sum_{i<j} theta_ij s_i s_j, s in {+-1}^n. Phân phối Born p_Q(x) là bình
phương biên độ sau biến đổi Walsh-Hadamard của exp(i Phi). Paper đề xuất
bộ lấy mẫu cổ điển dạng đóng chỉ đọc tham số đã huấn luyện: rút dấu
z in {+-1}^n đều, đặt h_i(z) = theta_i + sum_j theta_ij z_j, rồi rút từng
bit độc lập Pr(x_i=1|z) = sin^2 h_i(z). Moment parity
mu(S) = E[(-1)^{sum_{i in S} x_i}] của hai phân phối chỉ khác nhau qua
coupling nội bộ tập đo S: marginal 1-bit khớp chính xác, cặp {i,j} có
mu_Q - mu_C = mu_Q * sin^2(2 theta_ij), và nói chung
|mu_Q(S) - mu_C(S)| <= 4 sum_{i<j in S} theta_ij^2. Coupling dày cỡ
n^-1/2 (thang coupling của model đã huấn luyện) thì MMD^2 suy giảm n^-2,
nhưng parity toàn cục vẫn phân biệt được. Tác giả báo MMD^2 1e-7..4e-6
trên 4 model công khai 484-1.000 qubit, coupling RMS c/sqrt(n) với
c ~ 0,3-0,8 (số liệu tác giả công bố, chưa tự tái lập).

Đồ chơi ở đây: n <= 16 liệt kê chính xác cả hai phân phối (FWHT cho phía
lượng tử, hỗn hợp trên z cho phía cổ điển), moment parity mọi tập S qua
FWHT của phân phối hoặc khai triển dấu eps cho tập nhỏ ở n lớn, đối chứng
sampler độc lập bỏ coupling, coupling mạnh/thưa, và parity toàn cục.
"""

from __future__ import annotations

import itertools
import math
import random
from dataclasses import dataclass


@dataclass
class IQPModel:
    theta: list[float]                 # góc một qubit theta_i
    coupling: list[list[float]]        # theta_ij đối xứng, đường chéo 0

    @property
    def n(self) -> int:
        return len(self.theta)


def make_model(n: int, c: float = 0.5, seed: int = 0,
               theta_sd: float = 0.3,
               coupling_sd: float | None = None) -> IQPModel:
    """Coupling dày theta_ij ~ N(0, c^2/n) (thang đã huấn luyện của paper).

    coupling_sd ghi đè thang tuyệt đối, dùng cho chế độ coupling mạnh
    không co theo n.
    """
    if n < 1:
        raise ValueError("n phải >= 1")
    rng = random.Random(seed)
    theta = [rng.gauss(0.0, theta_sd) for _ in range(n)]
    sd = c / math.sqrt(n) if coupling_sd is None else coupling_sd
    coupling = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            v = rng.gauss(0.0, sd)
            coupling[i][j] = coupling[j][i] = v
    return IQPModel(theta, coupling)


def make_sparse_model(n: int, degree: int = 3, strength: float = 0.7,
                      seed: int = 0, theta_sd: float = 0.3) -> IQPModel:
    """Coupling thưa mạnh trên đồ thị vòng + cạnh ngẫu nhiên: mỗi cạnh
    theta_ij = +-strength, không co theo n (ngoài chế độ của paper)."""
    rng = random.Random(seed)
    theta = [rng.gauss(0.0, theta_sd) for _ in range(n)]
    coupling = [[0.0] * n for _ in range(n)]
    edges = set()
    for i in range(n):
        for d in range(1, degree // 2 + 1):
            edges.add((min(i, (i + d) % n), max(i, (i + d) % n)))
    while len(edges) < n * degree // 2:
        i, j = rng.randrange(n), rng.randrange(n)
        if i != j:
            edges.add((min(i, j), max(i, j)))
    for i, j in edges:
        v = strength if rng.random() < 0.5 else -strength
        coupling[i][j] = coupling[j][i] = v
    return IQPModel(theta, coupling)


def phase(model: IQPModel, s: list[int]) -> float:
    """Phi(s) = sum_i theta_i s_i + sum_{i<j} theta_ij s_i s_j."""
    n = model.n
    total = sum(model.theta[i] * s[i] for i in range(n))
    for i in range(n):
        row = model.coupling[i]
        si = s[i]
        for j in range(i + 1, n):
            total += row[j] * si * s[j]
    return total


def _fwht(a: list) -> list:
    """Biến đổi Walsh-Hadamard không chuẩn hóa, tại chỗ trên bản sao."""
    a = list(a)
    n = len(a)
    step = 1
    while step < n:
        for base in range(0, n, 2 * step):
            for k in range(base, base + step):
                u, v = a[k], a[k + step]
                a[k] = u + v
                a[k + step] = u - v
        step *= 2
    return a


def quantum_distribution(model: IQPModel) -> list[float]:
    """p_Q(x) chính xác, x mã hóa bit i ở vị trí i. Chi phí O(n 2^n)."""
    n = model.n
    size = 1 << n
    amps = []
    for mask in range(size):
        s = [1 - 2 * ((mask >> i) & 1) for i in range(n)]
        ph = phase(model, s)
        amps.append(complex(math.cos(ph), math.sin(ph)))
    amps = _fwht(amps)
    scale = 1.0 / (size * size)
    return [(a.real * a.real + a.imag * a.imag) * scale for a in amps]


def local_fields(model: IQPModel, z: list[int]) -> list[float]:
    """h_i(z) = theta_i + sum_{j != i} theta_ij z_j."""
    n = model.n
    out = []
    for i in range(n):
        row = model.coupling[i]
        out.append(model.theta[i] + sum(row[j] * z[j] for j in range(n) if j != i))
    return out


def classical_distribution(model: IQPModel) -> list[float]:
    """p_C(x) chính xác: hỗn hợp đều trên z của tích sin^2/cos^2 h_i(z).

    Chi phí O(4^n) phần tử, chỉ dùng n <= 14.
    """
    n = model.n
    size = 1 << n
    dist = [0.0] * size
    for mask in range(size):
        z = [1 - 2 * ((mask >> i) & 1) for i in range(n)]
        h = local_fields(model, z)
        cur = [1.0]
        for i in range(n):
            p1 = math.sin(h[i]) ** 2
            p0 = 1.0 - p1
            cur = [v * p0 for v in cur] + [v * p1 for v in cur]
        dist = [a + b for a, b in zip(dist, cur)]
    return [v / size for v in dist]


def independent_distribution(model: IQPModel) -> list[float]:
    """Sampler bỏ coupling: x_i độc lập Pr=1 là sin^2(theta_i)."""
    cur = [1.0]
    for t in model.theta:
        p1 = math.sin(t) ** 2
        cur = [v * (1.0 - p1) for v in cur] + [v * p1 for v in cur]
    return cur


def sample_classical(model: IQPModel, rng: random.Random) -> list[int]:
    """Một mẫu từ sampler cổ điển của paper."""
    z = [1 if rng.random() < 0.5 else -1 for _ in range(model.n)]
    h = local_fields(model, z)
    return [1 if rng.random() < math.sin(hi) ** 2 else 0 for hi in h]


def parity_moments(dist: list[float]) -> list[float]:
    """mu(S) mọi S từ phân phối: mu[mask] = sum_x (-1)^{popcount(mask&x)} p(x)."""
    return _fwht(dist)


def _moment_eps(model: IQPModel, subset: tuple[int, ...],
                classical: bool) -> float:
    """Moment parity qua khai triển dấu eps trên S (rẻ khi |S| nhỏ, n lớn).

    mu_Q = 2^-k sum_eps cos(2 sum_i eps_i theta_i)
             prod_{j not in S} cos(2 sum_{i in S} eps_i theta_ij)
    mu_C cùng công thức nhưng tích chạy mọi j, với tổng trong bỏ i=j.
    """
    n = model.n
    k = len(subset)
    if k == 0:
        return 1.0
    in_s = [False] * n
    for i in subset:
        in_s[i] = True
    total = 0.0
    for mask in range(1 << k):
        eps = [1 if (mask >> t) & 1 else -1 for t in range(k)]
        term = math.cos(2.0 * sum(eps[t] * model.theta[subset[t]]
                                  for t in range(k)))
        for j in range(n):
            if not classical and in_s[j]:
                continue
            inner = 0.0
            for t in range(k):
                i = subset[t]
                if i != j:
                    inner += eps[t] * model.coupling[i][j]
            term *= math.cos(2.0 * inner)
        total += term
    return total / (1 << k)


def parity_moment_quantum(model: IQPModel, subset) -> float:
    subset = tuple(sorted(subset))
    if len(subset) == model.n:
        # Không còn qubit ngoài S: mu_Q(toàn cục) = prod_i cos(2 theta_i).
        out = 1.0
        for t in model.theta:
            out *= math.cos(2.0 * t)
        return out
    return _moment_eps(model, subset, classical=False)


def parity_moment_classical(model: IQPModel, subset) -> float:
    subset = tuple(sorted(subset))
    if len(subset) <= 12:
        return _moment_eps(model, subset, classical=True)
    # Tập lớn: liệt kê z theo mã Gray, cập nhật h_i tăng dần O(|S|) mỗi bước.
    n = model.n
    z = [1] * n
    h = {i: model.theta[i] + sum(model.coupling[i][j] for j in range(n) if j != i)
         for i in subset}
    total = 0.0
    prev_gray = 0
    for step in range(1 << n):
        gray = step ^ (step >> 1)
        if step:
            changed = gray ^ prev_gray
            j = changed.bit_length() - 1
            old = z[j]
            for i in subset:
                if i != j:
                    h[i] -= 2.0 * model.coupling[i][j] * old
            z[j] = -old
        prev_gray = gray
        prod = 1.0
        for i in subset:
            prod *= math.cos(2.0 * h[i])
        total += prod
    return total / (1 << n)


def pair_gap_closed(model: IQPModel, i: int, j: int) -> float:
    """mu_Q({i,j}) - mu_C({i,j}) dạng đóng = mu_Q * sin^2(2 theta_ij)."""
    mu_q = pair_moment_quantum_fast(model, i, j)
    return mu_q * math.sin(2.0 * model.coupling[i][j]) ** 2


def moment_bound(model: IQPModel, subset) -> float:
    """Cận của paper: 4 sum_{i<j in S} theta_ij^2."""
    return 4.0 * sum(model.coupling[i][j] ** 2
                     for i, j in itertools.combinations(sorted(subset), 2))


def tv_distance(p: list[float], q: list[float]) -> float:
    return 0.5 * sum(abs(a - b) for a, b in zip(p, q))


def marginal_tv(p: list[float], q: list[float], indices) -> float:
    """TV của marginal trên các bit indices, từ phân phối đầy đủ."""
    idx = list(indices)
    k = len(idx)
    mp = [0.0] * (1 << k)
    mq = [0.0] * (1 << k)
    for x in range(len(p)):
        key = 0
        for t, i in enumerate(idx):
            key |= ((x >> i) & 1) << t
        mp[key] += p[x]
        mq[key] += q[x]
    return tv_distance(mp, mq)


def pair_mmd2(model: IQPModel) -> float:
    """Trung bình (mu_Q - mu_C)^2 trên mọi cặp: proxy MMD^2 bậc hai.

    Kernel parity chuẩn hóa theo bậc: mỗi bậc k đóng góp trung bình
    bình phương chênh moment trên các tập cỡ k. Bậc 1 bằng 0 chính xác,
    bậc 2 là hạng tử dẫn đầu; coupling c/sqrt(n) cho suy giảm ~n^-2.
    """
    n = model.n
    total = 0.0
    count = 0
    for i in range(n):
        for j in range(i + 1, n):
            d = pair_gap_closed(model, i, j)
            total += d * d
            count += 1
    return total / count


def triple_mmd2(model: IQPModel) -> float:
    """Trung bình (mu_Q - mu_C)^2 trên mọi bộ ba."""
    n = model.n
    total = 0.0
    count = 0
    for subset in itertools.combinations(range(n), 3):
        d = (parity_moment_quantum(model, subset)
             - parity_moment_classical(model, subset))
        total += d * d
        count += 1
    return total / count


def coupling_rms(model: IQPModel) -> float:
    n = model.n
    vals = [model.coupling[i][j] ** 2
            for i in range(n) for j in range(i + 1, n)]
    return math.sqrt(sum(vals) / len(vals)) if vals else 0.0


def pair_moment_quantum_fast(model: IQPModel, i: int, j: int) -> float:
    """mu_Q({i,j}) dạng đóng hai hạng tử, O(n) thay vì khai triển 4 dấu:

    1/2 [cos2(theta_i+theta_j) prod_{k!=i,j} cos2(theta_ik+theta_jk)
         + cos2(theta_i-theta_j) prod_{k!=i,j} cos2(theta_ik-theta_jk)]
    """
    n = model.n
    plus = 1.0
    minus = 1.0
    ri, rj = model.coupling[i], model.coupling[j]
    for k in range(n):
        if k == i or k == j:
            continue
        plus *= math.cos(2.0 * (ri[k] + rj[k]))
        minus *= math.cos(2.0 * (ri[k] - rj[k]))
    return 0.5 * (math.cos(2.0 * (model.theta[i] + model.theta[j])) * plus
                  + math.cos(2.0 * (model.theta[i] - model.theta[j])) * minus)


def scaled_coupling_model(model: IQPModel, alpha: float) -> IQPModel:
    """Model với coupling nhân alpha: sampler cổ điển co coupling trong h_i."""
    return IQPModel(list(model.theta),
                    [[alpha * v for v in row] for row in model.coupling])
