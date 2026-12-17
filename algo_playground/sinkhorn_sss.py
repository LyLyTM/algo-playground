"""Semi-stochastic Sinkhorn cho optimal transport lệch kích thước hỗ trợ.

Mô phỏng ý tưởng của arXiv:2612.24791 (Lee, Wang, Kawaguchi, Nitanda,
nộp 2026-12-15): khi cỡ hỗ trợ nguồn ``m`` và đích ``n`` chênh lệch lớn,
mỗi vòng Sinkhorn đầy đủ tốn ``O(mn)`` đánh giá kernel. Bài báo đề xuất
semi-stochastic Sinkhorn (SSS) với chi phí mỗi vòng ``O(min(m, n) * b)``
(``b`` là cỡ minibatch), bảo đảm tổng độ phức tạp tương đương Sinkhorn,
và gần nghiệm tối ưu SSS đọc được như bản Gauss-Seidel của Sinkhorn.

Bản mô phỏng này không tái lập thuật toán chính xác trong bài báo (chỉ
dựa trên abstract công khai); nó dựng ba biến thể cùng họ để đo đánh đổi
thật trên bài toán đồ chơi, đếm *đánh giá kernel* thay vì đếm vòng:

- ``full_sinkhorn``: Sinkhorn đầy đủ, mỗi vòng quét toàn bộ ``m x n``
  (tổng cột tích lũy trong cùng lượt quét nên một vòng = ``mn``).
- ``block_sinkhorn``: cập nhật chính xác một khối ``b`` hàng rồi cập
  nhật ``g`` ngay, duy trì tổng cột chính xác bằng delta của khối
  (``bn`` mỗi bước, cộng một lượt quét khởi tạo ``mn``). Đây là bản
  Gauss-Seidel xác định: hàm đối ngẫu tăng đơn điệu từng bước.
- ``sss_sinkhorn``: lấy mẫu minibatch ``b`` hàng (có hoàn lại), chuẩn
  hóa chính xác các hàng đó, ước lượng tổng cột không chệch bằng hệ số
  ``m / b`` rồi bước ``g`` có hệ số giảm chấn ``eta``. Không cần lượt
  quét khởi tạo; ``bn`` mỗi bước. ``importance=False`` bỏ hệ số
  ``m / b`` làm đối chứng chệch.

Quy ước: kế hoạch ``P_ij = exp((f_i + g_j - C_ij) / eps)``, hàm đối
ngẫu ``D(f, g) = a.f + b.g - eps * sum(P)``, hàm nguyên thủy
``J(P) = <P, C> + eps * sum(P (log P - 1))``. Tại nghiệm tối ưu
``D = J``; với mọi ``(f, g)``, ``D <= J(P)`` cho ``P`` khả thi bất kỳ.

Lịch sử hội tụ trong ``Result.history`` được đo bằng oracle (quét toàn
bộ ma trận) và *không* tính vào ``kernel_evals`` — chi phí kiểm tra
dừng thật được bàn riêng trong benchmark, vì chính nó tốn ``O(mn)``.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field


@dataclass
class Problem:
    """Bài toán EOT rời rạc: biên a (m), b (n), chi phí C (m x n), eps."""

    a: list[float]
    b: list[float]
    cost: list[list[float]]
    eps: float

    @property
    def m(self) -> int:
        return len(self.a)

    @property
    def n(self) -> int:
        return len(self.b)


@dataclass
class Result:
    f: list[float]
    g: list[float]
    kernel_evals: int
    steps: int
    # (kernel_evals, marginal_error, dual) đo bằng oracle, không tính phí.
    history: list[tuple[int, float, float]] = field(default_factory=list)
    # Tổng cột duy trì nội bộ (chỉ block_sinkhorn), để test bất biến.
    maintained_colsum: list[float] | None = None


def make_problem(
    m: int = 2000,
    n: int = 20,
    eps: float = 0.05,
    seed: int = 0,
    clusters: int = 5,
    marginal: str = "uniform",
    spread: float = 0.15,
) -> Problem:
    """Điểm nguồn/đích 2D quanh các tâm cụm chung; C = khoảng cách bình phương.

    ``marginal="skew"``: trọng số biên tỉ lệ exp(N(0, 1)) chuẩn hóa —
    vài hàng nặng chiếm phần lớn khối lượng, ca khó cho lấy mẫu đều.
    """
    rng = random.Random(seed)
    centers = [(rng.random(), rng.random()) for _ in range(clusters)]

    def points(k: int) -> list[tuple[float, float]]:
        pts = []
        for _ in range(k):
            cx, cy = centers[rng.randrange(clusters)]
            pts.append((cx + rng.gauss(0.0, spread), cy + rng.gauss(0.0, spread)))
        return pts

    src, dst = points(m), points(n)
    cost = [
        [(x1 - x2) ** 2 + (y1 - y2) ** 2 for (x2, y2) in dst] for (x1, y1) in src
    ]

    def weights(k: int) -> list[float]:
        if marginal == "uniform":
            return [1.0 / k] * k
        if marginal == "skew":
            w = [math.exp(rng.gauss(0.0, 1.0)) for _ in range(k)]
            s = sum(w)
            return [x / s for x in w]
        raise ValueError(f"marginal không rõ: {marginal!r}")

    return Problem(a=weights(m), b=weights(n), cost=cost, eps=eps)


def _exp(x: float) -> float:
    """exp có chặn trên: giữ số hữu hạn khi biến thể ngẫu nhiên phân kỳ."""
    return math.exp(x) if x < 700.0 else math.exp(700.0)


def plan(prob: Problem, f: list[float], g: list[float]) -> list[list[float]]:
    eps = prob.eps
    return [
        [_exp((f[i] + g[j] - prob.cost[i][j]) / eps) for j in range(prob.n)]
        for i in range(prob.m)
    ]


def marginals(
    prob: Problem, f: list[float], g: list[float]
) -> tuple[list[float], list[float]]:
    row = [0.0] * prob.m
    col = [0.0] * prob.n
    eps = prob.eps
    for i in range(prob.m):
        ci, fi, s = prob.cost[i], f[i], 0.0
        for j in range(prob.n):
            p = _exp((fi + g[j] - ci[j]) / eps)
            s += p
            col[j] += p
        row[i] = s
    return row, col


def marginal_error(prob: Problem, f: list[float], g: list[float]) -> float:
    """L1 lỗi biên hàng + cột (0 tại nghiệm; tối đa ~2 khi lệch hẳn)."""
    row, col = marginals(prob, f, g)
    return sum(abs(r - a) for r, a in zip(row, prob.a)) + sum(
        abs(c - b) for c, b in zip(col, prob.b)
    )


def dual_objective(prob: Problem, f: list[float], g: list[float]) -> float:
    row, _ = marginals(prob, f, g)
    return (
        sum(a * fi for a, fi in zip(prob.a, f))
        + sum(b * gj for b, gj in zip(prob.b, g))
        - prob.eps * sum(row)
    )


def primal_objective(prob: Problem, p: list[list[float]]) -> float:
    total = 0.0
    for i in range(prob.m):
        for j in range(prob.n):
            pij = p[i][j]
            if pij > 0.0:
                total += pij * prob.cost[i][j] + prob.eps * pij * (math.log(pij) - 1.0)
    return total


def _record(prob: Problem, res: Result) -> None:
    row, col = marginals(prob, res.f, res.g)
    err = sum(abs(r - a) for r, a in zip(row, prob.a)) + sum(
        abs(c - b) for c, b in zip(col, prob.b)
    )
    dual = (
        sum(a * fi for a, fi in zip(prob.a, res.f))
        + sum(b * gj for b, gj in zip(prob.b, res.g))
        - prob.eps * sum(row)
    )
    res.history.append((res.kernel_evals, err, dual))


def full_sinkhorn(
    prob: Problem, tol: float = 1e-9, max_iter: int = 10000
) -> Result:
    """Sinkhorn đầy đủ; một vòng = mn đánh giá kernel (gồm tích lũy cột)."""
    m, n, eps = prob.m, prob.n, prob.eps
    f, g = [0.0] * m, [0.0] * n
    res = Result(f=f, g=g, kernel_evals=0, steps=0)
    for _ in range(max_iter):
        colsum = [0.0] * n
        for i in range(m):
            ci = prob.cost[i]
            q = [_exp((g[j] - ci[j]) / eps) for j in range(n)]
            sq = sum(q)
            f[i] = eps * (math.log(prob.a[i]) - math.log(sq))
            scale = prob.a[i] / sq
            for j in range(n):
                colsum[j] += scale * q[j]
        res.kernel_evals += m * n
        res.steps += 1
        for j in range(n):
            g[j] += eps * (math.log(prob.b[j]) - math.log(colsum[j]))
        _record(prob, res)
        if res.history[-1][1] < tol:
            break
    return res


def block_sinkhorn(
    prob: Problem,
    block: int = 50,
    tol: float = 1e-9,
    max_steps: int = 100000,
    order: str = "cyclic",
    seed: int = 0,
    record_every: int = 1,
) -> Result:
    """Gauss-Seidel theo khối: f của khối chính xác, g cập nhật ngay sau.

    Tổng cột được duy trì chính xác bằng delta của khối, nên biên cột
    khớp tuyệt đối sau mỗi bước; chỉ biên hàng của các hàng chưa chạm
    gần đây còn lệch. Khởi tạo tổng cột tốn một lượt quét mn (đếm phí).
    """
    m, n, eps = prob.m, prob.n, prob.eps
    if not 1 <= block <= m:
        raise ValueError("block phải trong [1, m]")
    rng = random.Random(seed)
    f, g = [0.0] * m, [0.0] * n
    colsum = [0.0] * n
    for i in range(m):
        ci = prob.cost[i]
        for j in range(n):
            colsum[j] += _exp(-ci[j] / eps)
    res = Result(f=f, g=g, kernel_evals=m * n, steps=0,
                 maintained_colsum=colsum)
    starts = list(range(0, m, block))
    cursor = 0
    for step in range(max_steps):
        if order == "cyclic":
            lo = starts[cursor % len(starts)]
            rows = list(range(lo, min(lo + block, m)))
            cursor += 1
        elif order == "random":
            rows = rng.sample(range(m), block)
        else:
            raise ValueError(f"order không rõ: {order!r}")
        for i in rows:
            ci = prob.cost[i]
            q = [_exp((g[j] - ci[j]) / eps) for j in range(n)]
            sq = sum(q)
            old_scale = _exp(f[i] / eps)
            new_scale = prob.a[i] / sq
            f[i] = eps * (math.log(prob.a[i]) - math.log(sq))
            d = new_scale - old_scale
            for j in range(n):
                colsum[j] += d * q[j]
        res.kernel_evals += len(rows) * n
        res.steps += 1
        for j in range(n):
            g[j] += eps * (math.log(prob.b[j]) - math.log(colsum[j]))
            colsum[j] = prob.b[j]
        if step % record_every == 0 or step == max_steps - 1:
            _record(prob, res)
            if res.history[-1][1] < tol:
                break
    return res


def minibatch_colsum_estimate(
    prob: Problem,
    f: list[float],
    g: list[float],
    rows: list[int],
    importance: bool = True,
    probs: list[float] | None = None,
) -> list[float]:
    """Ước lượng tổng cột từ các hàng mẫu có hoàn lại. ``probs`` là xác
    suất lấy mẫu từng hàng (mặc định đều 1/m); importance=True nhân
    trọng số 1/(b*p_i) nên không chệch, False thì chệch hệ thống."""
    n, eps = prob.n, prob.eps
    est = [0.0] * n
    for i in rows:
        ci, fi = prob.cost[i], f[i]
        w = 1.0
        if importance:
            p_i = probs[i] if probs is not None else 1.0 / prob.m
            w = 1.0 / (len(rows) * p_i)
        for j in range(n):
            est[j] += w * _exp((fi + g[j] - ci[j]) / eps)
    return est


def sss_sinkhorn(
    prob: Problem,
    batch: int = 50,
    tol: float = 1e-9,
    max_steps: int = 100000,
    eta: float = 1.0,
    seed: int = 0,
    importance: bool = True,
    record_every: int = 1,
    clip: float = 20.0,
    sampling: str = "uniform",
) -> Result:
    """SSS kiểu minibatch: f hàng mẫu chính xác, g bước giảm chấn eta
    theo ước lượng tổng cột từ chính minibatch đó. bn mỗi bước, không
    lượt quét khởi tạo. eta=1 là bước Sinkhorn đầy đủ trên ước lượng
    nhiễu; eta nhỏ đánh đổi tốc độ lấy ổn định. ``clip`` chặn bước
    log-tỉ-lệ mỗi tọa độ (đơn vị eps) để tránh tràn số khi phân kỳ;
    nó không cứu hội tụ, chỉ giữ số hữu hạn để đo được mức phân kỳ."""
    m, n, eps = prob.m, prob.n, prob.eps
    if not 1 <= batch:
        raise ValueError("batch phải >= 1")
    if sampling not in ("uniform", "mass"):
        raise ValueError(f"sampling không rõ: {sampling!r}")
    rng = random.Random(seed)
    f, g = [0.0] * m, [0.0] * n
    res = Result(f=f, g=g, kernel_evals=0, steps=0)
    for step in range(max_steps):
        if sampling == "uniform":
            rows = [rng.randrange(m) for _ in range(batch)]
            row_weight = [m / batch] * batch
        else:  # lấy mẫu theo khối lượng biên a_i, trọng số 1/(b*a_i)
            rows = rng.choices(range(m), weights=prob.a, k=batch)
            row_weight = [1.0 / (batch * prob.a[i]) for i in rows]
        col_est = [0.0] * n
        for i, w in zip(rows, row_weight):
            ci = prob.cost[i]
            q = [_exp((g[j] - ci[j]) / eps) for j in range(n)]
            sq = sum(q)
            f[i] = eps * (math.log(prob.a[i]) - math.log(sq))
            scale = prob.a[i] / sq
            if importance:
                scale *= w
            for j in range(n):
                col_est[j] += scale * q[j]
        res.kernel_evals += batch * n
        res.steps += 1
        for j in range(n):
            if col_est[j] > 0.0:
                dg = eta * (math.log(prob.b[j]) - math.log(col_est[j]))
                g[j] += eps * max(-clip, min(clip, dg))
        if step % record_every == 0 or step == max_steps - 1:
            _record(prob, res)
            if res.history[-1][1] < tol:
                break
    return res


def evals_to_tol(res: Result, tol: float) -> int | None:
    """Đánh giá kernel tại điểm lịch sử đầu tiên đạt lỗi biên < tol."""
    for evals, err, _ in res.history:
        if err < tol:
            return evals
    return None
