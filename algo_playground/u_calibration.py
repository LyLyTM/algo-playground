"""U-calibration: một thuật toán dự báo gần tối ưu cho mọi proper loss
(mô phỏng arXiv:2612.25866).

Paper "Near-Optimal Regret in U-Calibration for Every Proper Loss"
(Frongillo, Luo, Mehta, Schneider, nộp 2026-12-16) xét bài toán dự báo
trực tuyến cho downstream agent chưa biết: mỗi vòng forecaster công bố
phân phối ``P_t`` trên K nhãn, adversary chọn nhãn ``i_t`` (phụ thuộc
lịch sử nhưng không thấy hiện thực ``P_t``), regret đo theo một proper
loss ``l`` bất kỳ so với dự báo cố định tốt nhất hậu nghiệm. Thuật toán
của paper cực kỳ đơn giản: lấy mẫu ``P_t ~ Dir(N_{t-1} + 1)`` (đếm nhãn
đã thấy cộng một nhãn ảo mỗi loại, Laplace smoothing). Một thuật toán
duy nhất, không biết loss, đạt regret tối ưu minimax cho *mọi* proper
loss (kể cả không bị chặn như log loss) sai khác tối đa hệ số ``K log T``,
và hệ số này bỏ được ở nhiều họ loss phổ biến. Đặc trưng hóa minimax:
``L_F(T) = T sup_q {E[F(M/T)] - F(q)}`` với ``M ~ Mult(T, q)`` và ``F``
là thế lồi của loss (âm Bayes risk) — T lần khe xấp xỉ Bernstein lớn
nhất của F.

Bản mô phỏng này không chứng minh lại định lý; nó dựng đồ chơi liệt kê
chính xác để đo cơ chế, chủ yếu K=2:

- Bốn proper loss đại diện bốn chế độ độ trơn: Brier (bậc hai), log
  (mixable, không bị chặn), 0-1 argmax (không trơn, downstream chỉ lấy
  nhãn trội), pinball ngưỡng tau (downstream chỉ hành động khi
  ``p_1 > tau``, kiểu quyết định nhạy chi phí). Cộng loss tuyến tính
  ``1 - p_y`` *không* proper làm đối chứng cảnh báo.
- Thuật toán: lấy mẫu Dirichlet ``Dir(c*(N + alpha))`` (paper: c=1,
  alpha=1) vs dự báo xác định bằng trung bình hậu nghiệm cùng alpha,
  vs tần suất thực nghiệm, vs đều cố định. Kỳ vọng loss của mẫu
  Dirichlet có dạng đóng (digamma cho log, incomplete beta cho
  argmax/pinball) nên regret worst-case tính **chính xác** bằng DP trên
  lưới đếm: adversary thích ứng chọn nhãn tệ nhất tại mỗi trạng thái.
- Oracle minimax riêng từng loss bằng DP ngược (adversary không thấy
  hiện thực P_t nên phía 0-1 tối ưu trên xác suất argmax), và
  ``L_F(T)`` liệt kê nhị thức chính xác, để đo thuật toán phổ quát thua
  oracle chuyên biệt bao nhiêu.
- Phân rã regret BTPL + stability của paper kiểm chứng số học:
  ``Reg = Lambda_F(1) - Lambda_F(N_T+1) + T F(p_hat) + sum delta``.

Câu hỏi đo được: ngẫu nhiên hóa mua được gì và tốn gì (thuế Jensen ở
loss trơn vs cứu loss không trơn khỏi regret tuyến tính), smoothing
alpha và nhiệt độ c đánh đổi ra sao, và loss không proper phá vỡ mọi
thứ thế nào.
"""

import math
from functools import lru_cache

LOSSES = ("brier", "log", "zero_one", "pinball", "linear")
PROPER_LOSSES = ("brier", "log", "zero_one", "pinball")


# ---------------------------------------------------------------------------
# Hàm đặc biệt: digamma, incomplete beta chính quy hóa (continued fraction)
# ---------------------------------------------------------------------------

def digamma(x):
    """psi(x) cho x > 0: truy hồi lên vùng tiệm cận + khai triển Bernoulli."""
    if x <= 0:
        raise ValueError("digamma cần x > 0")
    result = 0.0
    while x < 8.0:
        result -= 1.0 / x
        x += 1.0
    inv = 1.0 / x
    inv2 = inv * inv
    return result + math.log(x) - 0.5 * inv - inv2 * (
        1.0 / 12.0 - inv2 * (1.0 / 120.0 - inv2 / 252.0)
    )


def _betacf(a, b, x):
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < 1e-300:
        d = 1e-300
    d = 1.0 / d
    h = d
    for m in range(1, 301):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < 1e-300:
            d = 1e-300
        c = 1.0 + aa / c
        if abs(c) < 1e-300:
            c = 1e-300
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < 1e-300:
            d = 1e-300
        c = 1.0 + aa / c
        if abs(c) < 1e-300:
            c = 1e-300
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 3e-14:
            break
    return h


def betainc(x, a, b):
    """I_x(a, b): CDF của Beta(a, b) tại x."""
    if a <= 0 or b <= 0:
        raise ValueError("betainc cần a, b > 0")
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    bt = math.exp(
        math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
        + a * math.log(x) + b * math.log(1.0 - x)
    )
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


# ---------------------------------------------------------------------------
# Loss tại một dự báo xác định p (K=2 cho zero_one/pinball/linear)
# ---------------------------------------------------------------------------

def point_loss(name, p, y, tau=0.2):
    """l(p, y) với p là tuple phân phối; pinball dùng p[1] so ngưỡng tau."""
    if name == "brier":
        return sum((pi - (1.0 if i == y else 0.0)) ** 2 for i, pi in enumerate(p))
    if name == "log":
        return -math.log(p[y]) if p[y] > 0 else math.inf
    if name == "zero_one":
        top = max(p)
        winners = [i for i, pi in enumerate(p) if pi == top]
        return 0.0 if winners == [y] else (0.5 if y in winners else 1.0)
    if name == "pinball":
        x = p[1]
        f = max(x - tau, 0.0)
        g = 1.0 if x > tau else 0.0
        return -f - g * ((1.0 if y == 1 else 0.0) - x)
    if name == "linear":
        return 1.0 - p[y]
    raise ValueError(name)


def potential(name, p, tau=0.2):
    """Thế lồi F(p) của loss (âm Bayes risk, sai khác affine/hằng số).

    brier: ||p||^2 (loss = l_F + 1); log: sum p log p + log K
    (loss = l_F + log K); zero_one: max p - 1/2 (loss = l_F + 1/2);
    pinball: (p_1 - tau)_+ (loss = l_F đúng). Hằng số triệt tiêu trong
    regret nhưng cần nhớ khi dùng phân rã BTPL.
    """
    if name == "brier":
        return sum(pi * pi for pi in p)
    if name == "log":
        return sum(pi * math.log(pi) for pi in p if pi > 0) + math.log(len(p))
    if name == "zero_one":
        return max(p) - 0.5
    if name == "pinball":
        return max(p[1] - tau, 0.0)
    raise ValueError(name)


def benchmark_loss(name, counts, tau=0.2):
    """min_q sum_t l(q, i_t) dạng đóng theo vector đếm cuối."""
    total = sum(counts)
    if total == 0:
        return 0.0
    if name == "brier":
        return total - sum(n * n for n in counts) / total
    if name == "log":
        return -sum(n * math.log(n / total) for n in counts if n)
    if name in ("zero_one", "linear"):
        return total - max(counts)
    if name == "pinball":
        return -total * max(counts[1] / total - tau, 0.0)
    raise ValueError(name)


# ---------------------------------------------------------------------------
# Kỳ vọng loss của thuật toán tại trạng thái đếm
# ---------------------------------------------------------------------------

def expected_loss(name, kind, a, y, tau=0.2):
    """E[l(P, y)] khi tham số Dirichlet là a (đã gồm smoothing/nhiệt độ).

    kind="sample": P ~ Dir(a) (thuật toán của paper khi a = N + 1).
    kind="mean":   P = a / ||a|| xác định.
    zero_one/pinball/linear chỉ K=2; brier/log mọi K.
    """
    total = sum(a)
    if kind == "mean":
        p = tuple(ai / total for ai in a)
        return point_loss(name, p, y, tau)
    if kind != "sample":
        raise ValueError(kind)
    if name == "brier":
        e_norm2 = sum(ai * (ai + 1.0) for ai in a) / (total * (total + 1.0))
        return e_norm2 - 2.0 * a[y] / total + 1.0
    if name == "log":
        return digamma(total) - digamma(a[y])
    if name == "linear":
        return 1.0 - a[y] / total  # tuyến tính: lấy mẫu không đổi kỳ vọng
    if len(a) != 2:
        raise ValueError("zero_one/pinball chỉ cài K=2")
    if name == "zero_one":
        # P(argmax != y) = P(P_y < 1/2), P_y ~ Beta(a_y, total - a_y)
        return betainc(0.5, a[y], total - a[y])
    if name == "pinball":
        a1, a0 = a[1], a[0]
        surv = 1.0 - betainc(tau, a1, a0)                    # P(X > tau)
        ex_above = (a1 / total) * (1.0 - betainc(tau, a1 + 1.0, a0))
        e_f = ex_above - tau * surv                          # E[(X-tau)_+]
        return -e_f - (surv * (1.0 if y == 1 else 0.0) - ex_above)
    raise ValueError(name)


def _params(counts, alpha, c):
    return tuple(c * (n + alpha) for n in counts)


def sequence_regret(name, kind, seq, alpha=1.0, c=1.0, tau=0.2, k=2):
    """Regret kỳ vọng trên một dãy nhãn cố định (chỉ ngẫu nhiên của P_t)."""
    counts = [0] * k
    total_loss = 0.0
    for y in seq:
        total_loss += expected_loss(name, kind, _params(counts, alpha, c), y, tau)
        counts[y] += 1
    return total_loss - benchmark_loss(name, counts, tau)


def worst_case_regret(name, kind, horizon, alpha=1.0, c=1.0, tau=0.2):
    """Regret worst-case chính xác K=2: DP adversary thích ứng trên lưới đếm.

    Adversary biết thuật toán và lịch sử nhưng không thấy hiện thực P_t,
    nên tại mỗi trạng thái nó chọn nhãn tối đa hóa kỳ vọng loss cộng
    giá trị tương lai; benchmark trừ ở lá theo đếm cuối.
    """
    @lru_cache(maxsize=None)
    def value(n0, n1):
        if n0 + n1 == horizon:
            return -benchmark_loss(name, (n0, n1), tau)
        a = _params((n0, n1), alpha, c)
        return max(
            expected_loss(name, kind, a, 0, tau) + value(n0 + 1, n1),
            expected_loss(name, kind, a, 1, tau) + value(n0, n1 + 1),
        )

    return value(0, 0)


def worst_case_path(name, kind, horizon, alpha=1.0, c=1.0, tau=0.2):
    """Dãy nhãn adversary tối ưu của worst_case_regret (truy vết DP)."""
    @lru_cache(maxsize=None)
    def value(n0, n1):
        if n0 + n1 == horizon:
            return -benchmark_loss(name, (n0, n1), tau)
        a = _params((n0, n1), alpha, c)
        return max(
            expected_loss(name, kind, a, 0, tau) + value(n0 + 1, n1),
            expected_loss(name, kind, a, 1, tau) + value(n0, n1 + 1),
        )

    n0 = n1 = 0
    seq = []
    while n0 + n1 < horizon:
        a = _params((n0, n1), alpha, c)
        left = expected_loss(name, kind, a, 0, tau) + value(n0 + 1, n1)
        right = expected_loss(name, kind, a, 1, tau) + value(n0, n1 + 1)
        if left >= right:
            seq.append(0)
            n0 += 1
        else:
            seq.append(1)
            n1 += 1
    return seq


def minimax_regret(name, horizon, tau=0.2):
    """Regret minimax chính xác K=2 cho riêng một loss (DP ngược).

    Tại mỗi trạng thái forecaster chọn phân phối dự báo (với zero_one:
    xác suất r để argmax là nhãn 0, vì adversary không thấy hiện thực)
    tối thiểu hóa nhãn tệ nhất. Brier/log/pinball lồi theo p nên dự báo
    xác định tối ưu; tối ưu 1 chiều bằng ternary search.
    """
    @lru_cache(maxsize=None)
    def value(n0, n1):
        if n0 + n1 == horizon:
            return -benchmark_loss(name, (n0, n1), tau)
        c0, c1 = value(n0 + 1, n1), value(n0, n1 + 1)
        if name == "zero_one":
            # min_r max((1-r)+c0, r+c1), r = P(argmax la nhan 0)
            r = min(1.0, max(0.0, (1.0 + c0 - c1) / 2.0))
            return max(1.0 - r + c0, r + c1)
        if name == "pinball":
            # Loss chi phu thuoc chi bao p_1 > tau: toi uu tren
            # r = P(p_1 > tau): min_r max(r*tau + c0, r*(tau-1) + c1)
            r = min(1.0, max(0.0, (c1 - c0) / 1.0)) if c1 > c0 else 0.0
            # diem can bang: r*tau + c0 = r*(tau-1) + c1  =>  r = c1 - c0
            return max(r * tau + c0, r * (tau - 1.0) + c1)
        lo, hi = 1e-12, 1.0 - 1e-12

        def worst(p0):
            p = (p0, 1.0 - p0)
            return max(point_loss(name, p, 0, tau) + c0,
                       point_loss(name, p, 1, tau) + c1)

        for _ in range(90):
            m1 = lo + (hi - lo) / 3.0
            m2 = hi - (hi - lo) / 3.0
            if worst(m1) < worst(m2):
                hi = m2
            else:
                lo = m1
        return worst(0.5 * (lo + hi))

    return value(0, 0)


# ---------------------------------------------------------------------------
# Đặc trưng hóa L_F(T) và phân rã BTPL + stability
# ---------------------------------------------------------------------------

def bernstein_gap(name, horizon, tau=0.2, grid=400):
    """L_F(T) K=2: T * sup_q {E[F(M/T)] - F(q)}, M ~ Bin(T, q), liệt kê chính xác."""
    best, best_q = 0.0, 0.5
    for qi in range(1, grid):
        q = qi / grid
        expect = 0.0
        for m in range(horizon + 1):
            log_pr = (
                math.lgamma(horizon + 1) - math.lgamma(m + 1)
                - math.lgamma(horizon - m + 1)
                + m * math.log(q) + (horizon - m) * math.log(1.0 - q)
            )
            expect += math.exp(log_pr) * potential(name, (1.0 - m / horizon, m / horizon), tau)
        gap = horizon * (expect - potential(name, (1.0 - q, q), tau))
        if gap > best:
            best, best_q = gap, q
    return best, best_q


def expected_potential(name, a, tau=0.2):
    """E[F(P)] với P ~ Dir(a), dạng đóng (zero_one/pinball K=2)."""
    total = sum(a)
    if name == "brier":
        return sum(ai * (ai + 1.0) for ai in a) / (total * (total + 1.0))
    if name == "log":
        return (
            sum((ai / total) * (digamma(ai + 1.0) - digamma(total + 1.0)) for ai in a)
            + math.log(len(a))
        )
    if len(a) != 2:
        raise ValueError("zero_one/pinball chỉ cài K=2")
    if name == "zero_one":
        a1, a0 = a[1], a[0]
        # E[max(X,1-X)] = 1/2 + E[(X-1/2)_+] + E[(1/2-X)_+]
        surv = 1.0 - betainc(0.5, a1, a0)
        ex_above = (a1 / total) * (1.0 - betainc(0.5, a1 + 1.0, a0))
        below = betainc(0.5, a1, a0)
        ex_below = (a1 / total) * betainc(0.5, a1 + 1.0, a0)
        return (ex_above - 0.5 * surv) + (0.5 * below - ex_below)
    if name == "pinball":
        a1, a0 = a[1], a[0]
        surv = 1.0 - betainc(tau, a1, a0)
        ex_above = (a1 / total) * (1.0 - betainc(tau, a1 + 1.0, a0))
        return ex_above - tau * surv
    raise ValueError(name)


def regret_decomposition(name, seq, tau=0.2):
    """Phân rã regret của thuật toán paper (alpha=1, c=1) trên một dãy.

    Trả (regret, btpl, stability) với
    regret = btpl + stability,
    btpl = Lambda_F(1) - Lambda_F(N_T + 1) + T F(p_hat),
    stability = sum_t delta^{i_t}(a_t) >= 0 từng hạng tử.
    """
    counts = [0, 0]
    stability = 0.0
    for y in seq:
        a = (counts[0] + 1.0, counts[1] + 1.0)
        a_next = list(a)
        a_next[y] += 1.0
        stability += (
            expected_loss(name, "sample", a, y, tau)
            - expected_loss(name, "sample", tuple(a_next), y, tau)
        )
        counts[y] += 1
    horizon = len(seq)
    lam_start = 2.0 * expected_potential(name, (1.0, 1.0), tau)
    a_end = (counts[0] + 1.0, counts[1] + 1.0)
    lam_end = sum(a_end) * expected_potential(name, a_end, tau)
    p_hat = (counts[0] / horizon, counts[1] / horizon) if horizon else (0.5, 0.5)
    btpl = lam_start - lam_end + horizon * potential(name, p_hat, tau)
    regret = sequence_regret(name, "sample", seq, tau=tau)
    return regret, btpl, stability


def iid_expected_regret(name, kind, horizon, q, alpha=1.0, c=1.0, tau=0.2):
    """Regret kỳ vọng chính xác khi nhãn i.i.d. Bernoulli(q) cho nhãn 1 (K=2).

    DP trên lưới đếm với trọng số xác suất; benchmark kỳ vọng trừ ở lá.
    """
    @lru_cache(maxsize=None)
    def value(n0, n1):
        if n0 + n1 == horizon:
            return -benchmark_loss(name, (n0, n1), tau)
        a = _params((n0, n1), alpha, c)
        return (
            (1.0 - q) * (expected_loss(name, kind, a, 0, tau) + value(n0 + 1, n1))
            + q * (expected_loss(name, kind, a, 1, tau) + value(n0, n1 + 1))
        )

    return value(0, 0)
