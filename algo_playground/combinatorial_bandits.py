"""Bandit tổ hợp và tuyến tính hóa khả thi (mô phỏng arXiv:2612.26992).

Paper "Approximation Regret for Combinatorial Bandits via Feasible
Linearizations" (Quinn & Aggarwal, nộp 2026-12-16) xét người học mỗi vòng
chơi một tổ hợp khả thi (ví dụ tập độc lập của matroid) và chỉ quan sát
**một** giá trị nhiễu của tổ hợp đó. Reward submodular/phi tuyến, thay đổi
đối kháng, nên người học cạnh tranh với alpha lần tổ hợp cố định tốt nhất
(alpha-regret). Điểm khó: các thuật toán xấp xỉ offline đi theo lượng như
marginal gain, mà dưới ràng buộc các lượng đó có thể liên quan tổ hợp
**không khả thi** — thứ người học không bao giờ quan sát được. Paper gọi
một bảo đảm xấp xỉ là *feasible linearization* khi phần hụt so với alpha
lần mọi tổ hợp cố định bị chặn bởi hàm tuyến tính mà hệ số là tổ hợp tuyến
tính cố định của giá trị các tổ hợp khả thi; với tập hành động hữu hạn và
reward có thể bằng 0, đó đúng là các lượng một lần chơi khả thi ước lượng
không chệch được dưới mọi quan sát không chệch trong [0,1]. Với hệ số lấy
mẫu bị chặn, một thuật toán không biết horizon T đạt alpha-regret kỳ vọng
O(T^{2/3}); vì các lần chơi khám phá vẫn kiếm reward, cùng lần chạy đó có
regret bị chặn độc lập T ở mọi hệ số nhỏ hơn cố định. Matroid hạng r
monotone: O((nr^2)^{1/3} T^{2/3}) tại 1-1/e; non-monotone trên matroid chỉ
với tập độc lập: 0,4013; reserve price cá nhân hóa: log T tại 1/2.

Bản mô phỏng này không tái tạo thuật toán của paper (abstract không cho
construction); nó kiểm chứng các cơ chế bằng oracle chính xác:

- ``tight_greedy_instance`` / ``greedy_slacks``: greedy cardinality đạt
  đúng alpha_k = 1-(1-1/k)^k trên instance coverage dựng tay (hòa phá về
  phía mồi), và phần hụt alpha_k f(O)-f(G) phân rã chính xác thành tổng có
  trọng số của các slack từng bước — mỗi slack là tổ hợp tuyến tính của
  giá trị các tập khả thi G_j, G_{j+1} và f(O).
- ``identifiability_pair``: hai hàm coverage trùng nhau trên **mọi** tập
  khả thi |S|<=k nhưng khác nhau trên tập |S|=k+1. Hệ quả: không estimator
  nào dựa trên một lần chơi khả thi + quan sát của nó ước lượng không chệch
  được giá trị/marginal của tập không khả thi — phân phối quan sát giống hệt
  nhau dưới cả hai hàm. Đây là phía "chỉ các lượng khả thi" của paper.
- ``estimator_second_moment`` / ``optimal_sampling``: lượng tuyến tính
  sum c_S f(S) trên các tập khả thi ước lượng không chệch bằng
  c_S Y/q_S khi chơi S với xác suất q_S; moment bậc hai chính xác, q tối ưu
  tỉ lệ |c_S| sqrt(f_S), và cái giá của hệ số lấy mẫu |c_S|/q_S không bị
  chặn (q đều trên 220 tập, c dồn một tập: moment phình đúng A lần).
- ``random_subset_expectation``: chơi ngẫu nhiên tự nó là xấp xỉ —
  E[f(R_p)] >= p f(N) cho monotone submodular (đa tuyến tính lõm theo
  đường chéo), và E[f(tập k ngẫu nhiên)]/f(O) đo chính xác bằng liệt kê.
  Đây là cơ chế "khám phá vẫn kiếm reward".
- Người học dưới bandit feedback một giá trị: EXP3 trên toàn bộ C(n,k)
  tập, explore-then-commit trên tập, plug-in theo item với epsilon giảm
  dần, đối chứng full-info Hedge; môi trường coverage trồng sẵn, modular,
  và đổi pha đối kháng (tập tốt nhất đổi giữa chừng) để thấy commit sụp
  còn khám phá liên tục sống, và alpha'-regret với alpha' < alpha bị chặn
  trong khi alpha-regret tăng ~T^{2/3}.

Giới hạn: n=12, k=3 (220 tập) liệt kê được; quan sát nhiễu hai điểm
f(S) +/- sigma không chệch thay Bernoulli (phương sai nhỏ hơn, cùng cơ
chế); plug-in theo item là heuristic có chệch dưới submodular chứ không
phải thuật toán feasible-linearization của paper; số liệu regret là Monte
Carlo theo seed cố định, không phải chứng minh thang tiệm cận.
"""

from __future__ import annotations

import itertools
import math
import random
from fractions import Fraction


# --------------------------------------------------------------------------
# Instance coverage và oracle liệt kê
# --------------------------------------------------------------------------

class Coverage:
    """f(S) = sum_u w_u * [u được phủ bởi S], monotone submodular."""

    def __init__(self, weights: list[float], covers: list[set[int]]):
        self.weights = list(weights)
        self.covers = [set(c) for c in covers]
        self.n = len(covers)

    def value(self, S) -> float:
        cov: set[int] = set()
        for i in S:
            cov |= self.covers[i]
        return sum(self.weights[u] for u in cov)


def all_sets(n: int, k: int) -> list[tuple[int, ...]]:
    return list(itertools.combinations(range(n), k))


def best_set(f, n: int, k: int) -> tuple[tuple[int, ...], float]:
    best_s, best_v = None, -math.inf
    for S in all_sets(n, k):
        v = f(S)
        if v > best_v:
            best_s, best_v = S, v
    return best_s, best_v


def greedy(f, n: int, k: int, order: list[int] | None = None):
    """Greedy cardinality; hòa phá theo ``order`` (mặc định chỉ số tăng)."""
    order = order if order is not None else list(range(n))
    rank = {i: r for r, i in enumerate(order)}
    G: list[int] = []
    prefixes: list[tuple[int, ...]] = [()]
    for _ in range(k):
        cand = [i for i in range(n) if i not in G]
        pick = max(cand, key=lambda i: (round(f(tuple(sorted(G + [i]))), 12), -rank[i]))
        G.append(pick)
        prefixes.append(tuple(sorted(G)))
    return tuple(sorted(G)), prefixes


def alpha_k(k: int) -> float:
    """Hệ số greedy cardinality chính xác 1-(1-1/k)^k (>= 1-1/e)."""
    return 1.0 - (1.0 - 1.0 / k) ** k


def planted_coverage(seed: int = 1, scale: float = 0.9) -> Coverage:
    """n=12: item 0,1,2 phủ ba khối rời nặng; 9 item còn lại phủ ngẫu nhiên."""
    r = random.Random(seed)
    U = 30
    w = [0.035] * 24 + [0.02] * 6
    tot = sum(w)
    w = [x / tot * scale for x in w]
    covers = [set(range(i * 8, (i + 1) * 8)) for i in range(3)]
    for _ in range(9):
        covers.append(set(r.sample(range(U), 8)))
    return Coverage(w, covers)


def sparse_modular(seed: int = 2) -> tuple[list[float], object]:
    """Reward modular: 3 item nặng 0,3, 9 item nhẹ 0,01 (xáo trộn vị trí)."""
    r = random.Random(seed)
    w = [0.3, 0.3, 0.3] + [0.01] * 9
    r.shuffle(w)
    return w, (lambda S: sum(w[i] for i in S))


def random_arm_mean(f, n: int, k: int) -> float:
    """E[f(tập k ngẫu nhiên đều)] chính xác bằng liệt kê."""
    vals = [f(S) for S in all_sets(n, k)]
    return sum(vals) / len(vals)


# --------------------------------------------------------------------------
# Greedy chặt và phân rã slack (tuyến tính hóa khả thi của greedy)
# --------------------------------------------------------------------------

def tight_greedy_instance(k: int) -> Coverage:
    """Coverage mà greedy (hòa phá về mồi) đạt đúng alpha_k.

    Item 0..k-1 là mồi G_j, item k..2k-1 là tối ưu O_i. Phần tử e_{i,j}
    trọng số (1/k)(1-1/k)^{j-1} được phủ bởi G_j và O_i; phần dư r_i trọng
    số (1-1/k)^k chỉ O_i phủ. f(O)=k, marginal của G_{j} và của mọi O_i tại
    bước j đều đúng (1-1/k)^{j-1} — hòa tuyệt đối, phá hòa quyết định tất cả.
    """
    weights: list[float] = []
    covers: list[set[int]] = [set() for _ in range(2 * k)]
    idx = 0
    for i in range(k):
        for j in range(k):
            weights.append((1.0 / k) * (1.0 - 1.0 / k) ** j)
            covers[j].add(idx)          # mồi G_j (j 0-based = bước j+1)
            covers[k + i].add(idx)      # tối ưu O_i
            idx += 1
    for i in range(k):
        weights.append((1.0 - 1.0 / k) ** k)
        covers[k + i].add(idx)
        idx += 1
    return Coverage(weights, covers)


def greedy_slacks(f, n: int, k: int, order: list[int] | None = None):
    """Slack từng bước và đẳng thức phân rã phần hụt alpha_k.

    Bất đẳng thức greedy bước j: f(O) <= k f(G_{j+1}) - (k-1) f(G_j)
    (submodular + marginal tối đa). Slack_j = RHS - f(O) >= 0. Trọng số
    w_j tỉ lệ (k/(k-1))^j chuẩn hóa làm tổng triệt tiêu mọi f(G_j), j<k:
        alpha_k f(O) - f(G_k) = -alpha_k * sum_j w_j slack_j <= 0.
    Trả (prefixes, slacks, weights, lhs, rhs).
    """
    _, prefixes = greedy(f, n, k, order)
    _, f_opt = best_set(f, n, k)
    slacks = []
    for j in range(k):
        rhs = k * f(prefixes[j + 1]) - (k - 1) * f(prefixes[j])
        slacks.append(rhs - f_opt)
    if k == 1:
        weights = [1.0]
    else:
        raw = [(k / (k - 1)) ** j for j in range(k)]
        weights = [x / sum(raw) for x in raw]
    lhs = alpha_k(k) * f_opt - f(prefixes[k])
    rhs = -alpha_k(k) * sum(w * s for w, s in zip(weights, slacks))
    return prefixes, slacks, weights, lhs, rhs


# --------------------------------------------------------------------------
# Không nhận diện được lượng không khả thi
# --------------------------------------------------------------------------

def _solve_fraction(A: list[list[Fraction]], b: list[Fraction]) -> list[Fraction]:
    """Khử Gauss chính xác trên Fraction (hệ nhỏ)."""
    m = len(b)
    M = [row[:] + [b[i]] for i, row in enumerate(A)]
    for col in range(m):
        piv = next(r for r in range(col, m) if M[r][col] != 0)
        M[col], M[piv] = M[piv], M[col]
        pv = M[col][col]
        M[col] = [x / pv for x in M[col]]
        for r in range(m):
            if r != col and M[r][col] != 0:
                factor = M[r][col]
                M[r] = [x - factor * y for x, y in zip(M[r], M[col])]
    return [M[i][m] for i in range(m)]


def identifiability_pair(k: int, t: Fraction):
    """Hai coverage đối xứng trên n=k+1 item, trùng mọi |S|<=k, khác |S|=k+1.

    Phần tử là mọi tập con không rỗng e; trọng số chỉ phụ thuộc |e|:
    a_1..a_{k+1}. f(S) với |S|=s là hàm tuyến tính của a. Lấy gốc
    a_d=1 mọi d, cố định a_{k+1}=t và giữ f(S) tại giá trị gốc với
    1<=s<=k (k phương trình, k ẩn a_1..a_k) cho họ một tham số;
    f(tập k+1) thay đổi theo t trong khi mọi giá trị khả thi (|S|<=k)
    đứng yên. Đạo hàm da/dt luân phiên dấu +-1 nên t trong [0,2] giữ
    mọi a_d >= 0: cả họ là coverage thật. Trả (a, f, giá trị f tại các
    cỡ 0..k+1) chính xác bằng Fraction.
    """
    n = k + 1
    # hệ số: f(S), |S|=s: sum_{d} a_d * #{e:|e|=d, e giao S != rong}
    def coeff(s: int, d: int) -> Fraction:
        total = math.comb(n, d)
        disjoint = math.comb(n - s, d) if n - s >= d else 0
        return Fraction(total - disjoint)

    A = [[coeff(s, d) for d in range(1, k + 1)] for s in range(1, k + 1)]
    base = [sum(coeff(s, d) for d in range(1, k + 2)) for s in range(1, k + 1)]
    b = [base[s - 1] - coeff(s, k + 1) * t for s in range(1, k + 1)]
    a = _solve_fraction(A, b) + [t]

    def f(S) -> Fraction:
        s = len(set(S))
        return sum(coeff(s, d) * a[d - 1] for d in range(1, k + 2))

    return a, f, [f(tuple(range(s))) for s in range(k + 2)]


def symmetric_weights(k: int, t: Fraction) -> list[Fraction]:
    a, _, _ = identifiability_pair(k, t)
    return a


# --------------------------------------------------------------------------
# Estimator không chệch cho lượng tuyến tính khả thi
# --------------------------------------------------------------------------

def estimator_second_moment(c: list[float], fvals: list[float],
                            q: list[float]) -> float:
    """E[(c_S Y/q_S)^2], S~q, Y Bernoulli(f_S): sum c_S^2 f_S / q_S."""
    return sum(ci * ci * fv / qi for ci, fv, qi in zip(c, fvals, q) if qi > 0)


def optimal_sampling(c: list[float], fvals: list[float]) -> list[float]:
    """q tối ưu moment bậc hai: q_S tỉ lệ |c_S| sqrt(f_S)."""
    raw = [abs(ci) * math.sqrt(max(fv, 0.0)) for ci, fv in zip(c, fvals)]
    tot = sum(raw)
    return [x / tot for x in raw]


def estimator_mc(c, fvals, q, trials: int, seed: int = 0):
    """Monte Carlo (mean, second moment) của estimator c_S Y/q_S."""
    r = random.Random(seed)
    cum = []
    acc = 0.0
    for qi in q:
        acc += qi
        cum.append(acc)
    s1 = s2 = 0.0
    for _ in range(trials):
        x = r.random()
        idx = next(i for i, cv in enumerate(cum) if x <= cv)
        y = 1.0 if r.random() < fvals[idx] else 0.0
        est = c[idx] * y / q[idx]
        s1 += est
        s2 += est * est
    return s1 / trials, s2 / trials


# --------------------------------------------------------------------------
# Chơi ngẫu nhiên là xấp xỉ; non-monotone
# --------------------------------------------------------------------------

def random_subset_expectation(f, n: int, p: float) -> float:
    """E[f(R_p)] liệt kê 2^n tập con, mỗi item vào độc lập xác suất p."""
    total = 0.0
    for mask in range(1 << n):
        S = tuple(i for i in range(n) if mask >> i & 1)
        prob = p ** len(S) * (1 - p) ** (n - len(S))
        total += prob * f(S)
    return total


def cut_value(n: int):
    """f(S)=|S|(n-|S|)/floor(n^2/4): non-monotone submodular chuẩn hóa."""
    denom = (n // 2) * (n - n // 2)
    return lambda S: len(set(S)) * (n - len(set(S))) / denom


# --------------------------------------------------------------------------
# Người học dưới bandit feedback một giá trị
# --------------------------------------------------------------------------

SIGMA = 0.15


def _observe(r: random.Random, v: float, sigma: float = SIGMA) -> float:
    """Quan sát không chệch hai điểm v +/- sigma."""
    return v + sigma if r.random() < 0.5 else v - sigma


def exp3_arms(f, n: int, k: int, T: int, seed: int = 0,
              eta: float | None = None) -> float:
    """EXP3 trên toàn bộ C(n,k) tập: không dùng cấu trúc, trả giá theo A."""
    arms = all_sets(n, k)
    A = len(arms)
    eta = eta if eta is not None else 0.02
    r = random.Random(seed)
    logw = [0.0] * A
    rew = 0.0
    for _ in range(T):
        m = max(logw)
        w = [math.exp(x - m) for x in logw]
        tot = sum(w)
        x = r.random() * tot
        acc = 0.0
        idx = A - 1
        for i, wi in enumerate(w):
            acc += wi
            if x <= acc:
                idx = i
                break
        v = f(arms[idx])
        rew += v
        y = _observe(r, v)
        logw[idx] += eta * y / (w[idx] / tot)
    return rew


def etc_arms(f, n: int, k: int, T: int, m: int, seed: int = 0) -> float:
    """Explore-then-commit trên tập: khám phá m vòng đều, rồi chốt một tập."""
    arms = all_sets(n, k)
    A = len(arms)
    r = random.Random(seed)
    order = list(range(A))
    r.shuffle(order)
    sums = [0.0] * A
    cnt = [0] * A
    rew = 0.0
    for t in range(min(m, T)):
        idx = order[t % A]
        v = f(arms[idx])
        rew += v
        sums[idx] += _observe(r, v)
        cnt[idx] += 1
    idx = max(range(A), key=lambda i: sums[i] / max(1, cnt[i]))
    rew += max(0, T - m) * f(arms[idx])
    return rew


def hedge_full_info(f, n: int, k: int, T: int,
                    eta: float | None = None) -> float:
    """Hedge full-info (thấy mọi f(S) mỗi vòng): đối chứng giá của feedback."""
    arms = all_sets(n, k)
    vals = [f(S) for S in arms]
    eta = eta if eta is not None else math.sqrt(math.log(len(arms)) / T)
    logw = [0.0] * len(arms)
    rew = 0.0
    for _ in range(T):
        m = max(logw)
        w = [math.exp(x - m) for x in logw]
        tot = sum(w)
        rew += sum(wi / tot * v for wi, v in zip(w, vals))
        logw = [x + eta * v for x, v in zip(logw, vals)]
    return rew


def item_plugin(f, n: int, k: int, T: int, seed: int = 0,
                eps0: float = 0.2, decay: float = 1.0 / 3.0,
                ucb_c: float = 0.3,
                checkpoints: tuple[int, ...] = ()) -> tuple[float, dict]:
    """Plug-in UCB theo item: điểm_i = trung bình Y khi i được chơi
    cộng bonus ucb_c*sqrt(log t / số lần chơi); item chưa chơi điểm 1
    (lạc quan). Với xác suất eps_t = eps0 * t^{-decay} chơi tập ngẫu
    nhiên (khám phá vẫn kiếm reward), còn lại chơi top-k theo điểm.
    Điểm là heuristic có chệch dưới submodular (item đi kèm item tốt
    được hưởng lây) và không có bonus thì khóa cứng vào tập sai khi
    epsilon teo, nhưng chỉ cần n tham số thay vì C(n,k). Trả (tổng
    reward, {checkpoint: reward tích lũy tới checkpoint}).
    """
    r = random.Random(seed)
    sums = [0.0] * n
    cnt = [0] * n
    rew = 0.0
    snaps: dict[int, float] = {}
    for t in range(1, T + 1):
        eps = eps0 * t ** (-decay)
        if r.random() < eps:
            S = tuple(sorted(r.sample(range(n), k)))
        else:
            score = [(sums[i] / cnt[i]
                      + ucb_c * math.sqrt(math.log(t + 1) / cnt[i]))
                     if cnt[i] else 1.0 for i in range(n)]
            S = tuple(sorted(sorted(range(n), key=lambda i: -score[i])[:k]))
        v = f(S)
        rew += v
        y = _observe(r, v)
        for i in S:
            sums[i] += y
            cnt[i] += 1
        if t in checkpoints:
            snaps[t] = rew
    return rew, snaps


def switch_environment(n: int = 12, k: int = 3):
    """Đổi pha đối kháng: nửa đầu tập A nặng, nửa sau tập B nặng.

    Trả (f_t(t, S), giá trị tập cố định tốt nhất theo vòng trung bình).
    A=(0,1,2), B=(3,4,5); f = 0,1 + 0,8 * |S giao tập nặng|/k.
    """
    A, B = (0, 1, 2), (3, 4, 5)

    def f_t(t: int, T: int, S) -> float:
        heavy = A if t < T // 2 else B
        return 0.1 + 0.8 * len(set(S) & set(heavy)) / k

    # tập cố định tốt nhất: A hoặc B, trung bình (0,9+0,1)/2 = 0,5
    return f_t, 0.5


def run_switch(learner: str, T: int, seed: int = 0) -> float:
    """Chạy một người học trên môi trường đổi pha, trả tổng reward."""
    n, k = 12, 3
    f_t, _ = switch_environment(n, k)
    r = random.Random(seed)
    rew = 0.0
    if learner == "etc":
        arms = all_sets(n, k)
        A = len(arms)
        m = T // 4
        order = list(range(A))
        r.shuffle(order)
        sums = [0.0] * A
        cnt = [0] * A
        committed = None
        for t in range(T):
            if t < m:
                idx = order[t % A]
                S = arms[idx]
            else:
                if committed is None:
                    committed = arms[max(range(A),
                                         key=lambda i: sums[i] / max(1, cnt[i]))]
                S = committed
            v = f_t(t, T, S)
            rew += v
            if t < m:
                sums[idx] += _observe(r, v)
                cnt[idx] += 1
        return rew
    if learner == "plugin":
        sums = [0.0] * n
        cnt = [0] * n
        for t in range(T):
            eps = 0.2 * (t + 1) ** (-1.0 / 3.0)
            if r.random() < eps:
                S = tuple(sorted(r.sample(range(n), k)))
            else:
                score = [(sums[i] / cnt[i]
                          + 0.3 * math.sqrt(math.log(t + 2) / cnt[i]))
                         if cnt[i] else 1.0 for i in range(n)]
                S = tuple(sorted(sorted(range(n), key=lambda i: -score[i])[:k]))
            v = f_t(t, T, S)
            rew += v
            y = _observe(r, v)
            for i in S:
                sums[i] += y
                cnt[i] += 1
        return rew
    if learner == "exp3":
        arms = all_sets(n, k)
        A = len(arms)
        logw = [0.0] * A
        for t in range(T):
            m_ = max(logw)
            w = [math.exp(x - m_) for x in logw]
            tot = sum(w)
            x = r.random() * tot
            acc = 0.0
            idx = A - 1
            for i, wi in enumerate(w):
                acc += wi
                if x <= acc:
                    idx = i
                    break
            v = f_t(t, T, arms[idx])
            rew += v
            logw[idx] += 0.02 * _observe(r, v) / (w[idx] / tot)
        return rew
    raise ValueError(learner)


def explore_exploit_regret(alpha: float, best: float, exploit: float,
                           explore_mean: float, T: int,
                           eps0: float = 0.2, decay: float = 1.0 / 3.0) -> float:
    """Alpha-regret kỳ vọng chính xác của khám phá epsilon giảm dần.

    Mỗi vòng t: với xác suất eps_t = eps0*t^{-decay} chơi ngẫu nhiên
    (kỳ vọng explore_mean), còn lại khai thác tập giá trị ``exploit``.
    Nếu exploit = alpha*best đúng ngưỡng và explore_mean < alpha*best
    thì alpha-regret = (alpha*best-explore_mean) * sum eps_t ~ T^{2/3};
    ở alpha' < alpha, số hạng -(alpha-alpha')*best*T tuyến tính âm
    nuốt tổng khám phá nên regret bị chặn trên độc lập T (đỉnh tại
    eps_t = (alpha-alpha')*best/(alpha*best-explore_mean)).
    """
    total = 0.0
    for t in range(1, T + 1):
        eps = eps0 * t ** (-decay)
        total += alpha * best - ((1 - eps) * exploit + eps * explore_mean)
    return total


def loglog_slope(xs: list[float], ys: list[float]) -> float:
    """Dốc hồi quy log-log (để đọc thang regret)."""
    lx = [math.log(x) for x in xs]
    ly = [math.log(y) for y in ys]
    mx = sum(lx) / len(lx)
    my = sum(ly) / len(ly)
    num = sum((a - mx) * (b - my) for a, b in zip(lx, ly))
    den = sum((a - mx) ** 2 for a in lx)
    return num / den
