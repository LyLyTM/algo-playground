"""Batch greedy cho hàm weakly modular: curvature cứu bảo đảm 1-1/e.

Mô phỏng ý tưởng của "Unified Weakly Modular Function Guarantees"
(arXiv:2612.22912): chọn k phần tử tối đa hóa một hàm tập đơn điệu f.
Batch greedy mỗi vòng lấy cùng lúc b phần tử có marginal gain cá nhân lớn
nhất (so với tập hiện tại) — rẻ về số vòng (active learning: gán nhãn cả
lô rồi mới huấn luyện lại) nhưng các phần tử trong cùng một lô không "thấy"
nhau, nên redundancy/synergy trong lô bị bỏ qua.

Ba tham số đo độ lệch khỏi modular, đều tính CHÍNH XÁC bằng liệt kê ở đây:

- gamma (submodularity ratio): min trên L, S rời nhau của
  [sum_{j in S} f_L(j)] / [f(L+S)-f(L)], chặn trên 1. gamma < 1 khi joint
  gain LỚN hơn tổng cá nhân (synergy: từng món riêng lẻ trông yếu).
- eta (supermodularity ratio): min của tỉ số nghịch đảo, chặn trên 1.
  eta < 1 khi joint gain NHỎ hơn tổng cá nhân (redundancy: các món trong
  lô giẫm chân nhau).
- alpha (curvature): phần marginal gain lớn nhất một phần tử có thể MẤT
  khi tập nền lớn lên, max_{L<=S, j} 1 - f_S(j)/f_L(j), chặn dưới 0.
  alpha = 0 là modular theo chiều mất mát; alpha = 1 là có phần tử mất
  sạch giá trị. Inverse curvature đo chiều ngược lại (gain tăng bao nhiêu).

Bảo đảm cổ điển 1-exp(-gamma*eta) không bao giờ vượt 1-1/e, kể cả trên hàm
modular nơi batch greedy tối ưu tuyệt đối. Bảo đảm có curvature của paper:

    f(batch greedy) >= (1/alpha)(1 - exp(-alpha*gamma*eta)) * OPT

tiến tới gamma*eta khi alpha -> 0 và khôi phục tối ưu cho modular
(alpha=0, gamma=eta=1). Module này kiểm chứng bất đẳng thức đó trên các họ
hàm đồ chơi (modular, coverage, redundancy/synergy từng cặp, hỗn hợp, phủ
mềm), đo độ lỏng của bảo đảm, và tìm chỗ nó mù: alpha chỉ nhìn chiều mất
mát nên synergy thuần có alpha=0 mà batch greedy vẫn thua xa; gamma/eta
toàn cục bị một cặp cực đoan kéo sụp trong khi hành vi thực tế vẫn tốt
(ước lượng từ mẫu còn tệ hơn); và một vòng local swap sau batch sửa được
phần lớn thiệt hại redundancy với chi phí rẻ.
"""

from __future__ import annotations

import itertools
import math
import random


# --------------------------------------------------------------------------
# Họ hàm tập đồ chơi. Mọi hàm nhận frozenset/set các chỉ số, trả float,
# f(empty)=0 và đơn điệu trên miền tham số dùng ở đây.
# --------------------------------------------------------------------------

def modular(weights):
    w = list(weights)
    return lambda S: sum(w[i] for i in S)


def coverage(item_sets, element_weights):
    """f(S) = tổng trọng số phần tử được phủ bởi ít nhất một món trong S."""
    sets = [set(s) for s in item_sets]
    ew = list(element_weights)

    def f(S):
        covered = set()
        for i in S:
            covered |= sets[i]
        return sum(ew[e] for e in covered)

    return f


def pairwise(weights, pair):
    """f(S) = sum a_i + sum_{i<j in S} pair[i][j].

    pair âm = redundancy (submodular), pair dương = synergy (supermodular).
    Đơn điệu nếu a_i + sum_{j} min(0, pair[i][j]) >= 0 mọi i.
    """
    a = list(weights)

    def f(S):
        idx = sorted(S)
        total = sum(a[i] for i in idx)
        for x, i in enumerate(idx):
            row = pair[i]
            for j in idx[x + 1:]:
                total += row[j]
        return total

    return f


def soft_coverage(strengths, element_weights):
    """f(S) = sum_e v_e (1 - exp(-sum_{i in S} x[i][e])): phủ mềm lõm."""
    x = [list(row) for row in strengths]
    v = list(element_weights)

    def f(S):
        total = 0.0
        for e, ve in enumerate(v):
            s = sum(x[i][e] for i in S)
            total += ve * (1.0 - math.exp(-s))
        return total

    return f


def mixed(weights, item_sets, element_weights, pair, cov_scale=1.0):
    """Modular + coverage (redundancy) + cặp (synergy/redundancy tùy dấu)."""
    fm = modular(weights)
    fc = coverage(item_sets, element_weights)
    fp = pairwise([0.0] * len(weights), pair)
    return lambda S: fm(S) + cov_scale * fc(S) + fp(S)


def random_coverage(n, universe, density, rng, weight_hi=1.0):
    sets = []
    for _ in range(n):
        s = {e for e in range(universe) if rng.random() < density}
        sets.append(s)
    ew = [rng.uniform(0.2, weight_hi) for _ in range(universe)]
    return coverage(sets, ew)


def random_pairwise(n, rng, pair_lo, pair_hi, base_lo=1.0, base_hi=2.0):
    a = [rng.uniform(base_lo, base_hi) for _ in range(n)]
    pair = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            v = rng.uniform(pair_lo, pair_hi)
            pair[i][j] = pair[j][i] = v
    # Nâng a_i để đơn điệu chắc chắn: marginal tệ nhất vẫn >= 0.05.
    for i in range(n):
        worst = a[i] + sum(min(0.0, pair[i][j]) for j in range(n))
        if worst < 0.05:
            a[i] += 0.05 - worst
    return pairwise(a, pair)


# --------------------------------------------------------------------------
# Bảng giá trị mọi tập con + marginal: nền cho mọi phép tính chính xác.
# --------------------------------------------------------------------------

class SetFunction:
    """Cache f trên mọi mask (n <= ~16) và marginal f_S(j)."""

    def __init__(self, f, n):
        if n < 1 or n > 20:
            raise ValueError("n phải trong [1, 20] cho liệt kê chính xác")
        self.n = n
        self.values = [0.0] * (1 << n)
        for mask in range(1 << n):
            S = {i for i in range(n) if mask >> i & 1}
            self.values[mask] = f(S)
        self.f_empty = self.values[0]

    def value(self, mask):
        return self.values[mask] - self.f_empty

    def marginal(self, mask, j):
        return self.values[mask | (1 << j)] - self.values[mask]

    def is_monotone(self, tol=1e-9):
        for mask in range(1 << self.n):
            for j in range(self.n):
                if not mask >> j & 1 and self.marginal(mask, j) < -tol:
                    return False
        return True

    def opt(self, k):
        """(giá trị, mask) tối ưu đúng k phần tử, liệt kê C(n,k)."""
        best_val, best_mask = -math.inf, 0
        for comb in itertools.combinations(range(self.n), k):
            mask = sum(1 << i for i in comb)
            v = self.value(mask)
            if v > best_val:
                best_val, best_mask = v, mask
        return best_val, best_mask

    # -- ba tham số weakly modular, liệt kê chính xác --------------------

    def ratios(self, max_batch=None, max_base=None):
        """(gamma, eta) không chặn trên mọi L, S rời nhau, S khác rỗng.

        gamma = min sum cá nhân / joint gain; eta = min joint / sum cá nhân.
        `max_batch` chặn |S| (bảo đảm của paper cần |S| tới k của OPT, không
        phải cỡ lô: chặn theo cỡ lô cho bảo đảm SAI, xem benchmark), và
        `max_base` chặn |L|. Bỏ qua cặp có mẫu số ~0.
        """
        n = self.n
        gamma = eta = math.inf
        full = (1 << n) - 1
        for L in range(1 << n):
            if max_base is not None and bin(L).count("1") > max_base:
                continue
            comp = full ^ L
            if not comp:
                continue
            marg = {j: self.marginal(L, j) for j in range(n)
                    if not L >> j & 1}
            indiv = {0: 0.0}  # DP theo lowbit trên các mask con của comp
            S = comp
            while S:
                if max_batch is None or bin(S).count("1") <= max_batch:
                    joint = self.values[L | S] - self.values[L]
                    low = S & -S
                    rest = S ^ low
                    if rest not in indiv:
                        # Điền DP cho rest bằng cách bóc lowbit dần.
                        chain = []
                        t = rest
                        while t not in indiv:
                            chain.append(t)
                            t ^= t & -t
                        for t in reversed(chain):
                            lb = t & -t
                            indiv[t] = indiv[t ^ lb] + marg[lb.bit_length() - 1]
                    total = indiv[rest] + marg[low.bit_length() - 1]
                    indiv[S] = total
                    if joint > 1e-12:
                        gamma = min(gamma, total / joint)
                    if total > 1e-12:
                        eta = min(eta, joint / total)
                S = (S - 1) & comp
        return gamma, eta

    def curvature(self):
        """(alpha, inverse): mất mát tối đa và tăng trưởng tối đa của gain.

        alpha = max(0, max_{L<=S, j ngoài S} 1 - f_S(j)/f_L(j));
        inverse = max(0, max f_S(j)/f_L(j) - 1). Với mỗi j và mỗi tập nền S,
        mẫu số cực trị trên các L con của S lấy bằng DP subset-max/min
        O(n 2^n) thay vì liệt kê mọi cặp L<=S.
        """
        n = self.n
        alpha = 0.0
        inverse = 0.0
        for j in range(n):
            gain = [0.0] * (1 << n)
            for mask in range(1 << n):
                if not mask >> j & 1:
                    gain[mask] = self.marginal(mask, j)
            sub_max = gain[:]
            sub_min = [g if g > 1e-12 else math.inf for g in gain]
            for i in range(n):
                if i == j:
                    continue
                for mask in range(1 << n):
                    if mask >> i & 1:
                        prev = mask ^ (1 << i)
                        if sub_max[prev] > sub_max[mask]:
                            sub_max[mask] = sub_max[prev]
                        if sub_min[prev] < sub_min[mask]:
                            sub_min[mask] = sub_min[prev]
            for mask in range(1 << n):
                if mask >> j & 1:
                    continue
                if sub_max[mask] > 1e-12:
                    alpha = max(alpha, 1.0 - gain[mask] / sub_max[mask])
                if sub_min[mask] < math.inf:
                    inverse = max(inverse, gain[mask] / sub_min[mask] - 1.0)
        return alpha, inverse


def guarantee(alpha, gamma, eta):
    """(1/alpha)(1-exp(-alpha*gamma*eta)); alpha->0 cho gamma*eta."""
    g = min(1.0, gamma) * min(1.0, eta)
    if alpha <= 1e-12:
        return g
    return (1.0 - math.exp(-alpha * g)) / alpha


def guarantee_no_curvature(gamma, eta):
    return 1.0 - math.exp(-min(1.0, gamma) * min(1.0, eta))


# --------------------------------------------------------------------------
# Thuật toán chọn
# --------------------------------------------------------------------------

def batch_greedy(sf, k, batch):
    """Mỗi vòng lấy `batch` món marginal cá nhân lớn nhất cùng lúc.

    Trả (mask, số vòng, số lần đánh giá marginal). batch=1 là greedy tuần
    tự cổ điển; batch=k là lấy top-k singleton một phát.
    """
    if not 1 <= k <= sf.n:
        raise ValueError("k phải trong [1, n]")
    if batch < 1:
        raise ValueError("batch phải >= 1")
    mask = 0
    chosen = 0
    rounds = 0
    evals = 0
    while chosen < k:
        take = min(batch, k - chosen)
        scored = []
        for j in range(sf.n):
            if not mask >> j & 1:
                scored.append((sf.marginal(mask, j), -j))
                evals += 1
        scored.sort(reverse=True)
        for _, neg_j in scored[:take]:
            mask |= 1 << (-neg_j)
        chosen += take
        rounds += 1
    return mask, rounds, evals


def random_set_value(sf, k, rng, trials=2000):
    vals = []
    for _ in range(trials):
        comb = rng.sample(range(sf.n), k)
        vals.append(sf.value(sum(1 << i for i in comb)))
    return sum(vals) / len(vals)


def local_swap(sf, mask, max_rounds=100):
    """Cải thiện bằng hoán đổi 1-1 tốt nhất cho tới khi kẹt cục bộ."""
    mask = mask
    swaps = 0
    for _ in range(max_rounds):
        cur = sf.value(mask)
        best_gain, best_mask = 1e-12, None
        inside = [i for i in range(sf.n) if mask >> i & 1]
        outside = [j for j in range(sf.n) if not mask >> j & 1]
        for i in inside:
            for j in outside:
                cand = mask ^ (1 << i) ^ (1 << j)
                gain = sf.value(cand) - cur
                if gain > best_gain:
                    best_gain, best_mask = gain, cand
        if best_mask is None:
            break
        mask = best_mask
        swaps += 1
    return mask, swaps


def sampled_ratios(sf, rng, samples=4000, max_batch=None):
    """Ước lượng gamma/eta/alpha từ mẫu (L, S) ngẫu nhiên thay vì liệt kê.

    Min trên mẫu luôn >= min thật: ước lượng lạc quan, bảo đảm suy ra từ
    nó có thể KHÔNG còn đúng. Trả (gamma_hat, eta_hat, alpha_hat).
    """
    n = sf.n
    gamma = eta = math.inf
    alpha = 0.0
    for _ in range(samples):
        order = list(range(n))
        rng.shuffle(order)
        cut1 = rng.randrange(0, n)
        cut2 = rng.randrange(cut1 + 1, n + 1) if cut1 < n else n
        L_list, S_list = order[:cut1], order[cut1:cut2]
        if max_batch is not None:
            S_list = S_list[:max_batch]
        if not S_list:
            continue
        L = sum(1 << i for i in L_list)
        S = sum(1 << i for i in S_list)
        joint = sf.values[L | S] - sf.values[L]
        indiv = sum(sf.marginal(L, j) for j in S_list)
        if joint > 1e-12:
            gamma = min(gamma, indiv / joint)
        if indiv > 1e-12:
            eta = min(eta, joint / indiv)
        j = S_list[0]
        gL = sf.marginal(L, j)
        bigger = L | (S & ~(1 << j))
        if gL > 1e-12:
            alpha = max(alpha, 1.0 - sf.marginal(bigger, j) / gL)
    return gamma, eta, max(0.0, alpha)
