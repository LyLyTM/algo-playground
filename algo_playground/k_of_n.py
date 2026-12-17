"""Kiểm tra tuần tự k-of-n: semi-bandit mà "tốt" không có một chiều.

Mô phỏng ý tưởng của "Semi-Bandit Learning for k-of-n Sequential Testing"
(arXiv:2612.22510): có n test, test i đạt với xác suất p_i chưa biết và tốn
chi phí c_i đã biết. Mỗi vòng (episode) kiểm tra tuần tự cho tới khi biết
chắc kết quả: dừng ngay khi đã có k test đạt (thành công) hoặc n-k+1 test
trượt (thất bại chắc chắn). Mục tiêu: tối thiểu chi phí kỳ vọng mỗi vòng,
lặp lại T vòng để học p_i từ phản hồi semi-bandit — chỉ test nào đã chạy
mới lộ kết quả, test chưa chạy không cho thông tin gì.

Khi p đã biết, chính sách tối ưu là DP chính xác trên trạng thái
(mask đã test, số đạt) — n <= 12 ở đây. Ba cấu trúc làm bài toán này khác
bandit thường:

- **Chiều "tốt" lật theo k.** k=1 (cần một test đạt): thứ tự tối ưu tĩnh
  theo c_i/p_i tăng dần. k=n (cần mọi test đạt): thứ tự tối ưu theo
  c_i/(1-p_i) — test rẻ và *dễ trượt* đi trước để fail-fast. Ở giữa,
  chính sách thích ứng (chọn test tiếp theo theo số đạt/trượt đã thấy)
  thắng mọi thứ tự tĩnh, và tăng p_i có thể làm chi phí tối ưu *tăng*
  hoặc đẩy test i ra khỏi vị trí đầu: p cao phá giá trị fail-fast.
  Đây là dạng không đơn điệu (non-monotonicity) khiến UCB ngây thơ —
  lạc quan theo chiều p cao — khám phá sai chiều khi k gần n.
- **Heuristic theo p thua heuristic theo chi phí.** Sắp xếp tĩnh theo
  p giảm dần hay p/c đều tệ hơn hẳn "rẻ nhất trước" trên instance ngẫu
  nhiên, vì dừng sớm thưởng cho chi phí thấp ở mọi chế độ k, còn p cao
  chỉ tốt ở một phía của k.
- **Plug-in tham lam đóng băng.** Ước lượng p bằng trung bình hậu nghiệm
  Beta rồi chạy DP plug-in, không khám phá: một kết quả xui đầu tiên có
  thể đẩy một test tốt ra khỏi chính sách vĩnh viễn (nó không bao giờ
  được test nữa nên ước lượng không bao giờ sửa) — regret tuyến tính
  với xác suất dương. Thompson sampling và epsilon-greedy sửa được,
  regret kỳ vọng tăng dưới tuyến tính; regret ở đây đo *chính xác* bằng
  cách đánh giá chính sách của learner dưới p thật (DP policy evaluation)
  thay vì lấy mẫu chi phí, nên đường regret không nhiễu do chi phí.
"""

from __future__ import annotations

import itertools
import math
import random
from functools import lru_cache


def _validate(p, c, k):
    p = [float(x) for x in p]
    c = [float(x) for x in c]
    if len(p) != len(c) or not p:
        raise ValueError("p và c phải cùng độ dài dương")
    if not 1 <= k <= len(p):
        raise ValueError("k phải trong [1, n]")
    if any(not 0.0 <= x <= 1.0 for x in p):
        raise ValueError("p_i phải trong [0, 1]")
    if any(x < 0.0 for x in c):
        raise ValueError("c_i phải không âm")
    return p, c, int(k)


def _terminal(n, k, tested, passes):
    return passes >= k or (tested - passes) > n - k


def optimal_value(p, c, k):
    """Chi phí kỳ vọng tối ưu khi biết p: DP chính xác trên (mask, passes)."""
    p, c, k = _validate(p, c, k)
    n = len(p)

    @lru_cache(maxsize=None)
    def V(mask, passes):
        if _terminal(n, k, bin(mask).count("1"), passes):
            return 0.0
        return min(
            c[i] + p[i] * V(mask | (1 << i), passes + 1)
            + (1.0 - p[i]) * V(mask | (1 << i), passes)
            for i in range(n) if not mask >> i & 1
        )

    return V(0, 0)


def optimal_policy(p, c, k):
    """Chính sách tối ưu dạng dict {(mask, passes): test tiếp theo}."""
    p, c, k = _validate(p, c, k)
    n = len(p)

    @lru_cache(maxsize=None)
    def V(mask, passes):
        if _terminal(n, k, bin(mask).count("1"), passes):
            return 0.0
        return min(
            c[i] + p[i] * V(mask | (1 << i), passes + 1)
            + (1.0 - p[i]) * V(mask | (1 << i), passes)
            for i in range(n) if not mask >> i & 1
        )

    policy = {}
    stack = [(0, 0)]
    while stack:
        mask, passes = stack.pop()
        if (mask, passes) in policy or _terminal(
                n, k, bin(mask).count("1"), passes):
            continue
        i = min(
            (j for j in range(n) if not mask >> j & 1),
            key=lambda j: c[j] + p[j] * V(mask | (1 << j), passes + 1)
            + (1.0 - p[j]) * V(mask | (1 << j), passes),
        )
        policy[(mask, passes)] = i
        stack.append((mask | (1 << i), passes + 1))
        stack.append((mask | (1 << i), passes))
    return policy


def policy_value(p, c, k, policy):
    """Chi phí kỳ vọng chính xác của một chính sách thích ứng dưới p thật.

    policy: callable (mask, passes) -> i, hoặc dict {(mask, passes): i}.
    """
    p, c, k = _validate(p, c, k)
    n = len(p)
    choose = policy if callable(policy) else (lambda m, pa: policy[(m, pa)])

    @lru_cache(maxsize=None)
    def V(mask, passes):
        if _terminal(n, k, bin(mask).count("1"), passes):
            return 0.0
        i = choose(mask, passes)
        if mask >> i & 1:
            raise ValueError("chính sách chọn lại test đã chạy")
        return (c[i] + p[i] * V(mask | (1 << i), passes + 1)
                + (1.0 - p[i]) * V(mask | (1 << i), passes))

    return V(0, 0)


def static_value(p, c, k, perm):
    """Chi phí kỳ vọng của thứ tự tĩnh perm (dừng sớm theo k-of-n)."""
    p, c, k = _validate(p, c, k)
    n = len(p)
    if sorted(perm) != list(range(n)):
        raise ValueError("perm phải là hoán vị của range(n)")
    dist = {0: 1.0}  # phân phối số đạt trong các test đã chạy, chưa dừng
    total = 0.0
    for t, i in enumerate(perm):
        reach = sum(pr for pa, pr in dist.items()
                    if not _terminal(n, k, t, pa))
        total += c[i] * reach
        nd = {}
        for pa, pr in dist.items():
            if _terminal(n, k, t, pa):
                continue
            nd[pa + 1] = nd.get(pa + 1, 0.0) + pr * p[i]
            nd[pa] = nd.get(pa, 0.0) + pr * (1.0 - p[i])
        dist = nd
    return total


def best_static(p, c, k):
    """Thứ tự tĩnh tốt nhất bằng liệt kê hoán vị (n <= 8)."""
    p, c, k = _validate(p, c, k)
    if len(p) > 8:
        raise ValueError("liệt kê hoán vị chỉ tới n=8")
    best_perm, best_val = None, math.inf
    for perm in itertools.permutations(range(len(p))):
        v = static_value(p, c, k, perm)
        if v < best_val:
            best_perm, best_val = perm, v
    return best_perm, best_val


def heuristic_perm(p, c, k, name):
    """Thứ tự tĩnh theo một chỉ số đơn giản.

    cheap: c tăng dần. high_p: p giảm dần. p_over_c, fail_over_c:
    (1-p)/c giảm dần (fail-fast). ratio_k1: c/p (tối ưu khi k=1).
    ratio_kn: c/(1-p) (tối ưu khi k=n). info: min(p,1-p)/c giảm dần.
    """
    p, c, k = _validate(p, c, k)
    eps = 1e-12
    keys = {
        "cheap": lambda i: c[i],
        "high_p": lambda i: -p[i],
        "p_over_c": lambda i: -p[i] / max(c[i], eps),
        "fail_over_c": lambda i: -(1.0 - p[i]) / max(c[i], eps),
        "ratio_k1": lambda i: c[i] / max(p[i], eps),
        "ratio_kn": lambda i: c[i] / max(1.0 - p[i], eps),
        "info": lambda i: -min(p[i], 1.0 - p[i]) / max(c[i], eps),
    }
    if name not in keys:
        raise ValueError(f"heuristic không biết: {name}")
    return sorted(range(len(p)), key=keys[name])


def simulate_episode(p, c, k, policy, rng):
    """Chạy một vòng dưới p thật; trả (chi phí, [(test, đạt?)...]).

    Chỉ các test đã chạy mới lộ kết quả — phản hồi semi-bandit.
    """
    p, c, k = _validate(p, c, k)
    n = len(p)
    choose = policy if callable(policy) else (lambda m, pa: policy[(m, pa)])
    mask, passes, cost, seen = 0, 0, 0.0, []
    while not _terminal(n, k, bin(mask).count("1"), passes):
        i = choose(mask, passes)
        ok = rng.random() < p[i]
        seen.append((i, ok))
        cost += c[i]
        mask |= 1 << i
        passes += ok
    return cost, seen


# --------------------------------------------------------------------------
# Learner semi-bandit. Mỗi learner giữ đếm (đạt, trượt) từng test, mỗi vòng
# dựng chính sách từ ước lượng hiện tại, chạy vòng, cập nhật đếm từ các
# test đã chạy. Regret vòng = policy_value dưới p thật - optimal_value,
# tính chính xác (không nhiễu chi phí lấy mẫu).
# --------------------------------------------------------------------------

class Learner:
    """Cơ sở: posterior Beta(a0, b0) độc lập từng test."""

    name = "base"

    def __init__(self, c, k, a0=1.0, b0=1.0, rng=None):
        self.c = [float(x) for x in c]
        self.k = int(k)
        self.n = len(c)
        self.a = [float(a0)] * self.n
        self.b = [float(b0)] * self.n
        self.rng = rng or random.Random(0)
        self.rounds = 0
        self._oracle_cache = {}

    def p_hat(self):
        return [self.a[i] / (self.a[i] + self.b[i]) for i in range(self.n)]

    def counts(self):
        return [int(self.a[i] + self.b[i] - 2) if self.a[i] + self.b[i] >= 2
                else 0 for i in range(self.n)]

    def policy(self):  # pragma: no cover - lớp con cài
        raise NotImplementedError

    def run_round(self, p_true):
        pol = self.policy()
        key = tuple(p_true)
        if key not in self._oracle_cache:
            self._oracle_cache[key] = optimal_value(p_true, self.c, self.k)
        regret = policy_value(p_true, self.c, self.k, pol) - \
            self._oracle_cache[key]
        _, seen = simulate_episode(p_true, self.c, self.k, pol, self.rng)
        for i, ok in seen:
            if ok:
                self.a[i] += 1
            else:
                self.b[i] += 1
        self.rounds += 1
        return regret, seen


class PluginGreedy(Learner):
    """DP plug-in trên trung bình hậu nghiệm, không khám phá."""

    name = "plugin"

    def policy(self):
        return optimal_policy(self.p_hat(), self.c, self.k)


class Thompson(Learner):
    """Mỗi vòng lấy mẫu p_i ~ Beta(a_i, b_i) rồi DP plug-in trên mẫu."""

    name = "thompson"

    def policy(self):
        sample = [self.rng.betavariate(self.a[i], self.b[i])
                  for i in range(self.n)]
        return optimal_policy(sample, self.c, self.k)


class EpsilonGreedy(Learner):
    """Với xác suất eps_t chạy thứ tự ngẫu nhiên đều, còn lại plug-in.

    eps_t = eps0 (hằng) hoặc eps0/sqrt(t) nếu decay=True.
    """

    name = "epsilon"

    def __init__(self, c, k, eps0=0.2, decay=True, **kw):
        super().__init__(c, k, **kw)
        self.eps0 = eps0
        self.decay = decay

    def policy(self):
        eps = self.eps0 / math.sqrt(self.rounds + 1) if self.decay \
            else self.eps0
        if self.rng.random() < eps:
            perm = list(range(self.n))
            self.rng.shuffle(perm)
            return lambda mask, passes: next(
                i for i in perm if not mask >> i & 1)
        return optimal_policy(self.p_hat(), self.c, self.k)


class OptimisticPlugin(Learner):
    """Plug-in lạc quan theo khoảng tin cậy [lo, hi] quanh p_hat.

    mode="high": p_tilde = hi (lạc quan kiểu bandit thường: p cao là tốt).
    mode="low": p_tilde = lo (fail-fast là tốt).
    mode="both": dựng chính sách cho cả hai đầu, chọn chính sách có giá
    trị lạc quan (đánh giá dưới chính đầu đó) thấp hơn — lạc quan theo
    giá trị thay vì theo một chiều p cố định.
    Bán kính: bonus * sqrt(log(t+2) / (số mẫu + 1)), chặn trong [0, 1].
    """

    name = "optimistic"

    def __init__(self, c, k, mode="both", bonus=0.5, **kw):
        super().__init__(c, k, **kw)
        if mode not in ("high", "low", "both"):
            raise ValueError("mode phải là high/low/both")
        self.mode = mode
        self.bonus = bonus

    def _ends(self):
        ph = self.p_hat()
        lo, hi = [], []
        for i in range(self.n):
            m = self.a[i] + self.b[i] - 2.0
            r = self.bonus * math.sqrt(math.log(self.rounds + 2) / (m + 1.0))
            lo.append(max(0.0, ph[i] - r))
            hi.append(min(1.0, ph[i] + r))
        return lo, hi

    def policy(self):
        lo, hi = self._ends()
        if self.mode == "high":
            return optimal_policy(hi, self.c, self.k)
        if self.mode == "low":
            return optimal_policy(lo, self.c, self.k)
        pol_lo = optimal_policy(lo, self.c, self.k)
        pol_hi = optimal_policy(hi, self.c, self.k)
        v_lo = policy_value(lo, self.c, self.k, pol_lo)
        v_hi = policy_value(hi, self.c, self.k, pol_hi)
        return pol_lo if v_lo <= v_hi else pol_hi


def run_learner(learner, p_true, T):
    """Chạy T vòng; trả danh sách regret từng vòng (chính xác)."""
    return [learner.run_round(p_true)[0] for _ in range(T)]


def cumulative(regrets):
    out, s = [], 0.0
    for r in regrets:
        s += r
        out.append(s)
    return out


def loglog_slope(xs, ys):
    """Dốc hồi quy tuyến tính log(y) theo log(x), bỏ điểm y <= 0."""
    pts = [(math.log(x), math.log(y)) for x, y in zip(xs, ys) if y > 0]
    if len(pts) < 2:
        raise ValueError("cần ít nhất 2 điểm dương")
    mx = sum(a for a, _ in pts) / len(pts)
    my = sum(b for _, b in pts) / len(pts)
    den = sum((a - mx) ** 2 for a, _ in pts)
    return sum((a - mx) * (b - my) for a, b in pts) / den


def random_instance(n, rng, p_lo=0.05, p_hi=0.95, c_lo=0.2, c_hi=3.0):
    p = [rng.uniform(p_lo, p_hi) for _ in range(n)]
    c = [rng.uniform(c_lo, c_hi) for _ in range(n)]
    return p, c
