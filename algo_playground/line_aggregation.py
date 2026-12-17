"""Online line aggregation with delays: gom yêu cầu trên nửa đường thẳng
(mô phỏng arXiv:2612.21614).

Paper "An Optimal Algorithm for Online Line Aggregation with Delays"
(Lu, Ren, Liu, nộp 2026-12-14) xét yêu cầu đến theo thời gian trên nửa
đường thẳng gốc 0. Một chuyến phục vụ độ dài ``L`` xử lý mọi yêu cầu đang
chờ trong khoảng ``L`` và tốn ``L``; mỗi yêu cầu chịu chi phí chờ tuyến
tính theo tốc độ riêng. Trước đây thuật toán xác định tốt nhất là
5-competitive, cận dưới 4 ngay cả khi tốc độ chờ đều bằng 1; paper cho
thuật toán xác định 4-competitive cho mọi tốc độ chờ dương: tại mỗi sự
kiện chọn độ dài phục vụ, phần còn lại được hẹn một sự kiện tương lai, và
chi phí được nạp vào các phần rời nhau của chi phí offline.

Abstract không nêu công thức chọn độ dài/hẹn sự kiện, nên bản mô phỏng
này **không** tái hiện thuật toán của paper. Nó dựng đồ chơi liệt kê
chính xác để đo cơ chế làm bài toán khó — quyết định phục vụ một phần
(prefix gần) hay phục vụ tất cả — bằng các chính sách ngưỡng tự nhiên:

- Oracle offline: DP trên mặt nạ yêu cầu đã phục vụ. Một chuyến tối ưu
  có thể dời về thời điểm đến của yêu cầu muộn nhất trong chuyến và độ
  dài bằng vị trí xa nhất được phục vụ, nên liệt kê (thời điểm đến x vị
  trí) là chính xác, không phải rời rạc hóa.
- ``threshold_all``: chờ tới khi tổng chi phí chờ đã tích lũy của mọi yêu
  cầu đang chờ đạt ``alpha * L_max`` rồi phục vụ tất cả.
- ``threshold_prefix``: cùng ngưỡng nhưng xét từng prefix theo vị trí —
  prefix gần tích lũy đủ ``alpha * L_prefix`` thì phục vụ riêng prefix
  đó, để yêu cầu xa chờ chuyến sau. Đây là chỗ "phục vụ một phần" cứu
  các yêu cầu xa kiên nhẫn khỏi bị kéo theo mỗi đợt yêu cầu gần khẩn
  cấp, nhưng cũng là chỗ thang vị trí đồng thời (1, 2, 4, 8, ...) làm
  tỉ số tiến tới ``2(1+alpha)`` vì mỗi bậc thang trả một chuyến riêng.
- Mở rộng độ dài khi prefix kích hoạt: ``extend="factor"`` phục vụ tới
  ``factor * L_prefix``, ``extend="theta"`` mở tới prefix xa nhất đã
  tích lũy ít nhất ``theta`` lần ngưỡng của chính nó, ``extend="all"``
  phục vụ tất cả. Câu hỏi đo được: mở rộng bao nhiêu thì sửa được thang
  vị trí mà không phá ca yêu cầu xa kiên nhẫn.
- Đối chứng: ``immediate`` (phục vụ ngay khi đến), ``deadline_all`` /
  ``deadline_prefix`` (mỗi yêu cầu có hạn ``a + beta*x/w``, bỏ qua số
  lượng đang chờ), ``periodic``, ``wait_fixed``.

Mọi tỉ số đều so với oracle offline chính xác trên cùng instance.
"""

import itertools
import math
import random
from functools import lru_cache

POLICIES = (
    "immediate",
    "threshold_all",
    "threshold_prefix",
    "deadline_all",
    "deadline_prefix",
    "periodic",
    "wait_fixed",
)
EXTENSIONS = ("none", "all", "factor", "theta")


def _validate(requests):
    reqs = []
    for r in requests:
        if len(r) != 3:
            raise ValueError("yêu cầu phải là (arrival, x, w)")
        a, x, w = float(r[0]), float(r[1]), float(r[2])
        if a < 0 or x <= 0 or w <= 0:
            raise ValueError("cần arrival >= 0, x > 0, w > 0")
        reqs.append((a, x, w))
    return sorted(reqs)


# ---------------------------------------------------------------------------
# Oracle offline chính xác
# ---------------------------------------------------------------------------

def offline_optimum(requests):
    """Chi phí offline tối ưu + kế hoạch chuyến [(t, L, số yêu cầu)].

    DP trên mặt nạ đã phục vụ; chuyến tiếp theo liệt kê mọi cặp
    (thời điểm đến của yêu cầu chưa phục vụ, vị trí của yêu cầu chưa
    phục vụ) và phục vụ mọi yêu cầu chưa phục vụ với ``a <= t, x <= L``
    (phục vụ thêm yêu cầu trong khoảng L là miễn phí nên chuyến tối ưu
    luôn "đóng" theo nghĩa này).
    """
    reqs = _validate(requests)
    n = len(reqs)
    if n == 0:
        return 0.0, []
    full = (1 << n) - 1

    @lru_cache(maxsize=None)
    def dp(mask):
        if mask == full:
            return 0.0, ()
        best_cost, best_plan = math.inf, ()
        times = sorted({reqs[i][0] for i in range(n) if not mask >> i & 1})
        poss = sorted({reqs[i][1] for i in range(n) if not mask >> i & 1})
        for t in times:
            for L in poss:
                batch = [i for i in range(n)
                         if not mask >> i & 1
                         and reqs[i][0] <= t and reqs[i][1] <= L]
                if not batch:
                    continue
                nmask = mask
                for i in batch:
                    nmask |= 1 << i
                rest_cost, rest_plan = dp(nmask)
                cost = (L + sum(reqs[i][2] * (t - reqs[i][0]) for i in batch)
                        + rest_cost)
                if cost < best_cost - 1e-12:
                    best_cost = cost
                    best_plan = ((t, L, len(batch)),) + rest_plan
        return best_cost, best_plan

    cost, plan = dp(0)
    return cost, list(plan)


def offline_bruteforce(requests):
    """Liệt kê mọi dãy chuyến (t, L) không memo — oracle độc lập cho test."""
    reqs = _validate(requests)
    n = len(reqs)
    if n == 0:
        return 0.0
    times = sorted({r[0] for r in reqs})
    poss = sorted({r[1] for r in reqs})
    best = math.inf

    def rec(mask, cost):
        nonlocal best
        if cost >= best:
            return
        if mask == (1 << n) - 1:
            best = cost
            return
        for t in times:
            for L in poss:
                batch = [i for i in range(n)
                         if not mask >> i & 1
                         and reqs[i][0] <= t and reqs[i][1] <= L]
                if not batch:
                    continue
                nmask = mask
                for i in batch:
                    nmask |= 1 << i
                rec(nmask, cost + L
                    + sum(reqs[i][2] * (t - reqs[i][0]) for i in batch))

    rec(0, 0.0)
    return best


def plan_cost(requests, plan):
    """Tính lại chi phí của một kế hoạch chuyến từ đầu (kiểm chứng)."""
    reqs = _validate(requests)
    pending = list(reqs)
    total = 0.0
    for t, L, _count in plan:
        batch = [r for r in pending if r[0] <= t and r[1] <= L]
        pending = [r for r in pending if not (r[0] <= t and r[1] <= L)]
        total += L + sum(w * (t - a) for a, _x, w in batch)
    if pending:
        raise ValueError("kế hoạch chưa phục vụ hết yêu cầu")
    return total


# ---------------------------------------------------------------------------
# Mô phỏng chính sách trực tuyến (sự kiện rời rạc, thời gian kích hoạt giải
# chính xác từ phương trình tích lũy chờ tuyến tính)
# ---------------------------------------------------------------------------

def simulate(requests, policy="threshold_prefix", alpha=0.5, beta=0.5,
             period=1.0, delay=1.0, extend="none", extend_param=4.0):
    """Chạy một chính sách trực tuyến; trả dict chi phí + nhật ký chuyến.

    Chính sách chỉ thấy yêu cầu đã đến. Thời điểm kích hoạt của ngưỡng
    chờ được giải chính xác: chi phí chờ tích lũy của một tập đang chờ
    tăng tuyến tính với tốc độ ``sum w`` nên thời điểm chạm ngưỡng có
    dạng đóng, không cần bước thời gian rời rạc.
    """
    if policy not in POLICIES:
        raise ValueError(f"chính sách lạ: {policy}")
    if extend not in EXTENSIONS:
        raise ValueError(f"kiểu mở rộng lạ: {extend}")
    if alpha < 0 or beta < 0 or period <= 0 or delay < 0:
        raise ValueError("tham số chính sách không hợp lệ")
    reqs = _validate(requests)
    pending = []
    idx = 0
    t = 0.0
    service_cost = 0.0
    waiting_cost = 0.0
    services = []
    next_tick = period

    def accumulated(group, when):
        return sum(w * (when - a) for a, _x, w in group)

    def prefixes():
        srt = sorted(pending, key=lambda r: r[1])
        return [(srt[k][1], srt[:k + 1]) for k in range(len(srt))]

    def trigger_time():
        if not pending:
            return math.inf
        if policy == "immediate":
            return t
        if policy == "threshold_all":
            L = max(r[1] for r in pending)
            W = sum(r[2] for r in pending)
            return t + max(0.0, alpha * L - accumulated(pending, t)) / W
        if policy == "threshold_prefix":
            best = math.inf
            for L, pref in prefixes():
                W = sum(r[2] for r in pref)
                best = min(best, t + max(
                    0.0, alpha * L - accumulated(pref, t)) / W)
            return best
        if policy in ("deadline_all", "deadline_prefix"):
            return max(t, min(a + beta * x / w for a, x, w in pending))
        if policy == "wait_fixed":
            return max(t, min(r[0] for r in pending) + delay)
        return next_tick  # periodic

    def choose_length():
        if policy == "threshold_prefix":
            L0 = next(L for L, pref in prefixes()
                      if accumulated(pref, t) >= alpha * L - 1e-9)
            if extend == "none":
                return L0
            if extend == "all":
                return max(r[1] for r in pending)
            if extend == "factor":
                return max([r[1] for r in pending
                            if r[1] <= extend_param * L0] + [L0])
            # theta: prefix xa nhất đã tích lũy >= theta lần ngưỡng của nó
            chosen = L0
            for L, pref in prefixes():
                if L > chosen and accumulated(pref, t) >= \
                        extend_param * alpha * L - 1e-9:
                    chosen = L
            return chosen
        if policy == "deadline_prefix":
            r = min(pending, key=lambda r: r[0] + beta * r[1] / r[2])
            return r[1]
        return max(r[1] for r in pending)

    guard = 0
    while idx < len(reqs) or pending:
        guard += 1
        if guard > 100000:
            raise RuntimeError("mô phỏng không tiến triển")
        next_arr = reqs[idx][0] if idx < len(reqs) else math.inf
        trig = trigger_time()
        if pending and trig <= next_arr:
            t = max(t, trig)
            L = choose_length()
            batch = [r for r in pending if r[1] <= L]
            pending = [r for r in pending if r[1] > L]
            service_cost += L
            waiting_cost += accumulated(batch, t)
            services.append((t, L, len(batch)))
            if policy == "periodic":
                while next_tick <= t:
                    next_tick += period
        else:
            t = max(t, next_arr)
            while idx < len(reqs) and reqs[idx][0] <= t + 1e-12:
                pending.append(reqs[idx])
                idx += 1
            if policy == "periodic":
                while next_tick < t:
                    next_tick += period
    return {
        "cost": service_cost + waiting_cost,
        "service_cost": service_cost,
        "waiting_cost": waiting_cost,
        "services": services,
        "n_served": sum(c for _t, _L, c in services),
    }


def ratio(requests, **kwargs):
    """Tỉ số cạnh tranh trên một instance: chi phí chính sách / offline."""
    opt, _plan = offline_optimum(requests)
    if opt == 0:
        return 1.0
    return simulate(requests, **kwargs)["cost"] / opt


def expected_cost_random_alpha(requests, lo=0.0, hi=1.0, points=401,
                               **kwargs):
    """Kỳ vọng chi phí khi alpha ~ Uniform[lo, hi] (tích phân hình thang)."""
    if points < 2 or hi <= lo:
        raise ValueError("khoảng alpha không hợp lệ")
    total = 0.0
    for i in range(points):
        a = lo + (hi - lo) * i / (points - 1)
        weight = 0.5 if i in (0, points - 1) else 1.0
        total += weight * simulate(requests, alpha=a, **kwargs)["cost"]
    return total * (hi - lo) / (points - 1) / (hi - lo)


# ---------------------------------------------------------------------------
# Họ instance
# ---------------------------------------------------------------------------

def ladder(k, base=2.0):
    """Thang vị trí đồng thời 1, base, base^2, ... tại t=0, tốc độ chờ 1."""
    return [(0.0, base ** i, 1.0) for i in range(k)]


def staggered_ladder(k, c=0.25, base=2.0):
    """Thang vị trí đến so le: vị trí base^i đến tại thời điểm c*base^i."""
    return [(c * base ** i, base ** i, 1.0) for i in range(k)]


def bursts(phases=3, far_x=32.0, far_w=1.0, near_count=3, near_w=1.0,
           gap=6.0):
    """Mỗi đợt: một yêu cầu xa + vài yêu cầu gần x=1 đến cùng lúc."""
    reqs = []
    for ph in range(phases):
        reqs.append((ph * gap, far_x, far_w))
        reqs += [(ph * gap, 1.0, near_w)] * near_count
    return reqs


def trickle(n=12, dt=0.2, x=4.0, w=1.0):
    """Yêu cầu cùng vị trí đến đều đặn — bài toán gom chuyến thuần túy."""
    return [(i * dt, x, w) for i in range(n)]


def near_far(far_x=10.0, far_t=0.0, near_w=1.0, far_w=1.0):
    return [(0.0, 1.0, near_w), (far_t, far_x, far_w)]


def grid_instances(times=(0.0, 0.5, 1.0, 2.0, 3.0), positions=(1.0, 2.0, 4.0),
                   max_n=4):
    """Mọi đa tập <= max_n yêu cầu trên lưới (thời gian x vị trí), w=1,
    yêu cầu đầu tại t=0 — không gian đối kháng liệt kê được."""
    types = [(t, x, 1.0) for t in times for x in positions]
    out = []
    for n in range(1, max_n + 1):
        for combo in itertools.combinations_with_replacement(types, n):
            if combo[0][0] == 0.0:
                out.append(list(combo))
    return out


def random_instances(seed=7, count=300, heterogeneous=False):
    """Instance ngẫu nhiên: thời gian đến Poisson, vị trí log-đều 1..32,
    tốc độ chờ đều 1 hoặc log-đều 1/4..4."""
    rng = random.Random(seed)
    out = []
    for _ in range(count):
        n = rng.randint(3, 10)
        reqs, t = [], 0.0
        for _i in range(n):
            t += rng.expovariate(0.7)
            w = 2 ** rng.uniform(-2, 2) if heterogeneous else 1.0
            reqs.append((t, 2 ** rng.uniform(0, 5), w))
        out.append(reqs)
    return out


def summarize_ratios(instances, **kwargs):
    """Thống kê tỉ số trên một tập instance: mean/p95/max + instance tệ nhất."""
    ratios = []
    worst_inst = None
    for inst in instances:
        r = ratio(inst, **kwargs)
        ratios.append(r)
        if worst_inst is None or r > worst_inst[0]:
            worst_inst = (r, inst)
    ratios.sort()
    return {
        "mean": sum(ratios) / len(ratios),
        "p95": ratios[min(len(ratios) - 1, int(0.95 * len(ratios)))],
        "max": ratios[-1],
        "worst_instance": worst_inst[1],
    }
