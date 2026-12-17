"""Smoothed online learning: hitting cost + switching cost (mô phỏng arXiv:2612.24094).

Mỗi vòng t người học chọn x_t, trả hitting cost f_t(x_t) cộng switching
cost c*|x_t - x_{t-1}|, rồi mới thấy f_t. Paper (Li & Zhang, 2026-12-15)
chỉ ra một lỗi "hitting-cost cancellation" trong lập luận cận dưới
Omega(sqrt(T)) cũ cho loss strongly convex, và thiết kế meta-expert
exponential weighting có phạt di chuyển đạt strongly adaptive regret
O(log T) kèm switching cost, từ đó dynamic regret ~ T^{1/3} P_T^{2/3}
với P_T là độ dài đường đi của comparator.

Bản mô phỏng 1D này không tái lập chứng minh; nó dựng oracle chính xác
và đo các hiện tượng mà lý thuyết nói tới, cộng vài hiện tượng dạng đóng
mà switching cost L1 tự nó tạo ra:

1. **Oracle động là DP Viterbi trên lưới** (chuyển trạng thái min-plus
   c*|g_i-g_j| làm bằng distance transform O(K) mỗi vòng), đối chiếu
   brute-force K^T. c=0 rút về minimizer từng vòng, c lớn rút về hằng số
   tối ưu (mean cho quadratic, median cho absolute).
2. **Vùng chết (dead zone).** z dao động +-d: biên độ tối ưu của oracle là
   u = max(0, d - 2c/a) với loss (a/2)(x-z)^2 — dưới ngưỡng d <= 2c/a
   oracle đứng yên tuyệt đối dù hitting cost mỗi vòng dương. Switching
   L1 không làm đáp ứng "mềm đi một phần" quanh ngưỡng; nó tắt hẳn.
3. **Không trễ trên ramp đơn điệu, nhảy một lần nhưng co chiều cao.**
   Trên ramp z_t = v*t, đạo hàm switching hai phía triệt tiêu nhau nên
   oracle interior x_t = z_t đúng tuyệt đối (không lag như bộ lọc mũ);
   chỉ đầu cuối chân trời mới hụt. Một cú nhảy vĩnh viễn cỡ D còn n vòng:
   oracle nhảy ngay vòng đầu tiên tới y = max(0, D - c/(a*n)) rồi đứng
   yên — thời điểm là all-at-once nhưng chiều cao bị soft-threshold co
   lại, và nhảy nhỏ D <= c/(a*n) bị nuốt trọn (vùng chết theo chân trời).
   Đổi switching sang quadratic (s/2)(dx)^2 thì cú nhảy bị trải hình học
   với hằng số thời gian ~sqrt(s/a) vòng thay vì nhảy một lần.
4. **Strong convexity đổi thang regret.** Exponential weighting trên lưới
   với loss quadratic (exp-concave) giữ regret tĩnh ~log T ngay cả khi
   z_t = +-1 đối kháng/Rademacher; loss absolute (lồi, không strongly)
   regret ~sqrt(T). Đây là phiên bản đo được của thông điệp paper:
   strong convexity mua được log thay vì sqrt, kể cả khi có switching.
5. **Chơi mean thắng lấy mẫu.** Với hitting lồi và switching L1, Jensen
   hai phía: chơi kỳ vọng của phân phối expert rẻ hơn hoặc bằng lấy mẫu
   độc lập từng vòng, và rẻ hơn cả ghép cặp mẫu tối ưu (E|X-Y| >=
   |E X - E Y|). Meta-expert ngẫu nhiên hóa là để phân tích; triển khai
   xác định bằng mean không mất gì trong mô hình này.

Giới hạn: 1D, lưới rời rạc cho oracle/EW (sai số lưới đo riêng), loss
quadratic/absolute quanh điểm z_t, không tái lập thuật toán sparse
expert hay reduction comparator ngẫu nhiên của paper.
"""

from __future__ import annotations

import itertools
import math
import random


# --------------------------------------------------------------------------
# Loss, chi phí đường đi, lưới
# --------------------------------------------------------------------------

def hitting(x: float, z: float, a: float = 1.0, loss: str = "quad") -> float:
    """Hitting cost một vòng: (a/2)(x-z)^2 hoặc a|x-z|."""
    if loss == "quad":
        return 0.5 * a * (x - z) ** 2
    if loss == "abs":
        return a * abs(x - z)
    raise ValueError(loss)


def path_cost(path, z, a: float = 1.0, c: float = 0.0, loss: str = "quad",
              x0: float | None = None, switch: str = "l1") -> float:
    """Tổng hitting + switching của một đường đi; x0 là vị trí trước vòng 1."""
    total = 0.0
    prev = x0
    for x, zt in zip(path, z):
        total += hitting(x, zt, a, loss)
        if prev is not None:
            if switch == "l1":
                total += c * abs(x - prev)
            elif switch == "quad":
                total += 0.5 * c * (x - prev) ** 2
            else:
                raise ValueError(switch)
        prev = x
    return total


def path_length(path, x0: float | None = None) -> float:
    """Tổng quãng đường di chuyển P = sum |x_t - x_{t-1}|."""
    total = 0.0
    prev = x0
    for x in path:
        if prev is not None:
            total += abs(x - prev)
        prev = x
    return total


def make_grid(lo: float, hi: float, k: int) -> list[float]:
    if k < 2:
        raise ValueError(k)
    step = (hi - lo) / (k - 1)
    return [lo + i * step for i in range(k)]


# --------------------------------------------------------------------------
# Oracle động: DP Viterbi + distance transform, brute-force đối chiếu
# --------------------------------------------------------------------------

def _min_plus_l1(values, grid, c: float):
    """min_j values[j] + c*|grid[i]-grid[j]| cho mọi i, hai lượt quét O(K).

    Chỉ đúng khi lưới đều; lưới không đều dùng bản naive trong dp_oracle.
    Trả (giá trị, argmin) từng i.
    """
    k = len(grid)
    step = grid[1] - grid[0]
    w = c * step
    best = list(values)
    arg = list(range(k))
    for i in range(1, k):
        if best[i - 1] + w < best[i]:
            best[i] = best[i - 1] + w
            arg[i] = arg[i - 1]
    for i in range(k - 2, -1, -1):
        if best[i + 1] + w < best[i]:
            best[i] = best[i + 1] + w
            arg[i] = arg[i + 1]
    return best, arg


def dp_oracle(z, grid, a: float = 1.0, c: float = 0.0, loss: str = "quad",
              x0: float | None = None, switch: str = "l1"):
    """Đường đi tối ưu chính xác trên lưới (hậu nghiệm, biết trước toàn bộ z).

    Trả (path, cost). Switching L1 trên lưới đều dùng distance transform
    O(T*K); các trường hợp còn lại O(T*K^2).
    """
    k = len(grid)
    uniform = all(abs((grid[i + 1] - grid[i]) - (grid[1] - grid[0])) < 1e-12
                  for i in range(k - 1))
    if x0 is None:
        prev_cost = [hitting(g, z[0], a, loss) for g in grid]
    else:
        prev_cost = [hitting(g, z[0], a, loss)
                     + (c * abs(g - x0) if switch == "l1"
                        else 0.5 * c * (g - x0) ** 2) for g in grid]
    parents = []
    for t in range(1, len(z)):
        if switch == "l1" and uniform:
            trans, arg = _min_plus_l1(prev_cost, grid, c)
        else:
            trans, arg = [], []
            for g in grid:
                best_j, best_v = 0, math.inf
                for j, gj in enumerate(grid):
                    sw = (c * abs(g - gj) if switch == "l1"
                          else 0.5 * c * (g - gj) ** 2)
                    v = prev_cost[j] + sw
                    if v < best_v:
                        best_v, best_j = v, j
                trans.append(best_v)
                arg.append(best_j)
        parents.append(arg)
        prev_cost = [trans[i] + hitting(grid[i], z[t], a, loss)
                     for i in range(k)]
    last = min(range(k), key=lambda i: prev_cost[i])
    cost = prev_cost[last]
    idx = [last]
    for arg in reversed(parents):
        idx.append(arg[idx[-1]])
    idx.reverse()
    return [grid[i] for i in idx], cost


def brute_force_oracle(z, grid, a: float = 1.0, c: float = 0.0,
                       loss: str = "quad", x0: float | None = None,
                       switch: str = "l1"):
    """Liệt kê mọi đường đi trên lưới — chỉ cho T, K nhỏ."""
    best_path, best_cost = None, math.inf
    for path in itertools.product(grid, repeat=len(z)):
        cost = path_cost(path, z, a, c, loss, x0, switch)
        if cost < best_cost:
            best_path, best_cost = list(path), cost
    return best_path, best_cost


def best_constant(z, a: float = 1.0, c: float = 0.0, loss: str = "quad",
                  x0: float | None = None):
    """Comparator tĩnh tối ưu liên tục: mean (quad) / median (abs).

    Nếu có x0, hằng số phải trả switching một lần c|x-x0|; tối ưu khi đó
    là shrink mean/median về phía x0 — giải bằng tìm kiếm ternary/golden
    trên đoạn bao phủ vì mục tiêu lồi.
    """
    if x0 is None:
        if loss == "quad":
            x = sum(z) / len(z)
        else:
            s = sorted(z)
            m = len(s)
            x = s[m // 2] if m % 2 else 0.5 * (s[m // 2 - 1] + s[m // 2])
        return x, path_cost([x] * len(z), z, a, c, loss, x0)
    lo = min(min(z), x0) - 1.0
    hi = max(max(z), x0) + 1.0
    for _ in range(200):
        m1 = lo + (hi - lo) / 3.0
        m2 = hi - (hi - lo) / 3.0
        f1 = path_cost([m1] * len(z), z, a, c, loss, x0)
        f2 = path_cost([m2] * len(z), z, a, c, loss, x0)
        if f1 < f2:
            hi = m2
        else:
            lo = m1
    x = 0.5 * (lo + hi)
    return x, path_cost([x] * len(z), z, a, c, loss, x0)


# --------------------------------------------------------------------------
# Dạng đóng: vùng chết, ramp, cú nhảy
# --------------------------------------------------------------------------

def alternating_amplitude(d: float, a: float, c: float) -> float:
    """Biên độ tối ưu khi z dao động +-d: max(0, d - 2c/a)."""
    return max(0.0, d - 2.0 * c / a)


def jump_threshold(a: float, c: float, remaining: int) -> float:
    """Cú nhảy vĩnh viễn cỡ D còn `remaining` vòng: có nhảy iff D > c/(a*n)."""
    return c / (a * remaining)


def jump_height(d: float, a: float, c: float, remaining: int) -> float:
    """Chiều cao nhảy tối ưu max(0, D - c/(a*n)): nhảy ngay, co soft-threshold."""
    return max(0.0, d - c / (a * remaining))


def quad_switch_decay(a: float, s: float) -> float:
    """Hệ số suy giảm hình học r<1 của đáp ứng cú nhảy dưới switching (s/2)dx^2.

    Nghiệm nhỏ của s r^2 - (a+2s) r + s = 0; hằng số thời gian -1/log r
    xấp xỉ sqrt(s/a) khi s >> a.
    """
    disc = (a + 2.0 * s) ** 2 - 4.0 * s * s
    return ((a + 2.0 * s) - math.sqrt(disc)) / (2.0 * s)


# --------------------------------------------------------------------------
# Thuật toán trực tuyến (chơi x_t trước khi thấy z_t)
# --------------------------------------------------------------------------

def chase_path(z, x0: float = 0.0):
    """Đuổi theo minimizer vòng trước: x_t = z_{t-1} (x_1 = x0)."""
    return [x0] + list(z[:-1])


def stay_path(z, x0: float = 0.0):
    return [x0] * len(z)


def _softmin_l1(values, grid, c: float, eta: float):
    """softmin_j values[j] + c*|grid[i]-grid[j]| mọi i, nhiệt độ 1/eta, O(K).

    sum_j u_j r^|i-j| với u_j = exp(-eta(values[j]-m)), r = exp(-eta c h)
    là chập với nhân hình học: hai lượt quét tiến/lùi. Lưới đều.
    """
    k = len(grid)
    step = grid[1] - grid[0]
    r = math.exp(-eta * c * step)
    m = min(values)
    u = [math.exp(-eta * (v - m)) for v in values]
    fwd = [0.0] * k
    acc = 0.0
    for i in range(k):
        acc = u[i] + r * acc
        fwd[i] = acc
    out = [0.0] * k
    acc = 0.0
    for i in range(k - 1, -1, -1):
        acc = u[i] + r * acc
        total = fwd[i] + acc - u[i]
        # total=0 khi mọi u_j underflow (eta lớn, điểm xa argmin): softmin
        # khi đó vượt m + 745/eta, chặn tại đó thay vì log(0).
        out[i] = m - math.log(total) / eta if total > 0 else m + 745.0 / eta
    return out


def ew_movement_path(z, grid, eta: float, a: float = 1.0,
                     c_hat: float = 0.0, loss: str = "quad",
                     x0: float = 0.0):
    """Exponential weighting phạt di chuyển (meta-expert của paper, bản lưới).

    Duy trì cost-to-come mềm V(i) = softmin_{đường đi kết thúc tại g_i}
    sum hitting + c_hat * di chuyển, nhiệt độ 1/eta:
        V_t(i) = f_t(g_i) + softmin_j [V_{t-1}(j) + c_hat |g_i - g_j|].
    Chơi mean của phân phối softmax(-eta * V_{t-1}) — mean thắng lấy mẫu
    theo Jensen (xem docstring module). eta lớn: gần follow-the-leader
    của DP; eta nhỏ: phân phối tản, mean ì. c_hat là switching cost
    thuật toán *tin*, có thể khác c thật. Lưu ý c_hat = 0 làm expert
    teleport miễn phí nên V mất toàn bộ bộ nhớ quá khứ (chỉ còn f_{t-1});
    muốn regret tĩnh phải dùng ew_static_path (expert cố định).
    """
    k = len(grid)
    values = [c_hat * abs(g - x0) for g in grid]
    path = []
    for zt in z:
        m = min(values)
        weights = [math.exp(-eta * (v - m)) for v in values]
        total_w = sum(weights)
        path.append(sum(w * g for w, g in zip(weights, grid)) / total_w)
        moved = _softmin_l1(values, grid, c_hat, eta)
        values = [moved[i] + hitting(grid[i], zt, a, loss) for i in range(k)]
        shift = min(values)
        values = [v - shift for v in values]
    return path


def ew_static_path(z, grid, eta: float, a: float = 1.0,
                   loss: str = "quad", x0: float = 0.0):
    """Exponential weighting expert cố định (FTRL): p_t ~ exp(-eta F_{t-1}),
    F(i) = sum_{s<t} f_s(g_i); chơi mean. Đây là bản cho regret tĩnh:
    loss quadratic (exp-concave) regret ~log T với eta hằng, loss absolute
    cần eta ~ 1/sqrt(T) và regret ~sqrt(T)."""
    k = len(grid)
    cumulative = [0.0] * k
    path = []
    for zt in z:
        m = min(cumulative)
        weights = [math.exp(-eta * (v - m)) for v in cumulative]
        total_w = sum(weights)
        path.append(sum(w * g for w, g in zip(weights, grid)) / total_w)
        for i, g in enumerate(grid):
            cumulative[i] += hitting(g, zt, a, loss)
    return path


def ogd_prox_path(z, eta: float, a: float = 1.0, c_hat: float = 0.0,
                  x0: float = 0.0):
    """Proximal OGD: x_{t+1} = argmin eta f_t(x) + (1/2)(x-x_t)^2
    + eta c_hat |x-x_t|, dạng đóng soft-threshold về phía x_t."""
    path = []
    x = x0
    for zt in z:
        path.append(x)
        m = (eta * a * zt + x) / (1.0 + eta * a)
        shrink = eta * c_hat / (1.0 + eta * a)
        step = m - x
        if abs(step) <= shrink:
            x_next = x
        else:
            x_next = x + math.copysign(abs(step) - shrink, step)
        x = x_next
    return path


def lazy_path(z, threshold: float, a: float = 1.0, x0: float = 0.0):
    """Lazy: đứng yên tích lũy gradient a(x-z_t); vượt ngưỡng thì nhảy tới z_t."""
    path = []
    x = x0
    accum = 0.0
    for zt in z:
        path.append(x)
        accum += a * (x - zt)
        if abs(accum) > threshold:
            x = zt
            accum = 0.0
    return path


# --------------------------------------------------------------------------
# Dãy z_t kịch bản + regret
# --------------------------------------------------------------------------

def alternating_z(d: float, t: int):
    return [d if i % 2 == 0 else -d for i in range(t)]


def ramp_z(v: float, t: int, start: float = 0.0):
    return [start + v * i for i in range(t)]


def jump_z(d: float, before: int, after: int):
    return [0.0] * before + [d] * after


def piecewise_z(levels, segment: int, sigma: float = 0.0, seed: int = 0):
    rng = random.Random(seed)
    z = []
    for level in levels:
        for _ in range(segment):
            z.append(level + (rng.gauss(0.0, sigma) if sigma else 0.0))
    return z


def rademacher_z(t: int, seed: int = 0):
    rng = random.Random(seed)
    return [1.0 if rng.random() < 0.5 else -1.0 for _ in range(t)]


def regret(path, z, a: float = 1.0, c: float = 0.0, loss: str = "quad",
           x0: float | None = None, comparator: str = "static",
           grid=None) -> float:
    """Regret so comparator tĩnh tối ưu hoặc oracle động trên lưới."""
    mine = path_cost(path, z, a, c, loss, x0)
    if comparator == "static":
        _, ref = best_constant(z, a, c, loss, x0)
    elif comparator == "dynamic":
        if grid is None:
            raise ValueError("dynamic comparator cần grid")
        _, ref = dp_oracle(z, grid, a, c, loss, x0)
    else:
        raise ValueError(comparator)
    return mine - ref


def loglog_slope(xs, ys) -> float:
    """Độ dốc hồi quy log-log (để đọc thang regret theo T)."""
    lx = [math.log(x) for x in xs]
    ly = [math.log(y) for y in ys]
    mx = sum(lx) / len(lx)
    my = sum(ly) / len(ly)
    num = sum((x - mx) * (y - my) for x, y in zip(lx, ly))
    den = sum((x - mx) ** 2 for x in lx)
    return num / den
