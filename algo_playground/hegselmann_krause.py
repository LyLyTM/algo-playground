"""Hegselmann-Krause 1D: freezing time từ tuyến tính tới cubic.

Mô phỏng cơ chế của arXiv:2612.23998 ("A Hegselmann-Krause Chain with
Cubic Freezing Time", Ye & Goel, nộp 2026-12-15): n agent trên đường
thẳng, mỗi vòng mọi agent nhảy tới trung bình vị trí của các agent trong
khoảng cách 1 (kể cả chính nó). Hệ luôn đóng băng; cận trên đã biết
O(n^3), cận dưới cũ Omega(n^2), paper đóng khoảng hở bằng một chain
đối xứng gồm tip nặng + buffer hai lớp + các cell (1, 2q, 1) settle
lần lượt, mỗi cell cách nhau Theta(n^2) vòng.

Module này cài:
- step naive O(n^2) làm oracle, step two-pointer O(n) trên dãy đã sắp,
  và bản có trọng số (mass = số agent trùng vị trí gộp lại);
- tension F_i của cut (i, i+1) và đẳng thức F_j - F_{j-1} = mu_j sigma_j s_j
  của paper (Lemma 2.2), kiểm chứng số học;
- các họ cấu hình thường: chuỗi cách đều, vị trí/gap ngẫu nhiên, cầu nối
  hai cụm (ngưỡng sắc d=2), profile khối lượng;
- builder chain của paper (Table 1 + reference tension mục 4.3, hằng số
  tip C thay cho 100 của bản tiệm cận để quét độ nhạy ở cỡ hữu hạn) và
  simulator ghi thời điểm từng cell settle;
- bản chính xác Fraction cho n nhỏ (mẫu số phình ra sao) và bản cập nhật
  bất đồng bộ (sequential sweep) để đối chứng đồng bộ.

Giới hạn: builder là bản dựng lại từ mô tả trong paper với một hằng số
được tổng quát hóa (C); số liệu ở q, m nhỏ là hành vi cỡ hữu hạn, không
phải chứng minh tiệm cận. Freezing đo bằng dung sai float trừ khi ghi rõ
bản Fraction.
"""

from __future__ import annotations

import math
import random
from fractions import Fraction

__all__ = [
    "step_naive",
    "step_fast",
    "step_weighted",
    "step_exact",
    "step_async",
    "simulate",
    "freeze_time",
    "clusters",
    "tensions",
    "spacing_chain",
    "bridge",
    "build_cubic_chain",
    "simulate_chain",
    "loglog_slope",
    "random_positions",
    "random_gaps",
]

_EPS = 1e-12


def step_naive(x, radius=1.0):
    """Một vòng HK đồng bộ, O(n^2), không giả định thứ tự. Oracle."""
    out = []
    for v in x:
        nb = [y for y in x if abs(y - v) <= radius + _EPS]
        out.append(sum(nb) / len(nb))
    return out


def step_fast(x, radius=1.0):
    """Một vòng HK trên dãy đã sắp xếp tăng dần, two-pointer + prefix sum.

    Thứ tự agent không bao giờ đảo (trung bình của cửa sổ trượt đơn điệu),
    nên sắp một lần ở đầu là đủ cho mọi vòng sau.
    """
    n = len(x)
    pref = [0.0]
    for v in x:
        pref.append(pref[-1] + v)
    lo = hi = 0
    out = []
    for i, v in enumerate(x):
        while x[lo] < v - radius - _EPS:
            lo += 1
        if hi < i:
            hi = i
        while hi + 1 < n and x[hi + 1] <= v + radius + _EPS:
            hi += 1
        out.append((pref[hi + 1] - pref[lo]) / (hi - lo + 1))
    return out


def step_weighted(x, mu, radius=1.0):
    """Một vòng HK cho agent đã gộp theo khối lượng mu (x đã sắp tăng dần).

    Tương đương đúng với việc mở mỗi agent khối lượng mu thành mu agent
    đơn vị trùng vị trí: chúng thấy cùng một tập và di chuyển cùng nhau.
    """
    n = len(x)
    pref = [0.0]
    prefm = [0.0]
    for v, w in zip(x, mu):
        pref.append(pref[-1] + v * w)
        prefm.append(prefm[-1] + w)
    lo = hi = 0
    out = []
    for i, v in enumerate(x):
        while x[lo] < v - radius - _EPS:
            lo += 1
        if hi < i:
            hi = i
        while hi + 1 < n and x[hi + 1] <= v + radius + _EPS:
            hi += 1
        out.append((pref[hi + 1] - pref[lo]) / (prefm[hi + 1] - prefm[lo]))
    return out


def step_exact(x, radius=Fraction(1)):
    """Một vòng HK chính xác bằng Fraction (x là list[Fraction])."""
    out = []
    for v in x:
        nb = [y for y in x if abs(y - v) <= radius]
        out.append(sum(nb, Fraction(0)) / len(nb))
    return out


def step_async(x, radius=1.0, order=None):
    """Một lượt cập nhật bất đồng bộ: agent cập nhật lần lượt tại chỗ.

    Không phải mô hình của paper; dùng để đo độ nhạy với tính đồng bộ.
    """
    y = list(x)
    idx = order if order is not None else range(len(y))
    for i in idx:
        nb = [v for v in y if abs(v - y[i]) <= radius + _EPS]
        y[i] = sum(nb) / len(nb)
    return y


def simulate(x, mu=None, max_rounds=100000, tol=1e-12, radius=1.0):
    """Chạy tới khi đóng băng (max move < tol) hoặc hết max_rounds.

    Trả (rounds, final_positions) với rounds là số vòng đã di chuyển
    thật; rounds=None nếu chưa đóng băng trong giới hạn.
    """
    x = sorted(x)
    if mu is None:
        mu = [1] * len(x)
    else:
        pairs = sorted(zip(x, mu))
        x = [p[0] for p in pairs]
        mu = [p[1] for p in pairs]
    for t in range(max_rounds + 1):
        y = step_weighted(x, mu, radius)
        if max((abs(a - b) for a, b in zip(x, y)), default=0.0) < tol:
            return t, x
        x = y
    return None, x


def freeze_time(x, **kw):
    return simulate(x, **kw)[0]


def clusters(x, tol=1e-9):
    """Các cụm vị trí phân biệt (đã sắp) cách nhau > tol."""
    out = []
    for v in sorted(x):
        if out and v - out[-1][-1] <= tol:
            out[-1].append(v)
        else:
            out.append([v])
    return out


def tensions(x, mu, radius=1.0):
    """Tension F_i của mỗi cut (i, i+1): tổng mu_j mu_k dist(j,k) trên
    các cạnh (j,k) thấy nhau và cắt qua cut (Definition 2.1 của paper).
    x phải đã sắp tăng dần."""
    n = len(x)
    out = []
    for i in range(n - 1):
        total = 0.0
        for j in range(i + 1):
            for k in range(i + 1, n):
                if x[k] - x[j] <= radius + _EPS:
                    total += mu[j] * mu[k] * (x[k] - x[j])
        out.append(total)
    return out


def spacing_chain(n, spacing):
    return [i * spacing for i in range(n)]


def bridge(m, d):
    """Hai cụm m agent tại 0 và d, một agent cầu ở giữa d/2."""
    return [0.0] * m + [d / 2] + [d] * m


def build_cubic_chain(q, m, C=5.0):
    """Dựng chain đối xứng của paper (mục 4.2-4.3) ở cỡ hữu hạn.

    q+1 phải là số chính phương (buffer dùng khối lượng sqrt(q+1)).
    m là số cell mỗi nửa. C là hằng số tip: reference tension ở tip là
    q - C*d với d = 1/(m(q+1)); paper lấy C=100 trong giới hạn q lớn
    trước, m lớn sau. Ở cỡ nhỏ C=100 phá cơ chế (cell settle gần như
    cùng lúc), C nhỏ giữ được settle tuần tự — benchmark đo cả hai.

    Trả dict: positions, masses (toàn chain, đã gương), cell_left
    (chỉ số agent trái của mỗi cell nửa trái), và thông số n, M, d, s.
    Vị trí ban đầu suy từ tension: gap_i = F_i/(mu_i mu_{i+1}) vì lúc
    đầu mỗi agent chỉ thấy hai hàng xóm kề (interaction graph là chain).
    """
    r = int(round(math.sqrt(q + 1)))
    if r * r != q + 1:
        raise ValueError("q+1 phải là số chính phương")
    d = 1.0 / (m * (q + 1))
    outer = []
    for _ in range(m * r):
        outer += [1, q + 1]
    inner = [r] * (m * (q + 1))
    cells = []
    for _ in range(m):
        cells += [q + 1, 1, 2 * q, 1]
    masses = [0, 1, q] + outer + inner + cells + [q + 1]

    def sigma(j):
        s = masses[j]
        if j > 0:
            s += masses[j - 1]
        if j + 1 < len(masses):
            s += masses[j + 1]
        return s

    outer_idx = range(3, 3 + len(outer))
    W = sum(masses[j] * sigma(j) for j in outer_idx)
    s = C * d / W
    # endpoint mass M từ s = q/(M(M+1))
    M = max(1, int(round((math.sqrt(1 + 4 * q / s) - 1) / 2)))
    masses[0] = M

    ncuts = len(masses) - 1
    f_ref = [float(q)] * ncuts
    inc_agents = list(range(1, 3 + len(outer)))
    raw = [masses[j] * sigma(j) for j in inc_agents]
    total = sum(raw)
    f = q - C * d
    f_ref[0] = f
    for idx, j in enumerate(inc_agents):
        f += C * d * raw[idx] / total
        if j < ncuts:
            f_ref[j] = f
    # vòng 0: mọi tension = reference + d (cell span = 1 + d/q > 1)
    gaps = [(f_ref[i] + d) / (masses[i] * masses[i + 1]) for i in range(ncuts)]
    pos = [0.0]
    for g in gaps:
        pos.append(pos[-1] + g)
    mid = pos[-1]
    full_m = masses + list(reversed(masses[:-1]))
    full_p = pos + [2 * mid - p for p in reversed(pos[:-1])]
    cell_start = 3 + len(outer) + len(inner)
    cell_left = [cell_start + 4 * i + 1 for i in range(m)]
    return {
        "positions": full_p,
        "masses": full_m,
        "cell_left": cell_left,
        "q": q,
        "m": m,
        "C": C,
        "d": d,
        "s": s,
        "M": M,
        "n": sum(full_m),
        "merged_agents": len(full_m),
    }


def simulate_chain(q, m, C=5.0, max_rounds=200000, tol=1e-12, stop_at_last_settle=False):
    """Chạy chain của paper, ghi vòng mỗi cell nửa trái settle
    (span <= 1 lần đầu) và vòng đóng băng.

    Trả dict với settle (list, None nếu chưa), freeze (None nếu vượt
    max_rounds), endpoint_step_mean trong lúc chờ cell cuối, và
    positions cuối.
    """
    chain = build_cubic_chain(q, m, C)
    x = list(chain["positions"])
    mu = chain["masses"]
    cells = chain["cell_left"]
    settle = [None] * len(cells)
    endpoint_steps = []
    freeze = None
    for t in range(max_rounds + 1):
        for i, c in enumerate(cells):
            if settle[i] is None and x[c + 2] - x[c] <= 1 + _EPS:
                settle[i] = t
        if stop_at_last_settle and all(v is not None for v in settle):
            freeze = None
            break
        y = step_weighted(x, mu)
        if settle[-1] is None:
            endpoint_steps.append(y[0] - x[0])
        if max(abs(a - b) for a, b in zip(x, y)) < tol:
            freeze = t
            break
        x = y
    chain.update(
        settle=settle,
        freeze=freeze,
        endpoint_step_mean=(sum(endpoint_steps) / len(endpoint_steps)
                            if endpoint_steps else None),
        final_positions=x,
    )
    return chain


def loglog_slope(xs, ys):
    """Hệ số góc hồi quy log-log (ước lượng số mũ tăng trưởng)."""
    lx = [math.log(v) for v in xs]
    ly = [math.log(v) for v in ys]
    mx = sum(lx) / len(lx)
    my = sum(ly) / len(ly)
    num = sum((a - mx) * (b - my) for a, b in zip(lx, ly))
    den = sum((a - mx) ** 2 for a in lx)
    return num / den


def random_positions(n, length, rng):
    return [rng.uniform(0, length) for _ in range(n)]


def random_gaps(n, lo, hi, rng):
    x = [0.0]
    for _ in range(n - 1):
        x.append(x[-1] + rng.uniform(lo, hi))
    return x
