"""Đặt knot LUT thích ứng theo độ cong + lỗi trọng số tần suất truy vấn
(mô phỏng AKQ + UWE).

Bối cảnh: "Adaptive Knot Quantization with Usage-Weighted Error for
Efficient Look-Up Table Compression in Image Super-Resolution"
(arXiv:2612.26217v1, nộp 2026-12-16). LUT thay convolution bằng tra bảng,
nhưng lưu trữ là nút thắt trên thiết bị biên. ShiftLUT (state of the art
trước đó) nén mỗi LUT bằng bước lấy mẫu đều theo dung sai lỗi (EAS):
bước đều bỏ qua độ cong của hàm LUT, và lỗi tính đều bỏ qua phân phối
tần suất truy vấn theo chỉ số đầu vào. AKQ đặt knot dày nơi hàm cong
mạnh, thưa nơi gần tuyến tính; UWE tính lỗi nội suy có trọng số tần
suất truy vấn để chỉ số hiếm khi được hỏi không chi phối quyết định nén.
Tác giả báo AKQ+UWE+EAS giảm lưu trữ LUT 107,52 -> 33,38 KiB (-69,0%)
với PSNR gần không giảm (số liệu tác giả công bố, chưa tự tái lập).

Mô hình đồ chơi giữ đúng hai cơ chế và cái giá ẩn của chúng:

- LUT một chiều: hàm ``f`` trên lưới đều ``n`` điểm trong [0, 1], phân
  phối truy vấn ``w`` (chuẩn hóa tổng 1). Nén = chọn ``k`` knot (gồm hai
  đầu mút), giá trị tại knot giữ nguyên, giữa các knot nội suy tuyến
  tính. Ba thước lỗi tách bạch: lỗi trọng số truy vấn (UWE, MSE có
  trọng số ``w``), MSE đều (kiểu PSNR), và lỗi tuyệt đối lớn nhất
  (dung sai kiểu EAS).
- Chính sách đặt knot: ``uniform`` (bước đều, kiểu ShiftLUT);
  ``density`` lấy mẫu theo mật độ tỉ lệ ``(w * |f''|^2)^alpha`` (lý
  thuyết tối ưu L2 cho nội suy tuyến tính từng đoạn cho alpha = 1/5,
  tức mật độ ~ w^(1/5) |f''|^(2/5)); ``greedy`` chèn dần knot giảm lỗi
  trọng số nhiều nhất (AKQ thực dụng); ``dp`` quy hoạch động phân đoạn
  tối ưu đúng ``k`` knot cho một mục tiêu cho trước (trần/oracle của
  mục tiêu đó: trọng số, đều, hoặc minimax); ``dp`` với trọng số có
  sàn ``w_beta = (1-beta) w + beta / n`` là bản UWE phòng thủ chống
  lệch phân phối truy vấn.
- Chi phí đoạn tính O(1) bằng tổng tiền tố (prefix sums) nên DP
  O(k n^2) chạy được ở n = 257; chi phí minimax quét trực tiếp.
- Mở rộng hai trục tách được ``f(x, y) = g(x) + h(y)``: lưới knot tích
  ``kx * ky`` dưới ngân sách ô, phân bổ knot giữa hai trục tham lam
  theo giảm lỗi biên so với chia đều -- LUT thật nhiều chiều trả giá
  tích, nên trục nào cong/truy vấn nhiều phải được knot, trục còn lại
  bị bỏ đói.

Giới hạn ghi rõ: LUT một chiều (hai trục tách được) thay vì LUT 4D của
siêu phân giải; knot phải nằm trên lưới gốc và giá trị knot không lượng
tử hóa thêm; phân phối truy vấn biết trước khi nén (hệ thật ước lượng
từ dữ liệu hiệu chuẩn, chính là nguồn lệch phân phối được đo ở đây).
Khẳng định của mô phỏng là cơ chế: đặt knot theo độ cong mua được bao
nhiêu so với bước đều và so với trần DP, trọng số truy vấn mua thêm bao
nhiêu và phải trả giá gì khi phân phối truy vấn dịch chuyển, và ba mục
tiêu lỗi (trọng số/đều/minimax) xung đột nhau ra sao.
"""

from __future__ import annotations

import math
from dataclasses import dataclass


# ----------------------------------------------------------------------
# Hàm LUT và phân phối truy vấn tổng hợp
# ----------------------------------------------------------------------


def make_grid(n: int) -> list[float]:
    if n < 2:
        raise ValueError("n >= 2")
    return [i / (n - 1) for i in range(n)]


def lut_function(xs: list[float], bump_width: float = 0.03,
                 bump_center: float = 0.72, kink: float = 0.0) -> list[float]:
    """Hàm LUT tổng hợp: nền trơn + một vùng cong tập trung (bump hẹp)
    + tùy chọn một điểm gãy (kink, đạo hàm nhảy) tại x = 0,37."""
    out = []
    for x in xs:
        v = 0.6 * math.sin(2.0 * math.pi * x) + 0.4 * x
        v += 0.9 * math.exp(-((x - bump_center) / bump_width) ** 2)
        v += 0.5 * math.tanh((x - 0.25) / 0.08)
        if kink:
            v += kink * abs(x - 0.37)
        out.append(v)
    return out


def usage_weights(xs: list[float], center: float = 0.30,
                  width: float = 0.10, floor: float = 0.02) -> list[float]:
    """Phân phối truy vấn tập trung quanh ``center`` (kiểu chỉ số LUT
    hay được hỏi) trên nền đều ``floor``; chuẩn hóa tổng 1."""
    raw = [floor + math.exp(-((x - center) / width) ** 2) for x in xs]
    s = sum(raw)
    return [r / s for r in raw]


def floored_weights(w: list[float], beta: float) -> list[float]:
    """Trọng số phòng thủ: (1-beta) w + beta đều. beta=0 là UWE thuần,
    beta=1 là lỗi đều."""
    n = len(w)
    return [(1.0 - beta) * wi + beta / n for wi in w]


# ----------------------------------------------------------------------
# Chi phí đoạn bằng tổng tiền tố
# ----------------------------------------------------------------------


class SegmentCosts:
    """Chi phí nội suy tuyến tính trên mọi đoạn [i, j] của lưới.

    ``mse(i, j)`` là tổng trọng số w_t * e_t^2 trên t trong [i, j] (e là
    sai số nội suy tuyến tính giữa hai đầu mút đoạn), tính O(1) từ tổng
    tiền tố. ``max_err(i, j)`` quét trực tiếp, có nhớ đệm.
    """

    def __init__(self, xs: list[float], fs: list[float], w: list[float]):
        if not (len(xs) == len(fs) == len(w)):
            raise ValueError("xs/fs/w cùng độ dài")
        self.xs, self.fs, self.w = xs, fs, w
        self.n = len(xs)
        # Tổng tiền tố của w, w x, w x^2, w f, w f x, w f^2.
        self._pre: list[list[float]] = [[0.0] * (self.n + 1) for _ in range(6)]
        for t in range(self.n):
            x, f, wt = xs[t], fs[t], w[t]
            vals = (wt, wt * x, wt * x * x, wt * f, wt * f * x, wt * f * f)
            for c in range(6):
                self._pre[c][t + 1] = self._pre[c][t] + vals[c]
        self._max_cache: dict[tuple[int, int], float] = {}
        self._mse_matrix: list[list[float]] | None = None
        self._max_matrix: list[list[float]] | None = None

    def _sums(self, i: int, j: int) -> tuple[float, ...]:
        return tuple(self._pre[c][j + 1] - self._pre[c][i] for c in range(6))

    def mse(self, i: int, j: int) -> float:
        """Tổng w e^2 trên đoạn [i, j]; hai đầu mút sai số 0."""
        if j - i < 2:
            return 0.0
        x0, x1 = self.xs[i], self.xs[j]
        f0, f1 = self.fs[i], self.fs[j]
        b = (f1 - f0) / (x1 - x0)
        a = f0 - b * x0
        sw, swx, swx2, swf, swfx, swf2 = self._sums(i, j)
        # sum w (f - a - b x)^2 khai triển.
        val = (swf2 - 2.0 * a * swf - 2.0 * b * swfx
               + a * a * sw + 2.0 * a * b * swx + b * b * swx2)
        return max(val, 0.0)

    def max_err(self, i: int, j: int) -> float:
        if j - i < 2:
            return 0.0
        key = (i, j)
        hit = self._max_cache.get(key)
        if hit is not None:
            return hit
        x0, x1 = self.xs[i], self.xs[j]
        f0, f1 = self.fs[i], self.fs[j]
        b = (f1 - f0) / (x1 - x0)
        best = 0.0
        for t in range(i + 1, j):
            e = abs(self.fs[t] - (f0 + b * (self.xs[t] - x0)))
            if e > best:
                best = e
        self._max_cache[key] = best
        return best

    def mse_matrix(self) -> list[list[float]]:
        """Ma trận chi phí đoạn đầy đủ, tính một lần cho DP."""
        if self._mse_matrix is None:
            n = self.n
            self._mse_matrix = [[self.mse(i, j) if j > i else 0.0
                                 for j in range(n)] for i in range(n)]
        return self._mse_matrix

    def max_matrix(self) -> list[list[float]]:
        if self._max_matrix is None:
            n = self.n
            self._max_matrix = [[self.max_err(i, j) if j > i else 0.0
                                 for j in range(n)] for i in range(n)]
        return self._max_matrix


def interpolate(xs: list[float], fs: list[float],
                knots: list[int]) -> list[float]:
    """Giá trị LUT đã nén tại mọi điểm lưới (nội suy tuyến tính)."""
    out = [0.0] * len(xs)
    for s in range(len(knots) - 1):
        i, j = knots[s], knots[s + 1]
        x0, x1, f0, f1 = xs[i], xs[j], fs[i], fs[j]
        for t in range(i, j + 1):
            out[t] = f0 if j == i else f0 + (f1 - f0) * (xs[t] - x0) / (x1 - x0)
    return out


@dataclass
class LutErrors:
    weighted_mse: float   # UWE: MSE trọng số phân phối truy vấn
    plain_mse: float      # MSE đều (kiểu PSNR)
    max_err: float        # lỗi tuyệt đối lớn nhất (kiểu dung sai EAS)


def evaluate_knots(xs: list[float], fs: list[float], w: list[float],
                   knots: list[int]) -> LutErrors:
    approx = interpolate(xs, fs, knots)
    wmse = sum(wi * (f - a) ** 2 for wi, f, a in zip(w, fs, approx))
    pmse = sum((f - a) ** 2 for f, a in zip(fs, approx)) / len(fs)
    merr = max(abs(f - a) for f, a in zip(fs, approx))
    return LutErrors(wmse, pmse, merr)


# ----------------------------------------------------------------------
# Chính sách đặt knot
# ----------------------------------------------------------------------


def _check_k(n: int, k: int) -> None:
    if not 2 <= k <= n:
        raise ValueError("2 <= k <= n")


def knots_uniform(n: int, k: int) -> list[int]:
    """Bước đều kiểu ShiftLUT: k knot cách đều, gồm hai đầu mút."""
    _check_k(n, k)
    return sorted({round(i * (n - 1) / (k - 1)) for i in range(k)})


def curvature(xs: list[float], fs: list[float]) -> list[float]:
    """|f''| ước lượng sai phân trung tâm (đầu mút sao chép lân cận)."""
    n = len(xs)
    h = xs[1] - xs[0]
    out = [0.0] * n
    for t in range(1, n - 1):
        out[t] = abs(fs[t - 1] - 2.0 * fs[t] + fs[t + 1]) / (h * h)
    out[0] = out[1]
    out[n - 1] = out[n - 2]
    return out


def knots_density(xs: list[float], fs: list[float], w: list[float],
                  k: int, alpha: float = 0.2,
                  use_usage: bool = True) -> list[int]:
    """Lấy mẫu knot theo mật độ (w |f''|^2)^alpha: alpha=0 là bước đều,
    alpha=1/5 là mật độ tối ưu L2 theo lý thuyết, alpha lớn tập trung
    quá tay vào vùng cong nhất."""
    n = len(xs)
    _check_k(n, k)
    curv = curvature(xs, fs)
    dens = []
    for t in range(n):
        base = (w[t] * n if use_usage else 1.0) * (curv[t] ** 2 + 1e-12)
        dens.append(base ** alpha if alpha else 1.0)
    # CDF của mật độ, lấy k điểm phân vị đều, ép hai đầu mút, khử trùng.
    cdf = [0.0] * n
    acc = 0.0
    for t in range(n):
        acc += dens[t]
        cdf[t] = acc
    knots = {0, n - 1}
    for s in range(1, k - 1):
        target = cdf[n - 1] * s / (k - 1)
        lo, hi = 0, n - 1
        while lo < hi:
            mid = (lo + hi) // 2
            if cdf[mid] < target:
                lo = mid + 1
            else:
                hi = mid
        knots.add(lo)
    # Bù knot còn thiếu do trùng bằng điểm chia đoạn dài nhất.
    knots = sorted(knots)
    while len(knots) < k:
        best_gap, best_mid = -1, None
        for s in range(len(knots) - 1):
            gap = knots[s + 1] - knots[s]
            if gap > best_gap:
                best_gap, best_mid = gap, (knots[s] + knots[s + 1]) // 2
        if best_mid is None or best_gap < 2:
            break
        knots = sorted(knots + [best_mid])
    return knots


def knots_greedy(costs: SegmentCosts, k: int) -> list[int]:
    """Chèn dần knot giảm tổng lỗi trọng số nhiều nhất (AKQ thực dụng).
    Tập knot lồng nhau theo k: lỗi không tăng khi k tăng."""
    n = costs.n
    _check_k(n, k)
    knots = [0, n - 1]
    while len(knots) < k:
        best_gain, best_t = -1.0, None
        for s in range(len(knots) - 1):
            i, j = knots[s], knots[s + 1]
            base = costs.mse(i, j)
            for t in range(i + 1, j):
                gain = base - costs.mse(i, t) - costs.mse(t, j)
                if gain > best_gain:
                    best_gain, best_t = gain, t
        if best_t is None:
            break
        knots = sorted(knots + [best_t])
    return knots


def knots_dp(costs: SegmentCosts, k: int,
             objective: str = "weighted") -> list[int]:
    """Phân đoạn tối ưu đúng k knot bằng quy hoạch động: trần của mục
    tiêu ``weighted`` (UWE), ``plain`` (MSE đều, cần costs trọng số đều)
    hoặc ``minimax`` (lỗi lớn nhất nhỏ nhất)."""
    n = costs.n
    _check_k(n, k)
    if objective == "minimax":
        seg = costs.max_matrix()
        minimax = True
    elif objective in ("weighted", "plain"):
        seg = costs.mse_matrix()
        minimax = False
    else:
        raise ValueError(objective)
    INF = float("inf")
    # dp[s][j]: chi phí tối ưu phủ [0..j] bằng s đoạn (s+1 knot), j là knot.
    dp = [[INF] * n for _ in range(k)]
    parent = [[-1] * n for _ in range(k)]
    for j in range(1, n):
        dp[1][j] = seg[0][j]
        parent[1][j] = 0
    for s in range(2, k):
        for j in range(s, n):
            best, arg = INF, -1
            row_prev = dp[s - 1]
            for i in range(s - 1, j):
                prev = row_prev[i]
                if prev == INF:
                    continue
                c = seg[i][j]
                val = prev if prev > c else c
                if not minimax:
                    val = prev + c
                if val < best:
                    best, arg = val, i
            dp[s][j] = best
            parent[s][j] = arg
    knots = [n - 1]
    j = n - 1
    for s in range(k - 1, 1, -1):
        j = parent[s][j]
        knots.append(j)
    knots.append(0)
    return sorted(set(knots))


def storage_bytes(k: int, value_bytes: int = 1, index_bytes: int = 1) -> int:
    """Lưu trữ LUT nén: mỗi knot một giá trị + một chỉ số vị trí (knot
    thích ứng phải lưu vị trí, bước đều thì không)."""
    return k * (value_bytes + index_bytes)


def uniform_storage_bytes(k: int, value_bytes: int = 1) -> int:
    return k * value_bytes


# ----------------------------------------------------------------------
# Hai trục tách được: phân bổ knot giữa các trục dưới ngân sách ô
# ----------------------------------------------------------------------


def axis_error_curve(xs: list[float], fs: list[float], w: list[float],
                     k_max: int) -> list[float]:
    """Lỗi trọng số tối ưu (DP) của một trục theo số knot 2..k_max."""
    costs = SegmentCosts(xs, fs, w)
    return [evaluate_knots(xs, fs, w, knots_dp(costs, k)).weighted_mse
            for k in range(2, k_max + 1)]


def allocate_axes(curves: list[list[float]], budget_cells: int,
                  mode: str = "greedy") -> list[int]:
    """Chọn số knot mỗi trục sao cho tích <= budget_cells.

    ``greedy``: bắt đầu 2 knot/trục, lặp lại nhân trục có tỉ số giảm
    lỗi trên log(tăng ô) cao nhất. ``equal``: chia đều căn bậc hai.
    Trả về danh sách số knot từng trục."""
    axes = len(curves)
    if mode == "equal":
        per = max(2, int(budget_cells ** (1.0 / axes)))
        return [min(per, len(c) + 1) for c in curves]
    if mode != "greedy":
        raise ValueError(mode)
    ks = [2] * axes
    while True:
        cells = 1
        for v in ks:
            cells *= v
        best_ratio, best_axis = 0.0, None
        for a in range(axes):
            if ks[a] - 1 >= len(curves[a]):
                continue
            new_cells = cells // ks[a] * (ks[a] + 1)
            if new_cells > budget_cells:
                continue
            gain = curves[a][ks[a] - 2] - curves[a][ks[a] - 1]
            ratio = gain / math.log(new_cells / cells)
            if ratio > best_ratio:
                best_ratio, best_axis = ratio, a
        if best_axis is None:
            return ks
        ks[best_axis] += 1
