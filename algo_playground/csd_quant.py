"""Lượng tử hóa ngân sách digit CSD: silicon tính bằng phép cộng, không phải bit.

Mô phỏng thu nhỏ của "Digit-Budget Quantization" (arXiv:2612.20748,
2026-12-13): trên chip hardwired, một trọng số được cài bằng các phép
dịch-cộng (shift-add) theo biểu diễn *canonical signed digit* (CSD) —
mỗi chữ số khác 0 trong {-1, 0, +1} không kề nhau tốn một phép cộng.
Paper đưa số digit CSD khác 0 vào vòng lặp GPTQ với một núm lambda đánh
đổi chính xác lấy silicon, báo cáo giảm 26-27% digit của int8 với
perplexity tăng rất ít (số liệu tác giả công bố, chưa tự tái lập).

Module này cài cơ chế đó ở dạng tối giản, kiểm chứng được:

- ``to_csd`` / ``csd_value`` / ``csd_weight``: biểu diễn CSD (ít digit
  nhất trong mọi biểu diễn signed-digit, không hai digit khác 0 kề nhau).
- ``quantize_uniform``: lượng tử hóa đối xứng int8/int4 thường (round
  tới mức gần nhất) — mốc so sánh.
- ``quantize_digit_budget``: chọn mức nguyên q tối thiểu hóa
  ``(w - q*scale)^2 + lam * csd_weight(q) * scale^2`` cho từng trọng số.
  lam=0 thoái hóa thành round gần nhất; lam lớn ép về các mức ít digit
  (lũy thừa của 2, 3*2^k, 0...). Đây là bản *độc lập từng trọng số* —
  paper dùng GPTQ có bù sai số theo Hessian; ở đây chỉ thêm trọng số
  độ nhạy theo cột (``col_sensitivity``, xấp xỉ đường chéo Hessian:
  cột nhạy cảm được giữ nhiều digit hơn ở cùng ngân sách).
- ``quantize_ternary`` / ``quantize_power_of_two``: hai cực đoan ít
  digit nhất (1 digit/trọng số) làm mốc dưới.
- ``metrics``: MSE, MSE có trọng số độ nhạy, digit/trọng số, số phép
  cộng shift-add (digit-1 cho trọng số khác 0).

Đây là mô phỏng cơ chế trên ma trận tổng hợp, không phải tái lập
perplexity của paper.
"""

from __future__ import annotations

import math
from dataclasses import dataclass


# ---------------------------------------------------------------- CSD cơ bản

def to_csd(n: int) -> list[int]:
    """Biểu diễn canonical signed digit của ``n``, digit thấp trước.

    Mỗi digit thuộc {-1, 0, +1}, không hai digit khác 0 kề nhau, và
    tổng số digit khác 0 là nhỏ nhất trong mọi biểu diễn signed-digit.
    """
    if n == 0:
        return [0]
    digits: list[int] = []
    x = n
    while x != 0:
        if x & 1:
            # x lẻ: chọn digit sao cho phần còn lại chia hết cho 4 khi có thể
            if x % 4 == 1:
                digits.append(1)
                x = (x - 1) // 2
            else:  # x % 4 == 3 (kể cả x âm: -1 % 4 == 3)
                digits.append(-1)
                x = (x + 1) // 2
        else:
            digits.append(0)
            x //= 2
    return digits


def csd_value(digits: list[int]) -> int:
    """Giá trị nguyên của một biểu diễn signed-digit (digit thấp trước)."""
    total = 0
    for i, d in enumerate(digits):
        if d not in (-1, 0, 1):
            raise ValueError("digit CSD phải thuộc {-1, 0, 1}")
        total += d << i if d >= 0 else -(1 << i)
    return total


def csd_weight(n: int) -> int:
    """Số digit khác 0 trong biểu diễn CSD của ``n`` (= số phép shift-add)."""
    return sum(1 for d in to_csd(n) if d != 0)


def is_canonical(digits: list[int]) -> bool:
    """True nếu không hai digit khác 0 nào kề nhau."""
    return all(
        digits[i] == 0 or digits[i + 1] == 0 for i in range(len(digits) - 1)
    )


# ------------------------------------------------------------- lượng tử hóa

@dataclass
class QuantResult:
    """Kết quả lượng tử hóa một ma trận trọng số."""

    levels: list[list[int]]      # mức nguyên q từng trọng số
    scales: list[float]          # scale theo từng hàng: w_hat = q * scales[i]
    method: str

    def dequantized(self) -> list[list[float]]:
        return [
            [q * self.scales[i] for q in row]
            for i, row in enumerate(self.levels)
        ]


def _row_scales(weights: list[list[float]], qmax: int) -> list[float]:
    """Scale đối xứng theo từng hàng (per-channel như lượng tử hóa thật).

    Scale một cho cả ma trận bị outlier phá: một trọng số lớn gấp 6 lần
    làm lưới mức thô đi 6 lần cho mọi trọng số còn lại.
    """
    scales = []
    for row in weights:
        peak = max((abs(w) for w in row), default=0.0)
        scales.append(peak / qmax if peak > 0 else 1.0)
    return scales


def quantize_uniform(
    weights: list[list[float]], bits: int = 8
) -> QuantResult:
    """Lượng tử hóa đối xứng thường: round(w/scale), kẹp [-qmax, qmax]."""
    if bits < 2:
        raise ValueError("bits phải >= 2")
    qmax = (1 << (bits - 1)) - 1
    scales = _row_scales(weights, qmax)
    levels = [
        [max(-qmax, min(qmax, round(w / scales[i]))) for w in row]
        for i, row in enumerate(weights)
    ]
    return QuantResult(levels, scales, f"int{bits}")


def quantize_digit_budget(
    weights: list[list[float]],
    lam: float,
    bits: int = 8,
    col_sensitivity: list[float] | None = None,
) -> QuantResult:
    """Chọn q tối thiểu hóa (w-q*scale)^2 + lam*digits(q)*scale^2.

    ``lam`` tính theo đơn vị "một digit đáng giá bao nhiêu sai số bình
    phương (theo scale^2)". Nếu có ``col_sensitivity`` (độ nhạy từng
    cột, ~ đường chéo Hessian), sai số cột j được nhân sensitivity[j]
    còn phạt digit giữ nguyên — cột nhạy cảm tự nhiên giữ nhiều digit
    hơn, cột ít nhạy bị ép ít digit trước. Scale lấy như int8 đối xứng
    để so sánh công bằng ở cùng lưới mức.
    """
    if lam < 0:
        raise ValueError("lam phải >= 0")
    if bits < 2:
        raise ValueError("bits phải >= 2")
    qmax = (1 << (bits - 1)) - 1
    scales = _row_scales(weights, qmax)
    digit_cost = [csd_weight(q) for q in range(-qmax, qmax + 1)]
    ncols = len(weights[0]) if weights else 0
    if col_sensitivity is not None and len(col_sensitivity) != ncols:
        raise ValueError("col_sensitivity phải dài bằng số cột")
    levels: list[list[int]] = []
    for i, row in enumerate(weights):
        out_row: list[int] = []
        for j, w in enumerate(row):
            sens = col_sensitivity[j] if col_sensitivity else 1.0
            if sens <= 0:
                raise ValueError("col_sensitivity phải dương")
            target = w / scales[i]
            best_q, best_cost = 0, math.inf
            for idx in range(2 * qmax + 1):
                q = idx - qmax
                err = target - q
                cost = sens * err * err + lam * digit_cost[idx]
                if cost < best_cost:
                    best_cost, best_q = cost, q
            out_row.append(best_q)
        levels.append(out_row)
    name = f"digit-budget lam={lam:g}" + (" +sens" if col_sensitivity else "")
    return QuantResult(levels, scales, name)


def quantize_ternary(weights: list[list[float]]) -> QuantResult:
    """Mức {-1, 0, +1} theo từng hàng, ngưỡng 0,7*mean|w| (TWN)."""
    levels: list[list[int]] = []
    scales: list[float] = []
    for row in weights:
        if not row:
            levels.append([])
            scales.append(1.0)
            continue
        mean_abs = sum(abs(w) for w in row) / len(row)
        threshold = 0.7 * mean_abs
        kept = [abs(w) for w in row if abs(w) > threshold]
        scales.append(sum(kept) / len(kept) if kept else mean_abs or 1.0)
        levels.append(
            [1 if w > threshold else -1 if w < -threshold else 0 for w in row]
        )
    return QuantResult(levels, scales, "ternary")


def quantize_power_of_two(weights: list[list[float]]) -> QuantResult:
    """Mỗi trọng số thành ±2^k * scale (đúng 1 digit CSD) hoặc 0."""
    qmax = 64  # scale theo 2^6 để mức lớn nhất cũng đúng 1 digit
    scales = _row_scales(weights, qmax)
    powers = [0] + [1 << k for k in range(7)]  # 1..64
    levels: list[list[int]] = []
    for i, row in enumerate(weights):
        out_row = []
        for w in row:
            target = w / scales[i]
            best = min(
                (p for p in powers),
                key=lambda p: (abs(target) - p) ** 2,
            )
            q = min(best, qmax)
            out_row.append(q if target >= 0 else -q)
        levels.append(out_row)
    return QuantResult(levels, scales, "power-of-two")


# ------------------------------------------------------------------- đo lường

@dataclass
class QuantMetrics:
    mse: float                 # sai số bình phương trung bình (đơn vị w^2)
    rel_mse: float             # mse / mean(w^2)
    digits_per_weight: float   # digit CSD khác 0 trung bình
    add_ops_per_weight: float  # phép cộng shift-add trung bình (digits-1)
    zero_fraction: float


def metrics(
    weights: list[list[float]],
    result: QuantResult,
    col_sensitivity: list[float] | None = None,
) -> QuantMetrics:
    """Đo MSE (có thể có trọng số độ nhạy cột) và chi phí digit."""
    total_sq = 0.0
    err_sq = 0.0
    weight_sum = 0.0
    digits = 0
    adds = 0
    zeros = 0
    count = 0
    for i, row in enumerate(weights):
        for j, w in enumerate(row):
            q = result.levels[i][j]
            sens = col_sensitivity[j] if col_sensitivity else 1.0
            err = w - q * result.scales[i]
            err_sq += sens * err * err
            total_sq += sens * w * w
            weight_sum += sens
            d = csd_weight(q)
            digits += d
            adds += max(0, d - 1)
            zeros += 1 if q == 0 else 0
            count += 1
    if count == 0:
        raise ValueError("ma trận rỗng")
    mse = err_sq / weight_sum
    return QuantMetrics(
        mse=mse,
        rel_mse=mse / (total_sq / weight_sum) if total_sq > 0 else 0.0,
        digits_per_weight=digits / count,
        add_ops_per_weight=adds / count,
        zero_fraction=zeros / count,
    )
