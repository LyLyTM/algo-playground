"""Conformal prediction khi dữ liệu hiệu chuẩn bị lộ vào huấn luyện.

Nguồn cảm hứng: Conformal Prediction Under Calibration Data Leakage in
Language Models (arXiv:2612.27189v1, nộp 2026-12-16). Split conformal chỉ
đáng tin khi tập hiệu chuẩn exchangeable với test; nếu ví dụ hiệu chuẩn
từng xuất hiện lúc fine-tune, model ghi nhớ chúng nên nonconformity score
thấp bất thường, ngưỡng quantile bị kéo xuống và tập dự báo quá nhỏ trên
dữ liệu thật chưa thấy. Tác giả báo qua 48 checkpoint fine-tune: coverage
danh nghĩa 90% giảm 90,0% (hiệu chuẩn dành riêng) xuống 59,1% (hiệu chuẩn
đã lộ toàn bộ, hai epoch), kích thước tập trung bình 2,28 -> 0,98 lựa
chọn, 8,2% tập rỗng; lộ một nửa tập hiệu chuẩn coverage còn 81,1% (số
liệu tác giả công bố, chưa tự tái lập ở đây).

Module này cô lập cơ chế bằng mô hình tổng hợp có oracle giải tích:

- **Classifier tổng hợp**: ``K`` lớp, logit lớp đúng ``mu + N(0, sigma)``,
  logit lớp sai ``N(0, sigma)``, softmax. Ghi nhớ (memorization) cộng
  ``boost`` vào logit lớp đúng *chỉ cho ví dụ hiệu chuẩn bị lộ* — đúng
  bản chất "model đã thấy ví dụ này kèm đáp án". Score LAC là
  ``s = 1 - p_true``; tập dự báo ``{y : 1 - p_y <= q}`` với ``q`` là
  quantile conformal hạng ``ceil((n+1)(1-alpha))``.
- **Bất biến then chốt**: conformal bất biến dưới mọi biến đổi đơn điệu
  áp dụng cho *cả* hiệu chuẩn lẫn test (model giỏi lên thật cho mọi
  người thì coverage giữ nguyên, tập chỉ nhỏ đi). Lộ dữ liệu phá vỡ
  chính tính đối xứng đó: biến đổi chỉ áp dụng phía hiệu chuẩn.
- **Sàn coverage khi ghi nhớ hoàn hảo**: tỉ lệ lộ ``f``, ghi nhớ đẩy
  score của phần lộ về 0. Quantile mức ``1-alpha`` của hỗn hợp khi đó là
  quantile mức ``((1-alpha)-f)/(1-f)`` của phần sạch, nên coverage
  không thể xuống dưới ``max(0, ((1-alpha)-f)/(1-f))`` — và cũng không
  cứu được cao hơn sàn đó bằng cách ghi nhớ ít đi một chút khi đã bão
  hòa. Lộ một nửa ở alpha=0,1: sàn đúng 0,80 (paper đo 81,1%).
- **Mô hình thang giải tích**: score sạch ``F(s) = s^gamma`` trên [0,1],
  ghi nhớ co score theo hệ số ``1-m``. Coverage tiệm cận dạng đóng là
  max của hai chế độ: chưa bão hòa ``(1-alpha)/((1-f)+f(1-m)^-gamma)``
  và sàn bão hòa ``((1-alpha)-f)/(1-f)`` (khi quantile vượt ``1-m``,
  toàn bộ khối lộ nằm dưới quantile và ghi nhớ mạnh hơn không làm hại
  thêm) — kiểm chứng bằng mô phỏng và nghiệm số CDF hỗn hợp.
- **Thuốc chữa đối đầu**: lọc oracle (bỏ đúng phần lộ), lọc theo điểm
  nghi ngờ thành viên ``p_true`` (bỏ ví dụ "dễ bất thường" — nhưng ví
  dụ sạch dễ cũng bị bỏ oan, quantile phình lên), hệ số sửa ngưỡng khi
  biết/ước lượng sai mức ghi nhớ, bổ sung ví dụ hiệu chuẩn tươi (pha
  loãng phần lộ), và Mondrian theo lớp khi lộ tập trung một lớp (coverage
  biên che giấu sụp đổ của lớp bị lộ).

Mọi mô phỏng dùng ``random.Random(seed)`` tường minh, tái lập được.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass


# ---------------------------------------------------------------------------
# Lõi conformal
# ---------------------------------------------------------------------------


def conformal_quantile(scores: list[float], alpha: float) -> float:
    """Quantile split-conformal: phần tử hạng ceil((n+1)(1-alpha)).

    Hạng vượt quá n (alpha quá nhỏ so với n) trả ``inf`` — tập dự báo khi
    đó chứa mọi lớp, đúng bảo đảm hữu hạn mẫu.
    """
    if not scores:
        raise ValueError("scores rỗng")
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha phải thuộc (0, 1)")
    ordered = sorted(scores)
    k = math.ceil((len(ordered) + 1) * (1.0 - alpha))
    if k > len(ordered):
        return math.inf
    return ordered[k - 1]


def prediction_set(probs: list[float], q: float) -> list[int]:
    """Tập dự báo LAC ``{y : 1 - p_y <= q}``."""
    return [y for y, p in enumerate(probs) if 1.0 - p <= q]


def expected_coverage_clean(n: int, alpha: float) -> float:
    """Coverage kỳ vọng chính xác khi exchangeable và score không hòa.

    Hạng của score test trong n+1 score là đều, nên coverage kỳ vọng
    đúng ``ceil((n+1)(1-alpha)) / (n+1)`` — nằm trong
    ``[1-alpha, 1-alpha + 1/(n+1)]``.
    """
    if n <= 0:
        raise ValueError("n phải dương")
    k = math.ceil((n + 1) * (1.0 - alpha))
    return min(k, n + 1) / (n + 1)


def coverage_floor(leak_fraction: float, alpha: float) -> float:
    """Sàn coverage khi ghi nhớ hoàn hảo (score phần lộ -> 0).

    Quantile hỗn hợp mức ``1-alpha`` rơi vào phần sạch ở mức
    ``((1-alpha)-f)/(1-f)``; nếu ``f >= 1-alpha`` quantile nằm ngay
    trong khối score 0 và coverage sụp về 0.
    """
    if not 0.0 <= leak_fraction <= 1.0:
        raise ValueError("leak_fraction phải thuộc [0, 1]")
    if leak_fraction >= 1.0 - alpha:
        return 0.0
    return ((1.0 - alpha) - leak_fraction) / (1.0 - leak_fraction)


def power_model_coverage(
    leak_fraction: float, memorization: float, gamma: float, alpha: float
) -> float:
    """Coverage tiệm cận dạng đóng cho mô hình thang ``F(s) = s^gamma``.

    CDF hỗn hợp ``F_cal(s) = (1-f)s^gamma + f*min(1, (s/(1-m))^gamma)``.
    Hai chế độ: quantile còn nằm trong vùng phần lộ chưa bão hòa
    (``q <= 1-m``) cho coverage ``(1-alpha)/((1-f)+f(1-m)^-gamma)``;
    quantile vượt ``1-m`` thì toàn bộ khối lộ đã nằm dưới quantile và
    coverage chạm sàn ``((1-alpha)-f)/(1-f)``. Coverage thật là max của
    hai — chế độ nào cho quantile lớn hơn thì chế độ đó thắng.
    """
    if not 0.0 <= leak_fraction <= 1.0:
        raise ValueError("leak_fraction phải thuộc [0, 1]")
    if not 0.0 <= memorization < 1.0:
        raise ValueError("memorization phải thuộc [0, 1)")
    if gamma <= 0:
        raise ValueError("gamma phải dương")
    denom = (1.0 - leak_fraction) + leak_fraction * (1.0 - memorization) ** (-gamma)
    unsaturated = (1.0 - alpha) / denom
    return max(unsaturated, coverage_floor(leak_fraction, alpha))


# ---------------------------------------------------------------------------
# Classifier tổng hợp
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Example:
    """Một ví dụ: vector xác suất, lớp đúng luôn là 0 theo quy ước sinh."""

    probs: tuple[float, ...]
    label: int = 0

    @property
    def score(self) -> float:
        """Nonconformity LAC ``1 - p_true``."""
        return 1.0 - self.probs[self.label]


def make_example(
    rng: random.Random,
    mu: float = 1.2,
    sigma: float = 1.0,
    classes: int = 4,
    boost: float = 0.0,
    label: int = 0,
) -> Example:
    """Sinh một ví dụ; ``boost`` cộng vào logit lớp đúng (ghi nhớ)."""
    logits = [rng.gauss(0.0, sigma) for _ in range(classes)]
    logits[label] += mu + boost
    peak = max(logits)
    weights = [math.exp(x - peak) for x in logits]
    total = sum(weights)
    return Example(tuple(w / total for w in weights), label)


def make_calibration(
    rng: random.Random,
    n: int,
    leak_fraction: float = 0.0,
    boost: float = 0.0,
    mu: float = 1.2,
    sigma: float = 1.0,
    classes: int = 4,
) -> tuple[list[Example], list[bool]]:
    """Tập hiệu chuẩn kèm cờ lộ từng ví dụ (oracle cho thuốc chữa)."""
    examples: list[Example] = []
    leaked: list[bool] = []
    for _ in range(n):
        is_leaked = rng.random() < leak_fraction
        examples.append(
            make_example(rng, mu, sigma, classes, boost if is_leaked else 0.0)
        )
        leaked.append(is_leaked)
    return examples, leaked


@dataclass(frozen=True)
class Report:
    coverage: float
    mean_set_size: float
    empty_rate: float
    quantile: float


def evaluate(
    calibration: list[Example],
    rng: random.Random,
    n_test: int = 4000,
    alpha: float = 0.1,
    mu: float = 1.2,
    sigma: float = 1.0,
    classes: int = 4,
    test_boost: float = 0.0,
    quantile_override: float | None = None,
) -> Report:
    """Đo coverage/kích thước tập/rỗng trên test tươi (không lộ).

    ``test_boost`` mô phỏng model giỏi lên thật cho cả test (đối chứng
    bất biến); mặc định test không được ghi nhớ.
    """
    q = (
        quantile_override
        if quantile_override is not None
        else conformal_quantile([ex.score for ex in calibration], alpha)
    )
    covered = size = empty = 0
    for _ in range(n_test):
        ex = make_example(rng, mu, sigma, classes, test_boost)
        chosen = prediction_set(list(ex.probs), q)
        covered += ex.label in chosen
        size += len(chosen)
        empty += not chosen
    return Report(covered / n_test, size / n_test, empty / n_test, q)


# ---------------------------------------------------------------------------
# Thuốc chữa
# ---------------------------------------------------------------------------


def oracle_filter(
    calibration: list[Example], leaked: list[bool]
) -> list[Example]:
    """Bỏ đúng các ví dụ bị lộ (cần biết sự thật — trần của mọi bộ lọc)."""
    return [ex for ex, lk in zip(calibration, leaked) if not lk]


def membership_filter(
    calibration: list[Example], drop_fraction: float
) -> list[Example]:
    """Bỏ ``drop_fraction`` ví dụ nghi ngờ nhất theo ``p_true`` cao nhất.

    Ví dụ bị ghi nhớ có ``p_true`` cao bất thường, nhưng ví dụ sạch dễ
    cũng vậy — bộ lọc không phân biệt được hai nhóm, và việc cắt đuôi
    score thấp làm quantile của phần còn lại phình lên.
    """
    if not 0.0 <= drop_fraction < 1.0:
        raise ValueError("drop_fraction phải thuộc [0, 1)")
    keep = len(calibration) - int(round(drop_fraction * len(calibration)))
    ordered = sorted(calibration, key=lambda ex: ex.probs[ex.label])
    return ordered[:keep]


def corrected_quantile(
    calibration: list[Example],
    alpha: float,
    leak_fraction: float,
    memorization: float,
    gamma: float,
) -> float:
    """Ngưỡng sửa bằng hệ số suy từ mô hình thang.

    Trong mô hình thang, ``q_leaked^gamma`` đúng bằng coverage thật
    (:func:`power_model_coverage`) còn ``q_clean^gamma = 1-alpha``, nên
    hệ số sửa là ``((1-alpha)/coverage)^(1/gamma)``. Cần biết đúng
    ``f``, ``m``, ``gamma`` — ước lượng thấp mức ghi nhớ thì sửa thiếu.
    """
    q = conformal_quantile([ex.score for ex in calibration], alpha)
    cov = power_model_coverage(leak_fraction, memorization, gamma, alpha)
    return q * ((1.0 - alpha) / cov) ** (1.0 / gamma)


def add_fresh(
    calibration: list[Example],
    rng: random.Random,
    n_fresh: int,
    mu: float = 1.2,
    sigma: float = 1.0,
    classes: int = 4,
) -> list[Example]:
    """Bổ sung ví dụ hiệu chuẩn tươi (không lộ) để pha loãng phần lộ."""
    fresh = [make_example(rng, mu, sigma, classes) for _ in range(n_fresh)]
    return calibration + fresh


# ---------------------------------------------------------------------------
# Mondrian: lộ tập trung một lớp
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MondrianReport:
    marginal_coverage: float
    per_class_coverage: tuple[float, ...]
    mean_set_size: float


def mondrian_evaluate(
    rng: random.Random,
    n_per_class: int = 500,
    classes: int = 4,
    leaked_class: int = 0,
    boost: float = 1.3,
    alpha: float = 0.1,
    n_test_per_class: int = 2000,
    mu: float = 1.2,
    sigma: float = 1.0,
) -> MondrianReport:
    """Hiệu chuẩn Mondrian theo lớp, chỉ một lớp bị lộ toàn bộ.

    Coverage biên là trung bình các lớp nên sụp đổ của lớp bị lộ bị pha
    loãng ``classes`` lần — con số tổng trông gần như ổn trong khi lớp
    đó mất bảo đảm gần như hoàn toàn.
    """
    quantiles: list[float] = []
    for c in range(classes):
        scores = [
            make_example(rng, mu, sigma, classes, boost if c == leaked_class else 0.0, label=c).score
            for _ in range(n_per_class)
        ]
        quantiles.append(conformal_quantile(scores, alpha))
    per_class: list[float] = []
    total_size = 0
    for c in range(classes):
        covered = 0
        for _ in range(n_test_per_class):
            ex = make_example(rng, mu, sigma, classes, label=c)
            # Tập Mondrian dùng ngưỡng của lớp ứng viên: y vào tập nếu
            # 1 - p_y <= q_y.
            chosen = [
                y for y in range(classes) if 1.0 - ex.probs[y] <= quantiles[y]
            ]
            covered += ex.label in chosen
            total_size += len(chosen)
        per_class.append(covered / n_test_per_class)
    return MondrianReport(
        sum(per_class) / classes,
        tuple(per_class),
        total_size / (classes * n_test_per_class),
    )
