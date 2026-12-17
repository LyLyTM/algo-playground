"""Ảo ảnh định tuyến LLM (routing mirage, mô phỏng arXiv:2612.26120).

Paper "Why LLM Routing Is Hard" (Lucas Fievet, nộp 2026-12-16) chỉ ra ba
rào cản thống kê khi học bộ định tuyến (router) giữa các mô hình ngôn ngữ,
đo bằng đánh giá lặp lại trên SWE-bench Verified, Terminal-Bench 2.0 và
SuperGPQA:

1. **Chuyên biệt hóa biểu kiến (apparent).** Hai mô hình giống hệt nhau,
   cùng xác suất thành công p=0,5, đánh giá độc lập 10 lần mỗi mô hình mỗi
   task, cho kỳ vọng "lợi ích định tuyến biểu kiến" 8,81 điểm phần trăm dù
   lợi ích thật bằng 0. Đo lại bằng mẫu độc lập thì lợi ích teo lại nhiều.
2. **Chuyên biệt hóa nhận diện được (identifiable).** Thêm mô hình có thể
   làm định tuyến tệ đi dưới ngân sách đánh giá hữu hạn; các so sánh khó
   nhất (gap nhỏ) thường ít hệ quả nhất. Phân bổ đánh giá tối ưu cho regret
   chỉ thắng phân bổ đều một cách khiêm tốn trong thí nghiệm của paper.
3. **Chuyên biệt hóa học được (learnable).** Biết mô hình nào thắng từng
   task không đảm bảo dự đoán được từ request đến: 0/4 router dựa trên văn
   bản thắng lựa chọn tĩnh (static selection) trên 58 task held-out, dù
   lợi ích same-task dương.

Bản mô phỏng này không tái lập thí nghiệm benchmark; nó dựng các oracle
chính xác (liệt kê phân phối nhị thức, không Monte Carlo khi tránh được)
cho cả ba rào cản:

- ``expected_max_score`` / ``mirage_gain``: E[max_i s_i]/r cho M mô hình
  (giống hệt hoặc khác p_i), mỗi mô hình r lần đánh giá Bernoulli(p_i).
  Kiểm chứng con số 8,81 điểm % của paper bằng cả float lẫn Fraction.
- ``selection_value``: giá trị thật kỳ vọng E[p_{argmax s_i}] khi chọn mô
  hình theo điểm mẫu (hòa phá ngẫu nhiên đều, tính chính xác bằng tích
  phân đa thức) — đây là cái router same-task thật sự thu về, đối chứng
  với điểm biểu kiến E[max s_i]/r.
- ``wrong_pick_prob`` / ``pair_regret``: xác suất chọn sai và regret kỳ
  vọng của một cặp mô hình theo phân bổ ngân sách (r1, r2).
- ``recoverable_gain``: router nhận diện loại task đúng với xác suất q
  thì thu về đúng (2q-1) phần lợi ích oracle — q=0,5 (đoán mò) thu 0
  bất kể chuyên biệt hóa thật lớn đến đâu.
- ``simulate_tasks``: ma trận p theo task, ước lượng apparent / fresh /
  split-half / noise-corrected trên cùng một ngân sách, để thấy ước lượng
  nào không chệch và ước lượng nào sửa quá tay.

Giới hạn: thành công Bernoulli độc lập theo lần đánh giá (paper có tương
quan theo task/seed mà mô hình này bỏ qua), một task một vector p cố định,
router same-task chọn argmax điểm mẫu chứ không học từ đặc trưng ngoài
mô hình q trừu tượng.
"""

from __future__ import annotations

import math
import random
from fractions import Fraction


# --------------------------------------------------------------------------
# Phân phối nhị thức ổn định số học
# --------------------------------------------------------------------------

def binom_pmf(r: int, p: float) -> list[float]:
    """PMF của Bin(r, p) qua lgamma, không tràn số ở r lớn."""
    if r < 0:
        raise ValueError("r phải >= 0")
    if not 0.0 <= p <= 1.0:
        raise ValueError("p phải trong [0, 1]")
    if p == 0.0:
        return [1.0] + [0.0] * r
    if p == 1.0:
        return [0.0] * r + [1.0]
    logp, logq = math.log(p), math.log1p(-p)
    lg = math.lgamma(r + 1)
    return [
        math.exp(lg - math.lgamma(k + 1) - math.lgamma(r - k + 1)
                 + k * logp + (r - k) * logq)
        for k in range(r + 1)
    ]


def binom_cdf(r: int, p: float) -> list[float]:
    """CDF F(k) = P(Bin(r, p) <= k) cho k = 0..r."""
    out, s = [], 0.0
    for x in binom_pmf(r, p):
        s += x
        out.append(min(s, 1.0))
    out[-1] = 1.0
    return out


# --------------------------------------------------------------------------
# Rào cản 1: chuyên biệt hóa biểu kiến
# --------------------------------------------------------------------------

def expected_max_score(ps: list[float], r: int) -> float:
    """E[max_i s_i] / r chính xác, s_i ~ Bin(r, p_i) độc lập.

    E[max] = sum_{k>=1} P(max >= k) = sum_{k>=1} (1 - prod_i F_i(k-1)).
    """
    if not ps:
        raise ValueError("cần ít nhất một mô hình")
    if r <= 0:
        raise ValueError("r phải dương")
    cdfs = [binom_cdf(r, p) for p in ps]
    total = 0.0
    for k in range(1, r + 1):
        prod = 1.0
        for F in cdfs:
            prod *= F[k - 1]
        total += 1.0 - prod
    return total / r


def mirage_gain(p: float, r: int, m: int) -> float:
    """Lợi ích biểu kiến của m mô hình giống hệt p: E[max]/r - p.

    Lợi ích thật bằng 0 theo cấu trúc; toàn bộ con số này là ảo ảnh.
    Paper: p=0,5, r=10, m=2 cho 0,0881 (8,81 điểm phần trăm).
    """
    if m < 1:
        raise ValueError("m phải >= 1")
    return expected_max_score([p] * m, r) - p


def mirage_gain_exact_half(r: int, m: int) -> Fraction:
    """mirage_gain(1/2, r, m) dạng phân số chính xác tuyệt đối."""
    cdf, s = [], Fraction(0)
    for k in range(r + 1):
        s += Fraction(math.comb(r, k), 2 ** r)
        cdf.append(s)
    emax = sum(1 - cdf[k - 1] ** m for k in range(1, r + 1))
    return emax / r - Fraction(1, 2)


def mirage_asymptotic(p: float, r: int) -> float:
    """Tiệm cận m=2: E|X-Y|/(2r) ~ sqrt(p(1-p)/(pi r)), X,Y ~ Bin(r, p)."""
    return math.sqrt(p * (1.0 - p) / (math.pi * r))


# --------------------------------------------------------------------------
# Giá trị thật của việc chọn theo điểm mẫu (winner's curse)
# --------------------------------------------------------------------------

def _poly_mul(a: list[float], b: list[float]) -> list[float]:
    out = [0.0] * (len(a) + len(b) - 1)
    for i, x in enumerate(a):
        for j, y in enumerate(b):
            out[i + j] += x * y
    return out


def selection_probs(ps: list[float], r: int) -> list[float]:
    """P(mô hình i được chọn) khi chọn argmax s_i, hòa phá ngẫu nhiên đều.

    P(chọn i | s_i = k) = E[ 1{s_j <= k mọi j} / (1 + #{j: s_j = k}) ]
    = integral_0^1 prod_{j != i} (F_j(k-1) + t * f_j(k)) dt
    (đẳng thức 1/(1+n) = integral_0^1 t^n dt). Đa thức theo t nhân trực
    tiếp rồi tích phân từng hạng tử — chính xác, không Monte Carlo.
    """
    if not ps:
        raise ValueError("cần ít nhất một mô hình")
    pmfs = [binom_pmf(r, p) for p in ps]
    cdfs = [binom_cdf(r, p) for p in ps]
    probs = []
    for i in range(len(ps)):
        total = 0.0
        for k in range(r + 1):
            if pmfs[i][k] == 0.0:
                continue
            poly = [1.0]
            for j in range(len(ps)):
                if j == i:
                    continue
                below = cdfs[j][k - 1] if k > 0 else 0.0
                poly = _poly_mul(poly, [below, pmfs[j][k]])
            integral = sum(c / (d + 1) for d, c in enumerate(poly))
            total += pmfs[i][k] * integral
        probs.append(total)
    return probs


def selection_value(ps: list[float], r: int) -> float:
    """E[p của mô hình được chọn theo điểm mẫu] — giá trị thật thu về."""
    return sum(prob * p for prob, p in zip(selection_probs(ps, r), ps))


def apparent_vs_true(ps: list[float], r: int) -> dict:
    """Đối chiếu biểu kiến vs thật cho một task với vector p cho trước.

    Mốc so sánh là mô hình tốt nhất thật của task (max p_i), nên
    true_gain <= 0 chính là âm regret chọn mẫu; lợi ích so với lựa
    chọn tĩnh xuyên task phải trừ mốc tĩnh của bài toán cụ thể.
    """
    static = max(ps)
    apparent = expected_max_score(ps, r)
    true = selection_value(ps, r)
    return {
        "best_true": static,
        "apparent_score": apparent,
        "apparent_gain": apparent - static,
        "true_value": true,
        "true_gain": true - static,
        "inflation": apparent - true,
    }


# --------------------------------------------------------------------------
# Rào cản 2: nhận diện — chọn sai, regret, phân bổ ngân sách
# --------------------------------------------------------------------------

def wrong_pick_prob(p1: float, p2: float, r1: int, r2: int) -> float:
    """P(chọn mô hình tệ hơn) khi so s1/r1 với s2/r2, hòa tính 1/2.

    Giả định p1 >= p2 (mô hình 1 tốt hơn hoặc bằng); liệt kê chính xác.
    """
    f1, f2 = binom_pmf(r1, p1), binom_pmf(r2, p2)
    cdf2 = binom_cdf(r2, p2)
    w = 0.0
    for a in range(r1 + 1):
        if f1[a] == 0.0:
            continue
        # b/r2 > a/r1  <=>  b > a*r2/r1; hòa khi b*r1 == a*r2.
        num = a * r2
        floor_b = num // r1
        w += f1[a] * (1.0 - cdf2[floor_b])
        if num % r1 == 0 and floor_b <= r2:
            w += 0.5 * f1[a] * f2[floor_b]
    return w


def pair_regret(p1: float, p2: float, r1: int, r2: int) -> float:
    """Regret kỳ vọng của việc chọn giữa hai mô hình: gap * P(chọn sai)."""
    return abs(p1 - p2) * wrong_pick_prob(max(p1, p2), min(p1, p2), r1, r2)


def best_split(p1: float, p2: float, budget: int) -> tuple[int, float]:
    """Phân bổ (r1, budget-r1) tối thiểu regret, liệt kê mọi cách chia.

    Trả (r1 tối ưu, regret tối ưu). r1 chạy 1..budget-1.
    """
    best_r1, best = None, math.inf
    for r1 in range(1, budget):
        reg = pair_regret(p1, p2, r1, budget - r1)
        if reg < best:
            best_r1, best = r1, reg
    return best_r1, best


def evals_needed(p1: float, p2: float, target: float = 0.05,
                 r_max: int = 200_000) -> int:
    """r mỗi mô hình nhỏ nhất để P(chọn sai) <= target (chia đều).

    Tìm kiếm nhị phân trên r; P(chọn sai) giảm đơn điệu theo r khi
    p1 != p2 (kiểm chứng thực nghiệm trong test ở vùng dùng).
    """
    if p1 == p2:
        raise ValueError("p1 == p2 thì P(chọn sai) = 1/2 mọi r")
    lo, hi = 1, r_max
    if wrong_pick_prob(max(p1, p2), min(p1, p2), hi, hi) > target:
        raise ValueError("r_max chưa đủ")
    while lo < hi:
        mid = (lo + hi) // 2
        if wrong_pick_prob(max(p1, p2), min(p1, p2), mid, mid) <= target:
            hi = mid
        else:
            lo = mid + 1
    return lo


# --------------------------------------------------------------------------
# Rào cản 3: học được — nhận diện loại task với xác suất q
# --------------------------------------------------------------------------

def recoverable_gain(d: float, q: float) -> float:
    """Lợi ích thu về khi hai loại task đối xứng p = 0,5 +- d.

    Static = 0,5, oracle biết loại task thu 0,5 + d. Router đoán loại
    đúng với xác suất q thu q(0,5+d) + (1-q)(0,5-d) = 0,5 + (2q-1)d,
    nên lợi ích thu về là (2q-1)d: q=0,5 thu đúng 0, q=1 thu trọn d.
    """
    if not 0.0 <= q <= 1.0:
        raise ValueError("q phải trong [0, 1]")
    return (2.0 * q - 1.0) * d


def recognition_needed(d: float, frac: float) -> float:
    """q cần để thu về frac phần lợi ích oracle d: q = (1+frac)/2."""
    if d <= 0:
        raise ValueError("d phải dương")
    return (1.0 + frac) / 2.0


# --------------------------------------------------------------------------
# Mô phỏng ma trận task: bốn ước lượng lợi ích trên cùng ngân sách
# --------------------------------------------------------------------------

def simulate_tasks(d: float, r: int, n_tasks: int, seed: int = 7) -> dict:
    """Hai loại task đối xứng (0,5+d, 0,5-d) và đảo ngược, static = 0,5.

    Bốn ước lượng lợi ích định tuyến (đều trừ static 0,5):
    - apparent: max điểm mẫu trên chính mẫu chọn (chệch lên — ảo ảnh).
    - fresh: chọn trên mẫu A, đo lại trên mẫu độc lập B cùng cỡ r
      (không chệch cho giá trị thật của chính sách chọn đó).
    - split: chọn trên nửa đầu, đo trên nửa sau của cùng ngân sách r
      (không chệch nhưng chính sách chọn yếu hơn vì chỉ dùng r/2).
    - corrected: apparent trừ mirage kỳ vọng tại p trung bình quan sát
      (noise correction kiểu paper; xem benchmark để thấy sửa quá tay
      khi chuyên biệt hóa thật lớn, vì lạm phát thật nhỏ hơn mirage null).
    """
    if r < 2 or r % 2:
        raise ValueError("r phải chẵn và >= 2 cho split-half")
    rng = random.Random(seed)
    half = r // 2
    sums = {"apparent": 0.0, "fresh": 0.0, "split": 0.0, "corrected": 0.0}
    for t in range(n_tasks):
        ps = (0.5 + d, 0.5 - d) if t % 2 == 0 else (0.5 - d, 0.5 + d)
        s = [sum(rng.random() < p for _ in range(r)) for p in ps]
        w = 0 if s[0] > s[1] else 1 if s[1] > s[0] else rng.randrange(2)
        sums["apparent"] += max(s) / r
        sums["fresh"] += sum(rng.random() < ps[w] for _ in range(r)) / r
        s1 = [sum(rng.random() < p for _ in range(half)) for p in ps]
        w1 = 0 if s1[0] > s1[1] else 1 if s1[1] > s1[0] else rng.randrange(2)
        sums["split"] += sum(rng.random() < ps[w1] for _ in range(half)) / half
        pbar = sum(s) / (2 * r)
        sums["corrected"] += max(s) / r - mirage_gain(pbar, r, 2)
    return {k: v / n_tasks - 0.5 for k, v in sums.items()}
