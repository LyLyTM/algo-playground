"""Phân rã likelihood: format / confidence / bias / knowledge.

Mô phỏng ý tưởng của "What Is in a Likelihood?" (arXiv:2612.25787): NLL của
đáp án đúng y tách chính xác thành bốn hạng tử

    -log p(y) = -log p(C)                                  (format)
              + [log q_tau(y) - log q_1(y)]                (confidence)
              + [log q_{tau,b}(y) - log q_tau(y)]          (option bias)
              - log q_{tau,b}(y)                           (knowledge)

trong đó C là tập token hợp lệ (các lựa chọn), q_1 là p giới hạn và chuẩn
hóa lại trên C, q_tau(i) ∝ q_1(i)^(1/tau) là bản temper, và
q_{tau,b}(i) ∝ q_tau(i)·exp(b_i) là bản cộng bias theo lựa chọn. Đẳng thức
đúng với MỌI tau > 0 và mọi b — nó là phép khử telescoping, không phải một
ước lượng. Hệ quả hai mặt mà module này đo:

- Mặt sáng: kỳ vọng hạng tử knowledge dưới phân phối đáp án thật h bằng
  H(h) + D_KL(h || q_{tau,b}), nên sau khi hiệu chuẩn (tau, b) đúng, hạng tử
  knowledge so sánh được "kiến thức" giữa các model mà không bị format mass
  p(C) hay độ tự tin (temperature) hay bias vị trí làm lệch thứ hạng.
- Mặt tối: vì đẳng thức đúng với mọi (tau, b), cách chia giữa confidence /
  bias / knowledge KHÔNG duy nhất nếu không có giao thức hiệu chuẩn cố định:
  quét tau từ nhỏ tới lớn chuyển gần như toàn bộ NLL từ knowledge sang
  confidence mà tổng không đổi một ly. "Knowledge chiếm x% likelihood" chỉ
  có nghĩa kèm giao thức chọn (tau, b). Thêm nữa, b có K tham số nên hiệu
  chuẩn bias trên ít mẫu overfit, và hiệu chuẩn trên phân phối lệch (shift)
  có thể làm knowledge tệ hơn không hiệu chuẩn.

Mọi thứ liệt kê chính xác trên vocab đồ chơi; không Monte Carlo trừ chỗ ghi rõ.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass


# --------------------------------------------------------------------------
# Phân phối cơ bản
# --------------------------------------------------------------------------

def normalize(weights):
    s = sum(weights)
    if s <= 0:
        raise ValueError("tổng trọng số phải dương")
    return [w / s for w in weights]


def entropy(h):
    return -sum(x * math.log(x) for x in h if x > 0)


def kl(h, q):
    out = 0.0
    for a, b in zip(h, q):
        if a > 0:
            if b <= 0:
                return math.inf
            out += a * math.log(a / b)
    return out


def cross_entropy(h, q):
    return entropy(h) + kl(h, q)


def restrict(p, options):
    """q_1: p giới hạn trên tập lựa chọn C rồi chuẩn hóa lại."""
    mass = sum(p[i] for i in options)
    if mass <= 0:
        raise ValueError("p(C) = 0: không định nghĩa được q_1")
    return [p[i] / mass for i in options], mass


def temper(q, tau):
    """q_tau(i) ∝ q(i)^(1/tau). tau>1 làm phẳng, tau<1 làm sắc."""
    if tau <= 0:
        raise ValueError("tau phải dương")
    # Tính trong không gian log: x^(1/tau) underflow về 0 hết khi tau rất nhỏ.
    logs = [math.log(x) / tau if x > 0 else -math.inf for x in q]
    m = max(logs)
    return normalize([math.exp(v - m) if v > -math.inf else 0.0 for v in logs])


def apply_bias(q, b):
    """q_b(i) ∝ q(i)·exp(b_i). Cộng hằng số vào mọi b_i không đổi kết quả."""
    if len(b) != len(q):
        raise ValueError("b phải cùng độ dài với q")
    m = max(b)
    return normalize([x * math.exp(bi - m) for x, bi in zip(q, b)])


def calibrate(q1, tau, b):
    """q_{tau,b}: temper rồi cộng bias."""
    return apply_bias(temper(q1, tau), b)


# --------------------------------------------------------------------------
# Phân rã
# --------------------------------------------------------------------------

@dataclass
class Decomposition:
    format: float      # -log p(C) >= 0
    confidence: float  # log q_tau(y) - log q_1(y), dấu tùy ý
    bias: float        # log q_{tau,b}(y) - log q_tau(y), dấu tùy ý
    knowledge: float   # -log q_{tau,b}(y) >= 0
    total: float       # -log p(y)

    @property
    def parts_sum(self):
        return self.format + self.confidence + self.bias + self.knowledge


def decompose(p, options, y_pos, tau=1.0, b=None):
    """Phân rã -log p(y); y_pos là vị trí của đáp án đúng trong options."""
    q1, mass = restrict(p, options)
    k = len(options)
    if b is None:
        b = [0.0] * k
    q_tau = temper(q1, tau)
    q_tb = apply_bias(q_tau, b)
    y = options[y_pos]
    return Decomposition(
        format=-math.log(mass),
        confidence=math.log(q_tau[y_pos]) - math.log(q1[y_pos]),
        bias=math.log(q_tb[y_pos]) - math.log(q_tau[y_pos]),
        knowledge=-math.log(q_tb[y_pos]),
        total=-math.log(p[y]),
    )


def expected_decomposition(h, p, options, tau=1.0, b=None):
    """Kỳ vọng bốn hạng tử khi y ~ h trên các lựa chọn (liệt kê chính xác)."""
    q1, mass = restrict(p, options)
    k = len(options)
    if b is None:
        b = [0.0] * k
    q_tau = temper(q1, tau)
    q_tb = apply_bias(q_tau, b)
    fmt = -math.log(mass)
    conf = sum(h[i] * (math.log(q_tau[i]) - math.log(q1[i])) for i in range(k))
    bias = sum(h[i] * (math.log(q_tb[i]) - math.log(q_tau[i])) for i in range(k))
    know = cross_entropy(h, q_tb)
    total = fmt + cross_entropy(h, q1)
    return Decomposition(fmt, conf, bias, know, total)


# --------------------------------------------------------------------------
# Model đồ chơi: kiến thức h bị bóp méo bởi alpha (confidence), bias vị trí,
# và format mass p(C) < 1.
# --------------------------------------------------------------------------

@dataclass
class ToyModel:
    h: list          # phân phối đáp án thật trên K lựa chọn
    g: list          # niềm tin nền của model; q_{tau,b} hiệu chuẩn đúng = g
    q1: list         # phân phối model trên lựa chọn sau chuẩn hóa (q_1)
    format_mass: float  # p(C)
    alpha: float     # q1 ∝ h^alpha · exp(bias_true); alpha>1 = quá tự tin
    bias_true: list

    def full_p(self, vocab_extra=8):
        """p trên vocab = K lựa chọn + vocab_extra token ngoài format.

        Khối lượng ngoài format chia đều; chỉ p(C) và q_1 mới quan trọng.
        """
        k = len(self.h)
        p = [self.format_mass * x for x in self.q1]
        rest = (1.0 - self.format_mass) / vocab_extra
        return p + [rest] * vocab_extra, list(range(k))


def make_model(h, format_mass=0.5, alpha=1.0, bias_true=None, g=None):
    """q_1 ∝ g^alpha · exp(bias_true); g mặc định = h (kiến thức hoàn hảo).

    Phần lệch g so với h là phần KHÔNG gỡ được bằng (tau, b): knowledge sau
    hiệu chuẩn đúng = H(h) + D_KL(h || g). alpha/bias/format đều gỡ được.
    """
    k = len(h)
    if bias_true is None:
        bias_true = [0.0] * k
    if g is None:
        g = list(h)
    q1 = normalize([g[i] ** alpha * math.exp(bias_true[i]) for i in range(k)])
    return ToyModel(list(h), list(g), q1, format_mass, alpha, list(bias_true))


def true_calibration(model):
    """(tau, b) khôi phục đúng g từ q_1: tau=alpha, b=-bias_true/alpha."""
    return model.alpha, [-x / model.alpha for x in model.bias_true]


# --------------------------------------------------------------------------
# Hiệu chuẩn từ mẫu: fit tau (1 tham số) và/hoặc b (K tham số)
# --------------------------------------------------------------------------

def _nll_counts(counts, q):
    n = sum(counts)
    return -sum(c * math.log(q[i]) for i, c in enumerate(counts) if c > 0) / n


def fit_tau(counts, q1, lo=0.05, hi=20.0, iters=200):
    """Tìm tau cực tiểu NLL của q_tau trên counts (golden-section trên log tau)."""
    def f(log_tau):
        return _nll_counts(counts, temper(q1, math.exp(log_tau)))

    a, bb = math.log(lo), math.log(hi)
    gr = (math.sqrt(5) - 1) / 2
    c = bb - gr * (bb - a)
    d = a + gr * (bb - a)
    for _ in range(iters):
        if f(c) < f(d):
            bb, d = d, c
            c = bb - gr * (bb - a)
        else:
            a, c = c, d
            d = a + gr * (bb - a)
    return math.exp((a + bb) / 2)


def fit_bias(counts, q_tau, prior=0.0):
    """b dạng đóng: q_{tau,b} = phân phối thực nghiệm (có làm trơn prior).

    b_i = log h_hat_i - log q_tau_i, với h_hat là tần suất + prior đều.
    prior=0 và một lựa chọn không xuất hiện => b_i = -inf (q=0): overfit cực đoan.
    """
    k = len(counts)
    n = sum(counts)
    h_hat = [(c + prior / k) / (n + prior) for c in counts]
    return [
        (math.log(h_hat[i]) - math.log(q_tau[i])) if h_hat[i] > 0 else -math.inf
        for i in range(k)
    ]


def sample_counts(h, n, seed=0):
    rng = random.Random(seed)
    counts = [0] * len(h)
    cum = []
    s = 0.0
    for x in h:
        s += x
        cum.append(s)
    for _ in range(n):
        u = rng.random()
        for i, c in enumerate(cum):
            if u <= c:
                counts[i] += 1
                break
    return counts


# --------------------------------------------------------------------------
# Xếp hạng nhiều model / nhiều domain
# --------------------------------------------------------------------------

def raw_nll(model):
    """E[-log p(y)]: format + cross-entropy của q_1."""
    return -math.log(model.format_mass) + cross_entropy(model.h, model.q1)


def knowledge_nll(model, tau=None, b=None):
    """E[-log q_{tau,b}(y)]; mặc định hiệu chuẩn đúng (tau,b) đã tiêm."""
    if tau is None or b is None:
        tau, b = true_calibration(model)
    return cross_entropy(model.h, calibrate(model.q1, tau, b))


def ranking_reversals(models):
    """Số cặp (i,j) mà thứ hạng raw NLL ngược thứ hạng knowledge NLL."""
    raw = [raw_nll(m) for m in models]
    know = [knowledge_nll(m) for m in models]
    rev = 0
    pairs = 0
    for i in range(len(models)):
        for j in range(i + 1, len(models)):
            pairs += 1
            if (raw[i] - raw[j]) * (know[i] - know[j]) < 0:
                rev += 1
    return rev, pairs


def domain_wins(models_per_domain):
    """Đếm domain mỗi model thắng theo raw và theo knowledge.

    models_per_domain[d] = danh sách model (cùng thứ tự) ở domain d.
    Trả (raw_wins, know_wins) theo chỉ số model.
    """
    m = len(models_per_domain[0])
    raw_wins = [0] * m
    know_wins = [0] * m
    for models in models_per_domain:
        raw = [raw_nll(x) for x in models]
        know = [knowledge_nll(x) for x in models]
        raw_wins[min(range(m), key=lambda i: raw[i])] += 1
        know_wins[min(range(m), key=lambda i: know[i])] += 1
    return raw_wins, know_wins


# --------------------------------------------------------------------------
# Hiệu chuẩn CHUNG qua nhiều prompt (giao thức của paper): tau và b dùng
# chung cho mọi câu hỏi. Đây là điểm sống còn: b riêng từng prompt có K
# tham số cho K lựa chọn nên hấp thụ toàn bộ knowledge (xem benchmark).
# --------------------------------------------------------------------------

def shared_nll(prompts, tau, b):
    """NLL trung bình của q_{tau,b} trên prompts = [(counts, q1), ...]."""
    total = 0.0
    n = 0
    for counts, q1 in prompts:
        q = calibrate(q1, tau, b)
        total += sum(c * -math.log(q[i]) for i, c in enumerate(counts) if c > 0)
        n += sum(counts)
    return total / n


def fit_shared_tau(prompts, b=None, lo=0.05, hi=20.0, iters=120):
    k = len(prompts[0][1])
    if b is None:
        b = [0.0] * k

    def f(log_tau):
        return shared_nll(prompts, math.exp(log_tau), b)

    a, bb = math.log(lo), math.log(hi)
    gr = (math.sqrt(5) - 1) / 2
    c = bb - gr * (bb - a)
    d = a + gr * (bb - a)
    for _ in range(iters):
        if f(c) < f(d):
            bb, d = d, c
            c = bb - gr * (bb - a)
        else:
            a, c = c, d
            d = a + gr * (bb - a)
    return math.exp((a + bb) / 2)


def fit_shared_bias(prompts, tau, prior_strength=0.0, iters=300, lr=0.5):
    """Fit b chung bằng gradient descent trên NLL (+ phạt L2 prior_strength).

    Gradient: trung bình trên prompt của (q_{tau,b} - tần suất thực nghiệm),
    trọng số theo số mẫu. b xác định tới hằng số cộng; chuẩn hóa mean 0.
    """
    k = len(prompts[0][1])
    b = [0.0] * k
    n_total = sum(sum(c) for c, _ in prompts)
    for _ in range(iters):
        grad = [prior_strength * x for x in b]
        for counts, q1 in prompts:
            q = calibrate(q1, tau, b)
            for i in range(k):
                grad[i] += counts[i] * 0 + (q[i] * sum(counts) - counts[i]) / n_total
        step = lr
        b = [x - step * g for x, g in zip(b, grad)]
        mean_b = sum(b) / k
        b = [x - mean_b for x in b]
    return b


def fit_shared(prompts, rounds=6, prior_strength=0.0):
    """Luân phiên fit tau và b chung; trả (tau, b)."""
    k = len(prompts[0][1])
    b = [0.0] * k
    tau = 1.0
    for _ in range(rounds):
        tau = fit_shared_tau(prompts, b)
        b = fit_shared_bias(prompts, tau, prior_strength=prior_strength)
    tau = fit_shared_tau(prompts, b)
    return tau, b
