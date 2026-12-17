"""Lấy mẫu trong không gian trọng số (weight-space sampling).

Nguồn cảm hứng: Sampling a Language Model by Perturbing Its Weights
(arXiv:2612.27227, nộp 2026-12-16). Thay vì cố định trọng số rồi lấy
mẫu token theo nhiệt độ, cộng nhiễu Gaussian đẳng hướng có thang tương
đối theo RMS từng tensor vào trọng số, rút một "model lân cận" rồi giải
mã greedy top-1 suốt chuỗi; phân phối top-1 là tần suất mỗi token thắng
trên quần thể model nhiễu. Tác giả báo phân phối top-1 khớp gần phân
phối token ở một nhiệt độ tương ứng (nhiễu lớn khớp nhiệt độ cao hơn),
JSD trung vị khớp tốt nhất 0,000-0,047 nat sau hiệu chỉnh thang nhiễu,
pass@16 chênh token-space tối đa 1,62 điểm % ở ba benchmark code/toán
trên OLMo-3-7B, Qwen3-8B hơn +3,54 điểm MBPP+ và +1,56 điểm
LiveCodeBench nhưng kém -6,02 điểm MathArena, và nhiễu chỉ lớp chuẩn
hóa (<0,01% tham số) khôi phục phần lớn biến thiên (số liệu tác giả
công bố, chưa tự tái lập ở đây).

Module cô lập cơ chế bằng LM đồ chơi tự hồi quy có oracle giải tích:

- **Model**: ngữ cảnh là token trước; ``h = tanh(A e_tok + b)``, chuẩn
  hóa RMS với gain từng chiều, ``logits = B (gain * h / rms(h)) + c``.
  Tensor: ``E, A, b, gain, B, c``. Ngữ cảnh hữu hạn (V token) nên chuỗi
  greedy của một model cố định cuối cùng tuần hoàn chu kỳ <= V.
- **Nhiễu trọng số**: mỗi tensor cộng ``N(0, (sigma * rms(tensor))^2)``
  từng phần tử (chế độ ``relative``), hoặc thang tuyệt đối chung
  (``absolute``). Có thể giới hạn nhiễu vào tập tensor con, ví dụ chỉ
  ``gain`` (lớp chuẩn hóa) như paper.
- **Oracle nhiễu logit**: nếu nhiễu cộng thẳng vào logits iid Gaussian
  thang ``s`` thì ``P(top-1 = i)`` có dạng đóng một chiều
  ``E_t[prod_{j != i} Phi(t + (z_i - z_j)/s)]`` tính bằng cầu phương;
  nhiễu Gumbel thang ``T`` cho đúng ``softmax(z/T)``. Hai họ này khác
  nhau ở đuôi: xác suất lật một khoảng cách ``gap`` là
  ``Phi(-gap/(s sqrt(2)))`` (siêu hàm mũ) so với tỉ lệ softmax
  ``exp(-gap/T)`` (hàm mũ) — nhiệt độ khớp ở khoảng cách nhỏ sẽ sai ở
  khoảng cách lớn.
- **Cố định vs rút lại**: một model nhiễu dùng cho cả chuỗi (chuỗi là
  hàm xác định của model, lỗi tương quan giữa các vị trí) so với rút
  nhiễu mới từng token (gần lấy mẫu token). Biên phân phối từng vị trí
  có thể khớp nhiệt độ trong khi phân phối chung của cả chuỗi thì
  không — đo bằng JSD chung trên vocab nhỏ liệt kê được và thông tin
  tương hỗ giữa hai vị trí.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field

TENSORS = ("E", "A", "b", "gain", "B", "c")


@dataclass
class Model:
    vocab: int
    dim: int
    hidden: int
    E: list  # vocab x dim
    A: list  # hidden x dim
    b: list  # hidden
    gain: list  # hidden
    B: list  # vocab x hidden
    c: list  # vocab
    _cache: dict = field(default_factory=dict, repr=False)

    def param_count(self, tensors=TENSORS) -> int:
        total = 0
        for name in tensors:
            t = getattr(self, name)
            if t and isinstance(t[0], list):
                total += sum(len(row) for row in t)
            else:
                total += len(t)
        return total


def make_model(seed=0, vocab=16, dim=12, hidden=24, logit_scale=1.6) -> Model:
    rng = random.Random(seed)
    E = [[rng.gauss(0.0, 1.0) for _ in range(dim)] for _ in range(vocab)]
    A = [[rng.gauss(0.0, 1.0 / math.sqrt(dim)) for _ in range(dim)]
         for _ in range(hidden)]
    b = [rng.gauss(0.0, 0.1) for _ in range(hidden)]
    gain = [1.0] * hidden
    B = [[rng.gauss(0.0, logit_scale / math.sqrt(hidden))
          for _ in range(hidden)] for _ in range(vocab)]
    c = [rng.gauss(0.0, 0.3) for _ in range(vocab)]
    return Model(vocab, dim, hidden, E, A, b, gain, B, c)


def logits(model: Model, token: int) -> list:
    cached = model._cache.get(token)
    if cached is not None:
        return cached
    e = model.E[token]
    h = []
    for row, bi in zip(model.A, model.b):
        s = bi
        for a, x in zip(row, e):
            s += a * x
        h.append(math.tanh(s))
    rms = math.sqrt(sum(x * x for x in h) / len(h)) or 1.0
    hn = [g * x / rms for g, x in zip(model.gain, h)]
    out = []
    for row, ci in zip(model.B, model.c):
        s = ci
        for w, x in zip(row, hn):
            s += w * x
        out.append(s)
    model._cache[token] = out
    return out


def argmax(xs) -> int:
    best = 0
    for i in range(1, len(xs)):
        if xs[i] > xs[best]:
            best = i
    return best


def greedy_sequence(model: Model, prompt: int, length: int) -> tuple:
    seq = []
    tok = prompt
    for _ in range(length):
        tok = argmax(logits(model, tok))
        seq.append(tok)
    return tuple(seq)


def _rms_flat(values) -> float:
    return math.sqrt(sum(v * v for v in values) / len(values))


def tensor_rms(model: Model, name: str) -> float:
    t = getattr(model, name)
    if t and isinstance(t[0], list):
        return _rms_flat([v for row in t for v in row])
    return _rms_flat(t)


def perturb(model: Model, sigma: float, rng: random.Random,
            tensors=TENSORS, mode: str = "relative") -> Model:
    """Bản sao model với nhiễu Gaussian cộng vào các tensor được chọn."""
    parts = {}
    for name in TENSORS:
        t = getattr(model, name)
        if name not in tensors or sigma == 0.0:
            parts[name] = [row[:] for row in t] if t and isinstance(t[0], list) else t[:]
            continue
        scale = sigma * tensor_rms(model, name) if mode == "relative" else sigma
        if t and isinstance(t[0], list):
            parts[name] = [[v + rng.gauss(0.0, scale) for v in row] for row in t]
        else:
            parts[name] = [v + rng.gauss(0.0, scale) for v in t]
    return Model(model.vocab, model.dim, model.hidden,
                 parts["E"], parts["A"], parts["b"], parts["gain"],
                 parts["B"], parts["c"])


def softmax(z, temperature: float = 1.0) -> list:
    m = max(z)
    exps = [math.exp((v - m) / temperature) for v in z]
    total = sum(exps)
    return [v / total for v in exps]


def sample_token(z, temperature: float, rng: random.Random) -> int:
    p = softmax(z, temperature)
    r = rng.random()
    acc = 0.0
    for i, pi in enumerate(p):
        acc += pi
        if r < acc:
            return i
    return len(p) - 1


def jsd(p, q) -> float:
    """Jensen-Shannon divergence (nat), 0 <= JSD <= ln 2."""
    total = 0.0
    for pi, qi in zip(p, q):
        mi = 0.5 * (pi + qi)
        if pi > 0.0:
            total += 0.5 * pi * math.log(pi / mi)
        if qi > 0.0:
            total += 0.5 * qi * math.log(qi / mi)
    return total


def entropy(p) -> float:
    return -sum(pi * math.log(pi) for pi in p if pi > 0.0)


def normal_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def gaussian_top1_exact(z, s: float) -> list:
    """P(argmax(z + s*eps) = i), eps iid N(0,1), cầu phương Simpson.

    P(i) = int phi(t) prod_{j != i} Phi(t + (z_i - z_j)/s) dt.
    """
    if s <= 0.0:
        out = [0.0] * len(z)
        out[argmax(z)] = 1.0
        return out
    lo, hi, n = -8.0, 8.0, 1600
    step = (hi - lo) / n
    out = []
    for i, zi in enumerate(z):
        gaps = [(zi - zj) / s for j, zj in enumerate(z) if j != i]
        total = 0.0
        for k in range(n + 1):
            t = lo + k * step
            w = 1.0 if k in (0, n) else (4.0 if k % 2 else 2.0)
            prod = math.exp(-0.5 * t * t) / math.sqrt(2.0 * math.pi)
            for g in gaps:
                prod *= normal_cdf(t + g)
                if prod == 0.0:
                    break
            total += w * prod
        out.append(total * step / 3.0)
    norm = sum(out)
    return [v / norm for v in out]


def flip_probability(gap: float, s: float) -> float:
    """P(token kém hơn gap thắng token dẫn đầu) với nhiễu logit Gaussian."""
    return normal_cdf(-gap / (s * math.sqrt(2.0)))


def top1_distribution_mc(model: Model, token: int, sigma: float, n: int,
                        rng: random.Random, tensors=TENSORS,
                        mode: str = "relative") -> list:
    counts = [0] * model.vocab
    for _ in range(n):
        noisy = perturb(model, sigma, rng, tensors=tensors, mode=mode)
        counts[argmax(logits(noisy, token))] += 1
    return [c / n for c in counts]


def best_temperature(p, z):
    """Nhiệt độ T làm softmax(z/T) gần p nhất theo JSD (tìm vàng log T)."""
    lo, hi = math.log(0.02), math.log(50.0)
    gr = (math.sqrt(5.0) - 1.0) / 2.0
    a, b = lo, hi
    c = b - gr * (b - a)
    d = a + gr * (b - a)
    fc = jsd(p, softmax(z, math.exp(c)))
    fd = jsd(p, softmax(z, math.exp(d)))
    for _ in range(80):
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - gr * (b - a)
            fc = jsd(p, softmax(z, math.exp(c)))
        else:
            a, c, fc = c, d, fd
            d = a + gr * (b - a)
            fd = jsd(p, softmax(z, math.exp(d)))
    t = math.exp(0.5 * (a + b))
    return t, jsd(p, softmax(z, t))


def weight_sequences(model: Model, prompt: int, length: int, sigma: float,
                     k: int, rng: random.Random, tensors=TENSORS,
                     resample: bool = False) -> list:
    """k chuỗi greedy từ k model nhiễu; resample=True rút nhiễu lại từng token."""
    seqs = []
    for _ in range(k):
        if not resample:
            noisy = perturb(model, sigma, rng, tensors=tensors)
            seqs.append(greedy_sequence(noisy, prompt, length))
        else:
            seq = []
            tok = prompt
            for _ in range(length):
                noisy = perturb(model, sigma, rng, tensors=tensors)
                tok = argmax(logits(noisy, tok))
                seq.append(tok)
            seqs.append(tuple(seq))
    return seqs


def token_sequences(model: Model, prompt: int, length: int,
                    temperature: float, k: int, rng: random.Random) -> list:
    seqs = []
    for _ in range(k):
        seq = []
        tok = prompt
        for _ in range(length):
            tok = sample_token(logits(model, tok), temperature, rng)
            seq.append(tok)
        seqs.append(tuple(seq))
    return seqs


def sequence_probability_token(model: Model, prompt: int, seq,
                               temperature: float) -> float:
    """Xác suất đúng chuỗi seq dưới lấy mẫu token theo nhiệt độ."""
    prob = 1.0
    tok = prompt
    for nxt in seq:
        prob *= softmax(logits(model, tok), temperature)[nxt]
        tok = nxt
    return prob


def joint_distribution_token(model: Model, prompt: int, length: int,
                             temperature: float) -> dict:
    """Phân phối chung chính xác trên mọi chuỗi (vocab nhỏ)."""
    dist = {(): 1.0}
    for _ in range(length):
        nxt = {}
        for seq, prob in dist.items():
            tok = seq[-1] if seq else prompt
            for i, pi in enumerate(softmax(logits(model, tok), temperature)):
                if pi > 0.0:
                    nxt[seq + (i,)] = nxt.get(seq + (i,), 0.0) + prob * pi
        dist = nxt
    return dist


def joint_jsd(p_dist: dict, q_dist: dict) -> float:
    keys = set(p_dist) | set(q_dist)
    return jsd([p_dist.get(k, 0.0) for k in keys],
               [q_dist.get(k, 0.0) for k in keys])


def position_marginals(seqs, vocab: int) -> list:
    if not seqs:
        return []
    length = len(seqs[0])
    out = []
    for pos in range(length):
        counts = [0] * vocab
        for seq in seqs:
            counts[seq[pos]] += 1
        out.append([c / len(seqs) for c in counts])
    return out


def mutual_information(seqs, pos_a: int, pos_b: int, vocab: int) -> float:
    """I(X_a ; X_b) ước lượng từ mẫu (nat), có thiên lệch mẫu hữu hạn."""
    joint = [[0] * vocab for _ in range(vocab)]
    for seq in seqs:
        joint[seq[pos_a]][seq[pos_b]] += 1
    n = len(seqs)
    pa = [sum(row) / n for row in joint]
    pb = [sum(joint[i][j] for i in range(vocab)) / n for j in range(vocab)]
    total = 0.0
    for i in range(vocab):
        for j in range(vocab):
            pij = joint[i][j] / n
            if pij > 0.0:
                total += pij * math.log(pij / (pa[i] * pb[j]))
    return total


def cycle_length(seq) -> int:
    """Chu kỳ của đuôi chuỗi (0 nếu chưa thấy lặp trong độ dài cho trước).

    Ngữ cảnh là token trước nên một token lặp lại kéo theo toàn bộ đuôi
    lặp lại: chu kỳ là khoảng cách giữa hai lần xuất hiện liên tiếp của
    token cuối... thực tế tìm chu kỳ nhỏ nhất p sao cho seq[-p:] lặp lại
    ở đoạn trước đó.
    """
    n = len(seq)
    for p in range(1, n // 2 + 1):
        if seq[n - p:] == seq[n - 2 * p:n - p]:
            return p
    return 0


def pass_at_k(success_prob: float, k: int) -> float:
    """P(ít nhất một thành công trong k mẫu độc lập)."""
    return 1.0 - (1.0 - success_prob) ** k
