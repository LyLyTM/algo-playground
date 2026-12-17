"""Zero Entropy Speculative Decoding (mô phỏng arXiv:2612.25280).

Speculative decoding thường giữ đúng *phân phối* của target model nhưng
không giữ đúng *chuỗi token cụ thể* mà target sẽ rút ra: mỗi lần verify
lại tung đồng xu mới. Bài báo gốc cố định trước các bit ngẫu nhiên dùng
để sampling của target, biến rollout thành xác định theo các bit đó, rồi
xây draft tree có điều kiện trên chính các bit ấy — draft không còn phải
đoán cả entropy sampling lẫn sai số mô hình, chỉ còn sai số mô hình.
Biến thể monotone (MZE) nới điều kiện chấp nhận: token chốt chỉ cần có
xác suất target ít nhất bằng token mà target sẽ rút tại cùng prefix và
cùng randomness, thay vì phải trùng hệt. Tác giả báo ZE throughput
1,15x DFlash-2, MZE end-to-end 1,32x trên 2.111 prompt/10 benchmark,
accuracy trong 1% giải mã chính xác (số liệu tác giả công bố, chưa tự
tái lập).

Mô phỏng này tách cơ chế thành các mảnh kiểm chứng được, với target là
chuỗi Markov categorical (logits phụ thuộc token trước) và draft là bản
nhiễu của target:

- Ba cách biểu diễn randomness đã cố định, cùng một target/draft:
  inverse-CDF theo thứ tự vocab (một số ``u`` mỗi vị trí), inverse-CDF
  theo thứ tự sắp xếp xác suất, và Gumbel-max (một vector nhiễu Gumbel
  mỗi vị trí, token = argmax(log p + g)). Xác suất draft trùng token
  target tính dạng đóng cho CDF (tổng độ chồng lấp khoảng) và bị chặn
  trên bởi ghép cặp tối đa ``1 - TV(p, q)`` — đúng bằng xác suất chấp
  nhận của speculative thường. Thứ tự khoảng và cách biểu diễn quyết
  định mất bao nhiêu so với trần đó.
- Draft không điều kiện (rút token từ q độc lập) trùng token target đã
  cố định với xác suất ``sum p_i q_i`` — sụp khi entropy cao, ngay cả
  khi q = p hoàn hảo. Đây là phần entropy mà việc cố định bit loại bỏ.
- ZE chain: draft đề xuất theo bit đã cố định, verify chấp nhận khi
  trùng hệt, sai thì chốt token target tại vị trí đó. Chuỗi ra trùng
  tuyệt đối với oracle giải mã tuần tự cùng bit, mọi cấu hình.
- MZE: chấp nhận khi ``p[y] >= p[x*]``. Phân phối token chốt một bước
  tính chính xác bằng cách tích phân trên các điểm gãy CDF; đo độ lệch
  TV so với p, entropy và E[log p] để thấy giá của việc nới điều kiện.
- Số bit cố định: draft chỉ biết ``u`` trong một bin rộng ``2^-b`` và
  đề xuất token chồng lấp bin nhiều nhất theo q. Quét b cho thấy vài
  bit đầu mua gần hết lợi ích, và bin thô đôi khi thắng bit chính xác
  vì đề xuất có tính phòng hộ (hedging) trước sai số q.
- Speculative thường làm đối chứng: phân phối đầu ra một bước bằng p
  chính xác (dạng đóng), nhưng trùng token với chuỗi bit-cố-định chỉ ở
  mức thấp — đúng phân phối không có nghĩa đúng chuỗi.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass


# ----------------------------------------------------------------------
# Phân phối cơ bản
# ----------------------------------------------------------------------

def softmax(logits: list[float]) -> list[float]:
    m = max(logits)
    e = [math.exp(x - m) for x in logits]
    s = sum(e)
    return [x / s for x in e]


def entropy(p: list[float]) -> float:
    return -sum(x * math.log(x) for x in p if x > 0.0)


def tv_distance(p: list[float], q: list[float]) -> float:
    return 0.5 * sum(abs(a - b) for a, b in zip(p, q))


def make_pair(
    vocab: int = 32,
    scale: float = 1.2,
    sigma: float = 0.5,
    seed: int = 0,
) -> tuple[list[float], list[float]]:
    """Một cặp (p, q): q là p bị nhiễu Gaussian sigma trên thang logit."""
    rng = random.Random(seed)
    base = [rng.gauss(0.0, scale) for _ in range(vocab)]
    p = softmax(base)
    q = softmax([x + rng.gauss(0.0, sigma) for x in base])
    return p, q


# ----------------------------------------------------------------------
# Inverse-CDF và ghép cặp (coupling) theo một số u chung
# ----------------------------------------------------------------------

def inv_cdf(p: list[float], u: float, order: list[int] | None = None) -> int:
    """Token mà inverse-CDF rút ra với số đều u, khoảng xếp theo order."""
    order = order if order is not None else list(range(len(p)))
    f = 0.0
    for i in order:
        f += p[i]
        if u < f:
            return i
    return order[-1]


def cdf_overlap(
    p: list[float], q: list[float], order: list[int] | None = None
) -> float:
    """P(inv_cdf(p,U) == inv_cdf(q,U)) dạng đóng: tổng chồng lấp khoảng."""
    order = order if order is not None else list(range(len(p)))
    fp = fq = 0.0
    total = 0.0
    for i in order:
        total += max(0.0, min(fp + p[i], fq + q[i]) - max(fp, fq))
        fp += p[i]
        fq += q[i]
    return total


def sorted_order(r: list[float]) -> list[int]:
    return sorted(range(len(r)), key=lambda i: -r[i])


def acceptance_standard(p: list[float], q: list[float]) -> float:
    """Xác suất chấp nhận speculative thường: sum min(p,q) = 1 - TV."""
    return sum(min(a, b) for a, b in zip(p, q))


def match_unconditioned(p: list[float], q: list[float]) -> float:
    """Draft rút độc lập từ q trùng token target rút từ p: sum p_i q_i."""
    return sum(a * b for a, b in zip(p, q))


def gumbel_match_mc(
    p: list[float], q: list[float], trials: int = 20000, seed: int = 0
) -> float:
    """P(argmax(log p+g) == argmax(log q+g)) với g Gumbel chung, Monte Carlo."""
    rng = random.Random(seed)
    lp = [math.log(x) for x in p]
    lq = [math.log(x) for x in q]
    v = len(p)
    match = 0
    for _ in range(trials):
        g = [-math.log(-math.log(rng.random())) for _ in range(v)]
        if max(range(v), key=lambda i: lp[i] + g[i]) == max(
            range(v), key=lambda i: lq[i] + g[i]
        ):
            match += 1
    return match / trials


def bits_match(p: list[float], q: list[float], bits: int) -> float:
    """Draft chỉ biết u trong bin rộng 2^-bits, đề xuất token chồng lấp
    bin nhiều nhất theo khoảng q. Xác suất trùng token target, chính xác.

    bits=0: draft không biết gì về u, đề xuất argmax q.
    bits lớn: tiến về cdf_overlap (đề xuất inverse-CDF chính xác).
    """
    nb = 1 << bits
    q_int: list[tuple[float, float]] = []
    f = 0.0
    for x in q:
        q_int.append((f, f + x))
        f += x
    p_int: list[tuple[float, float]] = []
    f = 0.0
    for x in p:
        p_int.append((f, f + x))
        f += x

    def overlap(a: float, b: float, lo: float, hi: float) -> float:
        return max(0.0, min(b, hi) - max(a, lo))

    total = 0.0
    for k in range(nb):
        a, b = k / nb, (k + 1) / nb
        y = max(range(len(q)), key=lambda i: overlap(a, b, *q_int[i]))
        total += overlap(a, b, *p_int[y])
    return total


def hedged_match(p: list[float], q: list[float], tau: float, grid: int = 4000) -> float:
    """Draft biết u chính xác nhưng phòng hộ sai số CDF của q với thang
    tau: điểm token i là Phi((Fq_i-u)/tau) - Phi((Fq_{i-1}-u)/tau).
    tau -> 0 rút về inverse-CDF. Tích phân số trên lưới đều của u."""
    fq = [0.0]
    for x in q:
        fq.append(fq[-1] + x)

    def phi(z: float) -> float:
        return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))

    total = 0
    for k in range(grid):
        u = (k + 0.5) / grid
        if tau <= 0.0:
            y = inv_cdf(q, u)
        else:
            y = max(
                range(len(q)),
                key=lambda i: phi((fq[i + 1] - u) / tau) - phi((fq[i] - u) / tau),
            )
        if inv_cdf(p, u) == y:
            total += 1
    return total / grid


# ----------------------------------------------------------------------
# MZE một bước: phân phối token chốt chính xác
# ----------------------------------------------------------------------

@dataclass
class MzeStep:
    accept_prob: float        # P(p[y] >= p[x*])
    match_prob: float         # P(y == x*) = cdf_overlap
    dist: list[float]         # phân phối token chốt
    tv: float                 # TV(dist, p)
    entropy: float            # H(dist)
    mean_logp: float          # E_dist[log p]


def mze_step(p: list[float], q: list[float]) -> MzeStep:
    """Một bước MZE với y = inv_cdf(q,U), x* = inv_cdf(p,U), U đều.

    Chấp nhận y khi p[y] >= p[x*], ngược lại chốt x*. Mọi đại lượng
    tính chính xác bằng cách chia [0,1] tại các điểm gãy CDF của p và q
    (trên mỗi đoạn, cả x* lẫn y không đổi).
    """
    pts = {0.0, 1.0}
    f = 0.0
    for x in p:
        f += x
        pts.add(f)
    f = 0.0
    for x in q:
        f += x
        pts.add(f)
    bounds = sorted(pts)
    dist = [0.0] * len(p)
    accept = 0.0
    match = 0.0
    for a, b in zip(bounds, bounds[1:]):
        if b - a < 1e-15:
            continue
        u = 0.5 * (a + b)
        x = inv_cdf(p, u)
        y = inv_cdf(q, u)
        if y == x:
            match += b - a
        if p[y] >= p[x]:
            dist[y] += b - a
            accept += b - a
        else:
            dist[x] += b - a
    return MzeStep(
        accept_prob=accept,
        match_prob=match,
        dist=dist,
        tv=tv_distance(dist, p),
        entropy=entropy(dist),
        mean_logp=sum(d * math.log(pi) for d, pi in zip(dist, p) if d > 0.0),
    )


def standard_output_dist(p: list[float], q: list[float]) -> list[float]:
    """Phân phối đầu ra một bước của speculative thường, dạng đóng.

    P(out=i) = min(p_i,q_i) + (1-alpha) * max(0,p_i-q_i)/(1-alpha) = p_i.
    """
    alpha = acceptance_standard(p, q)
    if alpha >= 1.0:
        return list(p)
    return [
        min(pi, qi) + max(0.0, pi - qi) for pi, qi in zip(p, q)
    ]


# ----------------------------------------------------------------------
# Chuỗi Markov: target/draft theo token trước, sinh chuỗi nhiều vòng
# ----------------------------------------------------------------------

@dataclass
class Scene:
    vocab: int
    target_logits: list[list[float]]   # [prev][next]
    draft_logits: list[list[float]]

    def p(self, prev: int) -> list[float]:
        return softmax(self.target_logits[prev])

    def q(self, prev: int) -> list[float]:
        return softmax(self.draft_logits[prev])


def make_scene(
    vocab: int = 24,
    scale: float = 1.2,
    sigma: float = 0.5,
    seed: int = 0,
) -> Scene:
    rng = random.Random(seed)
    target = [[rng.gauss(0.0, scale) for _ in range(vocab)] for _ in range(vocab)]
    draft = [
        [x + rng.gauss(0.0, sigma) for x in row] for row in target
    ]
    return Scene(vocab=vocab, target_logits=target, draft_logits=draft)


def sequential_ze(scene: Scene, start: int, us: list[float]) -> list[int]:
    """Oracle: giải mã tuần tự, token t = inv_cdf(p_t, u_t)."""
    out: list[int] = []
    prev = start
    for u in us:
        tok = inv_cdf(scene.p(prev), u)
        out.append(tok)
        prev = tok
    return out


@dataclass
class GenResult:
    tokens: list[int]
    rounds: int               # số vòng verify (target forward song song)
    accepted: int             # draft token được chấp nhận
    proposed: int             # draft token đã đề xuất
    deviations: int           # token chốt khác token oracle cùng vị trí/prefix thực
    violations: int           # lần chốt token có p nhỏ hơn p[x*] (MZE phải 0)
    mean_logp: float          # trung bình log p[token chốt] tại prefix thực

    @property
    def tokens_per_round(self) -> float:
        return len(self.tokens) / self.rounds if self.rounds else 0.0

    @property
    def accept_rate(self) -> float:
        return self.accepted / self.proposed if self.proposed else 0.0


def generate(
    scene: Scene,
    start: int,
    us: list[float],
    gamma: int = 4,
    mode: str = "ze",
    seed: int = 0,
) -> GenResult:
    """Sinh len(us) token theo từng vòng draft gamma token + verify.

    mode:
      "ze"     draft đề xuất inv_cdf(q, u_t), chấp nhận khi trùng x*.
      "mze"    như ze nhưng chấp nhận khi p[y] >= p[x*].
      "uncond" draft rút y ~ q độc lập (không biết u), chấp nhận khi
               trùng x* — vẫn ra đúng chuỗi oracle, chỉ chậm hơn.
      "greedy" draft đề xuất argmax q (không biết u), chấp nhận khi
               trùng x*.
    Sai tại vị trí nào thì chốt x* tại đó và kết thúc vòng; chấp nhận
    hết gamma thì được thêm một bonus token từ u kế tiếp.
    """
    if mode not in ("ze", "mze", "uncond", "greedy"):
        raise ValueError(mode)
    rng = random.Random(seed)
    n = len(us)
    tokens: list[int] = []
    rounds = accepted = proposed = deviations = violations = 0
    logp_sum = 0.0

    def commit(tok: int, prev: int, u: float) -> None:
        nonlocal deviations, violations, logp_sum
        p = scene.p(prev)
        x_star = inv_cdf(p, u)
        if tok != x_star:
            deviations += 1
        if p[tok] < p[x_star] - 1e-12:
            violations += 1
        logp_sum += math.log(p[tok])
        tokens.append(tok)

    prev = start
    while len(tokens) < n:
        rounds += 1
        # Draft gamma token dọc theo prefix dự đoán của chính draft.
        draft_prev = prev
        draft_tokens: list[int] = []
        for j in range(gamma):
            pos = len(tokens) + j
            if pos >= n:
                break
            q = scene.q(draft_prev)
            if mode in ("ze", "mze"):
                y = inv_cdf(q, us[pos])
            elif mode == "greedy":
                y = max(range(scene.vocab), key=lambda i: q[i])
            else:  # uncond
                y = inv_cdf(q, rng.random())
            draft_tokens.append(y)
            draft_prev = y
        # Verify tuần tự trên prefix thực (target chạy song song thật,
        # nhưng kết quả chấp nhận/chốt giống hệt).
        stopped = False
        for j, y in enumerate(draft_tokens):
            pos = len(tokens)
            if pos >= n:
                stopped = True
                break
            proposed += 1
            p = scene.p(prev)
            x_star = inv_cdf(p, us[pos])
            ok = p[y] >= p[x_star] if mode == "mze" else y == x_star
            if ok:
                accepted += 1
                commit(y, prev, us[pos])
                prev = y
            else:
                commit(x_star, prev, us[pos])
                prev = x_star
                stopped = True
                break
        if not stopped and len(tokens) < n:
            # Bonus token: verify đã tính p tại vị trí kế tiếp.
            pos = len(tokens)
            bonus = inv_cdf(scene.p(prev), us[pos])
            commit(bonus, prev, us[pos])
            prev = bonus
    return GenResult(
        tokens=tokens[:n],
        rounds=rounds,
        accepted=accepted,
        proposed=proposed,
        deviations=deviations,
        violations=violations,
        mean_logp=logp_sum / n if n else 0.0,
    )


def generate_standard(
    scene: Scene, start: int, n: int, gamma: int = 4, seed: int = 0
) -> GenResult:
    """Speculative decoding thường: đúng phân phối, không cố định bit.

    deviations/violations đo so với một chuỗi u cố định độc lập không
    có nghĩa ở đây nên để 0; dùng standard_output_dist cho tính đúng
    phân phối và so token trùng với oracle ZE ở mức từng vị trí trong
    benchmark bằng cách chạy cùng start.
    """
    rng = random.Random(seed)
    tokens: list[int] = []
    rounds = accepted = proposed = 0
    logp_sum = 0.0
    prev = start
    while len(tokens) < n:
        rounds += 1
        draft_prev = prev
        draft_tokens: list[int] = []
        draft_qs: list[list[float]] = []
        for _ in range(gamma):
            if len(tokens) + len(draft_tokens) >= n:
                break
            q = scene.q(draft_prev)
            y = inv_cdf(q, rng.random())
            draft_tokens.append(y)
            draft_qs.append(q)
            draft_prev = y
        stopped = False
        for y, q in zip(draft_tokens, draft_qs):
            if len(tokens) >= n:
                stopped = True
                break
            proposed += 1
            p = scene.p(prev)
            if rng.random() < min(1.0, p[y] / q[y]):
                accepted += 1
                tokens.append(y)
                logp_sum += math.log(p[y])
                prev = y
            else:
                resid = [max(0.0, pi - qi) for pi, qi in zip(p, q)]
                s = sum(resid)
                resid = [r / s for r in resid]
                tok = inv_cdf(resid, rng.random())
                tokens.append(tok)
                logp_sum += math.log(p[tok])
                prev = tok
                stopped = True
                break
        if not stopped and len(tokens) < n:
            p = scene.p(prev)
            tok = inv_cdf(p, rng.random())
            tokens.append(tok)
            logp_sum += math.log(p[tok])
            prev = tok
    return GenResult(
        tokens=tokens[:n],
        rounds=rounds,
        accepted=accepted,
        proposed=proposed,
        deviations=0,
        violations=0,
        mean_logp=logp_sum / n if n else 0.0,
    )


def expected_tokens_per_round(beta: float, gamma: int) -> float:
    """Kỳ vọng token/vòng khi mỗi draft token khớp độc lập xác suất beta
    (gồm bonus): (1 - beta^(gamma+1)) / (1 - beta)."""
    if beta >= 1.0:
        return float(gamma + 1)
    return (1.0 - beta ** (gamma + 1)) / (1.0 - beta)
