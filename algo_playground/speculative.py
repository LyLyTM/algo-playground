"""Giải mã suy đoán (speculative decoding): kiểm chứng chính xác vs nới lỏng FLy.

Mô phỏng thu nhỏ hai ý tưởng mới trong backlog công nghệ:

* Speculative decoding cổ điển (Leviathan et al. 2023; Chen et al. 2023):
  mô hình draft rẻ đề xuất gamma token, mô hình target đắt kiểm chứng cả
  khối trong một lượt forward song song. Với lấy mẫu (sampling), phép
  kiểm chứng chấp nhận token x với xác suất min(1, p(x)/q(x)) và khi từ
  chối thì lấy mẫu lại từ phân phối dư norm(max(0, p-q)) — phân phối đầu
  ra bằng *đúng* phân phối target p, không xấp xỉ. Nếu cả khối được chấp
  nhận thì được thêm một token thưởng (bonus) từ p.
* FLy (AMD ROCm, 2026-12-15): nới lỏng kiểm chứng greedy — token lệch
  khỏi argmax của target ở vùng entropy cao được *tạm* chấp nhận, chỉ bị
  loại hồi tố (rollback) khi xuất hiện lệch thứ hai trong cửa sổ W. Đổi
  lại tốc độ là phân phối đầu ra không còn bằng target nữa; module này đo
  cái giá đó (tỉ lệ token lệch argmax, log-prob trung bình dưới p).

Mọi thứ là mô phỏng trên phân phối/Markov chain tổng hợp, Python thuần.
Đơn vị chi phí: một lượt forward target = 1 (kiểm chứng gamma+1 vị trí
song song), một token draft tốn ``draft_cost`` lượt forward target.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field


# --------------------------------------------------------------------------
# Phân phối cơ bản
# --------------------------------------------------------------------------

def _validate(dist: list[float], name: str = "dist") -> list[float]:
    if not dist:
        raise ValueError(f"{name} rỗng")
    if any(x < 0.0 or math.isnan(x) or math.isinf(x) for x in dist):
        raise ValueError(f"{name} chứa giá trị âm/NaN/inf")
    total = sum(dist)
    if total <= 0.0:
        raise ValueError(f"{name} có tổng <= 0")
    return [x / total for x in dist]


def entropy(dist: list[float]) -> float:
    """Entropy Shannon (nats)."""
    p = _validate(dist)
    return -sum(x * math.log(x) for x in p if x > 0.0)


def normalized_entropy(dist: list[float]) -> float:
    """Entropy chia cho log|V|, nằm trong [0, 1]."""
    p = _validate(dist)
    if len(p) == 1:
        return 0.0
    return entropy(p) / math.log(len(p))


def tv_distance(p: list[float], q: list[float]) -> float:
    """Khoảng cách biến thiên toàn phần (total variation) giữa p và q."""
    if len(p) != len(q):
        raise ValueError("p và q khác kích thước")
    p, q = _validate(p, "p"), _validate(q, "q")
    return 0.5 * sum(abs(a - b) for a, b in zip(p, q))


def acceptance_rate(p: list[float], q: list[float]) -> float:
    """Xác suất một token draft từ q được kiểm chứng chính xác chấp nhận.

    alpha = sum_x min(p(x), q(x)) = 1 - TV(p, q).
    """
    if len(p) != len(q):
        raise ValueError("p và q khác kích thước")
    p, q = _validate(p, "p"), _validate(q, "q")
    return sum(min(a, b) for a, b in zip(p, q))


def residual_distribution(p: list[float], q: list[float]) -> list[float]:
    """Phân phối lấy mẫu lại khi token draft bị từ chối: norm(max(0, p-q))."""
    if len(p) != len(q):
        raise ValueError("p và q khác kích thước")
    p, q = _validate(p, "p"), _validate(q, "q")
    diff = [max(0.0, a - b) for a, b in zip(p, q)]
    total = sum(diff)
    if total <= 0.0:
        # p == q (hoặc p <= q từng điểm): không bao giờ từ chối, dư không
        # xác định; trả p để hàm vẫn dùng được.
        return list(p)
    return [x / total for x in diff]


def expected_tokens_per_round(alpha: float, gamma: int) -> float:
    """Số token kỳ vọng mỗi vòng khi mỗi token draft được nhận độc lập
    với xác suất alpha (trường hợp i.i.d.): (1 - alpha^(gamma+1))/(1-alpha).

    Gồm cả token thưởng/từ chối: vòng luôn cho ít nhất 1 token, tối đa
    gamma+1.
    """
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha phải nằm trong [0, 1]")
    if gamma < 0:
        raise ValueError("gamma phải >= 0")
    if alpha == 1.0:
        return float(gamma + 1)
    return (1.0 - alpha ** (gamma + 1)) / (1.0 - alpha)


def speedup(tokens_per_round: float, gamma: int, draft_cost: float) -> float:
    """Tăng tốc so với giải mã tự hồi quy (1 token / 1 forward target).

    Một vòng tốn 1 forward target (kiểm chứng song song) + gamma token
    draft, mỗi token draft tốn ``draft_cost`` forward target.
    """
    if draft_cost < 0.0:
        raise ValueError("draft_cost phải >= 0")
    return tokens_per_round / (1.0 + gamma * draft_cost)


def sample(dist: list[float], rng: random.Random) -> int:
    p = _validate(dist)
    r = rng.random()
    acc = 0.0
    for i, x in enumerate(p):
        acc += x
        if r < acc:
            return i
    return len(p) - 1


def argmax(dist: list[float]) -> int:
    return max(range(len(dist)), key=lambda i: dist[i])


def speculative_output_distribution(p: list[float], q: list[float]) -> list[float]:
    """Phân phối chính xác của token đầu tiên một vòng lấy mẫu suy đoán
    phát ra, tính bằng liệt kê giải tích (không Monte Carlo):

        P(out=x) = q(x)*min(1, p(x)/q(x)) + P(từ chối) * residual(x)

    Kết quả bằng đúng p với mọi q — đó là tính chất cốt lõi của thuật
    toán. Hàm này tồn tại để test khẳng định đó một cách chính xác.
    """
    if len(p) != len(q):
        raise ValueError("p và q khác kích thước")
    p, q = _validate(p, "p"), _validate(q, "q")
    alpha = sum(min(a, b) for a, b in zip(p, q))
    reject = 1.0 - alpha
    resid = residual_distribution(p, q)
    out = []
    for x in range(len(p)):
        accept_part = min(p[x], q[x])  # = q(x) * min(1, p(x)/q(x))
        out.append(accept_part + reject * resid[x])
    return out


# --------------------------------------------------------------------------
# Sinh phân phối / Markov chain tổng hợp
# --------------------------------------------------------------------------

def softmax(logits: list[float]) -> list[float]:
    m = max(logits)
    exps = [math.exp(x - m) for x in logits]
    total = sum(exps)
    return [x / total for x in exps]


def random_distribution(vocab: int, temperature: float, rng: random.Random) -> list[float]:
    """Phân phối ngẫu nhiên: softmax của Gaussian chia nhiệt độ.

    Nhiệt độ thấp -> phân phối nhọn (entropy thấp, target "chắc chắn");
    nhiệt độ cao -> phẳng (entropy cao).
    """
    if vocab < 2:
        raise ValueError("vocab phải >= 2")
    if temperature <= 0.0:
        raise ValueError("temperature phải > 0")
    return softmax([rng.gauss(0.0, 1.0) / temperature for _ in range(vocab)])


def perturb_distribution(p: list[float], sigma: float, rng: random.Random) -> list[float]:
    """Draft q = target p bị nhiễu logit Gaussian độ lệch sigma.

    sigma = 0 -> q = p (draft hoàn hảo); sigma lớn -> draft tệ.
    """
    if sigma < 0.0:
        raise ValueError("sigma phải >= 0")
    p = _validate(p)
    if sigma == 0.0:
        return list(p)
    logits = [math.log(max(x, 1e-300)) + rng.gauss(0.0, sigma) for x in p]
    return softmax(logits)


def make_markov(
    vocab: int, temperature: float, sigma: float, rng: random.Random
) -> tuple[list[list[float]], list[list[float]]]:
    """Cặp (target_rows, draft_rows): hàng i là phân phối token tiếp theo
    khi token trước là i. Draft là bản nhiễu logit của target từng hàng."""
    target = [random_distribution(vocab, temperature, rng) for _ in range(vocab)]
    draft = [perturb_distribution(row, sigma, rng) for row in target]
    return target, draft


# --------------------------------------------------------------------------
# Lấy mẫu suy đoán chính xác (sampling)
# --------------------------------------------------------------------------

@dataclass
class RoundResult:
    tokens: list[int]
    accepted_draft: int          # số token draft được chấp nhận
    rejected: bool               # có token draft nào bị từ chối không
    bonus: bool                  # có token thưởng (cả khối được nhận) không


def speculative_round_iid(
    p: list[float], q: list[float], gamma: int, rng: random.Random
) -> RoundResult:
    """Một vòng lấy mẫu suy đoán khi mọi vị trí dùng chung phân phối p/q."""
    if gamma < 1:
        raise ValueError("gamma phải >= 1")
    p, q = _validate(p, "p"), _validate(q, "q")
    draft_tokens = [sample(q, rng) for _ in range(gamma)]
    tokens: list[int] = []
    for x in draft_tokens:
        accept_prob = 1.0 if q[x] == 0.0 else min(1.0, p[x] / q[x])
        if rng.random() < accept_prob:
            tokens.append(x)
        else:
            tokens.append(sample(residual_distribution(p, q), rng))
            return RoundResult(tokens, len(tokens) - 1, True, False)
    tokens.append(sample(p, rng))  # token thưởng
    return RoundResult(tokens, gamma, False, True)


@dataclass
class SamplingStats:
    rounds: int
    tokens_per_round: float
    draft_accept_rate: float     # token draft được nhận / token draft đã xét
    output_tv: float             # TV giữa tần suất đầu ra và p (chỉ i.i.d.)
    output_freq: list[float] = field(default_factory=list)


def simulate_sampling_iid(
    p: list[float], q: list[float], gamma: int, rounds: int, seed: int = 0
) -> SamplingStats:
    """Chạy nhiều vòng i.i.d., đo token/vòng, tỉ lệ nhận, độ lệch đầu ra."""
    if rounds < 1:
        raise ValueError("rounds phải >= 1")
    p, q = _validate(p, "p"), _validate(q, "q")
    rng = random.Random(seed)
    counts = [0] * len(p)
    total_tokens = 0
    accepted = 0
    examined = 0
    for _ in range(rounds):
        res = speculative_round_iid(p, q, gamma, rng)
        total_tokens += len(res.tokens)
        accepted += res.accepted_draft
        examined += res.accepted_draft + (1 if res.rejected else 0)
        for t in res.tokens:
            counts[t] += 1
    freq = [c / total_tokens for c in counts]
    return SamplingStats(
        rounds=rounds,
        tokens_per_round=total_tokens / rounds,
        draft_accept_rate=accepted / examined if examined else 1.0,
        output_tv=tv_distance(freq, p),
        output_freq=freq,
    )


# --------------------------------------------------------------------------
# Kiểm chứng greedy: chính xác vs nới lỏng kiểu FLy
# --------------------------------------------------------------------------

@dataclass
class GreedyStats:
    tokens: list[int]
    rounds: int
    tokens_per_round: float
    off_target_rate: float       # tỉ lệ token phát ra != argmax p(tiền tố)
    mean_logp: float             # log p trung bình của token phát ra
    mean_regret: float = 0.0     # log p(argmax) - log p(token phát ra), trung bình
    tentative_accepted: int = 0  # lệch được tạm chấp nhận (FLy)
    permanent_mismatches: int = 0
    rollbacks: int = 0
    wasted_positions: int = 0    # vị trí đã kiểm chứng bị rollback bỏ đi


def _greedy_rollout(target_rows: list[list[float]], start: int, n: int) -> list[int]:
    """Chuỗi greedy thuần của target (oracle cho kiểm chứng chính xác)."""
    out: list[int] = []
    prev = start
    for _ in range(n):
        prev = argmax(target_rows[prev])
        out.append(prev)
    return out


def make_noisy_context_model(
    vocab: int,
    temperature: float,
    sigma_draft: float,
    sigma_context: float,
    seed: int = 0,
):
    """Mô hình ngữ cảnh tổng hợp: phân phối target phụ thuộc token trước
    *và* vị trí tuyệt đối.

    logit_target(prev, pos) = logit_base[prev] + nhiễu(pos, prev) * sigma_context,
    chia cho temperature. Nhiễu xác định theo (pos, prev) nên cùng một tiền
    tố luôn cho cùng phân phối (oracle greedy xác định), nhưng quỹ đạo
    greedy không sụp thành chu trình ngắn như Markov bậc 1 thuần — giống
    LLM thật, nơi ngữ cảnh dài ra làm phân phối thay đổi từng vị trí.
    Draft là bản nhiễu logit sigma_draft của target tại từng vị trí.

    Trả về (target_fn, draft_fn), mỗi hàm nhận tiền tố (tuple, phần tử
    cuối là token trước, độ dài = vị trí) và trả phân phối.
    """
    if vocab < 2 or temperature <= 0 or sigma_draft < 0 or sigma_context < 0:
        raise ValueError("tham số mô hình không hợp lệ")
    base_rng = random.Random(seed)
    base_logits = [
        [base_rng.gauss(0.0, 1.0) for _ in range(vocab)] for _ in range(vocab)
    ]
    target_cache: dict[tuple[int, int], list[float]] = {}
    draft_cache: dict[tuple[int, int], list[float]] = {}

    def target_fn(prefix: tuple[int, ...]) -> list[float]:
        prev, pos = prefix[-1], len(prefix)
        key = (prev, pos)
        if key not in target_cache:
            rng = random.Random(seed * 1_000_003 + pos * 131 + prev)
            logits = [
                (base_logits[prev][j] + sigma_context * rng.gauss(0.0, 1.0))
                / temperature
                for j in range(vocab)
            ]
            target_cache[key] = softmax(logits)
        return target_cache[key]

    def draft_fn(prefix: tuple[int, ...]) -> list[float]:
        prev, pos = prefix[-1], len(prefix)
        key = (prev, pos)
        if key not in draft_cache:
            rng = random.Random(seed * 7_919 + pos * 137 + prev)
            draft_cache[key] = perturb_distribution(
                target_fn(prefix), sigma_draft, rng
            )
        return draft_cache[key]

    return target_fn, draft_fn


def simulate_greedy_fn(
    target_fn,
    draft_fn,
    start: int,
    n_tokens: int,
    gamma: int = 8,
    fly_window: int = 0,
    fly_entropy_threshold: float = 1.1,
) -> GreedyStats:
    """Giải mã greedy suy đoán với phân phối cho bởi hàm theo tiền tố.

    Draft đề xuất gamma token greedy; target kiểm chứng song song.

    * ``fly_window=0`` hoặc ngưỡng entropy > 1: kiểm chứng chính xác —
      chuỗi phát ra bằng đúng greedy rollout của target.
    * FLy: token draft lệch argmax nhưng entropy chuẩn hóa của p vượt
      ngưỡng thì được tạm chấp nhận. Nếu một lệch thứ hai xuất hiện trong
      ``fly_window`` vị trí tiếp theo của cùng vòng, vòng bị rollback về
      lệch đầu tiên và phát token argmax tại đó. Lệch tạm còn mở ở cuối
      vòng trở thành vĩnh viễn (đơn giản hóa mô phỏng: cửa sổ không kéo
      dài qua biên vòng; ghi rõ trong README).

    Một vòng luôn phát ít nhất 1 token; vòng cuối có thể phát thừa rồi
    cắt về ``n_tokens`` (token/vòng tính trên số token thực giữ lại chia
    số vòng đã chạy).
    """
    if n_tokens < 1 or gamma < 1 or fly_window < 0:
        raise ValueError("n_tokens/gamma phải >= 1, fly_window phải >= 0")

    tokens: list[int] = []
    rounds = 0
    tentative = 0
    permanent = 0
    rollbacks = 0
    wasted = 0

    while len(tokens) < n_tokens:
        rounds += 1
        prefix = (start, *tokens)
        # Draft đề xuất gamma token greedy theo tiền tố của chính nó.
        draft_tokens: list[int] = []
        dprefix = prefix
        for _ in range(gamma):
            nxt = argmax(draft_fn(dprefix))
            draft_tokens.append(nxt)
            dprefix = (*dprefix, nxt)

        emitted: list[int] = []
        pending: int | None = None       # chỉ số lệch tạm trong vòng
        pending_prefix: tuple[int, ...] | None = None
        cprefix = prefix
        round_done = False
        for i, x in enumerate(draft_tokens):
            p_row = target_fn(cprefix)
            target_token = argmax(p_row)
            if pending is not None and i - pending > fly_window:
                permanent += 1  # cửa sổ trôi qua: lệch tạm thành thật
                pending = None
                pending_prefix = None
            if x == target_token:
                emitted.append(x)
                cprefix = (*cprefix, x)
                continue
            if pending is not None:
                # Lệch thứ hai trong cửa sổ: rollback về lệch đầu tiên.
                rollbacks += 1
                wasted += i - pending
                emitted = emitted[:pending]
                emitted.append(argmax(target_fn(pending_prefix)))  # type: ignore[arg-type]
                round_done = True
                break
            if fly_window > 0 and normalized_entropy(p_row) > fly_entropy_threshold:
                tentative += 1
                pending = i
                pending_prefix = cprefix
                emitted.append(x)
                cprefix = (*cprefix, x)
                continue
            emitted.append(target_token)
            round_done = True
            break
        if not round_done:
            if pending is not None:
                permanent += 1  # còn mở ở cuối vòng -> vĩnh viễn
            emitted.append(argmax(target_fn(cprefix)))  # token thưởng
        tokens.extend(emitted)

    tokens = tokens[:n_tokens]
    off = 0
    logp_sum = 0.0
    regret_sum = 0.0
    prefix = (start,)
    for t in tokens:
        row = target_fn(prefix)
        best = argmax(row)
        if t != best:
            off += 1
        logp_sum += math.log(max(row[t], 1e-300))
        regret_sum += math.log(max(row[best], 1e-300)) - math.log(max(row[t], 1e-300))
        prefix = (*prefix, t)
    return GreedyStats(
        tokens=tokens,
        rounds=rounds,
        tokens_per_round=len(tokens) / rounds,
        off_target_rate=off / len(tokens),
        mean_logp=logp_sum / len(tokens),
        mean_regret=regret_sum / len(tokens),
        tentative_accepted=tentative,
        permanent_mismatches=permanent,
        rollbacks=rollbacks,
        wasted_positions=wasted,
    )


def simulate_greedy(
    target_rows: list[list[float]],
    draft_rows: list[list[float]],
    start: int,
    n_tokens: int,
    gamma: int = 8,
    fly_window: int = 0,
    fly_entropy_threshold: float = 1.1,
) -> GreedyStats:
    """Bản Markov bậc 1 của :func:`simulate_greedy_fn` (hàng theo token trước).

    Lưu ý: greedy trên Markov bậc 1 là automaton xác định nên quỹ đạo sụp
    thành chu trình — dùng cho test oracle/ca dựng tay, benchmark dùng
    :func:`make_noisy_context_model`.
    """
    vocab = len(target_rows)
    if len(draft_rows) != vocab or any(len(r) != vocab for r in target_rows + draft_rows):
        raise ValueError("target_rows/draft_rows phải là ma trận vocab x vocab")
    if not 0 <= start < vocab:
        raise ValueError("start ngoài vocab")
    return simulate_greedy_fn(
        lambda prefix: target_rows[prefix[-1]],
        lambda prefix: draft_rows[prefix[-1]],
        start,
        n_tokens,
        gamma=gamma,
        fly_window=fly_window,
        fly_entropy_threshold=fly_entropy_threshold,
    )
