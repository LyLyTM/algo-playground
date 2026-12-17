"""Circuit: định tuyến theo ảnh hưởng phản thực, và phản ví dụ XOR (arXiv:2612.21581).

Ý tưởng của paper: thay một bước reasoning bằng lựa chọn thay thế khả thi,
chạy probe rollout ngắn, đo Jensen-Shannon divergence (JSD) giữa hai phân
phối đáp án; bước có influence cao là bước pivotal đáng mở rộng, thay vì
chọn theo entropy/likelihood của bước. Lá (leaf) được gom theo intervention
family để các hậu duệ trùng lặp không chi phối phiếu bầu. Tác giả báo stress
test 20 bước / 5 slot khôi phục 98,6% bước pivotal so 38,5% của entropy
routing (số liệu tác giả, chưa tự tái lập).

Bản mô phỏng này dựng một trace tổng hợp liệt kê chính xác được: n bước nhị
phân độc lập x_i ~ Bernoulli(p_i), đáp án y = f(x) xác định. Mọi đại lượng
đều tính chính xác bằng liệt kê 2^n (n <= 20), nên oracle là tuyệt đối:

- influence từng bước: JSD(P(y | x_i=0), P(y | x_i=1)) — đúng đại lượng
  Circuit đo bằng probe;
- influence của một tập: max trên hai cách gán của tập, JSD giữa hai phân
  phối đáp án;
- paired flip rate: P[f(x) != f(x lật bit i)] — đo trên cùng một rollout,
  không phải trên phân phối biên;
- mutual information I(x_i; y) và I(x_S; y).

Điểm mù cấu trúc mà mô phỏng phơi ra: JSD của phân phối *biên* mù trước
tương tác XOR. Nếu y = x_1 XOR x_2 với x_2 đều, cố định x_1=0 hay 1 đều cho
y đều 50/50 nên influence từng bước đúng bằng 0 và I(x_1;y)=0, trong khi lật
x_1 đổi đáp án trong *mọi* rollout (paired flip = 1) và influence của cặp
{x_1,x_2} là ln 2 (tối đa). Entropy routing cũng không cứu được một cách hệ
thống: bước XOR đều có entropy tối đa, ngang mọi decoy đều. Muốn thấy cặp
phải quét cặp (O(n^2) probe), điều kiện hóa lên bước bạn cặp, hoặc đo paired
flip thay vì JSD biên — ba cách sửa có giá khác nhau, benchmark đo cả ba.

Các trục còn lại: decoy entropy cao nhưng không chạm đáp án; cổng AND/OR
làm influence loãng theo xác suất bước bạn cặp; probe hữu hạn m rollout làm
JSD plug-in chệch dương (sàn nhiễu ~ 1/m) nên bước vô hại trông có influence;
gom lá theo family (sum để hậu duệ trùng lặp chi phối, max/mean/dedup thì
không); ngân sách mở rộng có chi phí không đều (greedy theo tỉ lệ
influence/chi phí so knapsack chính xác).
"""

import itertools
import math
import random

LN2 = math.log(2.0)


# --------------------------------------------------------------------------
# Phân phối và độ đo
# --------------------------------------------------------------------------

def entropy(dist):
    """Entropy (nats) của phân phối rời rạc cho bởi dict hoặc list xác suất."""
    probs = dist.values() if isinstance(dist, dict) else dist
    return -sum(p * math.log(p) for p in probs if p > 0.0)


def jsd(p, q):
    """Jensen-Shannon divergence (nats) giữa hai dict phân phối, tối đa ln 2."""
    keys = set(p) | set(q)
    total = 0.0
    for k in keys:
        pk, qk = p.get(k, 0.0), q.get(k, 0.0)
        mk = 0.5 * (pk + qk)
        if pk > 0.0:
            total += 0.5 * pk * math.log(pk / mk)
        if qk > 0.0:
            total += 0.5 * qk * math.log(qk / mk)
    return total


def tv_distance(p, q):
    """Khoảng cách biến thiên toàn phần giữa hai dict phân phối."""
    keys = set(p) | set(q)
    return 0.5 * sum(abs(p.get(k, 0.0) - q.get(k, 0.0)) for k in keys)


def bernoulli_entropy(p):
    if p <= 0.0 or p >= 1.0:
        return 0.0
    return -p * math.log(p) - (1.0 - p) * math.log(1.0 - p)


# --------------------------------------------------------------------------
# Trace tổng hợp: x_i ~ Bernoulli(p_i) độc lập, y = f(x)
# --------------------------------------------------------------------------

def _relevant(f, n, extra=()):
    """Các bước f thật sự đọc (f.relevant nếu khai báo), cộng `extra`.

    Bước ngoài tập này bị biên hóa chính xác (tổng xác suất 1) nên không
    cần liệt kê — đây là tối ưu thuần túy, không đổi kết quả.
    """
    rel = getattr(f, "relevant", None)
    if rel is None:
        return tuple(range(n))
    return tuple(sorted(set(rel) | set(extra)))


def _assignments(p, indices=None):
    """Liệt kê (x tuple đầy đủ, xác suất) trên các bước `indices`.

    Bước ngoài indices nhận giá trị 0 trong x (f không đọc chúng) và đóng
    góp hệ số xác suất 1.
    """
    n = len(p)
    indices = tuple(range(n)) if indices is None else tuple(indices)
    for mask in range(1 << len(indices)):
        x = [0] * n
        prob = 1.0
        for bit, i in enumerate(indices):
            x[i] = (mask >> bit) & 1
            prob *= p[i] if x[i] else 1.0 - p[i]
        if prob > 0.0:
            yield tuple(x), prob


def answer_dist(p, f, fixed=None):
    """Phân phối đáp án chính xác khi cố định một số bước (dict i -> 0/1)."""
    fixed = fixed or {}
    dist = {}
    total = 0.0
    for x, prob in _assignments(p, _relevant(f, len(p), fixed)):
        if any(x[i] != v for i, v in fixed.items()):
            continue
        y = f(x)
        dist[y] = dist.get(y, 0.0) + prob
        total += prob
    if total <= 0.0:
        raise ValueError("cố định có xác suất 0")
    return {y: v / total for y, v in dist.items()}


def single_influence(p, f, i):
    """JSD(P(y|x_i=0), P(y|x_i=1)) — đại lượng probe của Circuit."""
    return jsd(answer_dist(p, f, {i: 0}), answer_dist(p, f, {i: 1}))


def set_influence(p, f, steps):
    """Max JSD giữa hai cách gán của tập bước; tập rỗng cho 0."""
    steps = tuple(steps)
    if not steps:
        return 0.0
    dists = []
    for values in itertools.product((0, 1), repeat=len(steps)):
        dists.append(answer_dist(p, f, dict(zip(steps, values))))
    return max(jsd(a, b) for a, b in itertools.combinations(dists, 2))


def paired_flip_rate(p, f, i):
    """P[f(x) != f(x lật bit i)] trên cùng rollout — không qua phân phối biên."""
    total = 0.0
    for x, prob in _assignments(p, _relevant(f, len(p), (i,))):
        flipped = list(x)
        flipped[i] ^= 1
        if f(x) != f(tuple(flipped)):
            total += prob
    return total


def mutual_information(p, f, steps):
    """I(x_S; y) chính xác, nats."""
    steps = tuple(steps)
    if not steps:
        return 0.0
    joint = {}
    x_dist = {}
    y_dist = {}
    for x, prob in _assignments(p, _relevant(f, len(p), steps)):
        xs = tuple(x[i] for i in steps)
        y = f(x)
        joint[(xs, y)] = joint.get((xs, y), 0.0) + prob
        x_dist[xs] = x_dist.get(xs, 0.0) + prob
        y_dist[y] = y_dist.get(y, 0.0) + prob
    return sum(
        prob * math.log(prob / (x_dist[xs] * y_dist[y]))
        for (xs, y), prob in joint.items()
    )


def conditional_influence(p, f, i, given):
    """Influence của bước i khi đã điều kiện hóa lên gán của các bước `given`.

    Trả về trung bình có trọng số xác suất của JSD(P(y|x_i=0, given),
    P(y|x_i=1, given)) trên mọi gán của given. Đây là cách sửa "điều kiện
    hóa lên bạn cặp": với XOR, influence có điều kiện nhảy từ 0 lên ln 2.
    """
    given = tuple(given)
    total = 0.0
    for values in itertools.product((0, 1), repeat=len(given)):
        fixed = dict(zip(given, values))
        weight = 1.0
        for j, v in fixed.items():
            weight *= p[j] if v else 1.0 - p[j]
        if weight <= 0.0:
            continue
        d0 = answer_dist(p, f, {**fixed, i: 0})
        d1 = answer_dist(p, f, {**fixed, i: 1})
        total += weight * jsd(d0, d1)
    return total


def synergy(p, f, i, j):
    """Influence cặp trừ tổng influence đơn: dương = tương tác kiểu XOR/AND."""
    return set_influence(p, f, (i, j)) - single_influence(p, f, i) \
        - single_influence(p, f, j)


# --------------------------------------------------------------------------
# Họ hàm đáp án dựng sẵn
# --------------------------------------------------------------------------

def majority_fn(steps):
    steps = tuple(steps)
    f = lambda x: 1 if 2 * sum(x[i] for i in steps) > len(steps) else 0
    f.relevant = steps
    return f


def xor_fn(steps):
    steps = tuple(steps)
    f = lambda x: sum(x[i] for i in steps) % 2
    f.relevant = steps
    return f


def and_fn(steps):
    steps = tuple(steps)
    f = lambda x: 1 if all(x[i] for i in steps) else 0
    f.relevant = steps
    return f


def or_fn(steps):
    steps = tuple(steps)
    f = lambda x: 1 if any(x[i] for i in steps) else 0
    f.relevant = steps
    return f


def weighted_vote_fn(weights, threshold=0.0):
    weights = tuple(weights)
    f = lambda x: 1 if sum(w * (2 * x[i] - 1)
                               for i, w in enumerate(weights)) > threshold else 0
    f.relevant = tuple(i for i, w in enumerate(weights) if w != 0.0)
    return f


def make_trace(rng, n_pivotal=5, n_decoy=15, pivotal_p=(0.05, 0.3),
               decoy_p=(0.35, 0.65)):
    """Trace stress-test kiểu paper: ít bước pivotal chắc chắn (entropy thấp,
    chạm đáp án qua majority), nhiều decoy bất định (entropy cao, không chạm).

    Trả về (p, f, pivotal_set). Thứ tự bước đã xáo trộn.
    """
    pivotal = [rng.uniform(*pivotal_p) for _ in range(n_pivotal)]
    # Lật một nửa pivotal về phía 1 để entropy vẫn thấp nhưng đáp án cân bằng.
    pivotal = [q if rng.random() < 0.5 else 1.0 - q for q in pivotal]
    decoys = [rng.uniform(*decoy_p) for _ in range(n_decoy)]
    entries = [(q, True) for q in pivotal] + [(q, False) for q in decoys]
    rng.shuffle(entries)
    p = [q for q, _ in entries]
    pivotal_steps = tuple(i for i, (_, is_piv) in enumerate(entries) if is_piv)
    return p, majority_fn(pivotal_steps), set(pivotal_steps)


# --------------------------------------------------------------------------
# Chọn bước mở rộng theo ngân sách
# --------------------------------------------------------------------------

def topk(scores, k):
    """k chỉ số điểm cao nhất, hòa thì chỉ số nhỏ trước."""
    return sorted(range(len(scores)), key=lambda i: (-scores[i], i))[:k]


def recovery(selected, pivotal):
    """Tỉ lệ bước pivotal thật được chọn."""
    if not pivotal:
        return 1.0
    return len(set(selected) & set(pivotal)) / len(pivotal)


def greedy_set_selection(p, f, k):
    """Greedy tối đa influence của tập đã chọn: mỗi vòng thử thêm từng bước.

    Vì mục tiêu là influence của *tập*, vòng hai nhìn thấy bạn cặp XOR mà
    influence đơn bỏ sót — nhưng chỉ khi bước đầu tiên của cặp đã được chọn
    vì lý do khác; nếu mọi influence đơn đều 0, greedy mù như top-k.
    Trả về (danh sách đã chọn, số lần đánh giá set_influence).
    """
    chosen = []
    evals = 0
    remaining = set(range(len(p)))
    for _ in range(min(k, len(p))):
        best, best_val = None, -1.0
        for i in sorted(remaining):
            val = set_influence(p, f, chosen + [i])
            evals += 1
            if val > best_val:
                best, best_val = i, val
        chosen.append(best)
        remaining.discard(best)
    return chosen, evals


def pair_scan_selection(p, f, k):
    """Quét mọi cặp, chọn k bước theo influence cặp tốt nhất chứa bước đó.

    Giá: C(n,2) lần đánh giá influence cặp so n lần influence đơn.
    Trả về (danh sách đã chọn, số cặp đã quét).
    """
    n = len(p)
    best_pair = [0.0] * n
    evals = 0
    for i, j in itertools.combinations(range(n), 2):
        val = set_influence(p, f, (i, j))
        evals += 1
        best_pair[i] = max(best_pair[i], val)
        best_pair[j] = max(best_pair[j], val)
    return topk(best_pair, k), evals


def knapsack_exact(scores, costs, budget):
    """Chọn tập điểm tối đa trong ngân sách chi phí nguyên (DP chính xác)."""
    n = len(scores)
    dp = [[0.0] * (budget + 1) for _ in range(n + 1)]
    for i in range(n):
        for b in range(budget + 1):
            dp[i + 1][b] = dp[i][b]
            if costs[i] <= b:
                dp[i + 1][b] = max(dp[i + 1][b],
                                   dp[i][b - costs[i]] + scores[i])
    chosen, b = [], budget
    for i in range(n, 0, -1):
        if dp[i][b] != dp[i - 1][b]:
            chosen.append(i - 1)
            b -= costs[i - 1]
    return sorted(chosen), dp[n][budget]


def knapsack_greedy_ratio(scores, costs, budget):
    """Greedy theo tỉ lệ điểm/chi phí."""
    order = sorted(range(len(scores)),
                   key=lambda i: (-scores[i] / costs[i], i))
    chosen, spent = [], 0
    for i in order:
        if spent + costs[i] <= budget:
            chosen.append(i)
            spent += costs[i]
    return sorted(chosen), sum(scores[i] for i in chosen)


# --------------------------------------------------------------------------
# Probe hữu hạn: ước lượng influence từ m rollout mỗi nhánh
# --------------------------------------------------------------------------

def _sample_answer(p, f, fixed, rng):
    x = tuple(fixed[i] if i in fixed
              else (1 if rng.random() < p[i] else 0) for i in range(len(p)))
    return f(x)


def estimate_influence_mc(p, f, i, m, rng):
    """JSD plug-in từ m rollout mỗi nhánh cố định x_i=0 / x_i=1.

    Plug-in JSD chệch dương: ngay cả khi influence thật = 0, hai mẫu hữu hạn
    gần như không bao giờ trùng phân phối, nên ước lượng có sàn ~ 1/m.
    """
    dists = []
    for v in (0, 1):
        counts = {}
        for _ in range(m):
            y = _sample_answer(p, f, {i: v}, rng)
            counts[y] = counts.get(y, 0) + 1
        dists.append({y: c / m for y, c in counts.items()})
    return jsd(dists[0], dists[1])


def estimate_paired_flip_mc(p, f, i, m, rng):
    """Ước lượng paired flip từ m rollout dùng chung: không chệch, var <= 1/(4m)."""
    hits = 0
    for _ in range(m):
        x = [1 if rng.random() < q else 0 for q in p]
        y0 = f(tuple(x))
        x[i] ^= 1
        if f(tuple(x)) != y0:
            hits += 1
    return hits / m


# --------------------------------------------------------------------------
# Gom lá theo intervention family
# --------------------------------------------------------------------------

def aggregate_families(leaves, mode):
    """Gom điểm lá theo family: leaves là list (family, điểm).

    mode: "sum" (hậu duệ trùng lặp cộng dồn — cách paper cảnh báo),
    "max", "mean", "dedup" (mỗi family tính một lần theo lá đầu tiên,
    tương đương max khi các lá trùng lặp có cùng điểm).
    Trả về dict family -> điểm gom.
    """
    by_family = {}
    for family, score in leaves:
        by_family.setdefault(family, []).append(score)
    if mode == "sum":
        return {fam: sum(s) for fam, s in by_family.items()}
    if mode == "max":
        return {fam: max(s) for fam, s in by_family.items()}
    if mode == "mean":
        return {fam: sum(s) / len(s) for fam, s in by_family.items()}
    if mode == "dedup":
        return {fam: s[0] for fam, s in by_family.items()}
    raise ValueError(f"mode không biết: {mode}")
