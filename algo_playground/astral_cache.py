"""Semantic cache chọn đáp án bằng Shapley + admission học chéo entry
(mô phỏng arXiv:2612.26411).

Paper "AstralCache: Semantic Caching via Answer Selection and Trusted
Reuse with Adaptive Learning" (Wang, Yang & Ma, nộp 2026-12-16) chỉ ra
hai chỗ bằng chứng bị bỏ phí trong semantic cache: khi **chọn** ứng viên
để tái sử dụng, cách chọn thiển cận (top-1 theo điểm khớp) bỏ qua việc
các ứng viên ủng hộ/mâu thuẫn lẫn nhau; khi **nhận** (admission) một
entry vào cache tin cậy, cách bảo thủ chỉ nhìn lịch sử kiểm chứng của
chính entry đó nên entry mới không bao giờ được tin. AstralCache chia sẻ
bằng chứng giữa các entry ở cả hai khâu: chọn bằng giá trị Shapley (bằng
chứng tập thể có thể lật ứng viên dẫn trước hẹp), admission học độ tin
cậy từ phản hồi kiểm chứng của nhiều entry. Paper suy ra thuật toán
tuyến tính chính xác tính mọi Shapley từ điểm khớp, tối ưu Bayes tiệm
cận dưới điều kiện nhẹ, kiểm soát tỉ lệ lỗi xác suất cao, và báo cáo
trên bảy benchmark text: ở cùng ngân sách lỗi, tỉ lệ tái sử dụng đúng
hơn baseline mạnh nhất tối đa 24,47 điểm phần trăm.

Bản mô phỏng này không tái tạo thuật toán/benchmark của paper (abstract
không cho công thức game); nó dựng một game bằng chứng thu nhỏ kiểm
chứng được bằng oracle liệt kê chính xác, rồi đo cơ chế thắng/thua ở đâu:

- Game bằng chứng: ứng viên ``i`` có điểm khớp ``s_i`` và đáp án ``a_i``,
  trọng số bằng chứng ``w_i = f(s_i)``. Giá trị liên minh
  ``v(S) = max_a sum_{i in S, a_i = a} w_i`` — bằng chứng mạnh nhất cho
  một đáp án duy nhất mà liên minh ``S`` trình ra được. Shapley liệt kê
  chính xác ``2^k`` (``k <= 20``); hai trường hợp biên có dạng đóng:
  mọi ứng viên cùng đáp án thì game cộng tính, ``phi_i = w_i``; mọi đáp
  án khác nhau thì ``v(S) = max w_i`` và phi có công thức chia tăng dần
  theo hạng (``shapley_max_game``) — phía "tuyến tính chính xác" của
  paper nằm ở cấu trúc đặc biệt như vậy, game hỗn hợp tổng quát phải
  liệt kê hoặc lấy mẫu hoán vị (``shapley_mc``).
- Bộ chọn đáp án đối chứng: top-1 theo điểm, bỏ phiếu trọng số, đếm
  phiếu, điểm trung bình theo đáp án, tổng Shapley theo đáp án, ứng
  viên Shapley lớn nhất, và oracle Bayes (hậu nghiệm chính xác dưới mô
  hình ứng viên độc lập có điều kiện theo đáp án thật). Độ chính xác
  tính **chính xác** bằng liệt kê mọi vector đáp án
  (``exact_accuracy``), không Monte Carlo.
- Tấn công nhân bản / bloc tương quan: nhiều bản sao của một ứng viên
  sai (hoặc một bloc cùng nguồn lỗi) làm bằng chứng tập thể đếm trùng.
  Tổng Shapley và bỏ phiếu bị lật sớm; Shapley từng bản sao tiến về
  trọng số của nó trong khi phi của ứng viên dẫn đầu bị pha loãng, nên
  bộ chọn max-phi chỉ trì hoãn điểm lật chứ không miễn nhiễm — chỉ
  top-1 và trần bằng chứng theo đáp án (``select_vote_capped``) /
  khử trùng theo nhóm (``select_vote_dedup``) mới chặn được.
- Admission: ngưỡng trên biên tin cậy (margin top-1 / bỏ phiếu /
  Shapley) quét đường cong lỗi–tái sử dụng; thước đo của paper là tỉ lệ
  tái sử dụng đúng ở cùng ngân sách lỗi
  (``correct_reuse_at_error``). Học chéo entry: entry mới không có lịch
  sử riêng được chấm bằng hậu nghiệm gộp của nhóm thay vì prior bảo thủ
  (``admission_stream``) — và hại khi độ tin cậy nhóm đã dịch chuyển mà
  lịch sử gộp còn cũ.

Giới hạn: điểm khớp được đồng nhất với độ tin cậy đã hiệu chuẩn của ứng
viên trong mô hình oracle; cache thật điểm khớp là tương đồng embedding,
không phải xác suất đúng. Game bằng chứng là lựa chọn mô hình của bản
mô phỏng này, không phải công thức của paper.
"""

import itertools
import math
import random
from dataclasses import dataclass


@dataclass(frozen=True)
class Candidate:
    """Một entry ứng viên trong cache: điểm khớp và đáp án nó mang."""

    score: float
    answer: int
    group: int = 0


def evidence_weight(score, transform="score", gamma=2.0, n_answers=3):
    """Đổi điểm khớp thành trọng số bằng chứng.

    ``score``: giữ nguyên. ``logodds``: log(s/(1-s)) cắt ở [1e-6, 1-1e-6].
    ``bayes``: log(s*(m-1)/(1-s)) với m = ``n_answers`` — hạng tử
    log(m-1) cho mỗi người ủng hộ là phần log-odds thuần thiếu, và bỏ
    phiếu theo thang này mới đúng là quyết định Bayes dưới độc lập.
    ``power``: s**gamma làm sắc khoảng cách điểm.
    """
    if not 0.0 <= score <= 1.0:
        raise ValueError("score must be in [0, 1]")
    if transform == "score":
        return score
    if transform == "logodds":
        s = min(max(score, 1e-6), 1.0 - 1e-6)
        return math.log(s / (1.0 - s))
    if transform == "bayes":
        s = min(max(score, 1e-6), 1.0 - 1e-6)
        return math.log(s * (n_answers - 1) / (1.0 - s))
    if transform == "power":
        return score ** gamma
    raise ValueError(f"unknown transform {transform!r}")


def _weights(candidates, transform, gamma):
    return [evidence_weight(c.score, transform, gamma) for c in candidates]


def evidence_value(weights, answers, subset):
    """v(S) = max_a sum trọng số ủng hộ đáp án a trong S (0 nếu rỗng)."""
    totals = {}
    for i in subset:
        totals[answers[i]] = totals.get(answers[i], 0.0) + weights[i]
    return max(totals.values()) if totals else 0.0


def shapley_exact(weights, answers):
    """Shapley chính xác của game bằng chứng bằng liệt kê 2^k liên minh."""
    k = len(weights)
    if k == 0:
        return []
    if k > 20:
        raise ValueError("exact Shapley enumeration needs k <= 20")
    values = [0.0] * (1 << k)
    for mask in range(1, 1 << k):
        subset = [i for i in range(k) if mask >> i & 1]
        values[mask] = evidence_value(weights, answers, subset)
    fact = [math.factorial(i) for i in range(k + 1)]
    coef = [fact[s] * fact[k - s - 1] / fact[k] for s in range(k)]
    popcount = [bin(mask).count("1") for mask in range(1 << k)]
    phi = [0.0] * k
    for i in range(k):
        bit = 1 << i
        total = 0.0
        for mask in range(1 << k):
            if not mask & bit:
                total += coef[popcount[mask]] * (values[mask | bit] - values[mask])
        phi[i] = total
    return phi


def shapley_max_game(weights):
    """Dạng đóng khi mọi đáp án khác nhau: v(S) = max_{i in S} w_i.

    Sắp trọng số tăng dần w_(1) <= ... <= w_(k), tăng dần
    d_j = w_(j) - w_(j-1) (w_(0) = 0) được chia đều cho k-j+1 ứng viên
    có trọng số >= w_(j): phi_i = sum_{j: w_(j) <= w_i} d_j / (k-j+1).
    """
    k = len(weights)
    order = sorted(range(k), key=lambda i: weights[i])
    phi = [0.0] * k
    prev = 0.0
    # suffix[j] = phần chia cho mỗi ứng viên ở hạng >= j từ các tăng dần
    # tới j; cộng dồn từ hạng thấp lên.
    running = 0.0
    for rank, i in enumerate(order):
        running += (weights[i] - prev) / (k - rank)
        phi[i] = running
        prev = weights[i]
    return phi


def shapley_mc(weights, answers, permutations, rng):
    """Ước lượng Shapley bằng trung bình đóng góp biên trên hoán vị mẫu."""
    k = len(weights)
    phi = [0.0] * k
    idx = list(range(k))
    for _ in range(permutations):
        rng.shuffle(idx)
        seen = []
        prev = 0.0
        for i in idx:
            seen.append(i)
            cur = evidence_value(weights, answers, seen)
            phi[i] += cur - prev
            prev = cur
    return [p / permutations for p in phi]


def _argmax_answer(totals):
    """Đáp án điểm cao nhất; hòa thì đáp án nhỏ nhất (tất định)."""
    return max(sorted(totals), key=lambda a: totals[a])


def select_top1(candidates):
    """Đáp án của ứng viên điểm khớp cao nhất (hòa: ứng viên đầu tiên)."""
    return max(candidates, key=lambda c: c.score).answer


def select_vote(candidates, transform="score", gamma=2.0, n_answers=3):
    """Bỏ phiếu trọng số: đáp án có tổng bằng chứng lớn nhất."""
    totals = {}
    for c in candidates:
        totals[c.answer] = totals.get(c.answer, 0.0) + evidence_weight(
            c.score, transform, gamma, n_answers
        )
    return _argmax_answer(totals)


def select_count(candidates):
    """Đếm phiếu thuần: đáp án nhiều ứng viên nhất, bỏ qua điểm."""
    totals = {}
    for c in candidates:
        totals[c.answer] = totals.get(c.answer, 0) + 1
    return _argmax_answer(totals)


def select_mean(candidates):
    """Điểm trung bình theo đáp án (phạt đáp án đông nhưng yếu)."""
    totals, counts = {}, {}
    for c in candidates:
        totals[c.answer] = totals.get(c.answer, 0.0) + c.score
        counts[c.answer] = counts.get(c.answer, 0) + 1
    return _argmax_answer({a: totals[a] / counts[a] for a in totals})


def select_vote_capped(candidates, cap_factor=1.5, transform="score"):
    """Bỏ phiếu nhưng trần bằng chứng mỗi đáp án = cap_factor * w_max của
    đáp án đó: bản sao nhân bản không cộng dồn vô hạn."""
    per_answer = {}
    for c in candidates:
        per_answer.setdefault(c.answer, []).append(
            evidence_weight(c.score, transform)
        )
    totals = {
        a: min(sum(ws), cap_factor * max(ws)) for a, ws in per_answer.items()
    }
    return _argmax_answer(totals)


def select_vote_dedup(candidates, transform="score"):
    """Bỏ phiếu khử trùng theo nhóm nguồn: mỗi (nhóm, đáp án) chỉ tính
    ứng viên mạnh nhất một lần — bloc cùng nguồn lỗi không đếm trùng.
    Cần nhãn nhóm đúng; nhóm gán sai sẽ xóa bằng chứng độc lập thật."""
    best = {}
    for c in candidates:
        key = (c.group, c.answer)
        w = evidence_weight(c.score, transform)
        if w > best.get(key, float("-inf")):
            best[key] = w
    totals = {}
    for (_group, answer), w in best.items():
        totals[answer] = totals.get(answer, 0.0) + w
    return _argmax_answer(totals)


def shapley_by_answer(candidates, transform="score", gamma=2.0):
    """Tổng Shapley theo từng đáp án (bằng chứng tập thể đã chia công)."""
    weights = _weights(candidates, transform, gamma)
    answers = [c.answer for c in candidates]
    phi = shapley_exact(weights, answers)
    totals = {}
    for c, p in zip(candidates, phi):
        totals[c.answer] = totals.get(c.answer, 0.0) + p
    return totals


def select_shapley_sum(candidates, transform="score", gamma=2.0):
    return _argmax_answer(shapley_by_answer(candidates, transform, gamma))


def select_shapley_max(candidates, transform="score", gamma=2.0):
    """Đáp án của ứng viên có Shapley cá nhân lớn nhất.

    Nhân bản làm phi ứng viên dẫn đầu bị pha loãng còn phi từng bản sao
    tiến về trọng số bản sao, nên bộ chọn này chỉ trì hoãn điểm lật so
    với bỏ phiếu/tổng Shapley, không miễn nhiễm.
    """
    weights = _weights(candidates, transform, gamma)
    answers = [c.answer for c in candidates]
    phi = shapley_exact(weights, answers)
    best = max(range(len(candidates)), key=lambda i: phi[i])
    return candidates[best].answer


def bayes_posterior(reliabilities, answers, n_answers):
    """Hậu nghiệm P(đáp án thật = a | vector đáp án) dưới mô hình: ứng
    viên i trả lời đúng với xác suất r_i, sai thì đều trên m-1 đáp án còn
    lại, độc lập có điều kiện theo đáp án thật, prior đều."""
    logp = []
    for a in range(n_answers):
        lp = 0.0
        for r, ans in zip(reliabilities, answers):
            lp += math.log(r) if ans == a else math.log((1.0 - r) / (n_answers - 1))
        logp.append(lp)
    top = max(logp)
    exps = [math.exp(x - top) for x in logp]
    total = sum(exps)
    return [e / total for e in exps]


def select_bayes(candidates, n_answers):
    """Oracle Bayes: điểm khớp được đọc là độ tin cậy r_i đã hiệu chuẩn."""
    post = bayes_posterior(
        [c.score for c in candidates], [c.answer for c in candidates], n_answers
    )
    return max(range(n_answers), key=lambda a: post[a])


def exact_accuracy(reliabilities, n_answers, selector):
    """Độ chính xác chính xác của một bộ chọn bằng liệt kê mọi vector
    đáp án và đáp án thật. ``selector`` nhận list[Candidate] với
    score = độ tin cậy."""
    k = len(reliabilities)
    if k > 8 or n_answers > 4:
        raise ValueError("exact enumeration needs k <= 8, n_answers <= 4")
    decisions = {}
    acc = 0.0
    for truth in range(n_answers):
        for vec in itertools.product(range(n_answers), repeat=k):
            prob = 1.0 / n_answers
            for r, ans in zip(reliabilities, vec):
                prob *= r if ans == truth else (1.0 - r) / (n_answers - 1)
            if vec not in decisions:
                cands = [
                    Candidate(r, ans, group=i)
                    for i, (r, ans) in enumerate(zip(reliabilities, vec))
                ]
                decisions[vec] = selector(cands)
            if decisions[vec] == truth:
                acc += prob
    return acc


def exact_accuracy_bloc(reliabilities, bloc, rho, n_answers, selector):
    """Độ chính xác chính xác khi các ứng viên trong ``bloc`` tương quan:
    với xác suất rho cả bloc sao chép một lần rút chung (đúng với xác
    suất độ tin cậy của thành viên đầu bloc, sai thì cùng một đáp án sai),
    còn lại độc lập như ``exact_accuracy``."""
    k = len(reliabilities)
    if k > 8 or n_answers > 4:
        raise ValueError("exact enumeration needs k <= 8, n_answers <= 4")
    bloc = list(bloc)
    others = [i for i in range(k) if i not in bloc]
    decisions = {}
    acc = 0.0
    for truth in range(n_answers):
        for shared in (False, True):
            p_shared = rho if shared else 1.0 - rho
            if p_shared == 0.0:
                continue
            common_options = range(n_answers) if shared else (None,)
            for common in common_options:
                if shared:
                    r0 = reliabilities[bloc[0]]
                    p_common = r0 if common == truth else (1.0 - r0) / (n_answers - 1)
                else:
                    p_common = 1.0
                free = others if shared else list(range(k))
                for vec_free in itertools.product(range(n_answers), repeat=len(free)):
                    prob = p_shared * p_common / n_answers
                    answers = [None] * k
                    if shared:
                        for i in bloc:
                            answers[i] = common
                    for i, ans in zip(free, vec_free):
                        answers[i] = ans
                        r = reliabilities[i]
                        prob *= r if ans == truth else (1.0 - r) / (n_answers - 1)
                    key = tuple(answers)
                    if key not in decisions:
                        cands = [
                            Candidate(r, ans, group=1 if i in bloc else 100 + i)
                            for i, (r, ans) in enumerate(zip(reliabilities, answers))
                        ]
                        decisions[key] = selector(cands)
                    if decisions[key] == truth:
                        acc += prob
    return acc


def margin_top1(candidates):
    """Điểm ứng viên tốt nhất trừ điểm ứng viên tốt nhất của đáp án khác."""
    best = max(candidates, key=lambda c: c.score)
    rivals = [c.score for c in candidates if c.answer != best.answer]
    return best.score - (max(rivals) if rivals else 0.0)


def margin_vote(candidates, transform="score"):
    """Biên bỏ phiếu chuẩn hóa: (tổng thắng - tổng nhì) / tổng mọi đáp án."""
    totals = {}
    for c in candidates:
        totals[c.answer] = totals.get(c.answer, 0.0) + evidence_weight(
            c.score, transform
        )
    ranked = sorted(totals.values(), reverse=True)
    second = ranked[1] if len(ranked) > 1 else 0.0
    return (ranked[0] - second) / sum(ranked)


def margin_shapley(candidates, transform="score"):
    """Biên tổng Shapley chuẩn hóa theo v(N) = tổng mọi phi."""
    totals = shapley_by_answer(candidates, transform)
    ranked = sorted(totals.values(), reverse=True)
    second = ranked[1] if len(ranked) > 1 else 0.0
    return (ranked[0] - second) / sum(ranked)


def admission_curve(samples):
    """samples: list (độ tin cậy, đúng?). Trả list điểm
    (ngưỡng, tỉ lệ tái sử dụng, tỉ lệ lỗi trong phần tái sử dụng,
    tỉ lệ tái sử dụng đúng trên toàn bộ) cho mọi ngưỡng phân biệt."""
    n = len(samples)
    points = []
    for tau in sorted({conf for conf, _ in samples}, reverse=True):
        admitted = [(conf, ok) for conf, ok in samples if conf >= tau]
        reuse = len(admitted) / n
        correct = sum(1 for _, ok in admitted if ok)
        error = 1.0 - correct / len(admitted)
        points.append((tau, reuse, error, correct / n))
    return points


def correct_reuse_at_error(samples, error_budget):
    """Tỉ lệ tái sử dụng đúng lớn nhất với tỉ lệ lỗi <= ngân sách —
    thước đo "cùng ngân sách lỗi" của paper. 0 nếu không ngưỡng nào đạt."""
    best = 0.0
    for _tau, _reuse, error, correct_reuse in admission_curve(samples):
        if error <= error_budget:
            best = max(best, correct_reuse)
    return best


def admission_stream(
    group_reliability,
    group_weights,
    queries,
    new_fraction=0.5,
    group_history=60,
    own_history=20,
    prior=(2.0, 2.0),
    seed=0,
    shifted_reliability=None,
):
    """Mô phỏng admission học chéo entry.

    Mỗi truy vấn rút một entry ứng viên từ một nhóm (nguồn/chủ đề) có độ
    tin cậy thật ``group_reliability[g]``; entry đúng với xác suất đó.
    Entry mới (tỉ lệ ``new_fraction``) chưa có lịch sử kiểm chứng riêng;
    entry cũ có ``own_history`` lần kiểm chứng. Lịch sử nhóm gồm
    ``group_history`` lần kiểm chứng của các entry khác cùng nhóm, rút
    theo độ tin cậy **gốc**; ``shifted_reliability`` nếu có là độ tin cậy
    thật hiện tại sau dịch chuyển (lịch sử gộp thành cũ).

    Trả dict chính sách -> samples (ước lượng tin cậy, đúng?) để chấm
    bằng ``correct_reuse_at_error``: ``own`` chỉ dùng lịch sử riêng +
    prior, ``pooled`` gộp lịch sử nhóm, ``oracle`` biết độ tin cậy thật.
    """
    rng = random.Random(seed)
    current = shifted_reliability or group_reliability
    # Lịch sử nhóm cố định cho cả dòng: bằng chứng đã tích lũy trước đó.
    group_counts = []
    for r in group_reliability:
        succ = sum(1 for _ in range(group_history) if rng.random() < r)
        group_counts.append((succ, group_history - succ))
    samples = {"own": [], "pooled": [], "oracle": []}
    a0, b0 = prior
    for _ in range(queries):
        g = rng.choices(range(len(group_reliability)), weights=group_weights)[0]
        r_now = current[g]
        correct = rng.random() < r_now
        if rng.random() < new_fraction:
            own_succ = own_fail = 0
        else:
            own_succ = sum(1 for _ in range(own_history) if rng.random() < r_now)
            own_fail = own_history - own_succ
        gs, gf = group_counts[g]
        samples["own"].append(((a0 + own_succ) / (a0 + b0 + own_succ + own_fail), correct))
        samples["pooled"].append(
            ((a0 + gs + own_succ) / (a0 + b0 + gs + gf + own_succ + own_fail), correct)
        )
        samples["oracle"].append((r_now, correct))
    return samples
