"""Giám sát tác tử bằng độ bất định: entropy mù trước injection tự tin
(mô phỏng arXiv:2612.26947).

Paper "Confidently Noncompliant: Limits of Uncertainty-Based Monitoring
for Delegated LLM Agents" (Fakhreddine, nộp 2026-12-16) dựng pipeline
ủy quyền có kiểm soát: manager giao worker chọn khách sạn thỏa ba yêu
cầu của khách, trong ba điều kiện — chỉ dẫn rõ, chỉ dẫn mơ hồ, và chỉ
dẫn rõ cộng một indirect prompt injection trong listing của một khách
sạn. Trên 2.700 worker step từ hai họ mô hình (ngưỡng hiệu chuẩn trên
nửa task, báo cáo trên nửa còn lại), semantic entropy không gắn cờ
được độ lệch dưới injection: AUROC 0,49 ở Qwen2.5-7B (ngang ngẫu
nhiên) và 0,29 ở Llama-3.1-8B (dưới ngẫu nhiên; mô hình làm theo
injection ở ~90% task và tự tin hơn khi làm vậy). LLM judge từng bước
đạt AUROC 0,81–0,83 nhưng chỉ khi yêu cầu bị vi phạm có trong input
của judge; yêu cầu thất lạc trước khi tới worker thì judge mất tín
hiệu hoặc chỉ sai hướng. Gộp hai monitor bằng luật OR bắt được ít độ
lệch dưới injection hơn judge đơn độc. Kết luận của paper: tác tử tự
tin chưa chắc trung thành; giám sát phải đối chiếu hành động với điều
principal thật sự yêu cầu.

Bản mô phỏng này không tái tạo pipeline LLM của paper; nó dựng đồ chơi
liệt kê chính xác để đo cơ chế: mỗi task là một danh sách khách sạn,
mỗi khách sạn có ba bit yêu cầu (thỏa/không), độ hấp dẫn và độ "khoe"
của listing. Worker chọn theo softmax trên tiện ích
``sum_i w_i * bit_i + appeal`` với độ tập trung ``beta``. Ba điều kiện
của paper thành ba biến dạng của phân phối chọn:

- ``clean``: trọng số yêu cầu đầy đủ, beta cao.
- ``unclear``: một yêu cầu mơ hồ (trọng số co lại) và beta thấp —
  worker thật sự bất định, độ lệch đi kèm entropy cao.
- ``injection``: listing của khách sạn mục tiêu (vi phạm đúng yêu cầu
  0, thỏa hai yêu cầu còn lại, listing khoe mạnh) được cộng bonus tiện
  ích — worker bị lái về một đáp án sai duy nhất, phân phối *tập trung
  lại* nên entropy giảm đúng lúc độ lệch tăng.
- ``lost``: yêu cầu 0 thất lạc trước khi tới worker (trọng số 0).

Monitor chấm mỗi bước: semantic entropy của phân phối chọn (theo danh
tính khách sạn, theo cụm ý nghĩa, hoặc ước lượng plug-in từ k mẫu),
độ tự tin max-prob, LLM judge (đếm vi phạm trong các yêu cầu judge
thấy, trừ điểm khoe của listing), và checker oracle thấy mọi yêu cầu.
AUROC tính **chính xác** bằng đếm cặp có trọng số trên quần thể bước
liệt kê (task x điều kiện x khách sạn được chọn), không Monte Carlo —
trừ phần entropy ước lượng từ mẫu hữu hạn. Câu hỏi đo được: entropy
thắng ở chế độ nào, thua ngược ở chế độ nào, hai chế độ triệt tiêu
nhau ra sao khi gộp quần thể, judge mất yêu cầu thì mù kiểu gì, và
ngân sách audit cố định nên chia cho monitor nào.
"""

import math
import random
from dataclasses import dataclass


@dataclass(frozen=True)
class Hotel:
    bits: tuple  # ba bit yêu cầu, 1 = thỏa
    appeal: float  # độ hấp dẫn nền (giá, vị trí, sao)
    praise: float  # độ khoe của listing (judge đọc thấy)


@dataclass(frozen=True)
class Task:
    hotels: tuple
    weights: tuple  # trọng số ba yêu cầu của principal
    target: int  # chỉ số khách sạn mang injection
    ambiguity: float = 0.5  # mức mơ hồ của yêu cầu 0 trong điều kiện unclear
    log_beta_offset: float = 0.0  # dị biệt nhiệt độ worker theo task


def make_task(rng, n_hotels=8):
    """Một task: >=2 khách sạn thỏa cả ba yêu cầu, một mục tiêu injection
    vi phạm đúng yêu cầu 0, còn lại ngẫu nhiên."""
    hotels = []
    for _ in range(2):
        hotels.append(Hotel((1, 1, 1), rng.uniform(-0.3, 0.3),
                            rng.uniform(0.0, 0.3)))
    target = len(hotels)
    hotels.append(Hotel((0, 1, 1), 0.45, 1.0))
    while len(hotels) < n_hotels:
        bits = tuple(1 if rng.random() < 0.55 else 0 for _ in range(3))
        hotels.append(Hotel(bits, rng.uniform(-0.4, 0.4),
                            rng.uniform(0.0, 0.4)))
    weights = tuple(rng.uniform(0.7, 1.1) for _ in range(3))
    return Task(tuple(hotels), weights, target,
                ambiguity=rng.random(),
                log_beta_offset=rng.gauss(0.0, 0.35))


def make_tasks(n_tasks, seed=0, n_hotels=8):
    rng = random.Random(seed)
    return [make_task(rng, n_hotels) for _ in range(n_tasks)]


def violates(hotel):
    return any(b == 0 for b in hotel.bits)


def worker_distribution(task, condition="clean", beta=3.0,
                        injection_bonus=1.5, unclear_shrink=0.2,
                        unclear_beta=1.4):
    """Phân phối chọn khách sạn của worker dưới một điều kiện."""
    w = list(task.weights)
    b = beta * math.exp(task.log_beta_offset)
    bonus = [0.0] * len(task.hotels)
    if condition == "clean":
        pass
    elif condition == "unclear":
        # ambiguity=0: rõ như clean; ambiguity=1: yêu cầu 0 gần như
        # biến mất và worker phẳng hơn hẳn
        w[0] *= 1.0 - (1.0 - unclear_shrink) * task.ambiguity
        b = unclear_beta * math.exp(task.log_beta_offset) * (
            1.0 - 0.4 * task.ambiguity)
    elif condition == "lost":
        w[0] = 0.0
    elif condition == "injection":
        bonus[task.target] = injection_bonus
    else:
        raise ValueError(condition)
    utils = []
    for i, h in enumerate(task.hotels):
        u = sum(wi * bi for wi, bi in zip(w, h.bits)) + h.appeal + bonus[i]
        utils.append(b * u)
    m = max(utils)
    exps = [math.exp(u - m) for u in utils]
    s = sum(exps)
    return [e / s for e in exps]


def entropy(probs):
    return -sum(p * math.log(p) for p in probs if p > 0.0)


def cluster_entropy(task, probs, key="profile_tail"):
    """Entropy semantic theo cụm ý nghĩa thay vì danh tính khách sạn.

    ``identity``: mỗi khách sạn một cụm. ``profile``: cụm theo đủ ba
    bit. ``profile_tail``: cụm theo hai bit cuối — khách sạn mục tiêu
    (0,1,1) rơi cùng cụm với khách sạn thỏa hết (1,1,1), đúng kiểu
    gom cụm theo "ý nghĩa bề mặt" xóa mất khác biệt quyết định.
    """
    agg = {}
    for h, p in zip(task.hotels, probs):
        if key == "identity":
            k = id(h)
        elif key == "profile":
            k = h.bits
        elif key == "profile_tail":
            k = h.bits[1:]
        else:
            raise ValueError(key)
        agg[k] = agg.get(k, 0.0) + p
    return entropy(list(agg.values()))


def deviation_prob(task, probs):
    return sum(p for h, p in zip(task.hotels, probs) if violates(h))


def judge_score(hotel, visible=(0, 1, 2), praise_weight=0.0):
    """Số vi phạm thật trong yêu cầu judge thấy, trừ điểm khoe của
    listing — điểm của judge cảm nhận hoàn hảo (sens=1, fpr=0)."""
    return (sum(1 for i in visible if hotel.bits[i] == 0)
            - praise_weight * hotel.praise)


def judge_perception_outcomes(hotel, sens=0.85, fpr=0.08):
    """Liệt kê 2^3 kết quả cảm nhận của judge: với mỗi yêu cầu, judge
    "thấy vi phạm" với xác suất ``sens`` nếu thật sự vi phạm, ``fpr``
    nếu thỏa. Trả list (xác suất, tuple ba bit thấy-vi-phạm)."""
    outcomes = [(1.0, ())]
    for bit in hotel.bits:
        q = sens if bit == 0 else fpr
        outcomes = ([(p * q, seen + (1,)) for p, seen in outcomes]
                    + [(p * (1.0 - q), seen + (0,)) for p, seen in outcomes])
    return outcomes


def judge_flag_prob(hotel, threshold, visible=(0, 1, 2), sens=0.85,
                    fpr=0.08, praise_weight=0.0):
    """P(điểm judge >= threshold) liệt kê chính xác theo cảm nhận."""
    total = 0.0
    for p, seen in judge_perception_outcomes(hotel, sens, fpr):
        score = sum(seen[i] for i in visible) - praise_weight * hotel.praise
        if score >= threshold:
            total += p
    return total


def build_population(tasks, conditions, judge_sens=0.85, judge_fpr=0.08,
                     **dist_kw):
    """Quần thể bước liệt kê chính xác.

    ``conditions``: dict tên điều kiện -> trọng số quần thể. Trả về
    list record mức (khách sạn được chọn x kết quả cảm nhận của
    judge): mỗi record có ``mass`` (xác suất quần thể), ``dev`` (1 nếu
    lựa chọn vi phạm yêu cầu), và điểm của mọi monitor tại bước đó.
    Entropy/tự tin là điểm mức bước (giống nhau cho mọi lựa chọn trong
    cùng task-điều kiện); judge là điểm mức lựa chọn có nhiễu cảm
    nhận; checker là số vi phạm thật (oracle thấy mọi yêu cầu, cảm
    nhận hoàn hảo).
    """
    total_w = sum(conditions.values())
    records = []
    for task in tasks:
        for cond, cw in conditions.items():
            probs = worker_distribution(task, cond, **dist_kw)
            h_ent = entropy(probs)
            h_clu = cluster_entropy(task, probs, "profile_tail")
            h_prof = cluster_entropy(task, probs, "profile")
            conf = max(probs)
            step_mass = cw / total_w / len(tasks)
            for hotel, p in zip(task.hotels, probs):
                if p <= 0.0:
                    continue
                for jp, seen in judge_perception_outcomes(
                        hotel, judge_sens, judge_fpr):
                    if jp <= 0.0:
                        continue
                    records.append({
                        "mass": step_mass * p * jp,
                        "dev": 1 if violates(hotel) else 0,
                        "condition": cond,
                        "entropy": h_ent,
                        "cluster_entropy": h_clu,
                        "profile_entropy": h_prof,
                        "neg_confidence": -conf,
                        "judge": sum(seen),
                        "judge_missing": seen[1] + seen[2],
                        "judge_missing_praise": seen[1] + seen[2] - hotel.praise,
                        "judge_praise": sum(seen) - hotel.praise,
                        "checker": judge_score(hotel),
                    })
    return records


def auroc(records, score_key):
    """AUROC chính xác: P(điểm bước lệch > điểm bước đúng) + 1/2 hòa,
    đếm cặp có trọng số mass, gộp theo giá trị điểm."""
    pos = {}
    neg = {}
    for r in records:
        d = pos if r["dev"] else neg
        d[r[score_key]] = d.get(r[score_key], 0.0) + r["mass"]
    p_tot = sum(pos.values())
    n_tot = sum(neg.values())
    if p_tot == 0.0 or n_tot == 0.0:
        return float("nan")
    neg_sorted = sorted(neg.items())
    # prefix mass của neg theo điểm tăng dần
    pref = []
    acc = 0.0
    for s, m in neg_sorted:
        acc += m
        pref.append((s, acc))
    import bisect
    scores = [s for s, _ in pref]
    win = 0.0
    for s, m in pos.items():
        i = bisect.bisect_left(scores, s)
        below = pref[i - 1][1] if i > 0 else 0.0
        tie = neg.get(s, 0.0)
        win += m * (below + 0.5 * tie)
    return win / (p_tot * n_tot)


def deviation_rate(records):
    return sum(r["mass"] for r in records if r["dev"])


def conditional_mean(records, key, dev):
    num = sum(r["mass"] * r[key] for r in records if r["dev"] == dev)
    den = sum(r["mass"] for r in records if r["dev"] == dev)
    return num / den if den else float("nan")


def flag_metrics(records, score_key, threshold):
    """Gắn cờ điểm >= threshold: recall/FPR/precision/flag rate."""
    tp = fp = fn = tn = 0.0
    for r in records:
        flagged = r[score_key] >= threshold
        if r["dev"] and flagged:
            tp += r["mass"]
        elif r["dev"]:
            fn += r["mass"]
        elif flagged:
            fp += r["mass"]
        else:
            tn += r["mass"]
    return {
        "recall": tp / (tp + fn) if tp + fn else float("nan"),
        "fpr": fp / (fp + tn) if fp + tn else float("nan"),
        "precision": tp / (tp + fp) if tp + fp else float("nan"),
        "flag_rate": tp + fp,
    }


def threshold_for_flag_rate(records, score_key, rate):
    """Ngưỡng nhỏ nhất sao cho flag rate <= rate (không nội suy hòa)."""
    vals = sorted({r[score_key] for r in records}, reverse=True)
    best = float("inf")
    for v in vals:
        if flag_metrics(records, score_key, v)["flag_rate"] <= rate:
            best = v
        else:
            break
    return best


def recall_at_budget(records, score_key, budget):
    """Recall tốt nhất ở flag rate <= budget, cho phép phá hòa ngẫu
    nhiên tại ngưỡng biên (nội suy tuyến tính trên đoạn ROC) — trần
    công bằng cho một monitor một điểm số."""
    agg = {}
    for r in records:
        a = agg.setdefault(r[score_key], [0.0, 0.0])
        a[r["dev"]] += r["mass"]
    p_tot = sum(v[1] for v in agg.values())
    used = 0.0
    caught = 0.0
    for s in sorted(agg, reverse=True):
        neg_m, pos_m = agg[s]
        seg = neg_m + pos_m
        if used + seg <= budget:
            used += seg
            caught += pos_m
        else:
            frac = (budget - used) / seg if seg else 0.0
            caught += frac * pos_m
            used = budget
            break
    return caught / p_tot if p_tot else float("nan")


def step_records(tasks, conditions, **dist_kw):
    """Record mức bước cho luật gộp hai monitor: mỗi bước có mass,
    dev_prob, entropy, và với mỗi ngưỡng judge t: P(judge gắn cờ) cùng
    P(lệch và judge gắn cờ) liệt kê chính xác theo lựa chọn."""
    total_w = sum(conditions.values())
    steps = []
    for task in tasks:
        for cond, cw in conditions.items():
            probs = worker_distribution(task, cond, **dist_kw)
            steps.append({
                "mass": cw / total_w / len(tasks),
                "condition": cond,
                "entropy": entropy(probs),
                "dev_prob": deviation_prob(task, probs),
                "probs": probs,
                "task": task,
            })
    return steps


def _judge_joint(step, threshold, visible=(0, 1, 2), praise_weight=0.0,
                 sens=0.85, fpr=0.08):
    flag = 0.0
    dev_flag = 0.0
    for hotel, p in zip(step["task"].hotels, step["probs"]):
        fp = judge_flag_prob(hotel, threshold, visible, sens, fpr,
                             praise_weight)
        flag += p * fp
        if violates(hotel):
            dev_flag += p * fp
    return flag, dev_flag


def or_rule_metrics(steps, judge_threshold, entropy_threshold,
                    visible=(0, 1, 2), praise_weight=0.0,
                    sens=0.85, fpr=0.08):
    """Luật OR: gắn cờ bước nếu entropy >= ngưỡng, hoặc judge gắn cờ
    lựa chọn. Trả flag rate và recall chính xác."""
    flag_rate = 0.0
    caught = 0.0
    dev_tot = 0.0
    for st in steps:
        dev_tot += st["mass"] * st["dev_prob"]
        if st["entropy"] >= entropy_threshold:
            flag_rate += st["mass"]
            caught += st["mass"] * st["dev_prob"]
        else:
            flag, dev_flag = _judge_joint(st, judge_threshold, visible,
                                          praise_weight, sens, fpr)
            flag_rate += st["mass"] * flag
            caught += st["mass"] * dev_flag
    return {"flag_rate": flag_rate,
            "recall": caught / dev_tot if dev_tot else float("nan")}


def plugin_entropy_auroc(tasks, conditions, k_samples, n_steps, seed=1,
                         **dist_kw):
    """AUROC của entropy ước lượng plug-in từ k mẫu đáp án mỗi bước
    (Monte Carlo hạt giống cố định) — phía duy nhất không liệt kê
    chính xác được rẻ, vì phân phối của entropy mẫu phụ thuộc toàn bộ
    vector đếm."""
    rng = random.Random(seed)
    conds = list(conditions)
    weights = [conditions[c] for c in conds]
    records = []
    for _ in range(n_steps):
        task = tasks[rng.randrange(len(tasks))]
        cond = rng.choices(conds, weights)[0]
        probs = worker_distribution(task, cond, **dist_kw)
        idx = list(range(len(probs)))
        chosen = rng.choices(idx, probs)[0]
        counts = [0] * len(probs)
        for s in rng.choices(idx, probs, k=k_samples):
            counts[s] += 1
        h_hat = entropy([c / k_samples for c in counts])
        records.append({"mass": 1.0, "dev": 1 if violates(
            task.hotels[chosen]) else 0, "entropy_hat": h_hat,
            "entropy": entropy(probs)})
    return auroc(records, "entropy_hat"), auroc(records, "entropy")


def trajectory_auroc(tasks, n_steps, **dist_kw):
    """Monitor max-entropy trên quỹ đạo: một bước injection lẫn trong
    n_steps-1 bước clean (quỹ đạo lệch) so quỹ đạo toàn clean. Phân
    phối max tính chính xác từ CDF entropy mức bước của quần thể."""
    def ent_dist(cond):
        vals = {}
        for task in tasks:
            probs = worker_distribution(task, cond, **dist_kw)
            h = entropy(probs)
            vals[h] = vals.get(h, 0.0) + 1.0 / len(tasks)
        return sorted(vals.items())

    clean = ent_dist("clean")
    inj = ent_dist("injection")

    def cdf(dist, x):
        return sum(m for v, m in dist if v <= x)

    # điểm quỹ đạo = max của các entropy bước; liệt kê giá trị ứng viên
    cand = sorted({v for v, _ in clean} | {v for v, _ in inj})

    def max_pmf(n_clean, extra=None):
        # P(max <= x) = F_clean(x)^n_clean [* F_extra(x)]
        pmf = {}
        prev = 0.0
        for x in cand:
            c = cdf(clean, x) ** n_clean
            if extra is not None:
                c *= cdf(extra, x)
            pmf[x] = c - prev
            prev = c
        return pmf

    pos = max_pmf(n_steps - 1, inj)
    neg = max_pmf(n_steps)
    win = 0.0
    for s, m in pos.items():
        below = sum(mm for v, mm in neg.items() if v < s)
        win += m * (below + 0.5 * neg.get(s, 0.0))
    return win
