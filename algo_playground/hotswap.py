"""Cắt token thị giác: cắt vĩnh viễn vs token "cold" kích hoạt lại (HotSwap).

Bối cảnh: VLM prefill hàng nghìn token ảnh, phần lớn token nền ít quan
trọng. Họ phương pháp cắt token (FastV cắt một lần ở lớp sớm, PyramidDrop
cắt dần từng lớp) xóa token vĩnh viễn dựa trên điểm chú ý ở lớp cắt.
HotSwap-VLM (arXiv:2612.24366, nộp 2026-12-15) đề xuất ngược lại: token
điểm thấp không bị xóa mà chuyển sang trạng thái "cold" — bỏ phía query
và MLP, vẫn đi qua key–value, hidden state ước lượng từ token hot — và
được đánh giá lại ở từng lớp để kích hoạt lại khi cần. Tác giả báo cáo ở
ngân sách 1% FLOPs prefill giữ 87,6% độ chính xác so với 81,6% của
baseline cắt tốt nhất trên LLaVA-Video-7B/MLVU (số liệu tác giả công bố,
chưa tự tái lập ở đây).

Mô phỏng này tách cơ chế thành ba trục đo được, vì kết luận phụ thuộc
hoàn toàn vào cả ba:

- **Độ trôi độ liên quan theo lớp** (``drift``): token thuộc các nhóm vật
  thể, tiêu điểm nhóm đi bộ ngẫu nhiên qua các lớp; thêm một nhóm nhỏ
  token "đáp án" bị nén ở lớp sớm và chỉ quan trọng ở lớp sâu (chi tiết
  nhỏ/câu hỏi chỉ lộ rõ khi đã hiểu cảnh). Không trôi thì cắt tĩnh đã đủ;
  trôi mạnh thì quyết định cắt ở lớp 2 hết hạn nhanh.
- **Chất lượng bộ ước lượng token cold**: token cold không có điểm thật,
  chỉ có ước lượng — ``stale`` (điểm lần cuối còn hot), ``group`` (điểm
  cũ nhân xu hướng trung bình của nhóm), ``blend`` (trộn hình học điểm cũ
  với điểm thật lớp trước theo hệ số ``gamma``, đại diện cho việc đường
  KV rẻ hé lộ được bao nhiêu), ``perfect`` (trần). Token đáp án tăng
  vọt trong lúc cold là vô hình với ước lượng stale/group: bẫy cold
  (cold trap) — kích hoạt lại chỉ cứu được thứ bộ ước lượng nhìn thấy.
  ``refresh_every`` (một lớp dense định kỳ) và ``probe_frac`` (thăm dò
  ngẫu nhiên một phần token cold mỗi lớp) là hai cách trả tiền để khám
  phá, đối chứng với bẫy đó.
- **Chi phí đường cold** (``kv_frac``): token hot tốn 1 đơn vị/lớp,
  token cold tốn ``kv_frac`` (chỉ KV), token bị cắt tốn 0. Nếu KV là
  2 trong 12 ma trận d×d của một lớp transformer thì ``kv_frac`` ≈ 1/6
  và chi phí HotSwap có sàn cứng dù ngân sách hot tiến về 0; tuyên bố
  "1% FLOPs" chỉ khớp khi đường cold gần như miễn phí trong cách đếm.
  ``budget_for_cost`` giải ngân sách hot cho một tổng chi phí đích và trả
  ``None`` khi đích nằm dưới sàn — so sánh công bằng phải ở cùng tổng
  chi phí, không phải cùng số token hot.

Chính sách: ``dense`` (trần chi phí), ``oracle`` (top-budget theo điểm
thật từng lớp — trần chất lượng ở ngân sách hot đó), ``static`` (cắt một
lần ở ``prune_layer``), ``progressive`` (lịch cắt tuyến tính 1,5b → 0,5b,
trung bình đúng b, không bao giờ thêm lại), ``hotswap`` (chọn lại top-b
mỗi lớp từ điểm quan sát/ước lượng). Mọi chính sách chạy dense tới
``prune_layer`` để có điểm cắt; chất lượng đo trên các lớp sau cắt,
``answer_recall`` đo khối lượng token đáp án giữ được ở 1/4 lớp cuối.
Điểm quan sát của token hot là điểm thật lớp trước nhân nhiễu log-normal
``obs_noise`` (điểm chú ý là proxy nhiễu của độ liên quan thật, và quyết
định cho lớp l chỉ dùng thông tin tới lớp l−1).
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass


@dataclass
class TokenField:
    """Độ liên quan thật của từng token ở từng lớp (mỗi lớp tổng = 1)."""

    relevance: list[list[float]]  # relevance[layer][token]
    group: list[int]
    answer: list[bool]

    @property
    def layers(self) -> int:
        return len(self.relevance)

    @property
    def n(self) -> int:
        return len(self.group)


def make_token_field(
    n: int = 1024,
    layers: int = 32,
    groups: int = 16,
    seed: int = 1,
    drift: float = 0.3,
    answer_frac: float = 0.02,
    salience_sigma: float = 0.9,
    token_noise: float = 0.25,
    ar: float = 0.7,
) -> TokenField:
    """Sinh trường độ liên quan: salience log-normal × tiêu điểm nhóm trôi
    (đi bộ ngẫu nhiên bước ``drift``/lớp) × nhiễu AR(1) từng token, cộng
    nhóm token đáp án (một nhóm vật thể) bị nén e^-2 ở lớp đầu và khuếch
    đại e^2,5 ở lớp cuối."""
    if n < 8 or layers < 4 or groups < 1:
        raise ValueError("n>=8, layers>=4, groups>=1")
    if not 0.0 <= answer_frac < 1.0:
        raise ValueError("answer_frac phải trong [0, 1)")
    rng = random.Random(seed)
    group = [rng.randrange(groups) for _ in range(n)]
    salience = [math.exp(rng.gauss(0.0, salience_sigma)) for _ in range(n)]
    answer = [False] * n
    if answer_frac > 0:
        ans_group = rng.randrange(groups)
        members = [i for i in range(n) if group[i] == ans_group]
        rng.shuffle(members)
        for i in members[: max(1, round(answer_frac * n))]:
            answer[i] = True
    focus = [rng.gauss(0.0, 1.0) for _ in range(groups)]
    eps = [0.0] * n
    relevance: list[list[float]] = []
    for layer in range(layers):
        if layer > 0:
            focus = [x + rng.gauss(0.0, drift) for x in focus]
        weight = [math.exp(x) for x in focus]
        t = layer / (layers - 1)
        answer_factor = math.exp(-2.0 + 4.5 * t * t)
        row = []
        for i in range(n):
            eps[i] = ar * eps[i] + math.sqrt(1 - ar * ar) * rng.gauss(0.0, token_noise)
            v = salience[i] * weight[group[i]] * math.exp(eps[i])
            if answer[i]:
                v *= answer_factor
            row.append(v)
        total = sum(row)
        relevance.append([v / total for v in row])
    return TokenField(relevance=relevance, group=group, answer=answer)


@dataclass
class PruningReport:
    quality: float  # khối lượng độ liên quan giữ được, TB các lớp sau cắt
    answer_recall: float  # khối lượng token đáp án giữ được, 1/4 lớp cuối
    cost: float  # tổng chi phí / (layers * n); dense = 1
    swaps: int  # tổng số token đổi trạng thái hot/cold sau lớp cắt
    reactivations: int  # số lần token cold được kích hoạt lại (hotswap)


def _topk(scores, idxs, k: int) -> set[int]:
    return set(sorted(idxs, key=lambda i: -scores[i])[:k])


def simulate_pruning(
    field: TokenField,
    policy: str,
    budget: float = 0.05,
    *,
    prune_layer: int = 2,
    kv_frac: float = 1.0 / 6.0,
    obs_noise: float = 0.15,
    estimate: str = "group",
    gamma: float = 0.5,
    refresh_every: int = 0,
    probe_frac: float = 0.0,
    seed: int = 0,
) -> PruningReport:
    """Chạy một chính sách cắt/kích hoạt trên ``field``.

    ``budget`` là tỉ lệ token hot mỗi lớp sau cắt. ``estimate`` chỉ dùng
    cho hotswap: ``stale``/``group``/``blend`` (hệ số ``gamma``)/
    ``perfect``. ``refresh_every`` > 0: mỗi ``refresh_every`` lớp chạy
    dense một lớp. ``probe_frac``: mỗi lớp thăm dò ngẫu nhiên tỉ lệ này
    của token cold (trả chi phí hot lớp đó, điểm thật được quan sát).
    """
    if policy not in ("dense", "oracle", "static", "progressive", "hotswap"):
        raise ValueError(f"policy không rõ: {policy!r}")
    if estimate not in ("stale", "group", "blend", "perfect"):
        raise ValueError(f"estimate không rõ: {estimate!r}")
    if not 0.0 < budget <= 1.0:
        raise ValueError("budget phải trong (0, 1]")
    if not 0 <= prune_layer < field.layers:
        raise ValueError("prune_layer ngoài phạm vi")
    if not 0.0 <= kv_frac <= 1.0 or not 0.0 <= gamma <= 1.0:
        raise ValueError("kv_frac và gamma phải trong [0, 1]")
    if not 0.0 <= probe_frac <= 1.0 or refresh_every < 0:
        raise ValueError("probe_frac trong [0, 1], refresh_every >= 0")

    rng = random.Random(seed)
    layers, n = field.layers, field.n
    k = max(1, round(budget * n))
    hot: set[int] = set(range(n))
    last_obs = [0.0] * n
    group_mean_then = [0.0] * n
    quality = 0.0
    quality_layers = 0
    cost = 0.0
    swaps = 0
    reactivations = 0
    answer_kept = 0.0
    answer_total = 0.0
    prev_hot: set[int] | None = None
    true_prev: list[float] | None = None

    def observed(i: int) -> float:
        assert true_prev is not None
        return true_prev[i] * math.exp(rng.gauss(0.0, obs_noise))

    for layer in range(layers):
        true = field.relevance[layer]
        if policy == "dense" or budget >= 1.0:
            hot = set(range(n))
        elif policy == "oracle":
            hot = _topk(true, range(n), k)
        elif layer < prune_layer:
            hot = set(range(n))
        elif policy == "static":
            if layer == prune_layer:
                hot = _topk({i: observed(i) for i in hot}, hot, k)
        elif policy == "progressive":
            # Lịch 1,5b -> 0,5b trên các lớp sau cắt: trung bình đúng b.
            t = (layer - prune_layer) / max(1, layers - 1 - prune_layer)
            kk = max(1, round(budget * (1.5 - t) * n))
            if len(hot) > kk:
                hot = _topk({i: observed(i) for i in hot}, hot, kk)
        else:  # hotswap
            if refresh_every and layer % refresh_every == 0:
                hot = set(range(n))
            else:
                group_sum: dict[int, float] = {}
                group_cnt: dict[int, int] = {}
                assert true_prev is not None
                for i in hot:
                    g = field.group[i]
                    group_sum[g] = group_sum.get(g, 0.0) + true_prev[i]
                    group_cnt[g] = group_cnt.get(g, 0) + 1
                group_mean = {g: group_sum[g] / group_cnt[g] for g in group_sum}
                cold = [i for i in range(n) if i not in hot]
                probed = (
                    set(rng.sample(cold, round(probe_frac * len(cold))))
                    if probe_frac
                    else set()
                )
                est = [0.0] * n
                for i in range(n):
                    if estimate == "perfect":
                        est[i] = true[i]
                    elif i in hot or i in probed:
                        est[i] = observed(i)
                    elif estimate == "stale":
                        est[i] = last_obs[i]
                    elif estimate == "group":
                        g = field.group[i]
                        ratio = (
                            group_mean[g] / group_mean_then[i]
                            if g in group_mean and group_mean_then[i] > 0
                            else 1.0
                        )
                        est[i] = last_obs[i] * math.sqrt(ratio)
                    else:  # blend
                        est[i] = (true_prev[i] ** gamma) * (
                            max(last_obs[i], 1e-12) ** (1.0 - gamma)
                        )
                new_hot = _topk(est, range(n), k)
                reactivations += len(new_hot - hot)
                hot = new_hot | probed

        if prev_hot is not None and layer >= prune_layer:
            swaps += len(hot ^ prev_hot)
        prev_hot = set(hot)
        if layer >= prune_layer:
            quality += sum(true[i] for i in hot)
            quality_layers += 1
        if layer >= layers * 3 // 4:
            answer_kept += sum(true[i] for i in hot if field.answer[i])
            answer_total += sum(true[i] for i in range(n) if field.answer[i])
        cost += len(hot) + ((n - len(hot)) * kv_frac if policy == "hotswap" else 0.0)

        group_sum = {}
        group_cnt = {}
        for i in hot:
            g = field.group[i]
            group_sum[g] = group_sum.get(g, 0.0) + true[i]
            group_cnt[g] = group_cnt.get(g, 0) + 1
        for i in hot:
            last_obs[i] = true[i]
            group_mean_then[i] = group_sum[field.group[i]] / group_cnt[field.group[i]]
        true_prev = true

    return PruningReport(
        quality=quality / quality_layers,
        answer_recall=answer_kept / answer_total if answer_total else 0.0,
        cost=cost / (layers * n),
        swaps=swaps,
        reactivations=reactivations,
    )


def cost_floor(kv_frac: float, layers: int = 32, prune_layer: int = 2) -> float:
    """Chi phí tối thiểu của hotswap khi ngân sách hot -> 0: các lớp dense
    đầu cộng đường KV cho mọi token còn lại."""
    return (prune_layer + (layers - prune_layer) * kv_frac) / layers


def budget_for_cost(
    policy: str,
    target_cost: float,
    *,
    layers: int = 32,
    prune_layer: int = 2,
    kv_frac: float = 1.0 / 6.0,
) -> float | None:
    """Ngân sách hot để tổng chi phí bằng ``target_cost`` (xấp xỉ, bỏ qua
    làm tròn số token và chi phí refresh/probe). Trả ``None`` nếu đích
    nằm dưới sàn chi phí của chính sách — với hotswap đó là ``cost_floor``,
    với cắt vĩnh viễn là các lớp dense đầu."""
    if policy not in ("static", "progressive", "hotswap", "oracle"):
        raise ValueError(f"policy không rõ: {policy!r}")
    per_layer = (target_cost * layers - prune_layer) / (layers - prune_layer)
    if policy == "hotswap":
        if per_layer <= kv_frac:
            return None
        budget = (per_layer - kv_frac) / (1.0 - kv_frac)
    else:
        if per_layer <= 0:
            return None
        budget = per_layer
    return min(1.0, budget)
