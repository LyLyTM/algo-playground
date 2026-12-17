"""Khôi phục nhánh anh em trong speculative decoding dạng cây (mô phỏng ReTree).

Bối cảnh: "ReTree" (arXiv:2612.26034v1, nộp 2026-12-16) chỉ ra khi kiểm
chứng cây draft dừng tại một mismatch, các nhánh anh em đã được target
chấm điểm trong cùng một lượt forward thường bị bỏ phí. ReTree xét tần
suất ứng viên từng xuất hiện tại mismatch với cùng target token, so xác
suất target tại nút hiện tại, có stop-token guard, và tiếp tục dọc nhánh
khôi phục bằng logits gốc trong cùng ngân sách cây, với path prior cục
bộ theo request. Tác giả báo ở temperature 0, ngân sách 16 nút, tốc độ
hơn DDTree 9,3--10,5% và độ dài chấp nhận +11,8--12,9% trên bảy tác vụ
Qwen3-4B/8B (số liệu tác giả công bố, chưa tự tái lập).

Mô hình đồ chơi giữ đúng cơ chế quyết định và cái giá ẩn của nó:

- Target là phân phối trên ``vocab`` token phụ thuộc ngữ cảnh hai token
  cuối ``(a, b)``: logit = sharpness * (base[b] + sensitivity *
  ctx[(a, b)]). ``sensitivity=0`` là target Markov bậc một (chỉ nhìn
  token cuối); sensitivity lớn nghĩa là cùng một token cuối nhưng tiền
  tố khác nhau cho phân phối khác nhau. Draft là target bị nhiễu logit
  cố định theo ngữ cảnh (``draft_noise``) và nhiệt độ riêng.
- Mỗi vòng kiểm chứng: draft dựng cây tối đa ``budget`` nút (mở rộng
  best-first theo xác suất đường draft, mỗi nút tối đa ``branching``
  con), target chấm điểm mọi nút trong một lượt — mỗi nút lưu
  ``scored_argmax``, token greedy của target *theo ngữ cảnh của chính
  nút đó trong cây*. Kiểm chứng đi dọc cây: con khớp ``scored_argmax``
  thì chấp nhận và đi xuống; không con nào khớp thì phát token sửa
  (bonus) và vòng kết thúc (``tree``; ``branching=1`` là ``chain``).
- ``retree``: tại mismatch, thay vì dừng, tìm trong cây một nút anh em
  mang đúng token sửa mà cây con của nó đã được chấm điểm, ghép cây con
  đó vào và tiếp tục kiểm chứng bằng logits đã chấm. Điểm mấu chốt:
  logits của cây con ghép được tính theo tiền tố của nhánh anh em, không
  phải tiền tố thật vừa cam kết. Nếu target chỉ phụ thuộc token cuối
  (sensitivity=0) hoặc tiền tố khớp ở token kề trước, ghép là chính xác
  tuyệt đối; nếu target nhạy ngữ cảnh sâu, token chấp nhận sau ghép có
  thể lệch khỏi chuỗi greedy thật — tốc độ mua bằng exactness, và mô
  phỏng đo cả hai trục thay vì chỉ đếm token.
- Cổng khôi phục: ``retree_prob`` chỉ ghép khi xác suất target tại nút
  ứng viên >= ngưỡng (target tự tin thì ngữ cảnh ít đổi kết quả);
  ``retree_ctx`` chỉ ghép khi token cha của ứng viên bằng token thật
  ngay trước token sửa (ngữ cảnh bậc hai khớp hệt — chính xác nhưng
  hiếm); ``retree_freq`` học path prior cục bộ: đếm theo token sửa tỉ
  lệ lần ghép mà token đầu tiên sau ghép khớp argmax thật, bỏ qua ứng
  viên có lịch sử xấu. Stop-token guard: token sửa là EOS thì phát EOS
  và dừng, không bao giờ ghép qua EOS.
- ``context_invariance_rate`` liệt kê mọi ngữ cảnh để đo xác suất
  argmax sau một token không đổi khi đổi token kề trước — đại lượng
  dự đoán độ an toàn của ghép trước khi chạy mô phỏng.

Giới hạn ghi rõ: vòng kiểm chứng lấy ngữ cảnh đầu vòng độc lập đều
(không mô phỏng chuỗi sinh liên tục, vì chuỗi greedy xác định của mô
hình Markov nhỏ rơi vào chu trình ngắn và làm thống kê suy biến);
temperature 0 phía target (greedy), chưa mô phỏng lấy mẫu/acceptance
xác suất; chi phí một vòng tính bằng số nút chấm điểm, không tính chi
phí dựng cây draft hay attention thật. Khẳng định của mô phỏng là cơ
chế: ghép nhánh anh em thắng bao nhiêu token, exactness trả giá ở đâu
theo độ nhạy ngữ cảnh, và cổng nào lấy lại exactness rẻ nhất.
"""

from __future__ import annotations

import heapq
import math
import random
from dataclasses import dataclass, field

EOS = 0


class ReTreeWorld:
    """Target/draft Markov bậc hai thu nhỏ trên vocab token."""

    def __init__(self, seed: int = 1, vocab: int = 24,
                 sensitivity: float = 0.7, sharpness: float = 1.5,
                 draft_noise: float = 1.0, draft_temp: float = 1.0,
                 eos_bias: float = -8.0):
        if vocab < 3:
            raise ValueError("vocab >= 3")
        rng = random.Random(seed)
        self.vocab = vocab
        self.sensitivity = sensitivity
        self.sharpness = sharpness
        self.draft_temp = draft_temp
        self.eos_bias = eos_bias
        self._base = [[rng.gauss(0.0, 1.0) for _ in range(vocab)]
                      for _ in range(vocab)]
        self._ctx = {(a, b): [rng.gauss(0.0, 1.0) for _ in range(vocab)]
                     for a in range(vocab) for b in range(vocab)}
        self._draft_bias = {
            (a, b): [rng.gauss(0.0, draft_noise) for _ in range(vocab)]
            for a in range(vocab) for b in range(vocab)}
        self._pcache: dict = {}
        self._qcache: dict = {}

    def _logits(self, ctx: tuple[int, int]) -> list[float]:
        a, b = ctx
        lg = [self.sharpness * (self._base[b][t]
                                + self.sensitivity * self._ctx[(a, b)][t])
              for t in range(self.vocab)]
        lg[EOS] += self.eos_bias
        return lg

    @staticmethod
    def _softmax(lg: list[float]) -> list[float]:
        m = max(lg)
        ex = [math.exp(x - m) for x in lg]
        z = sum(ex)
        return [x / z for x in ex]

    def target_probs(self, ctx: tuple[int, int]) -> list[float]:
        if ctx not in self._pcache:
            self._pcache[ctx] = self._softmax(self._logits(ctx))
        return self._pcache[ctx]

    def draft_probs(self, ctx: tuple[int, int]) -> list[float]:
        if ctx not in self._qcache:
            lg = [x / self.draft_temp + self._draft_bias[ctx][t]
                  for t, x in enumerate(self._logits(ctx))]
            lg[EOS] += self.eos_bias
            self._qcache[ctx] = self._softmax(lg)
        return self._qcache[ctx]

    def target_argmax(self, ctx: tuple[int, int]) -> int:
        p = self.target_probs(ctx)
        return max(range(self.vocab), key=lambda t: p[t])

    def greedy(self, ctx: tuple[int, int], n: int) -> list[int]:
        """Chuỗi greedy thật từ ngữ cảnh ctx, tối đa n token, dừng ở EOS."""
        out = []
        c = ctx
        for _ in range(n):
            t = self.target_argmax(c)
            out.append(t)
            if t == EOS:
                break
            c = (c[1], t)
        return out


def context_invariance_rate(world: ReTreeWorld, token: int) -> float:
    """P(argmax sau `token` không đổi khi đổi token kề trước), liệt kê đủ.

    Đây là xác suất token đầu tiên sau một lần ghép khớp argmax thật nếu
    token kề trước của nhánh anh em và của tiền tố thật đều đều trên
    vocab — dự đoán dạng đóng cho độ an toàn của khôi phục.
    """
    argmaxes = [world.target_argmax((a, token)) for a in range(world.vocab)]
    same = sum(1 for x in argmaxes for y in argmaxes if x == y)
    return same / (world.vocab * world.vocab)


@dataclass
class DraftNode:
    token: int
    ctx: tuple[int, int]          # ngữ cảnh dự đoán con: (token cha, token)
    parent: "DraftNode | None" = None
    children: list = field(default_factory=list)
    depth: int = 0
    path_prob: float = 1.0
    scored_argmax: int = -1       # argmax target theo ctx của chính nút
    scored_prob: float = 0.0

    def subtree_height(self) -> int:
        if not self.children:
            return 0
        return 1 + max(c.subtree_height() for c in self.children)

    def subtree_ids(self) -> set:
        ids = {id(self)}
        for c in self.children:
            ids |= c.subtree_ids()
        return ids


def build_draft_tree(world: ReTreeWorld, ctx: tuple[int, int],
                     budget: int = 16, branching: int = 4,
                     expansion: str = "best") -> tuple[DraftNode, list]:
    """Dựng cây draft tối đa `budget` nút (không tính gốc) từ ngữ cảnh ctx.

    Gốc là token đã cam kết cuối cùng ``ctx[1]``. ``expansion``:
    ``best`` mở nút con có xác suất đường draft cao nhất trước,
    ``breadth`` mở theo lớp, ``depth`` ưu tiên đi sâu. Mọi nút được
    chấm điểm target theo ngữ cảnh của chính nó (một lượt forward).
    """
    if budget < 1:
        raise ValueError("budget >= 1")
    if branching < 1:
        raise ValueError("branching >= 1")
    if expansion not in ("best", "breadth", "depth"):
        raise ValueError(f"expansion không rõ: {expansion}")
    root = DraftNode(token=ctx[1], ctx=ctx)
    nodes = [root]
    state: dict = {}
    heap: list = []
    counter = 0

    def priority(node: DraftNode, child_path_prob: float) -> tuple:
        if expansion == "best":
            return (-child_path_prob,)
        if expansion == "breadth":
            return (node.depth, -child_path_prob)
        return (-node.depth, -child_path_prob)  # depth

    def push(node: DraftNode) -> None:
        nonlocal counter
        q = world.draft_probs(node.ctx)
        order = sorted(range(world.vocab), key=lambda t: -q[t])[:branching]
        state[id(node)] = [order, 0, q]
        if order:
            counter += 1
            heapq.heappush(heap, (priority(node, node.path_prob * q[order[0]]),
                                  counter, node))

    push(root)
    while heap and len(nodes) - 1 < budget:
        _, _, node = heapq.heappop(heap)
        order, idx, q = state[id(node)]
        if idx >= len(order):
            continue
        t = order[idx]
        state[id(node)][1] += 1
        if idx + 1 < len(order):
            counter += 1
            heapq.heappush(
                heap,
                (priority(node, node.path_prob * q[order[idx + 1]]),
                 counter, node))
        child = DraftNode(token=t, ctx=(node.token, t), parent=node,
                          depth=node.depth + 1,
                          path_prob=node.path_prob * q[t])
        node.children.append(child)
        nodes.append(child)
        push(child)
    for n in nodes:
        p = world.target_probs(n.ctx)
        n.scored_argmax = max(range(world.vocab), key=lambda t: p[t])
        n.scored_prob = p[n.scored_argmax]
    return root, nodes


def recovery_candidates(nodes: list, token: int, used_ids: set) -> list:
    """Nút anh em mang `token`, có con, cây con không chạm nút đã dùng.

    Điều kiện cây con rời nút đã dùng ngăn ghép lại chính đường đã đi
    (kể cả gốc) và giữ tổng token cam kết <= budget + 1.
    """
    return [n for n in nodes[1:]
            if n.token == token and n.children
            and not (n.subtree_ids() & used_ids)]


@dataclass
class RoundResult:
    tokens: list
    exact_prefix: int     # số token đầu khớp chuỗi greedy thật
    exact: bool           # toàn bộ token khớp greedy thật
    recoveries: int
    opportunities: int    # mismatch có ứng viên khôi phục (trước cổng)
    nodes_scored: int
    nodes_used: int       # nút draft được dùng (chấp nhận hoặc ghép)
    stopped_eos: bool

    @property
    def n_tokens(self) -> int:
        return len(self.tokens)

    @property
    def wasted(self) -> int:
        return self.nodes_scored - self.nodes_used


def verify_round(world: ReTreeWorld, ctx: tuple[int, int],
                 budget: int = 16, branching: int = 4,
                 policy: str = "retree", prob_threshold: float = 0.3,
                 freq_threshold: float = 0.5, freq_min_samples: int = 3,
                 max_recoveries: int = 1, expansion: str = "best",
                 history: dict | None = None) -> RoundResult:
    """Một vòng kiểm chứng cây draft từ ngữ cảnh ctx.

    ``policy``: ``chain`` (branching ép 1, không khôi phục), ``tree``
    (không khôi phục), ``retree`` (ghép không cổng), ``retree_prob``,
    ``retree_ctx``, ``retree_freq``. ``history`` là dict
    token -> [thành công, tổng] cho path prior cục bộ; được cập nhật tại
    chỗ mỗi lần ghép (thành công = token đầu tiên sau ghép khớp argmax
    thật tại vị trí đó).
    """
    if policy not in ("chain", "tree", "retree", "retree_prob",
                      "retree_ctx", "retree_freq"):
        raise ValueError(f"policy không rõ: {policy}")
    if policy == "chain":
        branching = 1
    root, nodes = build_draft_tree(world, ctx, budget, branching, expansion)
    committed: list[int] = []
    used: set = set()
    u = root
    recoveries = 0
    opportunities = 0
    stopped_eos = False
    pending: tuple[int, tuple[int, int]] | None = None  # (token sửa, ctx thật)

    while True:
        t_star = u.scored_argmax
        child = next((c for c in u.children if c.token == t_star), None)
        if child is not None:
            committed.append(t_star)
            used.add(id(child))
            u = child
            if pending is not None and history is not None:
                rec = history.setdefault(pending[0], [0, 0])
                rec[1] += 1
                rec[0] += int(t_star == world.target_argmax(pending[1]))
                pending = None
            if t_star == EOS:
                stopped_eos = True
                break
            continue
        # Mismatch: phát token sửa (bonus).
        committed.append(t_star)
        if pending is not None and history is not None:
            rec = history.setdefault(pending[0], [0, 0])
            rec[1] += 1
            rec[0] += int(t_star == world.target_argmax(pending[1]))
            pending = None
        if t_star == EOS:
            stopped_eos = True
            break
        if policy in ("chain", "tree") or recoveries >= max_recoveries:
            break
        cands = recovery_candidates(nodes, t_star, used)
        if not cands:
            break
        opportunities += 1
        prev_before = committed[-2] if len(committed) >= 2 else ctx[1]
        if policy == "retree_ctx":
            cands = [n for n in cands
                     if n.parent is not None and n.parent.token == prev_before]
        elif policy == "retree_prob":
            cands = [n for n in cands if n.scored_prob >= prob_threshold]
        elif policy == "retree_freq" and history is not None:
            succ, tot = history.get(t_star, (0, 0))
            if tot >= freq_min_samples and succ / tot < freq_threshold:
                cands = []
        if not cands:
            break
        v = max(cands, key=lambda n: (n.subtree_height(), n.path_prob))
        used.add(id(v))
        u = v
        recoveries += 1
        pending = (t_star, (prev_before, t_star))

    true = world.greedy(ctx, len(committed))
    exact_prefix = 0
    for x, y in zip(committed, true):
        if x != y:
            break
        exact_prefix += 1
    return RoundResult(
        tokens=committed, exact_prefix=exact_prefix,
        exact=(committed == true), recoveries=recoveries,
        opportunities=opportunities, nodes_scored=len(nodes) - 1,
        nodes_used=len(used), stopped_eos=stopped_eos)


@dataclass
class ReTreeStats:
    rounds: int
    tokens_per_round: float
    exact_tokens_per_round: float
    exact_round_rate: float
    recoveries_per_round: float
    opportunities_per_round: float
    wasted_per_round: float
    eos_rate: float


def simulate(world: ReTreeWorld, rounds: int = 600, seed: int = 7,
             **kwargs) -> ReTreeStats:
    """Trung bình qua các vòng ngữ cảnh độc lập đều (common random numbers:
    cùng seed cho cùng dãy ngữ cảnh ở mọi policy)."""
    rng = random.Random(seed)
    history: dict = {}
    tot_tokens = tot_exact_tokens = tot_exact = 0
    tot_rec = tot_opp = tot_wasted = tot_eos = 0
    for _ in range(rounds):
        ctx = (rng.randrange(1, world.vocab), rng.randrange(1, world.vocab))
        r = verify_round(world, ctx, history=history, **kwargs)
        tot_tokens += r.n_tokens
        tot_exact_tokens += r.exact_prefix
        tot_exact += int(r.exact)
        tot_rec += r.recoveries
        tot_opp += r.opportunities
        tot_wasted += r.wasted
        tot_eos += int(r.stopped_eos)
    n = float(rounds)
    return ReTreeStats(
        rounds=rounds, tokens_per_round=tot_tokens / n,
        exact_tokens_per_round=tot_exact_tokens / n,
        exact_round_rate=tot_exact / n,
        recoveries_per_round=tot_rec / n,
        opportunities_per_round=tot_opp / n,
        wasted_per_round=tot_wasted / n, eos_rate=tot_eos / n)
