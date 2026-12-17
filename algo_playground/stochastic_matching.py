"""Matching ngẫu nhiên có trọng số: ngân sách truy vấn Theta(1/p)
(mô phỏng arXiv:2612.26918).

Paper "Settling the Query Complexity of Weighted Stochastic Matching"
(Derakhshan, Ghasemi & Yu, nộp 2026-12-16) xét đồ thị có trọng số đã biết,
mỗi cạnh ``e`` xuất hiện độc lập với xác suất đã biết ``p_e``, và ta chỉ
biết cạnh có xuất hiện hay không bằng cách truy vấn nó. Tập cạnh truy vấn
phải cố định **trước** (không thích ứng). Câu hỏi: cần bao nhiêu truy vấn
mỗi đỉnh để các cạnh truy vấn đã xuất hiện chứa một matching có trọng số
kỳ vọng bằng ``1-eps`` lần optimum kỳ vọng của đồ thị đã hiện thực?

Viết ``p = min_e p_e``: mọi xấp xỉ hằng số đều cần ``Omega(1/p)`` truy vấn
mỗi đỉnh. Trước đây hoặc đạt ngân sách đó (tỉ lệ tốt nhất đã biết 0,68)
hoặc đạt độ chính xác gần tối ưu (``(1/p)^{O_eps(1)}`` truy vấn không trọng
số, mũ theo ``1/p`` có trọng số), không cả hai. Paper chứng minh hợp của
``O_eps(1/p)`` matching trọng số tối đa của các realization độc lập lấy mẫu
cho xấp xỉ ``1-eps``, trên đồ thị tổng quát, trọng số không âm tùy ý, xác
suất không đều — khớp cận dưới nên phụ thuộc vào ``p`` được giải quyết dứt
điểm: gần tối ưu chỉ đắt hơn hằng số (theo eps) lần so với bất kỳ xấp xỉ
hằng số nào. Ý tưởng chính: phân loại cạnh theo xác suất optimum dùng cạnh
đó **với điều kiện nó đã xuất hiện**, cộng một bound hiệp phương sai tính
tương quan vào các đường ngắn của cạnh đã xuất hiện, để ``p`` chỉ còn xuất
hiện qua số matching lấy mẫu.

Bản mô phỏng này không tái tạo chứng minh; nó kiểm chứng các cơ chế bằng
oracle liệt kê chính xác trên đồ thị nhỏ (``m <= 22`` cạnh):

- ``expected_optimum`` / ``expected_value``: kỳ vọng chính xác bằng liệt kê
  mọi realization (xác suất tích) và matching trọng số tối đa của từng
  realization (DP trên mặt nạ cạnh). Giá trị của một tập truy vấn ``Q`` là
  kỳ vọng của matching tốt nhất nằm trong ``Q`` giao realization.
- ``star_ratio``: họ cận dưới dạng đóng — sao ``n`` lá, mỗi cạnh xác suất
  ``p``, trọng số 1. Truy vấn ``b`` cạnh cho tỉ lệ
  ``(1-(1-p)^b)/(1-(1-p)^n)``; ``b`` cố định sụp khi ``p -> 0`` còn
  ``b = c/p`` giữ tỉ lệ ``1-e^{-c}``. Đây là phía ``Omega(1/p)``.
- ``sampled_union``: thuật toán của paper — hợp ``r`` matching tối đa của
  ``r`` realization độc lập; bậc truy vấn mỗi đỉnh ``<= r`` nhưng thường
  nhỏ hơn hẳn vì các matching chồng lấp. Đối chứng cùng trần bậc: greedy
  theo ``p``, theo ``w``, theo ``w*p``, cạnh ngẫu nhiên, và greedy marginal
  gain dùng oracle kỳ vọng chính xác (gần tối ưu nhưng đắt), cộng optimum
  tập truy vấn vét cạn trên đồ thị tí hon.
- ``bridge_instance``: một cạnh cầu nặng xác suất thấp nối hai cụm; cạnh đó
  vào matching mẫu đúng khi nó xuất hiện nên xác suất được truy vấn sau
  ``r`` mẫu là ``1-(1-p_cau)^r`` — cơ chế ``1/p`` nằm ở cạnh hiếm nhất chứ
  không phải cạnh điển hình. Heuristic theo ``p`` và cả theo ``w*p`` đều bỏ
  sót cầu (``w*p`` của cầu thua cạnh thường), greedy marginal oracle ở ngân
  sách 1 cũng bỏ sót vì thiển cận, trong khi tập truy vấn tối ưu ngân sách
  1 chứa cầu.
- ``BipartiteInstance``: K_{n,n} chấm Monte Carlo cho chế độ bậc đỉnh lớn
  hơn hẳn ngân sách; tỉ lệ của hợp matching mẫu sụp theo tích ``r*p``
  (không theo ``r`` hay ``p`` riêng lẻ) — dạng thực nghiệm của thang
  ``Theta(1/p)``. Kết quả âm đi kèm: trên instance ngẫu nhiên, greedy theo
  điểm thắng hợp mẫu ở cùng bậc tối đa thực dùng; hợp mẫu là bảo đảm
  worst-case và thích ứng cấu trúc, không phải tối ưu từng instance.
- Lệch mô hình: lấy mẫu matching bằng ``p_hat`` sai (đều hóa, nhân thang,
  hoán vị) xem tỉ lệ sụp bao nhiêu — paper giả thiết ``p_e`` đã biết.

Giới hạn: đồ thị nhỏ liệt kê được nên tỉ lệ đo được là của instance hữu hạn,
không phải thang tiệm cận; matching tối đa brute-force theo mặt nạ cạnh;
số liệu hợp matching mẫu là Monte Carlo theo seed cố định (mỗi tập truy vấn
được chấm bằng kỳ vọng chính xác, chỉ việc dựng tập là ngẫu nhiên).
"""

from __future__ import annotations

import itertools
import math
import random
from dataclasses import dataclass


@dataclass(frozen=True)
class Edge:
    u: int
    v: int
    w: float
    p: float


class StochasticGraph:
    """Đồ thị nhỏ: kỳ vọng chính xác bằng liệt kê realization.

    ``best[mask]`` = trọng số matching tối đa dùng cạnh con của ``mask``,
    tính bằng DP đệ quy có memo trên mặt nạ cạnh (m <= 22).
    """

    def __init__(self, edges):
        self.edges = list(edges)
        self.m = len(self.edges)
        if self.m > 22:
            raise ValueError("liệt kê realization cần m <= 22")
        for e in self.edges:
            if e.u == e.v:
                raise ValueError("không có khuyên")
            if not (0.0 < e.p <= 1.0):
                raise ValueError("p phải trong (0, 1]")
            if e.w < 0:
                raise ValueError("trọng số không âm")
        self.vertices = sorted({e.u for e in self.edges} | {e.v for e in self.edges})
        # conflict[i]: mặt nạ các cạnh chung đỉnh với cạnh i (gồm i)
        self.conflict = []
        for i, ei in enumerate(self.edges):
            mask = 0
            for j, ej in enumerate(self.edges):
                if len({ei.u, ei.v, ej.u, ej.v}) < 4:
                    mask |= 1 << j
            self.conflict.append(mask)
        self._best = {0: 0.0}
        self._best_set = {0: 0}
        self._sos = {}  # forced mask -> SOS table (xem expected_value)

    def best_value(self, mask: int) -> float:
        """Trọng số matching tối đa trong tập cạnh ``mask`` (chính xác)."""
        cached = self._best.get(mask)
        if cached is not None:
            return cached
        lsb = mask & -mask
        i = lsb.bit_length() - 1
        skip = self.best_value(mask ^ lsb)
        take = self.edges[i].w + self.best_value(mask & ~self.conflict[i])
        value = max(skip, take)
        self._best[mask] = value
        return value

    def best_matching(self, mask: int) -> int:
        """Một matching tối đa (mặt nạ cạnh) trong ``mask``; hòa phá về lấy."""
        cached = self._best_set.get(mask)
        if cached is not None:
            return cached
        lsb = mask & -mask
        i = lsb.bit_length() - 1
        skip_mask = mask ^ lsb
        take_rest = mask & ~self.conflict[i]
        if self.edges[i].w + self.best_value(take_rest) >= self.best_value(skip_mask):
            result = lsb | self.best_matching(take_rest)
        else:
            result = self.best_matching(skip_mask)
        self._best_set[mask] = result
        return result

    def _best_array(self):
        """best[mask] cho mọi mask, DP lặp theo thứ tự tăng dần của mask."""
        if getattr(self, "_best_arr", None) is not None:
            return self._best_arr
        size = 1 << self.m
        best = [0.0] * size
        for mask in range(1, size):
            lsb = mask & -mask
            i = lsb.bit_length() - 1
            skip = best[mask ^ lsb]
            take = self.edges[i].w + best[mask & ~self.conflict[i]]
            best[mask] = skip if skip >= take else take
        self._best_arr = best
        return best

    def _sos_table(self, forced: int):
        """Bảng SOS: ``table[Q] = sum_{S subset Q} best[S | forced] *
        prod_{i in S} p_i/(1-p_i)`` cho mọi Q không chứa cạnh p=1.

        Tiền xử lý O(m 2^m) một lần (theo từng ``forced``), sau đó kỳ vọng
        của bất kỳ tập truy vấn nào tốn O(m): nhân thêm prod_{i in Q}(1-p_i).
        """
        table = self._sos.get(forced)
        if table is not None:
            return table
        size = 1 << self.m
        ratio = [0.0] * self.m
        for i, e in enumerate(self.edges):
            if e.p < 1.0:
                ratio[i] = e.p / (1.0 - e.p)
        prod = [1.0] * size
        for mask in range(1, size):
            lsb = mask & -mask
            i = lsb.bit_length() - 1
            prod[mask] = prod[mask ^ lsb] * ratio[i]
        best = self._best_array()
        table = [best[mask | forced] * prod[mask] for mask in range(size)]
        for i in range(self.m):
            bit = 1 << i
            for mask in range(size):
                if mask & bit:
                    table[mask] += table[mask ^ bit]
        self._sos[forced] = table
        return table

    def expected_value(self, query_mask: int) -> float:
        """E[matching tốt nhất trong query ∩ realization], chính xác (SOS)."""
        forced = 0
        rest = 0
        scale = 1.0
        for i, e in enumerate(self.edges):
            if query_mask >> i & 1:
                if e.p == 1.0:
                    forced |= 1 << i
                else:
                    rest |= 1 << i
                    scale *= 1.0 - e.p
        return scale * self._sos_table(forced)[rest]

    def expected_value_bruteforce(self, query_mask: int) -> float:
        """Bản liệt kê tập con của query — oracle đối chiếu bản SOS."""
        idx = [i for i in range(self.m) if query_mask >> i & 1]
        total = 0.0
        for sub in range(1 << len(idx)):
            prob = 1.0
            mask = 0
            for k, i in enumerate(idx):
                if sub >> k & 1:
                    prob *= self.edges[i].p
                    mask |= 1 << i
                else:
                    prob *= 1.0 - self.edges[i].p
            total += prob * self.best_value(mask)
        return total

    def expected_optimum(self) -> float:
        return self.expected_value((1 << self.m) - 1)

    def ratio(self, query_mask: int) -> float:
        opt = self.expected_optimum()
        return self.expected_value(query_mask) / opt if opt > 0 else 1.0

    def degrees(self, query_mask: int) -> dict:
        deg = {v: 0 for v in self.vertices}
        for i, e in enumerate(self.edges):
            if query_mask >> i & 1:
                deg[e.u] += 1
                deg[e.v] += 1
        return deg

    def max_degree(self, query_mask: int) -> int:
        return max(self.degrees(query_mask).values(), default=0)

    def sample_realization(self, rng: random.Random, p_hat=None) -> int:
        mask = 0
        for i, e in enumerate(self.edges):
            p = e.p if p_hat is None else p_hat[i]
            if rng.random() < p:
                mask |= 1 << i
        return mask


# --------------------------------------------------------------------------
# Họ cận dưới dạng đóng: sao
# --------------------------------------------------------------------------

def star_edges(n: int, p: float, w: float = 1.0):
    return [Edge(0, i + 1, w, p) for i in range(n)]


def star_ratio(n: int, p: float, b: int) -> float:
    """Truy vấn b trong n cạnh sao (w=1): (1-(1-p)^b)/(1-(1-p)^n)."""
    return (1.0 - (1.0 - p) ** b) / (1.0 - (1.0 - p) ** n)


def star_budget_for_ratio(p: float, target: float) -> int:
    """b nhỏ nhất để 1-(1-p)^b >= target (sao vô hạn lá)."""
    if not (0.0 < target < 1.0):
        raise ValueError("target trong (0, 1)")
    return math.ceil(math.log(1.0 - target) / math.log(1.0 - p))


# --------------------------------------------------------------------------
# Chiến lược dựng tập truy vấn (trần bậc mỗi đỉnh = budget)
# --------------------------------------------------------------------------

def sampled_union(graph: StochasticGraph, r: int, rng: random.Random,
                  p_hat=None) -> int:
    """Thuật toán của paper: hợp r matching tối đa của r realization mẫu."""
    query = 0
    for _ in range(r):
        realized = graph.sample_realization(rng, p_hat=p_hat)
        query |= graph.best_matching(realized)
    return query


def greedy_by_score(graph: StochasticGraph, budget: int, score) -> int:
    """Thêm cạnh điểm cao nhất còn tôn trọng trần bậc ``budget`` mỗi đỉnh."""
    order = sorted(range(graph.m), key=lambda i: (-score(graph.edges[i]), i))
    deg = {v: 0 for v in graph.vertices}
    query = 0
    for i in order:
        e = graph.edges[i]
        if deg[e.u] < budget and deg[e.v] < budget:
            query |= 1 << i
            deg[e.u] += 1
            deg[e.v] += 1
    return query


def top_p(graph, budget):
    return greedy_by_score(graph, budget, lambda e: e.p)


def top_w(graph, budget):
    return greedy_by_score(graph, budget, lambda e: e.w)


def top_wp(graph, budget):
    return greedy_by_score(graph, budget, lambda e: e.w * e.p)


def random_edges(graph, budget, rng):
    order = list(range(graph.m))
    rng.shuffle(order)
    deg = {v: 0 for v in graph.vertices}
    query = 0
    for i in order:
        e = graph.edges[i]
        if deg[e.u] < budget and deg[e.v] < budget:
            query |= 1 << i
            deg[e.u] += 1
            deg[e.v] += 1
    return query


def greedy_marginal(graph: StochasticGraph, budget: int) -> int:
    """Greedy marginal gain với oracle kỳ vọng chính xác (đắt, gần tối ưu)."""
    query = 0
    current = 0.0
    while True:
        deg = graph.degrees(query)
        best_gain, best_i = 1e-12, None
        for i, e in enumerate(graph.edges):
            if query >> i & 1:
                continue
            if deg[e.u] >= budget or deg[e.v] >= budget:
                continue
            gain = graph.expected_value(query | (1 << i)) - current
            if gain > best_gain:
                best_gain, best_i = gain, i
        if best_i is None:
            return query
        query |= 1 << best_i
        current += best_gain


def optimal_query(graph: StochasticGraph, budget: int):
    """Tập truy vấn tối ưu vét cạn (chỉ đồ thị tí hon). Trả (mask, tỉ lệ)."""
    best_mask, best_value = 0, -1.0
    for mask in range(1 << graph.m):
        if graph.max_degree(mask) > budget:
            continue
        value = graph.expected_value(mask)
        if value > best_value:
            best_mask, best_value = mask, value
    opt = graph.expected_optimum()
    return best_mask, (best_value / opt if opt > 0 else 1.0)


def mean_sampled_ratio(graph, r, trials, seed, p_hat=None):
    """Tỉ lệ kỳ vọng của hợp r matching mẫu: MC dựng tập, chấm chính xác."""
    rng = random.Random(seed)
    ratios, max_degs, sizes = [], [], []
    for _ in range(trials):
        q = sampled_union(graph, r, rng, p_hat=p_hat)
        ratios.append(graph.ratio(q))
        max_degs.append(graph.max_degree(q))
        sizes.append(bin(q).count("1"))
    n = len(ratios)
    return {
        "ratio": sum(ratios) / n,
        "ratio_min": min(ratios),
        "max_degree": sum(max_degs) / n,
        "size": sum(sizes) / n,
    }


# --------------------------------------------------------------------------
# Instance dựng tay và instance ngẫu nhiên
# --------------------------------------------------------------------------

def bridge_instance(p_bridge: float = 0.05, w_bridge: float = 10.0):
    """Hai cụm tam giác cạnh thường (p=0,9, w=1) nối bằng cầu nặng hiếm.

    Cầu vào matching tối đa của realization đúng khi nó xuất hiện (trọng số
    10 thắng mọi tổ hợp thay thế chạm hai đầu cầu, tối đa 2), nên xác suất
    cầu được truy vấn sau r mẫu là đúng 1-(1-p_bridge)^r.
    """
    edges = [
        Edge(0, 1, 1.0, 0.9), Edge(1, 2, 1.0, 0.9), Edge(0, 2, 1.0, 0.9),
        Edge(3, 4, 1.0, 0.9), Edge(4, 5, 1.0, 0.9), Edge(3, 5, 1.0, 0.9),
        Edge(2, 3, w_bridge, p_bridge),
    ]
    return StochasticGraph(edges), 6  # chỉ số cạnh cầu


def weighted_trap_instance():
    """Một cạnh nặng hiếm đấu nhiều cạnh nhẹ thường xuyên quanh một đỉnh.

    Đỉnh 0 nối tới 1 bằng cạnh w=20, p=0,05 và tới 2..9 bằng w=1, p=0,9.
    Ngân sách bậc 1 tại đỉnh 0: theo p chọn cạnh nhẹ, theo w*p cũng chọn
    cạnh nhẹ (0,9 > 1,0? không: 20*0,05=1,0 > 0,9 nên w*p chọn cạnh nặng).
    """
    edges = [Edge(0, 1, 20.0, 0.05)]
    edges += [Edge(0, i, 1.0, 0.9) for i in range(2, 10)]
    return StochasticGraph(edges)


def random_instance(n_vertices=10, m=18, p=0.2, seed=0,
                    weight_lo=0.5, weight_hi=2.0, p_spread=0.0):
    """Đồ thị ngẫu nhiên m cạnh; p đều hoặc trải quanh p theo p_spread."""
    rng = random.Random(seed)
    pairs = [(u, v) for u in range(n_vertices) for v in range(u + 1, n_vertices)]
    rng.shuffle(pairs)
    edges = []
    for u, v in pairs[:m]:
        pe = p if p_spread == 0 else min(0.95, max(0.01, p * math.exp(rng.gauss(0, p_spread))))
        edges.append(Edge(u, v, rng.uniform(weight_lo, weight_hi), pe))
    return StochasticGraph(edges)


# --------------------------------------------------------------------------
# Đồ thị hai phía lớn hơn: matching DP theo mặt nạ phía phải, chấm Monte Carlo
# --------------------------------------------------------------------------

class BipartiteInstance:
    """K_{n,n} đầy đủ tiềm năng: trọng số w[i][j], xác suất p[i][j].

    Matching tối đa bằng DP đệ quy (hàng i, mặt nạ cột đã dùng). Kỳ vọng
    chấm bằng Monte Carlo trên realization cố định theo seed — dùng khi
    m = n^2 vượt giới hạn liệt kê chính xác, để thấy thang r*p ở chế độ
    bậc đỉnh lớn hơn hẳn ngân sách truy vấn.
    """

    def __init__(self, weights, probs):
        self.w = [list(row) for row in weights]
        self.p = [list(row) for row in probs]
        self.n = len(self.w)
        if any(len(row) != self.n for row in self.w + self.p):
            raise ValueError("ma trận vuông")

    @classmethod
    def random(cls, n=8, p=0.1, seed=1, weight_lo=0.5, weight_hi=2.0):
        rng = random.Random(seed)
        w = [[rng.uniform(weight_lo, weight_hi) for _ in range(n)]
             for _ in range(n)]
        return cls(w, [[p] * n for _ in range(n)])

    def sample_present(self, rng, p_scale=1.0):
        return tuple(
            sum(1 << j for j in range(self.n)
                if rng.random() < min(1.0, self.p[i][j] * p_scale))
            for i in range(self.n))

    def max_weight_matching(self, present):
        """(giá trị, danh sách (i, j)) của matching tối đa trong ``present``."""
        n, w = self.n, self.w
        from functools import lru_cache

        @lru_cache(maxsize=None)
        def f(i, mask):
            if i == n:
                return 0.0
            best = f(i + 1, mask)
            avail = present[i] & ~mask
            j = 0
            while avail:
                if avail & 1:
                    val = w[i][j] + f(i + 1, mask | (1 << j))
                    if val > best:
                        best = val
                avail >>= 1
                j += 1
            return best

        matching, mask = [], 0
        for i in range(n):
            if f(i, mask) == f(i + 1, mask):
                continue
            avail = present[i] & ~mask
            j = 0
            while avail:
                if avail & 1 and abs(w[i][j] + f(i + 1, mask | (1 << j))
                                     - f(i, mask)) < 1e-9:
                    matching.append((i, j))
                    mask |= 1 << j
                    break
                avail >>= 1
                j += 1
        return f(0, 0), matching

    def sampled_union_query(self, r, rng, p_scale=1.0):
        """Hợp r matching mẫu; trả mặt nạ truy vấn theo hàng."""
        query = [0] * self.n
        for _ in range(r):
            _, matching = self.max_weight_matching(
                self.sample_present(rng, p_scale=p_scale))
            for i, j in matching:
                query[i] |= 1 << j
        return tuple(query)

    def greedy_query(self, budget, score):
        """Greedy theo điểm, trần bậc ``budget`` cả hai phía."""
        cells = sorted(((score(i, j), i, j) for i in range(self.n)
                        for j in range(self.n)), reverse=True)
        row_deg, col_deg = [0] * self.n, [0] * self.n
        query = [0] * self.n
        for _, i, j in cells:
            if row_deg[i] < budget and col_deg[j] < budget:
                query[i] |= 1 << j
                row_deg[i] += 1
                col_deg[j] += 1
        return tuple(query)

    def evaluate(self, query, eval_present):
        """Giá trị trung bình của tập truy vấn trên các realization cho trước."""
        total = 0.0
        for present in eval_present:
            restricted = tuple(present[i] & query[i] for i in range(self.n))
            total += self.max_weight_matching(restricted)[0]
        return total / len(eval_present)

    def optimum_mc(self, eval_present):
        return sum(self.max_weight_matching(pr)[0]
                   for pr in eval_present) / len(eval_present)

    @staticmethod
    def query_degrees(query):
        n = len(query)
        rows = [bin(q).count("1") for q in query]
        cols = [sum(1 for i in range(n) if query[i] >> j & 1)
                for j in range(n)]
        return rows, cols


def conditional_use_probability(graph: StochasticGraph, i: int) -> float:
    """P(optimum dùng cạnh i | cạnh i xuất hiện) — lượng phân loại của paper.

    Hòa phá theo quy tắc của ``best_matching`` (ưu tiên lấy cạnh chỉ số nhỏ),
    nên đây là xác suất theo một optimum cố định, không phải mọi optimum.
    """
    others = [j for j in range(graph.m) if j != i]
    total = 0.0
    for sub in range(1 << len(others)):
        prob, mask = 1.0, 1 << i
        for k, j in enumerate(others):
            if sub >> k & 1:
                prob *= graph.edges[j].p
                mask |= 1 << j
            else:
                prob *= 1.0 - graph.edges[j].p
        if graph.best_matching(mask) >> i & 1:
            total += prob
    return total
