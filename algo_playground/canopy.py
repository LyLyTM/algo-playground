"""Sparse attention cây thô→mịn có chứng nhận bound (mô phỏng Canopy).

Canopy (arXiv:2612.21620v1, 2026-12-14) tổ chức key thành cây chunk
thô→mịn; mỗi nút giữ một "sketch" (ball: tâm + bán kính; box: min/max
từng kênh) cho chặn trên/dưới của điểm attention q·k của mọi key trong
nút, và chỉ mở (expand) những chunk mà bound còn lỏng. Hai chế độ ở đây:

- ``attend_budget``: mở nút theo bound khối lượng trên lớn nhất cho tới
  khi đủ ngân sách key, phần còn lại bị bỏ (chuẩn hóa lại trên phần giữ).
- ``attend_certified``: mở tiếp cho tới khi bound chứng minh được phần
  khối lượng softmax bị bỏ <= epsilon. Đây là điểm khác biệt với sparse
  attention heuristic: sai số bị chặn *trước*, không phải đo sau.

Bound cho nút với tâm c, bán kính r, hộp [lo, hi] (điểm s = scale·q·k):

- ball: scale·(q·c ± ||q||·r)          (Cauchy–Schwarz)
- box:  scale·sum_j max/min(q_j·lo_j, q_j·hi_j)

Lấy giao hai bound (max của các chặn dưới, min của các chặn trên).
Bound ball không đơn điệu theo cây (nút con có thể lỏng hơn nút cha khi
tâm con lệch vuông góc với q), nên khi duyệt ta kẹp bound con vào bound
cha — hợp lệ vì bound cha đúng cho mọi key trong nút con.

Chứng nhận: gọi U là tổng bound trên của khối lượng các nút chưa mở,
L là tổng bound dưới của chúng, Z_sel khối lượng đúng của key đã chọn.
Khối lượng bị bỏ thật D <= U và tổng Z >= Z_sel + L, nên
D/Z <= U/(Z_sel + L). Dừng khi tỉ số này <= epsilon.

Giới hạn mô phỏng: key tổng hợp theo cụm, thứ tự key cho trước (cụm nằm
liền nhau như chunk theo vị trí trong ngữ cảnh dài), value ngẫu nhiên,
không huấn luyện, không kernel GPU. Kết luận chuyển giao được là hình
dạng trade-off: bound mua được chứng nhận nhưng độ lỏng của bound —
theo chiều, độ tản của cụm và thứ tự key — quyết định giá.
"""

from __future__ import annotations

import heapq
import math
import random
from dataclasses import dataclass, field

Vector = list[float]


def _dot(a: Vector, b: Vector) -> float:
    return sum(x * y for x, y in zip(a, b))


def _norm(a: Vector) -> float:
    return math.sqrt(_dot(a, a))


def _check_vector(v: Vector, dim: int, name: str) -> None:
    if len(v) != dim:
        raise ValueError(f"{name} phải có chiều {dim}, nhận {len(v)}")


@dataclass
class _Node:
    start: int  # khoảng key [start, end) trong thứ tự đã cho
    end: int
    centroid: Vector
    radius: float
    lo: Vector
    hi: Vector
    left: "_Node | None" = None
    right: "_Node | None" = None

    @property
    def size(self) -> int:
        return self.end - self.start

    @property
    def is_leaf(self) -> bool:
        return self.left is None


@dataclass
class AttentionResult:
    output: Vector
    selected: list[int]  # chỉ số key được tính điểm đúng
    pairs_examined: int  # số cặp query–key tính đúng (ở lá)
    nodes_visited: int  # số lần đánh giá bound nút (chi phí sketch)
    certified_dropped: float | None = None  # bound trên của khối lượng bỏ


def exact_attention(
    query: Vector, keys: list[Vector], values: list[Vector], scale: float = 1.0
) -> tuple[Vector, list[float]]:
    """Attention dày đặc: trả (đầu ra, trọng số softmax) — oracle đối chiếu."""
    if not keys or len(keys) != len(values):
        raise ValueError("keys/values phải khác rỗng và cùng độ dài")
    scores = [scale * _dot(query, k) for k in keys]
    top = max(scores)
    exps = [math.exp(s - top) for s in scores]
    total = sum(exps)
    weights = [e / total for e in exps]
    dim_v = len(values[0])
    output = [sum(weights[i] * values[i][j] for i in range(len(keys))) for j in range(dim_v)]
    return output, weights


def retained_mass(weights: list[float], selected: list[int]) -> float:
    """Khối lượng softmax thật của tập key đã chọn (đo bằng oracle)."""
    return sum(weights[i] for i in selected)


def output_error(output: Vector, reference: Vector) -> float:
    """Sai số tương đối ||output - reference|| / ||reference||."""
    denom = _norm(reference)
    diff = [a - b for a, b in zip(output, reference)]
    return _norm(diff) / denom if denom > 0 else _norm(diff)


class CanopyIndex:
    """Cây chunk nhị phân trên thứ tự key cho trước, kèm sketch mỗi nút."""

    def __init__(self, keys: list[Vector], leaf_size: int = 16) -> None:
        if not keys:
            raise ValueError("keys không được rỗng")
        if leaf_size < 1:
            raise ValueError("leaf_size phải >= 1")
        self.keys = keys
        self.dim = len(keys[0])
        for k in keys:
            _check_vector(k, self.dim, "key")
        self.leaf_size = leaf_size
        self.root = self._build(0, len(keys))

    def _build(self, start: int, end: int) -> _Node:
        dim = self.dim
        centroid = [0.0] * dim
        lo = [math.inf] * dim
        hi = [-math.inf] * dim
        for i in range(start, end):
            k = self.keys[i]
            for j in range(dim):
                centroid[j] += k[j]
                if k[j] < lo[j]:
                    lo[j] = k[j]
                if k[j] > hi[j]:
                    hi[j] = k[j]
        m = end - start
        centroid = [c / m for c in centroid]
        radius = 0.0
        for i in range(start, end):
            d = _norm([self.keys[i][j] - centroid[j] for j in range(dim)])
            if d > radius:
                radius = d
        node = _Node(start, end, centroid, radius, lo, hi)
        if m > self.leaf_size:
            mid = start + m // 2
            node.left = self._build(start, mid)
            node.right = self._build(mid, end)
        return node

    def node_bounds(
        self, query: Vector, node: _Node, scale: float = 1.0
    ) -> tuple[float, float]:
        """(chặn dưới, chặn trên) của scale·q·k cho mọi key trong nút."""
        if scale <= 0:
            raise ValueError("scale phải > 0")
        _check_vector(query, self.dim, "query")
        center = _dot(query, node.centroid)
        spread = _norm(query) * node.radius
        ball_lo, ball_hi = center - spread, center + spread
        box_lo = box_hi = 0.0
        for j, qj in enumerate(query):
            a, b = qj * node.lo[j], qj * node.hi[j]
            box_lo += min(a, b)
            box_hi += max(a, b)
        return scale * max(ball_lo, box_lo), scale * min(ball_hi, box_hi)

    def _run(
        self,
        query: Vector,
        values: list[Vector],
        scale: float,
        budget: int | None,
        epsilon: float | None,
    ) -> AttentionResult:
        if len(values) != len(self.keys):
            raise ValueError("values phải cùng độ dài với keys")
        if budget is not None and budget < 1:
            raise ValueError("budget phải >= 1")
        if epsilon is not None and not (0.0 <= epsilon < 1.0):
            raise ValueError("epsilon phải trong [0, 1)")

        # Frontier heap. Ưu tiên mở nút khác nhau theo chế độ:
        # - ngân sách: bound trên của *điểm từng key* (branch-and-bound
        #   top-k: nút nào còn chứa key tốt nhất có thể thì mở trước);
        #   ưu tiên theo tổng khối lượng sẽ mở gần hết cây trước khi
        #   chạm lá, vì nút lớn luôn thắng lá.
        # - chứng nhận: bound trên của *tổng khối lượng* nút, để hạ U
        #   nhanh nhất.
        # Mỗi mục: (-priority, counter, node, lower, upper), bound đã
        # kẹp vào bound cha.
        def priority(upper: float, size: int) -> float:
            return upper if budget is not None else upper + math.log(size)

        counter = 0
        lo, hi = self.node_bounds(query, self.root, scale)
        frontier: list[tuple[float, int, _Node, float, float]] = [
            (-priority(hi, self.root.size), counter, self.root, lo, hi)
        ]
        nodes_visited = 1
        selected: list[int] = []
        exact_scores: dict[int, float] = {}

        # Khối lượng frontier cộng dồn tăng dần, quy chiếu exp(s - shift)
        # với shift = bound trên của gốc (mọi số mũ <= 0, không tràn).
        # D/Z <= U / (Z_sel + L) không đổi theo shift.
        shift = hi
        frontier_lower = self.root.size * math.exp(lo - shift)
        frontier_upper = self.root.size * math.exp(hi - shift)
        z_selected = 0.0

        certified: float | None = None
        while frontier:
            if epsilon is not None:
                denom = z_selected + frontier_lower
                certified = max(0.0, frontier_upper) / denom if denom > 0 else 1.0
                if certified <= epsilon:
                    break
            if budget is not None and len(selected) >= budget:
                break
            _, _, node, nlo, nhi = heapq.heappop(frontier)
            frontier_lower -= node.size * math.exp(nlo - shift)
            frontier_upper -= node.size * math.exp(nhi - shift)
            if node.is_leaf:
                for i in range(node.start, node.end):
                    s = scale * _dot(query, self.keys[i])
                    exact_scores[i] = s
                    z_selected += math.exp(s - shift)
                    selected.append(i)
                continue
            for child in (node.left, node.right):
                assert child is not None
                clo, chi = self.node_bounds(query, child, scale)
                nodes_visited += 1
                clo = max(clo, nlo)  # kẹp vào bound cha (đơn điệu hóa)
                chi = min(chi, nhi)
                frontier_lower += child.size * math.exp(clo - shift)
                frontier_upper += child.size * math.exp(chi - shift)
                counter += 1
                heapq.heappush(
                    frontier,
                    (-priority(chi, child.size), counter, child, clo, chi),
                )
        else:
            certified = 0.0 if epsilon is not None else certified

        if not selected:
            # epsilon quá lớn: chứng nhận đạt ngay cả khi chưa chọn key nào.
            # Đầu ra không xác định — chọn lá bound cao nhất để có đáp án,
            # và ghi rõ certified vẫn là bound của toàn bộ phần còn lại.
            _, _, node, _, _ = heapq.heappop(frontier)
            while not node.is_leaf:
                assert node.left is not None and node.right is not None
                node = node.left if node.left.size >= node.right.size else node.right
            for i in range(node.start, node.end):
                exact_scores[i] = scale * _dot(query, self.keys[i])
                selected.append(i)

        top = max(exact_scores[i] for i in selected)
        exps = {i: math.exp(exact_scores[i] - top) for i in selected}
        total = sum(exps.values())
        dim_v = len(values[0])
        output = [
            sum(exps[i] * values[i][j] for i in selected) / total
            for j in range(dim_v)
        ]
        return AttentionResult(
            output=output,
            selected=sorted(selected),
            pairs_examined=len(selected),
            nodes_visited=nodes_visited,
            certified_dropped=certified if epsilon is not None else None,
        )

    def attend_budget(
        self,
        query: Vector,
        values: list[Vector],
        budget: int,
        scale: float = 1.0,
    ) -> AttentionResult:
        """Mở chunk theo bound trên tới khi đủ ``budget`` key (làm tròn lên
        theo lá: selected có thể vượt budget tối đa leaf_size-1)."""
        return self._run(query, values, scale, budget=budget, epsilon=None)

    def attend_certified(
        self,
        query: Vector,
        values: list[Vector],
        epsilon: float,
        scale: float = 1.0,
    ) -> AttentionResult:
        """Mở chunk tới khi bound chứng minh khối lượng bị bỏ <= epsilon."""
        return self._run(query, values, scale, budget=None, epsilon=epsilon)


# --- Baseline chọn key cùng ngân sách (để đối chiếu công bằng) ---


def _result_from_selected(
    query: Vector,
    keys: list[Vector],
    values: list[Vector],
    selected: list[int],
    scale: float,
    nodes_visited: int = 0,
) -> AttentionResult:
    scores = {i: scale * _dot(query, keys[i]) for i in selected}
    top = max(scores.values())
    exps = {i: math.exp(s - top) for i, s in scores.items()}
    total = sum(exps.values())
    dim_v = len(values[0])
    output = [
        sum(exps[i] * values[i][j] for i in selected) / total for j in range(dim_v)
    ]
    return AttentionResult(output, sorted(selected), len(selected), nodes_visited)


def oracle_topk(
    query: Vector, keys: list[Vector], values: list[Vector],
    budget: int, scale: float = 1.0,
) -> AttentionResult:
    """Chọn đúng budget key điểm cao nhất — trần không đạt được (biết hết)."""
    order = sorted(range(len(keys)), key=lambda i: -scale * _dot(query, keys[i]))
    return _result_from_selected(query, keys, values, order[:budget], scale)


def flat_chunk_attention(
    query: Vector, keys: list[Vector], values: list[Vector],
    budget: int, chunk_size: int = 64, scale: float = 1.0,
) -> AttentionResult:
    """Chấm chunk phẳng bằng điểm tâm (pooled), lấy chunk tốt nhất đủ ngân
    sách — heuristic không bound, kiểu block-sparse thường gặp."""
    dim = len(keys[0])
    chunks = []
    for start in range(0, len(keys), chunk_size):
        end = min(start + chunk_size, len(keys))
        centroid = [sum(keys[i][j] for i in range(start, end)) / (end - start)
                    for j in range(dim)]
        chunks.append((scale * _dot(query, centroid), start, end))
    chunks.sort(reverse=True)
    selected: list[int] = []
    for _, start, end in chunks:
        if len(selected) >= budget:
            break
        selected.extend(range(start, end))
    return _result_from_selected(
        query, keys, values, selected, scale, nodes_visited=len(chunks)
    )


def local_window_attention(
    query: Vector, keys: list[Vector], values: list[Vector],
    budget: int, scale: float = 1.0,
) -> AttentionResult:
    """Chỉ attend ``budget`` key cuối (cửa sổ trượt cục bộ)."""
    selected = list(range(max(0, len(keys) - budget), len(keys)))
    return _result_from_selected(query, keys, values, selected, scale)


def random_selection(
    query: Vector, keys: list[Vector], values: list[Vector],
    budget: int, scale: float = 1.0, seed: int = 0,
) -> AttentionResult:
    rng = random.Random(seed)
    selected = rng.sample(range(len(keys)), min(budget, len(keys)))
    return _result_from_selected(query, keys, values, selected, scale)


# --- Dữ liệu tổng hợp ---


@dataclass
class ClusteredData:
    keys: list[Vector]
    values: list[Vector]
    labels: list[int]
    centers: list[Vector] = field(default_factory=list)


def _random_unit(rng: random.Random, dim: int) -> Vector:
    v = [rng.gauss(0.0, 1.0) for _ in range(dim)]
    n = _norm(v)
    return [x / n for x in v]


def generate_clustered(
    n: int = 4096,
    dim: int = 32,
    n_clusters: int = 64,
    sigma: float = 0.35,
    value_dim: int = 16,
    seed: int = 0,
    shuffle: bool = False,
) -> ClusteredData:
    """Key theo cụm: tâm đơn vị + nhiễu Gaussian độ lớn tổng ``sigma``
    (mỗi tọa độ sigma/sqrt(dim), để độ chặt cụm không đổi theo chiều)
    rồi chuẩn hóa. Value cũng theo cụm (tâm riêng trong không gian
    value) để sai số đầu ra có ý nghĩa.

    Mặc định key cùng cụm nằm liền nhau (chunk theo vị trí chứa chủ đề
    thuần); ``shuffle=True`` phá tính cục bộ đó để đo giá của thứ tự.
    """
    rng = random.Random(seed)
    centers = [_random_unit(rng, dim) for _ in range(n_clusters)]
    keys: list[Vector] = []
    labels: list[int] = []
    for c in range(n_clusters):
        count = n // n_clusters + (1 if c < n % n_clusters else 0)
        for _ in range(count):
            step = sigma / math.sqrt(dim)
            v = [centers[c][j] + step * rng.gauss(0.0, 1.0) for j in range(dim)]
            nv = _norm(v)
            keys.append([x / nv for x in v])
            labels.append(c)
    value_centers = [_random_unit(rng, value_dim) for _ in range(n_clusters)]
    vstep = 0.3 / math.sqrt(value_dim)
    values = []
    for label in labels:
        v = [value_centers[label][j] + vstep * rng.gauss(0.0, 1.0)
             for j in range(value_dim)]
        nv = _norm(v)
        values.append([x / nv for x in v])
    if shuffle:
        order = list(range(n))
        rng.shuffle(order)
        keys = [keys[i] for i in order]
        values = [values[i] for i in order]
        labels = [labels[i] for i in order]
    return ClusteredData(keys, values, labels, centers)


def generate_query(
    centers: list[Vector],
    seed: int = 0,
    n_topics: int = 3,
    noise: float = 0.15,
) -> Vector:
    """Query là hỗn hợp vài tâm cụm + nhiễu, chuẩn hóa đơn vị."""
    rng = random.Random(seed)
    dim = len(centers[0])
    topics = rng.sample(range(len(centers)), min(n_topics, len(centers)))
    q = [0.0] * dim
    for t in topics:
        w = rng.uniform(0.5, 1.0)
        for j in range(dim):
            q[j] += w * centers[t][j]
    q = [q[j] + noise * rng.gauss(0.0, 1.0) for j in range(dim)]
    nq = _norm(q)
    return [x / nq for x in q]
