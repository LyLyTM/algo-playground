"""Kiểm chứng an toàn policy ensemble cây bằng BDD (mô phỏng arXiv:2612.20649).

Paper "Safety Verification of Additive Tree Ensemble Policies via Symbolic
Search" (Schubert, Steinmetz & Höller, nộp 2026-12-13): policy cho planning
nondeterministic học bằng ensemble cây quyết định cộng điểm; thay vì liệt kê
trạng thái policy chạm tới, tác giả biểu diễn tập trạng thái đó bằng BDD gọn,
dựng BDD vùng quyết định (decision region) của policy rồi ghép với symbolic
search cổ điển, và đan xen việc dựng vùng tăng dần giới hạn theo frontier
tìm kiếm hiện tại. Abstract báo vượt state-of-the-art trên benchmark planning
rời rạc, không nêu số liệu chi tiết.

Bản mô phỏng này tự cài ROBDD từ đầu (unique table, apply, lượng tử tồn tại,
đổi tên biến) và đo cơ chế quanh nó trên gridworld nondeterministic:

- Policy = ensemble cây cộng điểm lá theo hành động, argmax (hòa lấy chỉ số
  nhỏ nhất). Vùng quyết định của mỗi hành động là tập ô mà argmax chọn nó:
  các vùng rời nhau và phủ kín lưới.
- Reachable tường minh bằng BFS theo policy (mọi kết cục trượt) đối chiếu
  reachable symbolic: frontier BDD, image qua transition relation
  ``T_a(current, next)`` + lượng tử tồn tại biến current + đổi tên next.
  Verdict unsafe (reachable chạm ô unsafe) phải trùng tuyệt đối, kể cả lớp
  BFS đầu tiên chạm.
- Dựng vùng giới hạn theo frontier: chỉ đánh giá policy trên trạng thái
  frontier thật sự chạm tới thay vì toàn bộ lưới, và BDD vùng đã cắt theo
  frontier so với BDD vùng đầy đủ.
- Chi phí ẩn: liệt kê tổ hợp lá của các cây (``leaves**trees``) so với số ô
  và số node BDD vùng; thứ tự biến (x-rồi-y so xen kẽ bit, current/next chặn
  khối so xen kẽ) quyết định kích thước BDD; checkerboard hóa ra chỉ là XOR
  hai bit thấp nhất (3 node mọi cỡ lưới) trong khi đường chéo x==y và tập
  ngẫu nhiên mới là nơi BDD phình.
- An toàn nondeterministic: policy an toàn nếu chỉ xét chuyển động dự định
  vẫn có thể unsafe khi trượt ngang; trích đường phản ví dụ từ BFS.

Câu hỏi đo: BDD gọn hơn liệt kê ở đâu, frontier-constrained mua được bao
nhiêu lần đánh giá policy, và thứ tự biến / hình dạng tập phá vỡ tính gọn
như thế nào.
"""

from __future__ import annotations

import itertools
import random
from collections import deque

__all__ = [
    "BDD",
    "GridWorld",
    "TreeEnsemblePolicy",
    "checkerboard_cells",
    "counterexample_path",
    "equality_bdd",
    "explicit_reachable",
    "frontier_constrained_stats",
    "parity_bdd",
    "random_ensemble",
    "region_bdds",
    "stripes_cells",
    "symbolic_reachable",
    "transition_relation_bdds",
]

# Hành động: 0 = đông (+x), 1 = tây (-x), 2 = bắc (+y), 3 = nam (-y).
ACTIONS = ((1, 0), (-1, 0), (0, 1), (0, -1))


class BDD:
    """ROBDD với thứ tự biến cố định 0..n_vars-1 (0 ở gốc nhất).

    Node là số nguyên id; 0 = False, 1 = True. Mọi node nội bộ qua unique
    table và luật rút gọn low == high nên hai hàm bằng nhau có cùng id
    trong cùng một manager.
    """

    def __init__(self, n_vars: int):
        if n_vars <= 0:
            raise ValueError("n_vars must be positive")
        self.n_vars = n_vars
        self._var = [n_vars, n_vars]  # terminal: var = n_vars (sau mọi biến)
        self._low = [0, 1]
        self._high = [0, 1]
        self._unique: dict[tuple[int, int, int], int] = {}
        self._apply_cache: dict[tuple[str, int, int], int] = {}
        self.apply_calls = 0

    # -- dựng cơ bản -----------------------------------------------------
    def mk(self, var: int, low: int, high: int) -> int:
        if low == high:
            return low
        key = (var, low, high)
        node = self._unique.get(key)
        if node is None:
            node = len(self._var)
            self._unique[key] = node
            self._var.append(var)
            self._low.append(low)
            self._high.append(high)
        return node

    def var_node(self, var: int) -> int:
        return self.mk(var, 0, 1)

    def cube(self, literals: dict[int, bool]) -> int:
        node = 1
        for var in sorted(literals, reverse=True):
            node = self.mk(var, node, 0) if not literals[var] else self.mk(var, 0, node)
        return node

    def from_assignments(self, assignments) -> int:
        """Dựng BDD từ tập gán bằng đệ quy Shannon chia theo biến.

        Rẻ hơn hẳn OR từng cube: số node tạo ra tỉ lệ kích thước BDD cuối,
        không tỉ lệ số cube nhân độ sâu (đo ở benchmark phần 2)."""
        rows = {tuple(bool(v) for v in a) for a in assignments}
        if not rows:
            return 0
        if len(rows) == 1 << self.n_vars:
            return 1

        def build(rows: frozenset, var: int) -> int:
            if not rows:
                return 0
            if var == self.n_vars:
                return 1
            if len(rows) == 1 << (self.n_vars - var):
                return 1
            low = frozenset(r for r in rows if not r[var])
            high = frozenset(r for r in rows if r[var])
            return self.mk(var, build(low, var + 1), build(high, var + 1))

        return build(frozenset(rows), 0)

    def from_assignments_cube_or(self, assignments) -> int:
        """Bản ngây thơ OR từng cube, giữ để đo chi phí dựng."""
        node = 0
        for a in assignments:
            node = self.apply("or", node, self.cube({i: bool(v) for i, v in enumerate(a)}))
        return node

    # -- phép toán -------------------------------------------------------
    def apply(self, op: str, f: int, g: int) -> int:
        self.apply_calls += 1
        if op == "and":
            if f == 0 or g == 0:
                return 0
            if f == 1:
                return g
            if g == 1 or f == g:
                return f
        elif op == "or":
            if f == 1 or g == 1:
                return 1
            if f == 0:
                return g
            if g == 0 or f == g:
                return f
        elif op == "xor":
            if f == 0:
                return g
            if g == 0:
                return f
            if f == g:
                return 0
        else:
            raise ValueError(f"unknown op {op!r}")
        if f > g and op in ("and", "or", "xor"):
            f, g = g, f
        key = (op, f, g)
        cached = self._apply_cache.get(key)
        if cached is not None:
            return cached
        vf, vg = self._var[f], self._var[g]
        top = min(vf, vg)
        f_lo, f_hi = (self._low[f], self._high[f]) if vf == top else (f, f)
        g_lo, g_hi = (self._low[g], self._high[g]) if vg == top else (g, g)
        node = self.mk(
            top,
            self.apply(op, f_lo, g_lo),
            self.apply(op, f_hi, g_hi),
        )
        self._apply_cache[key] = node
        return node

    def negate(self, f: int) -> int:
        memo: dict[int, int] = {}

        def rec(node: int) -> int:
            if node < 2:
                return 1 - node
            if node not in memo:
                memo[node] = self.mk(self._var[node], rec(self._low[node]), rec(self._high[node]))
            return memo[node]

        return rec(f)

    def restrict(self, f: int, var: int, value: bool) -> int:
        memo: dict[int, int] = {}

        def rec(node: int) -> int:
            if node < 2 or self._var[node] > var:
                return node
            if node not in memo:
                if self._var[node] == var:
                    memo[node] = rec(self._high[node] if value else self._low[node])
                else:
                    memo[node] = self.mk(
                        self._var[node], rec(self._low[node]), rec(self._high[node])
                    )
            return memo[node]

        return rec(f)

    def exists(self, f: int, variables) -> int:
        for var in variables:
            f = self.apply("or", self.restrict(f, var, False), self.restrict(f, var, True))
        return f

    def rename(self, f: int, mapping: dict[int, int]) -> int:
        """Đổi tên biến; mapping phải giữ thứ tự tương đối của các biến xuất hiện."""
        memo: dict[int, int] = {}

        def rec(node: int) -> int:
            if node < 2:
                return node
            if node not in memo:
                memo[node] = self.mk(
                    mapping.get(self._var[node], self._var[node]),
                    rec(self._low[node]),
                    rec(self._high[node]),
                )
            return memo[node]

        return rec(f)

    # -- truy vấn --------------------------------------------------------
    def evaluate(self, f: int, assignment) -> bool:
        node = f
        while node >= 2:
            node = self._high[node] if assignment[self._var[node]] else self._low[node]
        return node == 1

    def node_count(self, f: int) -> int:
        """Số node nội bộ reachable từ f (không đếm terminal)."""
        seen: set[int] = set()
        stack = [f]
        while stack:
            node = stack.pop()
            if node >= 2 and node not in seen:
                seen.add(node)
                stack.append(self._low[node])
                stack.append(self._high[node])
        return len(seen)

    def sat_count(self, f: int) -> int:
        # Sat từ một node chỉ phụ thuộc var của node; biến bị bỏ qua phía
        # trên/trong nhân đôi số gán.
        memo2: dict[int, int] = {}

        def count_from(node: int) -> int:
            """Số gán cho các biến từ var(node) trở đi thỏa node."""
            if node == 0:
                return 0
            if node == 1:
                return 1
            if node not in memo2:
                v = self._var[node]
                total = 0
                for child in (self._low[node], self._high[node]):
                    if child == 0:
                        continue
                    if child == 1:
                        total += 1 << (self.n_vars - v - 1)
                    else:
                        total += (1 << (self._var[child] - v - 1)) * count_from(child)
                memo2[node] = total
            return memo2[node]

        if f == 0:
            return 0
        if f == 1:
            return 1 << self.n_vars
        return (1 << self._var[f]) * count_from(f)

    def assignments(self, f: int):
        """Liệt kê mọi gán thỏa (chỉ dùng khi n_vars nhỏ)."""
        for bits in itertools.product((False, True), repeat=self.n_vars):
            if self.evaluate(f, bits):
                yield bits


def parity_bdd(n: int) -> tuple[BDD, int]:
    bdd = BDD(n)
    node = 0
    for var in range(n):
        node = bdd.apply("xor", node, bdd.var_node(var))
    return bdd, node


def equality_bdd(n_bits: int, interleaved: bool) -> tuple[BDD, int]:
    """x == y cho hai số n_bits; thứ tự xen kẽ (x0,y0,x1,y1...) hay chặn khối."""
    bdd = BDD(2 * n_bits)
    if interleaved:
        x_vars = [2 * i for i in range(n_bits)]
        y_vars = [2 * i + 1 for i in range(n_bits)]
    else:
        x_vars = list(range(n_bits))
        y_vars = list(range(n_bits, 2 * n_bits))
    node = 1
    for xv, yv in zip(x_vars, y_vars):
        eq = bdd.negate(bdd.apply("xor", bdd.var_node(xv), bdd.var_node(yv)))
        node = bdd.apply("and", node, eq)
    return bdd, node


# ---------------------------------------------------------------------------
# Gridworld + policy ensemble cây
# ---------------------------------------------------------------------------


class GridWorld:
    """Lưới W x H, tường bao quanh (đi ra ngoài = đứng yên).

    Mã hóa trạng thái thành bit: mặc định chặn khối (bit x rồi bit y);
    ``interleaved=True`` xen kẽ bit x/y theo trọng số. W, H nên là lũy thừa
    của 2 để mọi gán bit đều là ô hợp lệ.
    """

    def __init__(self, width: int, height: int, interleaved: bool = False,
                 obstacles=(), goal=None):
        self.width = width
        self.height = height
        self.obstacles = frozenset(obstacles)
        self.goal = goal
        self.x_bits = max(1, (width - 1).bit_length())
        self.y_bits = max(1, (height - 1).bit_length())
        self.interleaved = interleaved
        if interleaved:
            order = []
            for i in range(max(self.x_bits, self.y_bits)):
                if i < self.x_bits:
                    order.append(("x", i))
                if i < self.y_bits:
                    order.append(("y", i))
            self._order = order
        else:
            self._order = [("x", i) for i in range(self.x_bits)] + [
                ("y", i) for i in range(self.y_bits)
            ]
        self.n_vars = len(self._order)

    def encode(self, cell: tuple[int, int]) -> tuple[bool, ...]:
        x, y = cell
        return tuple(bool((x if axis == "x" else y) >> i & 1) for axis, i in self._order)

    def decode(self, bits) -> tuple[int, int]:
        x = y = 0
        for value, (axis, i) in zip(bits, self._order):
            if value:
                if axis == "x":
                    x |= 1 << i
                else:
                    y |= 1 << i
        return x, y

    def cells(self):
        return [(x, y) for x in range(self.width) for y in range(self.height)]

    def step(self, cell: tuple[int, int], action: int) -> tuple[int, int]:
        dx, dy = ACTIONS[action]
        nxt = (
            min(max(cell[0] + dx, 0), self.width - 1),
            min(max(cell[1] + dy, 0), self.height - 1),
        )
        return cell if nxt in self.obstacles else nxt

    def outcomes(self, cell: tuple[int, int], action: int, slip: bool = True):
        """Kết cục nondeterministic: dự định + trượt ngang hai phía + đứng yên.
        Ô goal hấp thụ (tới nơi thì dừng, như planning)."""
        if self.goal is not None and cell == self.goal:
            return {cell}
        result = {self.step(cell, action)}
        if slip:
            dx, dy = ACTIONS[action]
            for px, py in ((dy, dx), (-dy, -dx)):
                nxt = (
                    min(max(cell[0] + px, 0), self.width - 1),
                    min(max(cell[1] + py, 0), self.height - 1),
                )
                result.add(cell if nxt in self.obstacles else nxt)
            result.add(cell)
        return result


class _Tree:
    """Cây quyết định: split (feature, threshold) với feature 0=x, 1=y."""

    __slots__ = ("feature", "threshold", "left", "right", "scores")

    def __init__(self, scores=None, feature=None, threshold=None, left=None, right=None):
        self.scores = scores
        self.feature = feature
        self.threshold = threshold
        self.left = left
        self.right = right

    @property
    def is_leaf(self) -> bool:
        return self.scores is not None

    def leaf_scores(self, cell) -> tuple[float, ...]:
        node = self
        while not node.is_leaf:
            node = node.left if cell[node.feature] <= node.threshold else node.right
        return node.scores

    def leaf_count(self) -> int:
        if self.is_leaf:
            return 1
        return self.left.leaf_count() + self.right.leaf_count()


class TreeEnsemblePolicy:
    """Policy cộng điểm: score_a(cell) = sum qua cây của điểm lá, argmax."""

    def __init__(self, trees):
        self.trees = list(trees)

    def scores(self, cell) -> tuple[float, ...]:
        total = [0.0] * len(ACTIONS)
        for tree in self.trees:
            leaf = tree.leaf_scores(cell)
            for a in range(len(ACTIONS)):
                total[a] += leaf[a]
        return tuple(total)

    def action(self, cell) -> int:
        scores = self.scores(cell)
        return max(range(len(ACTIONS)), key=lambda a: (scores[a], -a))

    def leaf_combinations(self) -> int:
        combos = 1
        for tree in self.trees:
            combos *= tree.leaf_count()
        return combos


def random_ensemble(
    rng: random.Random,
    world: GridWorld,
    n_trees: int,
    depth: int,
    score_sd: float = 1.0,
    goal: tuple[int, int] | None = None,
    goal_weight: float = 0.0,
) -> TreeEnsemblePolicy:
    """Ensemble ngẫu nhiên; goal_weight>0 cộng điểm lá theo hướng về goal
    tại tâm vùng lá xấp xỉ (ước lượng qua ô đại diện truyền xuống đệ quy)."""

    def build(d: int, x_lo, x_hi, y_lo, y_hi) -> _Tree:
        if d == 0 or (x_lo >= x_hi and y_lo >= y_hi):
            scores = [rng.gauss(0.0, score_sd) for _ in ACTIONS]
            if goal is not None and goal_weight:
                cx, cy = (x_lo + x_hi) / 2, (y_lo + y_hi) / 2
                for a, (dx, dy) in enumerate(ACTIONS):
                    before = abs(cx - goal[0]) + abs(cy - goal[1])
                    after = abs(cx + dx - goal[0]) + abs(cy + dy - goal[1])
                    scores[a] += goal_weight * (before - after)
            return _Tree(scores=tuple(scores))
        feature = rng.randrange(2)
        if feature == 0 and x_lo < x_hi:
            threshold = rng.randint(x_lo, x_hi - 1)
            return _Tree(
                feature=0,
                threshold=threshold,
                left=build(d - 1, x_lo, threshold, y_lo, y_hi),
                right=build(d - 1, threshold + 1, x_hi, y_lo, y_hi),
            )
        if y_lo < y_hi:
            threshold = rng.randint(y_lo, y_hi - 1)
            return _Tree(
                feature=1,
                threshold=threshold,
                left=build(d - 1, x_lo, x_hi, y_lo, threshold),
                right=build(d - 1, x_lo, x_hi, threshold + 1, y_hi),
            )
        return build(0, x_lo, x_hi, y_lo, y_hi)

    return TreeEnsemblePolicy(
        [build(depth, 0, world.width - 1, 0, world.height - 1) for _ in range(n_trees)]
    )


# ---------------------------------------------------------------------------
# Vùng quyết định, reachable tường minh / symbolic
# ---------------------------------------------------------------------------


def region_bdds(world: GridWorld, policy: TreeEnsemblePolicy):
    """BDD vùng quyết định từng hành động dựng từ bảng chân trị toàn lưới.

    Trả (bdd, [region_a...], evaluations) với evaluations = số ô đã đánh giá
    policy (toàn lưới)."""
    bdd = BDD(world.n_vars)
    by_action: list[list] = [[] for _ in ACTIONS]
    for cell in world.cells():
        by_action[policy.action(cell)].append(world.encode(cell))
    regions = [bdd.from_assignments(cells) for cells in by_action]
    return bdd, regions, world.width * world.height


def explicit_reachable(world, policy, start, slip: bool = True):
    """BFS theo policy. Trả (layers: list[set], parent dict)."""
    layers = [{start}]
    seen = {start}
    parent = {start: None}
    frontier = {start}
    while frontier:
        nxt = set()
        for cell in frontier:
            for succ in world.outcomes(cell, policy.action(cell), slip=slip):
                if succ not in seen:
                    seen.add(succ)
                    parent[succ] = cell
                    nxt.add(succ)
        if nxt:
            layers.append(nxt)
        frontier = nxt
    return layers, parent


def counterexample_path(parent, target):
    path = []
    node = target
    while node is not None:
        path.append(node)
        node = parent[node]
    return list(reversed(path))


def transition_relation_bdds(world: GridWorld, slip: bool = True, interleaved_pair: bool = True):
    """T_a(current, next) cho từng hành động trên 2*n_vars biến.

    interleaved_pair=True: biến current/next xen kẽ từng cặp (c0,n0,c1,n1...);
    False: chặn khối current rồi next. Trả (bdd, [T_a], rename_next_to_current)
    trong đó rename ánh xạ biến next về vị trí biến current tương ứng trong
    cùng manager — dùng cho image rồi restrict các biến next... xem
    symbolic_reachable: sau lượng tử current, hàm chỉ còn biến next, đổi tên
    về current cho vòng sau.
    """
    n = world.n_vars
    if interleaved_pair:
        cur = [2 * i for i in range(n)]
        nxt = [2 * i + 1 for i in range(n)]
    else:
        cur = list(range(n))
        nxt = list(range(n, 2 * n))
    bdd = BDD(2 * n)
    relations = []
    for action in range(len(ACTIONS)):
        pairs = []
        for cell in world.cells():
            cur_bits = world.encode(cell)
            for succ in world.outcomes(cell, action, slip=slip):
                nxt_bits = world.encode(succ)
                assignment = [False] * (2 * n)
                for i in range(n):
                    assignment[cur[i]] = cur_bits[i]
                    assignment[nxt[i]] = nxt_bits[i]
                pairs.append(tuple(assignment))
        relations.append(bdd.from_assignments(pairs))
    return bdd, relations, cur, nxt


def symbolic_reachable(world, policy, start, unsafe=(), slip: bool = True,
                       interleaved_pair: bool = True):
    """Reachable symbolic: frontier BDD + image qua transition relation.

    Vùng quyết định được dựng lại trong manager 2*n_vars (biến current) để
    AND với frontier và T_a. Trả dict gồm verdict, lớp đầu chạm unsafe,
    kích thước frontier từng lớp (sat_count), node BDD đỉnh của frontier và
    của phép image, tổng apply_calls.
    """
    n = world.n_vars
    bdd, relations, cur, nxt = transition_relation_bdds(
        world, slip=slip, interleaved_pair=interleaved_pair
    )
    # Vùng quyết định trên biến current.
    by_action: list[list] = [[] for _ in ACTIONS]
    for cell in world.cells():
        bits = world.encode(cell)
        assignment = [False] * (2 * n)
        for i in range(n):
            assignment[cur[i]] = bits[i]
        by_action[policy.action(cell)].append(tuple(assignment))
    # from_assignments cố định cả biến next = False -> phải lượng tử next đi.
    regions = [bdd.exists(bdd.from_assignments(cells), nxt) for cells in by_action]

    def lift(cells):
        assignments = []
        for cell in cells:
            bits = world.encode(cell)
            assignment = [False] * (2 * n)
            for i in range(n):
                assignment[cur[i]] = bits[i]
            assignments.append(tuple(assignment))
        return bdd.exists(bdd.from_assignments(assignments), nxt) if assignments else 0

    unsafe_bdd = lift(set(unsafe))
    rename_next = {nxt[i]: cur[i] for i in range(n)}

    reached = lift({start})
    frontier = reached
    layer_sizes = [1]
    peak_frontier_nodes = bdd.node_count(frontier)
    peak_image_nodes = 0
    first_unsafe_layer = 0 if start in set(unsafe) else None
    layer = 0
    while frontier != 0:
        image = 0
        for action in range(len(ACTIONS)):
            piece = bdd.apply("and", frontier, regions[action])
            if piece == 0:
                continue
            piece = bdd.apply("and", piece, relations[action])
            piece = bdd.exists(piece, cur)
            piece = bdd.rename(piece, rename_next)
            image = bdd.apply("or", image, piece)
        peak_image_nodes = max(peak_image_nodes, bdd.node_count(image))
        frontier = bdd.apply("and", image, bdd.negate(reached))
        if frontier == 0:
            break
        layer += 1
        # sat_count trên 2n biến: biến next tự do nhân 2^n.
        layer_sizes.append(bdd.sat_count(frontier) >> n)
        peak_frontier_nodes = max(peak_frontier_nodes, bdd.node_count(frontier))
        reached = bdd.apply("or", reached, frontier)
        if first_unsafe_layer is None and bdd.apply("and", frontier, unsafe_bdd) != 0:
            first_unsafe_layer = layer
    return {
        "unsafe": first_unsafe_layer is not None,
        "first_unsafe_layer": first_unsafe_layer,
        "layer_sizes": layer_sizes,
        "reached_count": bdd.sat_count(reached) >> n,
        "peak_frontier_nodes": peak_frontier_nodes,
        "peak_image_nodes": peak_image_nodes,
        "region_nodes": [bdd.node_count(r) for r in regions],
        "relation_nodes": [bdd.node_count(t) for t in relations],
        "apply_calls": bdd.apply_calls,
        "manager_nodes": len(bdd._var) - 2,
    }


def frontier_constrained_stats(world, policy, start, slip: bool = True):
    """Dựng vùng giới hạn theo frontier so với dựng toàn lưới.

    - evaluations_full: đánh giá policy mọi ô.
    - evaluations_frontier: chỉ ô reachable (mỗi ô một lần, có cache).
    - region_nodes_full / region_nodes_frontier: tổng node BDD vùng đầy đủ
      so với vùng đã cắt theo tập reachable (frontier hợp nhất).
    """
    layers, _ = explicit_reachable(world, policy, start, slip=slip)
    reached = set().union(*layers)
    bdd, regions, evaluations_full = region_bdds(world, policy)
    reached_bdd = bdd.from_assignments([world.encode(c) for c in reached])
    cut = [bdd.apply("and", r, reached_bdd) for r in regions]
    return {
        "evaluations_full": evaluations_full,
        "evaluations_frontier": len(reached),
        "reached": len(reached),
        "cells": world.width * world.height,
        "region_nodes_full": sum(bdd.node_count(r) for r in regions),
        "region_nodes_frontier": sum(bdd.node_count(r) for r in cut),
        "reached_nodes": bdd.node_count(reached_bdd),
    }


def checkerboard_cells(world: GridWorld):
    return [c for c in world.cells() if (c[0] + c[1]) % 2 == 0]


def stripes_cells(world: GridWorld, period: int = 2):
    return [c for c in world.cells() if c[0] % period == 0]
