"""Truy vấn tổng hình chữ nhật 2D: sáu cách, sáu điểm nói dối.

Bài toán: điểm trên lưới có trọng số, cộng delta tại một điểm (point
update), hỏi tổng trong hình chữ nhật đóng [x1..x2] x [y1..y2]. Mọi
cấu trúc dưới đây đều đúng; chúng khác nhau ở *giả định* chúng lặng lẽ
đặt cược vào:

- **BruteForce2D** — cược rằng dữ liệu nhỏ. Update O(1), query O(P).
- **PrefixSum2D** — cược rằng không có update. Query O(1) bằng bao hàm
  – loại trừ bốn góc, nhưng một point update phải sửa cả góc phần tư
  phía dưới-phải của bảng prefix: O(W·H) tệ nhất. Đây là cấu trúc
  "query nhanh nhất" trong mọi bảng so sánh tĩnh và là thảm họa đầu
  tiên khi workload có ghi.
- **Fenwick2D (BIT 2D)** — cược lưới đặc và vừa bộ nhớ. Update/query
  O(log W · log H), bộ nhớ O(W·H) bất kể có bao nhiêu điểm thật. Lưới
  10^9 x 10^9 với 10^3 điểm là không thể, dù toán học vẫn đúng.
- **SqrtDecomp2D** — cược vào hằng số nhỏ và block vừa tay. Update
  O(1), query chạm O((W/b + b)·(H/b + b)) ô biên + block nguyên. Block
  tối ưu phụ thuộc tỉ lệ đọc/ghi và kích thước hình chữ nhật, không
  phải một hằng số vũ trụ: block=1 thoái hóa thành prefix-không-có-gì,
  block=lưới thoái hóa thành brute-force theo hàng biên.
- **QuadTree2D** — cược điểm cụm lại. Chỉ tạo node dọc đường tới điểm
  thật nên bộ nhớ O(P·depth) và tọa độ khổng lồ không sao; query hình
  chữ nhật lớn phủ trọn vùng cụm thì dừng ở node cao. Nhưng điểm rải
  đều kiểu bàn cờ khiến cây đầy và query biên chạm gần như mọi node —
  lợi thế biến mất đúng khi phân phối "đẹp" nhất.
- **CompressedBIT2D** — cược tập điểm *biết trước* (offline build):
  nén tọa độ x, mỗi node Fenwick giữ danh sách y đã sắp xếp của điểm
  trong cây con của nó (Fenwick tree of order statistics). Update/query
  O(log^2 P), bộ nhớ O(P log P), tọa độ tùy ý. Đổi lại: điểm mới ngoài
  tập đã khai báo là không chèn được — phải rebuild.
- **CDQ divide & conquer** — cược rằng toàn bộ dãy thao tác biết trước
  (offline theo thời gian): mỗi query hình chữ nhật tách thành 4 query
  prefix có dấu, bài toán thành thứ tự bộ phận 3 chiều (thời gian, x,
  y) giải trong O((N+Q)·log^2). Không cần cấu trúc online nào, nhưng
  cũng không trả lời được một query nào trước khi thấy hết tương lai.

Mọi cấu trúc đếm ``cells_touched`` / ``nodes_visited`` để benchmark so
sánh bằng số thao tác nguyên thủy chứ không chỉ đồng hồ Python.
"""

from __future__ import annotations

import bisect
import random


def _check_rect(x1, y1, x2, y2):
    if x1 > x2 or y1 > y2:
        raise ValueError(f"hình chữ nhật ngược: ({x1},{y1})-({x2},{y2})")


# ------------------------------------------------------------------ brute

class BruteForce2D:
    """Oracle: dict điểm -> giá trị, query quét mọi điểm."""

    def __init__(self):
        self.points: dict[tuple[int, int], float] = {}
        self.cells_touched = 0

    def add(self, x, y, delta):
        self.points[(x, y)] = self.points.get((x, y), 0) + delta
        self.cells_touched += 1

    def rect_sum(self, x1, y1, x2, y2):
        _check_rect(x1, y1, x2, y2)
        total = 0
        for (x, y), v in self.points.items():
            self.cells_touched += 1
            if x1 <= x <= x2 and y1 <= y <= y2:
                total += v
        return total


# ----------------------------------------------------------------- prefix

class PrefixSum2D:
    """Bảng prefix đặc W x H: query O(1), update sửa góc phần tư."""

    def __init__(self, width, height):
        if width <= 0 or height <= 0:
            raise ValueError("kích thước lưới phải dương")
        self.width, self.height = width, height
        self.grid = [[0] * height for _ in range(width)]
        self.prefix = [[0] * (height + 1) for _ in range(width + 1)]
        self.cells_touched = 0

    def build(self, points):
        """Nạp hàng loạt rồi dựng prefix O(W·H) một lần."""
        for x, y, v in points:
            self._check(x, y)
            self.grid[x][y] += v
        for x in range(self.width):
            row_sum = 0
            for y in range(self.height):
                row_sum += self.grid[x][y]
                self.prefix[x + 1][y + 1] = self.prefix[x][y + 1] + row_sum
                self.cells_touched += 1

    def _check(self, x, y):
        if not (0 <= x < self.width and 0 <= y < self.height):
            raise ValueError(f"điểm ngoài lưới: ({x},{y})")

    def add(self, x, y, delta):
        self._check(x, y)
        self.grid[x][y] += delta
        # mọi prefix[i][j] với i>x, j>y đều chứa điểm này
        for i in range(x + 1, self.width + 1):
            row = self.prefix[i]
            for j in range(y + 1, self.height + 1):
                row[j] += delta
                self.cells_touched += 1

    def _prefix(self, x, y):
        """Tổng [0..x] x [0..y]; x hoặc y âm -> 0."""
        if x < 0 or y < 0:
            return 0
        self.cells_touched += 1
        return self.prefix[x + 1][y + 1]

    def rect_sum(self, x1, y1, x2, y2):
        _check_rect(x1, y1, x2, y2)
        return (self._prefix(x2, y2) - self._prefix(x1 - 1, y2)
                - self._prefix(x2, y1 - 1) + self._prefix(x1 - 1, y1 - 1))


# ---------------------------------------------------------------- fenwick

class Fenwick2D:
    """BIT 2D đặc: update/query O(log W · log H), bộ nhớ O(W·H)."""

    def __init__(self, width, height):
        if width <= 0 or height <= 0:
            raise ValueError("kích thước lưới phải dương")
        self.width, self.height = width, height
        self.bit = [[0] * (height + 2) for _ in range(width + 2)]
        self.cells_touched = 0

    def add(self, x, y, delta):
        if not (0 <= x < self.width and 0 <= y < self.height):
            raise ValueError(f"điểm ngoài lưới: ({x},{y})")
        i = x + 1
        while i <= self.width:
            j = y + 1
            row = self.bit[i]
            while j <= self.height:
                row[j] += delta
                self.cells_touched += 1
                j += j & -j
            i += i & -i

    def _prefix(self, x, y):
        if x < 0 or y < 0:
            return 0
        total = 0
        i = x + 1
        while i > 0:
            j = y + 1
            row = self.bit[i]
            while j > 0:
                total += row[j]
                self.cells_touched += 1
                j -= j & -j
            i -= i & -i
        return total

    def rect_sum(self, x1, y1, x2, y2):
        _check_rect(x1, y1, x2, y2)
        return (self._prefix(x2, y2) - self._prefix(x1 - 1, y2)
                - self._prefix(x2, y1 - 1) + self._prefix(x1 - 1, y1 - 1))


# ------------------------------------------------------------------- sqrt

class SqrtDecomp2D:
    """Chia lưới đặc thành block b x b, mỗi block giữ tổng."""

    def __init__(self, width, height, block=None):
        if width <= 0 or height <= 0:
            raise ValueError("kích thước lưới phải dương")
        self.width, self.height = width, height
        self.block = block or max(1, int(round((width * height) ** 0.25)))
        if self.block <= 0:
            raise ValueError("block phải dương")
        self.grid = [[0] * height for _ in range(width)]
        self.nbx = (width + self.block - 1) // self.block
        self.nby = (height + self.block - 1) // self.block
        self.block_sum = [[0] * self.nby for _ in range(self.nbx)]
        self.cells_touched = 0

    def add(self, x, y, delta):
        if not (0 <= x < self.width and 0 <= y < self.height):
            raise ValueError(f"điểm ngoài lưới: ({x},{y})")
        self.grid[x][y] += delta
        self.block_sum[x // self.block][y // self.block] += delta
        self.cells_touched += 1

    def rect_sum(self, x1, y1, x2, y2):
        _check_rect(x1, y1, x2, y2)
        b = self.block
        total = 0
        bx1, bx2 = x1 // b, x2 // b
        by1, by2 = y1 // b, y2 // b
        for bx in range(bx1, bx2 + 1):
            for by in range(by1, by2 + 1):
                gx1, gx2 = bx * b, min(self.width, (bx + 1) * b) - 1
                gy1, gy2 = by * b, min(self.height, (by + 1) * b) - 1
                if x1 <= gx1 and gx2 <= x2 and y1 <= gy1 and gy2 <= y2:
                    total += self.block_sum[bx][by]
                    self.cells_touched += 1
                else:
                    for x in range(max(x1, gx1), min(x2, gx2) + 1):
                        row = self.grid[x]
                        for y in range(max(y1, gy1), min(y2, gy2) + 1):
                            total += row[y]
                            self.cells_touched += 1
        return total


# --------------------------------------------------------------- quadtree

class _QuadNode:
    __slots__ = ("x0", "y0", "x1", "y1", "total", "children", "value")

    def __init__(self, x0, y0, x1, y1):
        self.x0, self.y0, self.x1, self.y1 = x0, y0, x1, y1
        self.total = 0
        self.children = None  # None = lá (có thể là một ô hoặc rỗng)
        self.value = 0        # chỉ dùng khi là ô đơn


class QuadTree2D:
    """Quadtree thưa trên miền [x0..x1] x [y0..y1], tọa độ tùy ý lớn.

    Node chỉ sinh khi có điểm đi qua; miền được chia đôi tại trung
    điểm cho tới ô đơn. Query dừng sớm ở node nằm trọn trong hình chữ
    nhật.
    """

    def __init__(self, x0, y0, x1, y1):
        _check_rect(x0, y0, x1, y1)
        self.root = _QuadNode(x0, y0, x1, y1)
        self.node_count = 1
        self.nodes_visited = 0

    def add(self, x, y, delta):
        r = self.root
        if not (r.x0 <= x <= r.x1 and r.y0 <= y <= r.y1):
            raise ValueError(f"điểm ngoài miền: ({x},{y})")
        node = r
        while True:
            node.total += delta
            self.nodes_visited += 1
            if node.x0 == node.x1 and node.y0 == node.y1:
                node.value += delta
                return
            if node.children is None:
                node.children = self._split(node)
            node = self._child_for(node, x, y)

    def _split(self, node):
        mx = (node.x0 + node.x1) // 2
        my = (node.y0 + node.y1) // 2
        children = []
        for (ax, bx) in ((node.x0, mx), (mx + 1, node.x1)):
            for (ay, by) in ((node.y0, my), (my + 1, node.y1)):
                if ax <= bx and ay <= by:
                    children.append(_QuadNode(ax, ay, bx, by))
                    self.node_count += 1
        return children

    @staticmethod
    def _child_for(node, x, y):
        for c in node.children:
            if c.x0 <= x <= c.x1 and c.y0 <= y <= c.y1:
                return c
        raise AssertionError("không tìm thấy node con")  # không xảy ra

    def rect_sum(self, x1, y1, x2, y2):
        _check_rect(x1, y1, x2, y2)
        return self._query(self.root, x1, y1, x2, y2)

    def _query(self, node, x1, y1, x2, y2):
        self.nodes_visited += 1
        if x2 < node.x0 or node.x1 < x1 or y2 < node.y0 or node.y1 < y1:
            return 0
        if x1 <= node.x0 and node.x1 <= x2 and y1 <= node.y0 and node.y1 <= y2:
            return node.total
        if node.children is None:
            # lá chưa tách: hoặc ô đơn, hoặc vùng rỗng chưa có điểm
            if node.x0 == node.x1 and node.y0 == node.y1:
                return node.value
            return 0
        return sum(self._query(c, x1, y1, x2, y2) for c in node.children)


# --------------------------------------------------------- compressed BIT

class CompressedBIT2D:
    """Fenwick 2D nén tọa độ: tập điểm phải khai báo trước.

    Mỗi node Fenwick theo x giữ danh sách y đã sắp xếp của các điểm
    thuộc cây con của nó, kèm một BIT 1D trên danh sách đó. Bộ nhớ
    O(P log P); điểm ngoài tập đã khai báo bị từ chối.
    """

    def __init__(self, points):
        pts = sorted(set(points))
        self._known = set(pts)
        self.xs = sorted({x for x, _ in pts})
        n = len(self.xs)
        self.ys: list[list[int]] = [[] for _ in range(n + 2)]
        for x, y in pts:
            i = bisect.bisect_left(self.xs, x) + 1
            while i <= n:
                self.ys[i].append(y)
                i += i & -i
        self.bits = []
        self.stored = 0
        for lst in self.ys:
            lst.sort()
            # khử trùng y trong cùng node
            dedup = []
            for y in lst:
                if not dedup or dedup[-1] != y:
                    dedup.append(y)
            lst[:] = dedup
            self.stored += len(dedup)
            self.bits.append([0] * (len(dedup) + 2))
        self.cells_touched = 0

    def add(self, x, y, delta):
        if (x, y) not in self._known:
            raise ValueError(f"điểm chưa khai báo khi build: ({x},{y})")
        n = len(self.xs)
        i = bisect.bisect_left(self.xs, x) + 1
        while i <= n:
            j = bisect.bisect_left(self.ys[i], y) + 1
            bit = self.bits[i]
            while j < len(bit):
                bit[j] += delta
                self.cells_touched += 1
                j += j & -j
            i += i & -i

    def _prefix(self, x, y):
        """Tổng các điểm có px <= x và py <= y."""
        total = 0
        i = bisect.bisect_right(self.xs, x)
        while i > 0:
            j = bisect.bisect_right(self.ys[i], y)
            bit = self.bits[i]
            while j > 0:
                total += bit[j]
                self.cells_touched += 1
                j -= j & -j
            i -= i & -i
        return total

    def rect_sum(self, x1, y1, x2, y2):
        _check_rect(x1, y1, x2, y2)
        return (self._prefix(x2, y2) - self._prefix(x1 - 1, y2)
                - self._prefix(x2, y1 - 1) + self._prefix(x1 - 1, y1 - 1))


# -------------------------------------------------------------------- CDQ

def cdq_rectangle_queries(ops):
    """Trả lời offline cả dãy thao tác bằng CDQ divide & conquer.

    ``ops``: danh sách ``("add", x, y, delta)`` hoặc
    ``("query", x1, y1, x2, y2)``. Trả về danh sách đáp án theo thứ tự
    query. Mỗi query tách thành 4 prefix có dấu; một add đóng góp vào
    prefix (X, Y) khi nó xảy ra trước, x <= X, y <= Y — thứ tự bộ phận
    3 chiều (thời gian, x, y). CDQ chia theo thời gian, merge-sort theo
    x, BIT 1D trên y nén.
    """
    events = []  # [time, x, y, kind, delta_or_sign, query_idx]
    n_queries = 0
    for t, op in enumerate(ops):
        if op[0] == "add":
            _, x, y, delta = op
            events.append([t, x, y, 0, delta, -1])
        elif op[0] == "query":
            _, x1, y1, x2, y2 = op
            _check_rect(x1, y1, x2, y2)
            for X, Y, sign in ((x2, y2, 1), (x1 - 1, y2, -1),
                               (x2, y1 - 1, -1), (x1 - 1, y1 - 1, 1)):
                events.append([t, X, Y, 1, sign, n_queries])
            n_queries += 1
        else:
            raise ValueError(f"thao tác lạ: {op!r}")
    answers = [0] * n_queries
    if not events:
        return answers

    ys = sorted({e[2] for e in events})
    for e in events:
        e[2] = bisect.bisect_left(ys, e[2]) + 1  # 1-based cho BIT
    bit = [0] * (len(ys) + 2)

    def bit_add(i, delta):
        while i < len(bit):
            bit[i] += delta
            i += i & -i

    def bit_sum(i):
        total = 0
        while i > 0:
            total += bit[i]
            i -= i & -i
        return total

    tmp = [None] * len(events)

    def cdq(lo, hi):
        """events[lo:hi] ban đầu theo thời gian; khi ra, sắp theo x.

        Chia theo chỉ số = chia theo thời gian. Sau đệ quy hai nửa đều
        sắp theo x nhưng vẫn là hai tập trái/phải theo thời gian, nên
        bước merge vừa trộn theo x vừa tính đóng góp add-trái ->
        query-phải bằng BIT trên y.
        """
        if hi - lo <= 1:
            return
        mid = (lo + hi) // 2
        cdq(lo, mid)
        cdq(mid, hi)
        added = []
        i, j, k = lo, mid, lo
        while i < mid and j < hi:
            if events[i][1] <= events[j][1]:
                e = events[i]
                if e[3] == 0:
                    bit_add(e[2], e[4])
                    added.append(e)
                tmp[k] = e
                i += 1
            else:
                e = events[j]
                if e[3] == 1:
                    answers[e[5]] += e[4] * bit_sum(e[2])
                tmp[k] = e
                j += 1
            k += 1
        while i < mid:
            e = events[i]
            if e[3] == 0:
                bit_add(e[2], e[4])
                added.append(e)
            tmp[k] = e
            i += 1
            k += 1
        while j < hi:
            e = events[j]
            if e[3] == 1:
                answers[e[5]] += e[4] * bit_sum(e[2])
            tmp[k] = e
            j += 1
            k += 1
        events[lo:hi] = tmp[lo:hi]
        for e in added:
            bit_add(e[2], -e[4])

    cdq(0, len(events))
    return answers


def online_rectangle_queries(ops, width=None, height=None):
    """Đối chứng online: chạy ops qua Fenwick2D (tọa độ phải >= 0)."""
    adds = [op for op in ops if op[0] == "add"]
    if width is None:
        width = max((op[1] for op in adds), default=0) + 1
    if height is None:
        height = max((op[2] for op in adds), default=0) + 1
    fw = Fenwick2D(width, height)
    out = []
    for op in ops:
        if op[0] == "add":
            fw.add(op[1], op[2], op[3])
        else:
            out.append(fw.rect_sum(op[1], op[2], op[3], op[4]))
    return out


# -------------------------------------------------------------- generators

def make_random_ops(seed, n_ops, width, height, query_ratio=0.5,
                    max_rect=None):
    """Dãy add/query ngẫu nhiên trên lưới width x height."""
    rng = random.Random(seed)
    ops = []
    for _ in range(n_ops):
        if rng.random() < query_ratio:
            w = rng.randint(1, max_rect or width)
            h = rng.randint(1, max_rect or height)
            x1 = rng.randint(0, width - w)
            y1 = rng.randint(0, height - h)
            ops.append(("query", x1, y1, x1 + w - 1, y1 + h - 1))
        else:
            ops.append(("add", rng.randrange(width), rng.randrange(height),
                        rng.randint(-5, 9)))
    return ops


def make_clustered_points(seed, n, span, clusters=4, radius=8):
    rng = random.Random(seed)
    centers = [(rng.randrange(span), rng.randrange(span))
               for _ in range(clusters)]
    pts = []
    for _ in range(n):
        cx, cy = centers[rng.randrange(clusters)]
        x = min(span - 1, max(0, cx + rng.randint(-radius, radius)))
        y = min(span - 1, max(0, cy + rng.randint(-radius, radius)))
        pts.append((x, y, rng.randint(1, 9)))
    return pts


def make_uniform_points(seed, n, span):
    rng = random.Random(seed)
    return [(rng.randrange(span), rng.randrange(span), rng.randint(1, 9))
            for _ in range(n)]
