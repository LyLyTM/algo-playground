"""Euler Tour Tree — rừng động online với aggregate trên thành phần liên thông.

Ý tưởng (Henzinger & King 1995): biểu diễn mỗi cây bằng *tour Euler* của nó —
dãy các đỉnh/cạnh có hướng khi đi quanh cây. Mỗi đỉnh xuất hiện đúng một lần
như một mục "đỉnh", mỗi cạnh vô hướng {u, v} xuất hiện hai lần như hai cung
u->v và v->u. Một cây k đỉnh có tour dài 3k-2 mục (k đỉnh + 2(k-1) cung), và tour là một dãy tuyến
tính nên chứa được trong một cây cân bằng theo vị trí (ở đây: implicit treap
có con trỏ cha). Khi đó:

- ``link(u, v)``: xoay tour của u để u đứng đầu, xoay tour của v để v đứng
  đầu, rồi nối: tour_u + [u->v] + tour_v + [v->u].
- ``cut(u, v)``: hai cung u->v và v->u chia tour thành hai đoạn; mỗi đoạn
  (bỏ cung ở hai đầu) là tour của một cây con sau khi cắt.
- ``make_root(u)``: xoay tour (split tại u rồi merge ngược) — O(log n).
- Aggregate trên cả thành phần (số đỉnh, tổng giá trị) đọc ở gốc treap: O(1)
  sau khi leo con trỏ cha tới gốc treap, O(log n) kỳ vọng.

So với Link-Cut Tree (v0.15.0): LCT trả lời aggregate trên *đường* u-v và LCA,
nhưng aggregate trên cả cây con/thành phần cần thêm "virtual children" phức
tạp. ETT ngược lại: aggregate thành phần là miễn phí, nhưng không trả lời
được truy vấn trên đường. Hai cấu trúc bổ sung cho nhau; DSU thường thì
không cắt được cạnh.

Giới hạn ghi rõ: chỉ rừng (link hai đỉnh đã cùng cây bị từ chối), không có
truy vấn đường/LCA, không có aggregate cây con theo gốc cố định (bản này
reroot tự do nên "cây con" không cố định). Độ sâu treap là kỳ vọng nhờ
priority ngẫu nhiên, không phải bảo đảm trường hợp xấu nhất.
"""

from __future__ import annotations

import random
from dataclasses import dataclass


class _Node:
    __slots__ = (
        "vertex",  # int nếu là mục đỉnh, -1 nếu là cung
        "head",  # với cung: đỉnh đích; với đỉnh: chính nó
        "tail",  # với cung: đỉnh nguồn; với đỉnh: chính nó
        "value",  # chỉ mục đỉnh đóng góp
        "priority",
        "left",
        "right",
        "parent",
        "size",  # số mục trong treap con
        "vertex_count",
        "total",
    )

    def __init__(self, vertex: int, tail: int, head: int, value: float, priority: int):
        self.vertex = vertex
        self.tail = tail
        self.head = head
        self.value = value
        self.priority = priority
        self.left: _Node | None = None
        self.right: _Node | None = None
        self.parent: _Node | None = None
        self.size = 1
        self.vertex_count = 1 if vertex >= 0 else 0
        self.total = value if vertex >= 0 else 0.0


def _size(node: _Node | None) -> int:
    return node.size if node is not None else 0


def _update(node: _Node) -> None:
    node.size = 1 + _size(node.left) + _size(node.right)
    node.vertex_count = (
        (1 if node.vertex >= 0 else 0)
        + (node.left.vertex_count if node.left else 0)
        + (node.right.vertex_count if node.right else 0)
    )
    node.total = (
        (node.value if node.vertex >= 0 else 0.0)
        + (node.left.total if node.left else 0.0)
        + (node.right.total if node.right else 0.0)
    )


def _set_parent(child: _Node | None, parent: _Node | None) -> None:
    if child is not None:
        child.parent = parent


def _split(root: _Node | None, k: int) -> tuple[_Node | None, _Node | None]:
    """Tách thành (k mục đầu, phần còn lại). Gốc của hai treap có parent=None."""
    if root is None:
        return None, None
    if _size(root.left) >= k:
        left, right = _split(root.left, k)
        root.left = right
        _set_parent(right, root)
        _update(root)
        root.parent = None
        return left, root
    left, right = _split(root.right, k - _size(root.left) - 1)
    root.right = left
    _set_parent(left, root)
    _update(root)
    root.parent = None
    return root, right


def _merge(a: _Node | None, b: _Node | None) -> _Node | None:
    if a is None:
        _set_parent(b, None)
        return b
    if b is None:
        _set_parent(a, None)
        return a
    if a.priority < b.priority:
        a.right = _merge(a.right, b)
        _set_parent(a.right, a)
        _update(a)
        a.parent = None
        return a
    b.left = _merge(a, b.left)
    _set_parent(b.left, b)
    _update(b)
    b.parent = None
    return b


@dataclass(frozen=True)
class ComponentAggregate:
    size: int  # số đỉnh trong thành phần
    total: float  # tổng giá trị các đỉnh


class EulerTourTree:
    """Rừng động: link/cut/make_root/connected + aggregate thành phần.

    Đỉnh đánh số ``0..n-1``, mỗi đỉnh có một giá trị số (mặc định 0).
    Mọi thao tác O(log n) kỳ vọng.
    """

    def __init__(self, n: int, values: list[float] | None = None, seed: int = 0):
        if n <= 0:
            raise ValueError("n phải dương")
        if values is not None and len(values) != n:
            raise ValueError("values phải dài đúng n")
        self._n = n
        self._rng = random.Random(seed)
        self._vertex_node = [
            _Node(i, i, i, float(values[i]) if values else 0.0, self._rng.getrandbits(64))
            for i in range(n)
        ]
        # (min, max) -> (cung min->max, cung max->min)
        self._edges: dict[tuple[int, int], tuple[_Node, _Node]] = {}
        self.operations = 0  # đếm thao tác link/cut/make_root đã thực hiện

    # -- tiện ích nội bộ -------------------------------------------------
    def _check(self, v: int) -> None:
        if not 0 <= v < self._n:
            raise IndexError(f"đỉnh {v} ngoài [0, {self._n})")

    @staticmethod
    def _treap_root(node: _Node) -> _Node:
        while node.parent is not None:
            node = node.parent
        return node

    @staticmethod
    def _index(node: _Node) -> int:
        idx = _size(node.left)
        while node.parent is not None:
            if node.parent.right is node:
                idx += 1 + _size(node.parent.left)
            node = node.parent
        return idx

    def _reroot(self, v: int) -> _Node:
        """Xoay tour để mục đỉnh v đứng đầu; trả gốc treap."""
        node = self._vertex_node[v]
        root = self._treap_root(node)
        idx = self._index(node)
        if idx == 0:
            return root
        left, right = _split(root, idx)
        merged = _merge(right, left)
        assert merged is not None
        return merged

    # -- API -------------------------------------------------------------
    def connected(self, u: int, v: int) -> bool:
        self._check(u)
        self._check(v)
        return self._treap_root(self._vertex_node[u]) is self._treap_root(
            self._vertex_node[v]
        )

    def make_root(self, v: int) -> None:
        self._check(v)
        self._reroot(v)
        self.operations += 1

    def link(self, u: int, v: int) -> None:
        """Nối hai cây khác nhau bằng cạnh {u, v}. Cùng cây -> ValueError."""
        self._check(u)
        self._check(v)
        if u == v:
            raise ValueError("không link đỉnh với chính nó")
        if self.connected(u, v):
            raise ValueError(f"{u} và {v} đã cùng một cây")
        root_u = self._reroot(u)
        root_v = self._reroot(v)
        arc_uv = _Node(-1, u, v, 0.0, self._rng.getrandbits(64))
        arc_vu = _Node(-1, v, u, 0.0, self._rng.getrandbits(64))
        _merge(_merge(_merge(root_u, arc_uv), root_v), arc_vu)
        self._edges[(min(u, v), max(u, v))] = (
            arc_uv if u < v else arc_vu,
            arc_vu if u < v else arc_uv,
        )
        self.operations += 1

    def cut(self, u: int, v: int) -> None:
        """Cắt cạnh {u, v} đang tồn tại. Không có cạnh -> ValueError."""
        self._check(u)
        self._check(v)
        key = (min(u, v), max(u, v))
        if key not in self._edges:
            raise ValueError(f"không có cạnh {{{u}, {v}}}")
        arc_a, arc_b = self._edges.pop(key)
        root = self._treap_root(arc_a)
        i, j = sorted((self._index(arc_a), self._index(arc_b)))
        left, rest = _split(root, i)
        middle, right = _split(rest, j - i + 1)
        # middle = [cung, tour của một phía..., cung]; bỏ hai cung ở đầu/cuối.
        _, middle = _split(middle, 1)
        middle, _ = _split(middle, _size(middle) - 1)
        _merge(left, right)  # phía còn lại
        # middle tự nó đã là một treap hợp lệ (gốc parent=None nhờ split).
        for arc in (arc_a, arc_b):
            arc.left = arc.right = arc.parent = None
            _update(arc)
        self.operations += 1

    def has_edge(self, u: int, v: int) -> bool:
        self._check(u)
        self._check(v)
        return (min(u, v), max(u, v)) in self._edges

    def set_value(self, v: int, value: float) -> None:
        self._check(v)
        node = self._vertex_node[v]
        node.value = float(value)
        while node is not None:
            _update(node)
            node = node.parent

    def value(self, v: int) -> float:
        self._check(v)
        return self._vertex_node[v].value

    def component(self, v: int) -> ComponentAggregate:
        """Số đỉnh + tổng giá trị của thành phần chứa v."""
        self._check(v)
        root = self._treap_root(self._vertex_node[v])
        return ComponentAggregate(size=root.vertex_count, total=root.total)

    def tour(self, v: int) -> list[tuple[int, int]]:
        """Tour Euler của cây chứa v dưới dạng (tail, head) từng mục.

        Mục đỉnh là (v, v); cung là (u, v). Tour hợp lệ khi mục sau bắt đầu
        tại nơi mục trước kết thúc (kể cả vòng từ cuối về đầu).
        """
        self._check(v)
        root = self._treap_root(self._vertex_node[v])
        out: list[tuple[int, int]] = []
        stack: list[tuple[_Node, bool]] = [(root, False)]
        while stack:
            node, visited = stack.pop()
            if visited:
                out.append((node.tail, node.head))
                continue
            if node.right is not None:
                stack.append((node.right, False))
            stack.append((node, True))
            if node.left is not None:
                stack.append((node.left, False))
        return out

    def validate(self) -> None:
        """Kiểm mọi bất biến; ném AssertionError nếu sai. Dùng cho test."""
        seen_roots: set[int] = set()
        for v in range(self._n):
            root = self._treap_root(self._vertex_node[v])
            if id(root) in seen_roots:
                continue
            seen_roots.add(id(root))
            tour = self.tour(v)
            k = root.vertex_count
            assert len(tour) == 3 * k - 2, (len(tour), k)
            assert root.size == len(tour)
            vertices = [t for t, h in tour if t == h]
            assert len(vertices) == k and len(set(vertices)) == k
            for (t1, h1), (t2, _h2) in zip(tour, tour[1:] + tour[:1]):
                assert h1 == t2, f"tour đứt: {(t1, h1)} -> {(t2, _h2)}"
            arcs = [(t, h) for t, h in tour if t != h]
            assert sorted(arcs) == sorted((h, t) for t, h in arcs)
        assert len(self._edges) == self._n - len(seen_roots)
