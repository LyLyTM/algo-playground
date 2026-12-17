"""Fibonacci heap (Fredman & Tarjan, 1987) viết từ đầu.

Cấu trúc heap lười biếng nổi tiếng nhất trong sách giáo khoa: ``push``,
``meld`` và ``decrease_key`` đều O(1) khấu hao, ``pop_min`` O(log n) khấu
hao. Mẹo nằm ở hai chỗ:

* **Không dọn dẹp khi chèn.** Node mới chỉ ném vào danh sách gốc (root
  list); việc gom cây cùng bậc (consolidate) để dành tới ``pop_min``.
* **Cắt lười khi giảm khóa.** ``decrease_key`` cắt node vi phạm thứ tự
  heap lên root list thay vì sift-up; một node chỉ được mất **một** con
  trước khi chính nó bị cắt (bit ``marked``) — luật "mất con thứ hai thì
  cắt" này giữ cho cây con của node bậc d có ít nhất F_{d+2} node, nên
  bậc tối đa là O(log_phi n) và consolidate rẻ.

Đây là cấu trúc làm cho Dijkstra/Prim đạt O(E + V log V) trên giấy: mỗi
cạnh thư giãn là một ``decrease_key`` O(1). Câu hỏi benchmark trả lời:
trong CPython, hằng số của danh sách vòng + con trỏ Python có nuốt hết
lợi thế tiệm cận đó không, so với ``heapq`` (heap nhị phân chạy ở C,
decrease-key mô phỏng bằng lazy deletion) và một indexed binary heap
Python thuần có decrease-key thật?

API: ``push(key, value)`` trả về handle node; handle dùng cho
``decrease_key``/``delete``. Khóa phải so sánh được với nhau. Node đã
pop/delete thì handle hết hiệu lực (dùng lại sẽ báo ``ValueError``).
"""

from __future__ import annotations

from dataclasses import dataclass
from math import log


@dataclass
class FibonacciHeapStats:
    """Bộ đếm để benchmark nhìn thấy cơ chế, không chỉ thời gian."""

    inserts: int = 0
    extract_mins: int = 0
    decrease_keys: int = 0
    deletes: int = 0
    melds: int = 0
    cuts: int = 0            # mọi lần cắt node lên root list
    cascading_cuts: int = 0  # trong đó: cắt do mất con thứ hai
    links: int = 0           # lần nối hai cây cùng bậc khi consolidate
    consolidations: int = 0  # số lần chạy consolidate (mỗi pop_min một lần)


class _Node:
    __slots__ = ("key", "value", "degree", "marked", "parent",
                 "child", "left", "right", "alive")

    def __init__(self, key, value):
        self.key = key
        self.value = value
        self.degree = 0
        self.marked = False
        self.parent = None
        self.child = None
        self.left = self
        self.right = self
        self.alive = True


def _splice_into(root, node):
    """Chèn ``node`` (danh sách vòng riêng) vào vòng chứa ``root``."""
    node.right = root.right
    node.left = root
    root.right.left = node
    root.right = node


def _unlink(node):
    node.left.right = node.right
    node.right.left = node.left
    node.left = node.right = node


class FibonacciHeap:
    """Min-heap với decrease-key/delete/meld O(1) khấu hao."""

    def __init__(self):
        self._min = None
        self._n = 0
        self.stats = FibonacciHeapStats()

    def __len__(self):
        return self._n

    def __bool__(self):
        return self._n > 0

    @property
    def root_count(self):
        """Số cây trong root list hiện tại (đo độ "lười" chưa dọn)."""
        if self._min is None:
            return 0
        count = 1
        node = self._min.right
        while node is not self._min:
            count += 1
            node = node.right
        return count

    def peek_min(self):
        if self._min is None:
            raise IndexError("peek_min từ heap rỗng")
        return self._min.key, self._min.value

    def push(self, key, value=None):
        """Chèn O(1): ném node vào root list, không consolidate."""
        node = _Node(key, value)
        if self._min is None:
            self._min = node
        else:
            _splice_into(self._min, node)
            if key < self._min.key:
                self._min = node
        self._n += 1
        self.stats.inserts += 1
        return node

    def meld(self, other):
        """Gộp ``other`` vào heap này trong O(1); ``other`` thành rỗng."""
        if other is self:
            raise ValueError("không meld heap với chính nó")
        self.stats.melds += 1
        if other._min is None:
            return self
        if self._min is None:
            self._min = other._min
        else:
            # Nối hai vòng gốc thành một.
            a, b = self._min, other._min
            a_right, b_left = a.right, b.left
            a.right = b
            b.left = a
            b_left.right = a_right
            a_right.left = b_left
            if b.key < a.key:
                self._min = b
        self._n += other._n
        other._min = None
        other._n = 0
        return self

    def decrease_key(self, node, new_key):
        """Giảm khóa node còn sống; cắt lên gốc nếu vi phạm thứ tự heap."""
        self._check_alive(node)
        if new_key > node.key:
            raise ValueError("decrease_key chỉ được giảm khóa")
        node.key = new_key
        self.stats.decrease_keys += 1
        parent = node.parent
        if parent is not None and new_key < parent.key:
            self._cut(node, parent)
            self._cascading_cut(parent)
        if new_key < self._min.key:
            self._min = node

    def delete(self, node):
        """Xóa node bất kỳ: ép lên root list rồi extract như node min."""
        self._check_alive(node)
        self.stats.deletes += 1
        parent = node.parent
        if parent is not None:
            self._cut(node, parent)
            self._cascading_cut(parent)
        self._min = node
        self.pop_min()

    def pop_min(self):
        """Lấy node khóa nhỏ nhất; đây là lúc trả nợ consolidate."""
        z = self._min
        if z is None:
            raise IndexError("pop_min từ heap rỗng")
        # Con của z thăng lên root list.
        if z.child is not None:
            child = z.child
            children = [child]
            node = child.right
            while node is not child:
                children.append(node)
                node = node.right
            for c in children:
                c.parent = None
                c.marked = False
                _unlink(c)
                _splice_into(z, c)
            z.child = None
            z.degree = 0
        nxt = z.right
        _unlink(z)
        z.alive = False
        self._n -= 1
        self.stats.extract_mins += 1
        if self._n == 0:
            self._min = None
        else:
            self._min = nxt
            self._consolidate()
        return z.key, z.value

    # -- nội bộ ---------------------------------------------------------

    def _check_alive(self, node):
        if not isinstance(node, _Node) or not node.alive:
            raise ValueError("handle node không còn thuộc heap nào")

    def _cut(self, node, parent):
        if node.right is node:
            parent.child = None
        else:
            if parent.child is node:
                parent.child = node.right
            _unlink(node)
        parent.degree -= 1
        node.parent = None
        node.marked = False
        _splice_into(self._min, node)
        self.stats.cuts += 1

    def _cascading_cut(self, node):
        # Node mất con thứ hai thì bị cắt theo; gốc không bao giờ marked.
        parent = node.parent
        if parent is None:
            return
        if not node.marked:
            node.marked = True
        else:
            self.stats.cascading_cuts += 1
            self._cut(node, parent)
            self._cascading_cut(parent)

    def _link(self, child, parent):
        """Nối cây ``child`` dưới ``parent`` (khóa parent <= khóa child)."""
        _unlink(child)
        child.parent = parent
        child.marked = False
        if parent.child is None:
            parent.child = child
        else:
            _splice_into(parent.child, child)
        parent.degree += 1
        self.stats.links += 1

    def _consolidate(self):
        """Gom root list sao cho không hai cây nào cùng bậc.

        Sau consolidate, số cây tối đa là bậc tối đa + 1 = O(log_phi n);
        đây là nơi toàn bộ chi phí lười biếng được trả, khấu hao vào các
        push/decrease_key trước đó.
        """
        self.stats.consolidations += 1
        roots = [self._min]
        node = self._min.right
        while node is not self._min:
            roots.append(node)
            node = node.right
        by_degree = {}
        for root in roots:
            x = root
            d = x.degree
            while d in by_degree:
                y = by_degree.pop(d)
                if y.key < x.key:
                    x, y = y, x
                self._link(y, x)
                d += 1
            by_degree[d] = x
        self._min = None
        for root in by_degree.values():
            root.left = root.right = root
            root.parent = None
            root.marked = False
            if self._min is None:
                self._min = root
            else:
                _splice_into(self._min, root)
                if root.key < self._min.key:
                    self._min = root

    # -- kiểm chứng ------------------------------------------------------

    def validate(self):
        """Kiểm mọi bất biến; raise AssertionError nếu sai. O(n)."""
        if self._n == 0:
            assert self._min is None
            return True
        assert self._min is not None and self._min.parent is None
        seen = 0
        max_degree = 0
        roots = [self._min]
        node = self._min.right
        while node is not self._min:
            roots.append(node)
            node = node.right
        for root in roots:
            assert root.parent is None, "gốc phải không có cha"
            assert not root.marked, "gốc không bao giờ marked"
            assert self._min.key <= root.key, "min phải là gốc nhỏ nhất"
            size, degree = self._validate_subtree(root)
            assert degree == root.degree
            max_degree = max(max_degree, degree)
            seen += size
        assert seen == self._n, f"đếm {seen} node nhưng len={self._n}"
        # Bậc tối đa <= log_phi(n) + 1 (hệ quả luật mất-con-thứ-hai).
        phi = (1 + 5 ** 0.5) / 2
        assert max_degree <= log(max(self._n, 2)) / log(phi) + 1, (
            f"bậc {max_degree} vượt giới hạn log_phi({self._n})")
        return True

    def _validate_subtree(self, node):
        size = 1
        if node.child is None:
            assert node.degree == 0
            return size, 0
        children = [node.child]
        c = node.child.right
        while c is not node.child:
            children.append(c)
            c = c.right
        assert len(children) == node.degree, "degree != số con"
        for c in children:
            assert c.parent is node
            assert node.key <= c.key, "vi phạm thứ tự heap"
            sub, _ = self._validate_subtree(c)
            size += sub
        # Cây con node bậc d chứa ít nhất F_{d+2} node (Fibonacci!).
        a, b = 1, 2  # F_2=1, F_3=2
        for _ in range(node.degree):
            a, b = b, a + b
        assert size >= a, (
            f"cây con bậc {node.degree} chỉ có {size} node < F_{node.degree + 2}={a}")
        return size, node.degree
