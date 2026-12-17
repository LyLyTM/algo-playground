"""Pairing heap (Fredman, Sedgewick, Sleator & Tarjan, 1986) viết từ đầu.

Đối thủ thực dụng của Fibonacci heap (v0.24.0): cùng ý tưởng "cây heap
nhiều con, meld bằng một lần nối", nhưng **không** có bậc, không bit
marked, không consolidate theo bậc. Toàn bộ cấu trúc là một cây heap
duy nhất và một phép toán duy nhất:

* **link(a, b)**: gốc khóa nhỏ hơn thắng, gốc còn lại thành con đầu
  tiên của nó. ``push``/``meld`` là một link: O(1) thật, không khấu hao.
* **pop_min**: bỏ gốc, các con của nó thành một danh sách cây rời;
  ghép lại bằng *pairing pass* — ghép từng cặp kề nhau (pass trái→phải),
  rồi gấp kết quả phải→trái (biến thể **two-pass** kinh điển), hoặc lặp
  ghép cặp cho tới khi còn một cây (**multipass**).
* **decrease_key**: cắt cây con của node ra khỏi cha rồi link lại với
  gốc. Không cascading cut, không đánh dấu — đơn giản hơn Fibonacci
  heap ở mọi chỗ.

Cái giá nằm ở lý thuyết: pop_min khấu hao O(log n) đã chứng minh, nhưng
decrease_key khấu hao của pairing heap là bài toán mở nổi tiếng — cận
trên tốt nhất được biết là O(2^{2√(log log n)}) (Fredman 1999, Elmasry
2010) và cận dưới Ω(log log n) cho chính cấu trúc này, trong khi
Fibonacci heap đạt O(1). Trên thực tế pairing heap thường *nhanh hơn*
Fibonacci heap vì hằng số nhỏ — benchmark đi kèm đo đúng câu hỏi đó
trong CPython: hằng số nhỏ hơn bao nhiêu, và decrease-key ngập lụt có
lật ngược kết quả không?

API giống ``FibonacciHeap``: ``push(key, value)`` trả handle dùng cho
``decrease_key``/``delete``; handle hết hiệu lực sau pop/delete.
``variant`` chọn ``"two-pass"`` (mặc định) hoặc ``"multipass"``.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class PairingHeapStats:
    """Bộ đếm để benchmark nhìn thấy cơ chế, không chỉ thời gian."""

    inserts: int = 0
    extract_mins: int = 0
    decrease_keys: int = 0
    deletes: int = 0
    melds: int = 0
    links: int = 0        # mọi lần link hai cây (push/meld/pop/decrease)
    pop_links: int = 0    # trong đó: link trong pairing pass của pop_min
    cuts: int = 0         # lần cắt cây con khi decrease_key/delete
    max_children: int = 0  # số con lớn nhất của gốc thấy khi pop_min


class _Node:
    __slots__ = ("key", "value", "parent", "child", "left", "right", "alive")

    def __init__(self, key, value):
        self.key = key
        self.value = value
        self.parent = None
        self.child = None   # con đầu tiên
        self.left = None    # anh em trái
        self.right = None   # anh em phải
        self.alive = True


class PairingHeap:
    """Min-heap một cây, meld O(1), pop_min ghép cặp các con của gốc."""

    def __init__(self, variant="two-pass"):
        if variant not in ("two-pass", "multipass"):
            raise ValueError(f"variant không biết: {variant!r}")
        self.variant = variant
        self._root = None
        self._n = 0
        self.stats = PairingHeapStats()

    def __len__(self):
        return self._n

    def __bool__(self):
        return self._n > 0

    @property
    def root_degree(self):
        """Số con của gốc — chi phí pop_min tỉ lệ với con số này."""
        if self._root is None:
            return 0
        count = 0
        node = self._root.child
        while node is not None:
            count += 1
            node = node.right
        return count

    def peek_min(self):
        if self._root is None:
            raise IndexError("peek_min từ heap rỗng")
        return self._root.key, self._root.value

    # -- phép toán lõi -------------------------------------------------

    def _link(self, a, b):
        """Nối hai cây rời: gốc nhỏ hơn thắng, gốc kia thành con đầu.

        Cả a và b phải là gốc cây rời (parent/left/right đều None).
        """
        if a is None:
            return b
        if b is None:
            return a
        self.stats.links += 1
        if b.key < a.key:
            a, b = b, a
        # b thành con đầu tiên của a.
        b.parent = a
        b.left = None
        b.right = a.child
        if a.child is not None:
            a.child.left = b
        a.child = b
        return a

    def _cut(self, node):
        """Cắt cây con của ``node`` khỏi cha, trả về node như gốc rời."""
        parent = node.parent
        if parent is not None:
            if parent.child is node:
                parent.child = node.right
            if node.left is not None:
                node.left.right = node.right
            if node.right is not None:
                node.right.left = node.left
            node.parent = node.left = node.right = None
            self.stats.cuts += 1
        return node

    def _merge_children(self, first_child):
        """Ghép danh sách cây con thành một cây bằng pairing pass."""
        children = []
        node = first_child
        while node is not None:
            nxt = node.right
            node.parent = node.left = node.right = None
            children.append(node)
            node = nxt
        if len(children) > self.stats.max_children:
            self.stats.max_children = len(children)
        if not children:
            return None
        before = self.stats.links
        if self.variant == "multipass":
            while len(children) > 1:
                paired = []
                for i in range(0, len(children) - 1, 2):
                    paired.append(self._link(children[i], children[i + 1]))
                if len(children) % 2:
                    paired.append(children[-1])
                children = paired
            root = children[0]
        else:  # two-pass: ghép cặp trái→phải, gấp phải→trái
            paired = []
            for i in range(0, len(children) - 1, 2):
                paired.append(self._link(children[i], children[i + 1]))
            if len(children) % 2:
                paired.append(children[-1])
            root = paired[-1]
            for i in range(len(paired) - 2, -1, -1):
                root = self._link(paired[i], root)
        self.stats.pop_links += self.stats.links - before
        return root

    # -- API công khai --------------------------------------------------

    def push(self, key, value=None):
        """Chèn O(1): một link với gốc hiện tại."""
        node = _Node(key, value)
        self._root = self._link(self._root, node)
        self._n += 1
        self.stats.inserts += 1
        return node

    def pop_min(self):
        if self._root is None:
            raise IndexError("pop_min từ heap rỗng")
        root = self._root
        self._root = self._merge_children(root.child)
        root.child = None
        root.alive = False
        self._n -= 1
        self.stats.extract_mins += 1
        return root.key, root.value

    def decrease_key(self, node, new_key):
        """Giảm khóa: cắt cây con rồi link lại với gốc (nếu cần)."""
        if not node.alive:
            raise ValueError("handle đã hết hiệu lực (node đã pop/delete)")
        if new_key > node.key:
            raise ValueError("decrease_key không được tăng khóa")
        node.key = new_key
        self.stats.decrease_keys += 1
        if node is self._root:
            return
        if node.parent is not None and new_key >= node.parent.key:
            return  # vẫn đúng thứ tự heap, khỏi cắt
        self._cut(node)
        self._root = self._link(self._root, node)

    def delete(self, node):
        """Xóa node bất kỳ: cắt cây con, ghép các con của nó, link lại."""
        if not node.alive:
            raise ValueError("handle đã hết hiệu lực (node đã pop/delete)")
        self.stats.deletes += 1
        if node is self._root:
            self.pop_min()
            self.stats.extract_mins -= 1  # đây là delete, không phải pop
            return node.key, node.value
        self._cut(node)
        merged = self._merge_children(node.child)
        node.child = None
        node.alive = False
        self._root = self._link(self._root, merged)
        self._n -= 1
        return node.key, node.value

    def meld(self, other):
        """Gộp ``other`` vào heap này bằng một link; ``other`` thành rỗng.

        Hai heap phải cùng variant (variant quyết định pop_min sau này).
        """
        if other is self:
            raise ValueError("không meld heap với chính nó")
        if other.variant != self.variant:
            raise ValueError("không meld hai variant khác nhau")
        self.stats.melds += 1
        if other._root is not None:
            self._root = self._link(self._root, other._root)
            self._n += other._n
            other._root = None
            other._n = 0

    def validate(self):
        """Kiểm thứ tự heap, liên kết cha/con/anh-em và tổng số node."""
        if self._root is None:
            assert self._n == 0, "heap rỗng nhưng _n != 0"
            return
        assert self._root.parent is None
        assert self._root.left is None and self._root.right is None
        count = 0
        stack = [self._root]
        while stack:
            node = stack.pop()
            assert node.alive
            count += 1
            child = node.child
            prev = None
            while child is not None:
                assert child.parent is node, "con trỏ parent sai"
                assert child.left is prev, "con trỏ left sai"
                assert child.key >= node.key, "vi phạm thứ tự heap"
                stack.append(child)
                prev = child
                child = child.right
        assert count == self._n, f"đếm được {count} node, _n={self._n}"
