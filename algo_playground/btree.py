"""B-tree ordered map viết từ đầu (Bayer & McCreight, 1972).

B-tree là cấu trúc đứng sau hầu hết database và filesystem: mỗi node chứa
nhiều khóa (fanout lớn) nên cây rất thấp — tra cứu một khóa chỉ chạm
O(log_{t} n) node. Khi node = một trang đĩa (page), số node chạm = số lần
đọc đĩa, và đó là lý do fanout hàng trăm thắng cây nhị phân dù cùng O(log n).

Bản này dùng quy ước CLRS: bậc tối thiểu ``t >= 2``, mỗi node (trừ gốc) có
``t-1 .. 2t-1`` khóa và ``t .. 2t`` con. Ngoài get/set/delete/floor/ceiling/
range như các ordered map ở v0.11.0, mỗi node còn giữ ``count`` = số khóa
trong cây con của nó, nên ``rank``/``select`` cũng chỉ chạm O(chiều cao) node
— thứ B-tree "thật" trong database thường không có (chúng không cần), ở đây
thêm vào để so sánh công bằng với skip list/treap.

Từ v0.19.0 mỗi node trong còn giữ một cây Fenwick nhỏ trên các "khe" con
(trọng số khe j = ``children[j].count`` + 1 cho khóa phân cách sau nó, khe
cuối không +1). Bản v0.16.0 quét tuyến tính count của các con ở mỗi tầng khi
rank/select — O(t) vòng lặp Python mỗi tầng, và đó là lý do rank thua treap
dù chạm ít node hơn ~15 lần. Fenwick trong node biến tổng tiền tố và tìm khe
theo thứ hạng thành O(log t) bước, đổi lại mỗi chèn/xóa phải cập nhật điểm
O(log t) ở mỗi tầng trên đường đi (thay vì chỉ tăng ``count`` O(1)), và mọi
thay đổi cấu trúc (tách/gộp/mượn) phải dựng lại Fenwick của node bị đụng
O(t). Đánh đổi ghi lấy đọc, đo thật trong ``bench_btree_rank.py``.

Chèn: tách node đầy trên đường đi xuống (proactive split), một lượt duy nhất.
Xóa: đảm bảo node con có >= t khóa trước khi đi xuống (mượn từ anh em hoặc
gộp), cũng một lượt. ``bulk_load`` dựng cây từ danh sách đã sắp xếp trong
O(n) bằng cách chọn chiều cao trước rồi chia đều — nhanh hơn chèn từng khóa
và cho cây đầy đặn hơn (ít node hơn).

Giới hạn ghi rõ: khóa phải so sánh được với nhau; không có giao dịch/WAL/
trang đĩa thật — ``node_visits`` chỉ đếm số node chạm để mô phỏng chi phí
đọc trang, không phải I/O thật. Trong RAM thuần Python, node càng to càng
đắt chi phí dịch chuyển list khi chèn/xóa (memmove C nhưng vẫn O(t)).
"""

from __future__ import annotations

import bisect
from typing import Any, Iterable, Iterator, Optional

_MISSING = object()


class _Node:
    __slots__ = ("keys", "values", "children", "count", "fenwick")

    def __init__(self) -> None:
        self.keys: list[Any] = []
        self.values: list[Any] = []
        self.children: list[_Node] = []  # rỗng = lá
        self.count: int = 0  # tổng số khóa trong cây con gốc tại node này
        # Fenwick 1-based trên khe con (rỗng ở lá): trọng số khe j là
        # children[j].count + (1 nếu j < len(keys) else 0), tức số khóa của
        # cây con j cộng khóa phân cách ngay sau nó. Tổng tiền tố tới khe i
        # (không gồm i) = số khóa đứng trước cây con i trong node này.
        self.fenwick: list[int] = []

    @property
    def leaf(self) -> bool:
        return not self.children


def _slot_weight(node: _Node, j: int) -> int:
    return node.children[j].count + (1 if j < len(node.keys) else 0)


def _rebuild_index(node: _Node) -> None:
    """Dựng lại Fenwick của node từ count hiện tại của các con, O(số con)."""
    m = len(node.children)
    if not m:
        node.fenwick = []
        return
    fw = [0] * (m + 1)
    for j in range(m):
        fw[j + 1] = _slot_weight(node, j)
    for j in range(1, m + 1):
        parent = j + (j & -j)
        if parent <= m:
            fw[parent] += fw[j]
    node.fenwick = fw


def _index_add(node: _Node, j: int, delta: int) -> None:
    """Cộng delta vào trọng số khe con j (count của con đó vừa đổi)."""
    fw, m = node.fenwick, len(node.children)
    i = j + 1
    while i <= m:
        fw[i] += delta
        i += i & -i


def _index_prefix(node: _Node, i: int) -> int:
    """Số khóa đứng trước cây con i (tổng trọng số các khe < i)."""
    fw, total = node.fenwick, 0
    while i > 0:
        total += fw[i]
        i -= i & -i
    return total


def _index_find(node: _Node, index: int) -> tuple[int, int]:
    """Khe con chứa vị trí ``index`` trong node; trả (khe, offset trong khe).

    offset < children[khe].count nghĩa là vị trí nằm trong cây con đó;
    offset == children[khe].count nghĩa là chính khóa phân cách khe.
    Giả thiết 0 <= index < node.count và mọi trọng số khe > 0.
    """
    fw, m = node.fenwick, len(node.children)
    pos = 0  # số khe đã bỏ qua trọn vẹn (chỉ số Fenwick)
    step = 1 << (m.bit_length() - 1)
    while step:
        nxt = pos + step
        if nxt <= m and fw[nxt] <= index:
            index -= fw[nxt]
            pos = nxt
        step >>= 1
    return pos, index


def _recount(node: _Node) -> None:
    node.count = len(node.keys) + sum(c.count for c in node.children)
    _rebuild_index(node)


class BTreeMap:
    """Ordered map B-tree bậc tối thiểu ``min_degree`` (t >= 2)."""

    def __init__(self, min_degree: int = 16) -> None:
        if min_degree < 2:
            raise ValueError("min_degree (t) phải >= 2")
        self.t = min_degree
        self._root = _Node()
        self._len = 0
        self.node_visits = 0  # đếm node chạm ở get/rank/select/floor/ceiling

    # -- thông tin cấu trúc -------------------------------------------------
    @property
    def max_keys(self) -> int:
        return 2 * self.t - 1

    def __len__(self) -> int:
        return self._len

    def height(self) -> int:
        """Số tầng (cây rỗng = 1, chỉ gốc)."""
        h, node = 1, self._root
        while not node.leaf:
            node = node.children[0]
            h += 1
        return h

    def node_count(self) -> int:
        total, stack = 0, [self._root]
        while stack:
            node = stack.pop()
            total += 1
            stack.extend(node.children)
        return total

    def reset_stats(self) -> None:
        self.node_visits = 0

    # -- tra cứu ------------------------------------------------------------
    def _find(self, key: Any) -> tuple[Optional[_Node], int]:
        node = self._root
        while True:
            self.node_visits += 1
            i = bisect.bisect_left(node.keys, key)
            if i < len(node.keys) and node.keys[i] == key:
                return node, i
            if node.leaf:
                return None, -1
            node = node.children[i]

    def get(self, key: Any, default: Any = None) -> Any:
        node, i = self._find(key)
        return node.values[i] if node is not None else default

    def __contains__(self, key: Any) -> bool:
        return self._find(key)[0] is not None

    def __getitem__(self, key: Any) -> Any:
        node, i = self._find(key)
        if node is None:
            raise KeyError(key)
        return node.values[i]

    def floor_key(self, key: Any) -> Optional[Any]:
        """Khóa lớn nhất <= key, hoặc None."""
        node, best = self._root, None
        while True:
            self.node_visits += 1
            i = bisect.bisect_right(node.keys, key)
            if i > 0:
                best = node.keys[i - 1]
                if best == key:
                    return best
            if node.leaf:
                return best
            node = node.children[i]

    def ceiling_key(self, key: Any) -> Optional[Any]:
        """Khóa nhỏ nhất >= key, hoặc None."""
        node, best = self._root, None
        while True:
            self.node_visits += 1
            i = bisect.bisect_left(node.keys, key)
            if i < len(node.keys):
                best = node.keys[i]
                if best == key:
                    return best
            if node.leaf:
                return best
            node = node.children[i]

    def rank(self, key: Any) -> int:
        """Số khóa < key (key không cần tồn tại)."""
        node, total = self._root, 0
        while True:
            self.node_visits += 1
            i = bisect.bisect_left(node.keys, key)
            if node.leaf:
                return total + i
            total += _index_prefix(node, i)
            if i < len(node.keys) and node.keys[i] == key:
                return total + node.children[i].count
            node = node.children[i]

    def select(self, index: int) -> Any:
        """Khóa thứ ``index`` theo thứ tự tăng dần (0-based)."""
        if not 0 <= index < self._len:
            raise IndexError(index)
        node = self._root
        while True:
            self.node_visits += 1
            if node.leaf:
                return node.keys[index]
            i, offset = _index_find(node, index)
            child = node.children[i]
            if offset < child.count:
                node, index = child, offset
            elif offset == child.count and i < len(node.keys):
                return node.keys[i]
            else:  # pragma: no cover - count/Fenwick sai mới tới đây
                raise AssertionError("count/Fenwick không nhất quán")

    # -- duyệt --------------------------------------------------------------
    def items(self) -> Iterator[tuple[Any, Any]]:
        yield from self._items_from(self._root, 0)

    def _items_from(self, node: _Node, start: int) -> Iterator[tuple[Any, Any]]:
        for i in range(start, len(node.keys)):
            if not node.leaf:
                yield from self._items_from(node.children[i], 0)
            yield node.keys[i], node.values[i]
        if not node.leaf:
            yield from self._items_from(node.children[-1], 0)

    def keys(self) -> Iterator[Any]:
        for k, _ in self.items():
            yield k

    def range_items(self, lo: Any, hi: Any) -> list[tuple[Any, Any]]:
        """Mọi cặp (k, v) với lo <= k <= hi, tăng dần; cắt tỉa cây con ngoài khoảng."""
        out: list[tuple[Any, Any]] = []

        def walk(node: _Node) -> None:
            for i, k in enumerate(node.keys):
                if not node.leaf and k >= lo:
                    walk(node.children[i])
                if lo <= k <= hi:
                    out.append((k, node.values[i]))
                elif k > hi:
                    return
            if not node.leaf and node.keys[-1] <= hi:
                walk(node.children[-1])

        if self._len:
            walk(self._root)
        return out

    # -- chèn ---------------------------------------------------------------
    def __setitem__(self, key: Any, value: Any) -> None:
        node, i = self._find(key)
        if node is not None:
            node.values[i] = value
            return
        root = self._root
        if len(root.keys) == self.max_keys:
            new_root = _Node()
            new_root.children = [root]
            new_root.count = root.count
            self._root = new_root
            self._split_child(new_root, 0)
        self._insert_nonfull(self._root, key, value)
        self._len += 1

    def _split_child(self, parent: _Node, i: int) -> None:
        """Tách con đầy thứ i của parent; khóa giữa đi lên parent."""
        t = self.t
        child = parent.children[i]
        right = _Node()
        median_key, median_val = child.keys[t - 1], child.values[t - 1]
        right.keys, right.values = child.keys[t:], child.values[t:]
        child.keys, child.values = child.keys[: t - 1], child.values[: t - 1]
        if not child.leaf:
            right.children = child.children[t:]
            child.children = child.children[:t]
        _recount(child)
        _recount(right)
        parent.keys.insert(i, median_key)
        parent.values.insert(i, median_val)
        parent.children.insert(i + 1, right)
        # parent.count không đổi: tổng khóa trong cây con của parent giữ nguyên,
        # nhưng số khe con tăng nên Fenwick của parent phải dựng lại
        _rebuild_index(parent)

    def _insert_nonfull(self, node: _Node, key: Any, value: Any) -> None:
        node.count += 1
        i = bisect.bisect_left(node.keys, key)
        if node.leaf:
            node.keys.insert(i, key)
            node.values.insert(i, value)
            return
        if len(node.children[i].keys) == self.max_keys:
            self._split_child(node, i)
            if key > node.keys[i]:
                i += 1
        self._insert_nonfull(node.children[i], key, value)
        _index_add(node, i, 1)  # cây con i vừa thêm một khóa

    # -- xóa ----------------------------------------------------------------
    def __delitem__(self, key: Any) -> None:
        if not self.discard(key):
            raise KeyError(key)

    def discard(self, key: Any) -> bool:
        """Xóa key nếu có; trả về True nếu đã xóa."""
        if self._find(key)[0] is None:
            return False
        self._delete(self._root, key)
        self._len -= 1
        if not self._root.keys and not self._root.leaf:
            self._root = self._root.children[0]
        return True

    def _delete(self, node: _Node, key: Any) -> None:
        """Xóa key (chắc chắn có trong cây con của node), một lượt đi xuống."""
        node.count -= 1
        i = bisect.bisect_left(node.keys, key)
        if i < len(node.keys) and node.keys[i] == key:
            if node.leaf:
                del node.keys[i]
                del node.values[i]
                return
            left, right = node.children[i], node.children[i + 1]
            if len(left.keys) >= self.t:
                pred_k, pred_v = self._extreme(left, last=True)
                node.keys[i], node.values[i] = pred_k, pred_v
                self._delete(left, pred_k)
                _index_add(node, i, -1)
            elif len(right.keys) >= self.t:
                succ_k, succ_v = self._extreme(right, last=False)
                node.keys[i], node.values[i] = succ_k, succ_v
                self._delete(right, succ_k)
                _index_add(node, i + 1, -1)
            else:
                merged = self._merge_children(node, i)
                self._delete(merged, key)
                _index_add(node, i, -1)
            return
        # key nằm trong children[i]: đảm bảo con đó có >= t khóa trước khi xuống
        child = node.children[i]
        if len(child.keys) == self.t - 1:
            child = self._fill(node, i)
            # _fill có thể gộp và đổi chỉ số; tìm lại vị trí đi xuống
            i = bisect.bisect_left(node.keys, key)
            if i < len(node.keys) and node.keys[i] == key:
                # khóa vừa bị kéo xuống node gộp rồi lại... không xảy ra:
                # _fill chỉ kéo khóa phân cách xuống, key vẫn ở cây con.
                raise AssertionError("key nổi lên sau _fill")
            child = node.children[i]
        self._delete(child, key)
        _index_add(node, i, -1)  # cây con i vừa mất một khóa

    @staticmethod
    def _extreme(node: _Node, last: bool) -> tuple[Any, Any]:
        while not node.leaf:
            node = node.children[-1] if last else node.children[0]
        return (node.keys[-1], node.values[-1]) if last else (node.keys[0], node.values[0])

    def _merge_children(self, node: _Node, i: int) -> _Node:
        """Gộp children[i] + khóa i + children[i+1] thành một node."""
        left, right = node.children[i], node.children[i + 1]
        left.keys.append(node.keys[i])
        left.values.append(node.values[i])
        left.keys.extend(right.keys)
        left.values.extend(right.values)
        left.children.extend(right.children)
        _recount(left)
        del node.keys[i]
        del node.values[i]
        del node.children[i + 1]
        _rebuild_index(node)  # mất một khe con; count của node do caller giữ
        return left

    def _fill(self, node: _Node, i: int) -> _Node:
        """Đảm bảo children[i] có >= t khóa bằng mượn/gộp; trả node sẽ đi xuống."""
        t = self.t
        child = node.children[i]
        left_sib = node.children[i - 1] if i > 0 else None
        right_sib = node.children[i + 1] if i + 1 < len(node.children) else None
        if left_sib is not None and len(left_sib.keys) >= t:
            # mượn qua khóa phân cách i-1: phân cách xuống đầu child,
            # khóa cuối của anh trái lên thay phân cách
            child.keys.insert(0, node.keys[i - 1])
            child.values.insert(0, node.values[i - 1])
            node.keys[i - 1], node.values[i - 1] = left_sib.keys.pop(), left_sib.values.pop()
            moved = 0
            if not left_sib.leaf:
                moved_node = left_sib.children.pop()
                child.children.insert(0, moved_node)
                moved = moved_node.count
            child.count += 1 + moved
            left_sib.count -= 1 + moved
            _rebuild_index(child)
            _rebuild_index(left_sib)
            # node không đổi cấu trúc: chỉ trọng số hai khe anh em đổi
            _index_add(node, i, 1 + moved)
            _index_add(node, i - 1, -(1 + moved))
            return child
        if right_sib is not None and len(right_sib.keys) >= t:
            child.keys.append(node.keys[i])
            child.values.append(node.values[i])
            node.keys[i], node.values[i] = right_sib.keys.pop(0), right_sib.values.pop(0)
            moved = 0
            if not right_sib.leaf:
                moved_node = right_sib.children.pop(0)
                child.children.append(moved_node)
                moved = moved_node.count
            child.count += 1 + moved
            right_sib.count -= 1 + moved
            _rebuild_index(child)
            _rebuild_index(right_sib)
            # node không đổi cấu trúc: chỉ trọng số hai khe anh em đổi
            _index_add(node, i, 1 + moved)
            _index_add(node, i + 1, -(1 + moved))
            return child
        # cả hai anh em đều tối thiểu: gộp với một anh em qua khóa phân cách
        if left_sib is not None:
            return self._merge_children(node, i - 1)
        return self._merge_children(node, i)

    # -- bulk load ----------------------------------------------------------
    @classmethod
    def bulk_load(cls, items: Iterable[tuple[Any, Any]], min_degree: int = 16) -> "BTreeMap":
        """Dựng cây từ các cặp (key, value) khóa tăng dần nghiêm ngặt, O(n)."""
        pairs = list(items)
        for (k1, _), (k2, _) in zip(pairs, pairs[1:]):
            if not k1 < k2:
                raise ValueError("bulk_load cần khóa tăng dần nghiêm ngặt")
        tree = cls(min_degree)
        tree._len = len(pairs)
        if not pairs:
            return tree
        t = tree.t
        height = 1
        while len(pairs) > (2 * t) ** height - 1:
            height += 1
        tree._root = tree._build(pairs, height, is_root=True)
        return tree

    def _min_items(self, height: int) -> int:
        """Số khóa ít nhất của cây con cao ``height`` (node gốc con không phải gốc cây)."""
        total, level_min = self.t - 1, self.t - 1
        for _ in range(height - 1):
            total = (self.t - 1) + self.t * total
        return total

    def _build(self, pairs: list[tuple[Any, Any]], height: int, is_root: bool) -> _Node:
        node = _Node()
        node.count = len(pairs)
        if height == 1:
            node.keys = [k for k, _ in pairs]
            node.values = [v for _, v in pairs]
            return node
        max_child = (2 * self.t) ** (height - 1) - 1
        min_child = self._min_items(height - 1)
        lo_c = 2 if is_root else self.t
        children = None
        for c in range(lo_c, 2 * self.t + 1):
            rest = len(pairs) - (c - 1)
            if rest < 0:
                break
            biggest = -(-rest // c)  # ceil
            smallest = rest // c
            if biggest <= max_child and smallest >= min_child:
                children = c
                break
        if children is None:  # pragma: no cover - bulk_load chọn height nên không tới
            raise AssertionError(f"không chia được {len(pairs)} khóa, height={height}")
        rest = len(pairs) - (children - 1)
        base, extra = divmod(rest, children)
        pos = 0
        for j in range(children):
            size = base + (1 if j < extra else 0)
            node.children.append(self._build(pairs[pos : pos + size], height - 1, False))
            pos += size
            if j < children - 1:
                node.keys.append(pairs[pos][0])
                node.values.append(pairs[pos][1])
                pos += 1
        _rebuild_index(node)
        return node

    # -- kiểm chứng bất biến (cho test) --------------------------------------
    def validate(self) -> None:
        """Ném AssertionError nếu bất kỳ bất biến B-tree nào bị phá."""
        leaf_depths: list[int] = []

        def walk(node: _Node, lo: Any, hi: Any, depth: int, is_root: bool) -> int:
            assert node.keys == sorted(node.keys), "khóa trong node không tăng dần"
            assert len(set(node.keys)) == len(node.keys), "khóa trùng trong node"
            if is_root:
                assert len(node.keys) <= self.max_keys
            else:
                assert self.t - 1 <= len(node.keys) <= self.max_keys, (
                    f"node có {len(node.keys)} khóa, ngoài [{self.t - 1}, {self.max_keys}]"
                )
            for k in node.keys:
                assert (lo is _MISSING or lo < k) and (hi is _MISSING or k < hi), (
                    "khóa ngoài khoảng của cây con"
                )
            if node.leaf:
                leaf_depths.append(depth)
                assert node.count == len(node.keys), "count lá sai"
                assert node.fenwick == [], "lá không được có Fenwick"
                return node.count
            assert len(node.children) == len(node.keys) + 1, "số con != số khóa + 1"
            assert len(node.fenwick) == len(node.children) + 1, "Fenwick sai độ dài"
            running = 0
            for j in range(len(node.children)):
                assert _index_prefix(node, j) == running, (
                    f"Fenwick prefix sai ở khe {j}: "
                    f"{_index_prefix(node, j)} != {running}"
                )
                running += _slot_weight(node, j)
            assert running == node.count, "tổng trọng số khe != count"
            total = len(node.keys)
            bounds = [_MISSING, *node.keys, _MISSING]
            for j, child in enumerate(node.children):
                c_lo = lo if j == 0 else node.keys[j - 1]
                c_hi = hi if j == len(node.keys) else node.keys[j]
                total += walk(child, c_lo, c_hi, depth + 1, False)
            assert node.count == total, f"count sai: {node.count} != {total}"
            return total

        total = walk(self._root, _MISSING, _MISSING, 0, True)
        assert total == self._len, f"len sai: {self._len} != {total}"
        assert len(set(leaf_depths)) <= 1, "lá không cùng độ sâu"
