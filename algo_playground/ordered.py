"""Ordered maps from scratch: skip list (with spans) and treap (split/merge).

Both expose the same small mapping interface so one oracle test and one
benchmark can drive either structure:

    m[key] = value; m[key]; del m[key]; key in m; len(m)
    m.keys() / m.items()          -- ascending order
    m.floor_key(x) / m.ceiling_key(x)
    m.rank(x)                     -- number of keys strictly below x
    m.select(i)                   -- i-th smallest key (0-based)
    m.range_items(lo, hi)         -- items with lo <= key <= hi

Why these two?  A skip list balances *probabilistically* with express lanes
and needs no rotations; storing a span (how many level-0 steps each forward
pointer jumps) turns it into an order-statistics tree.  A treap balances by
giving every key a random priority and keeping the tree heap-ordered by
priority and search-ordered by key, which makes split/merge by key trivial
-- the operation behind persistent / functional ordered sets.

Randomness is seeded per instance so tests and benchmarks reproduce exactly.
"""

from __future__ import annotations

import random
from typing import Any, Hashable, Iterator, Optional

__all__ = ["SkipListMap", "TreapMap"]


# --------------------------------------------------------------------------
# Skip list
# --------------------------------------------------------------------------


class _SkipNode:
    __slots__ = ("key", "value", "forward", "span")

    def __init__(self, key: Any, value: Any, level: int) -> None:
        self.key = key
        self.value = value
        self.forward: list[Optional["_SkipNode"]] = [None] * level
        # span[i] = number of level-0 nodes this pointer jumps over,
        # i.e. rank(forward[i]) - rank(self).  This is what makes
        # rank()/select() O(log n) instead of O(n).
        self.span: list[int] = [0] * level


class SkipListMap:
    """Ordered map on a skip list with span-augmented express lanes.

    ``p`` is the probability a node is promoted one more level
    (Redis uses 0.25, the original paper suggests 0.5).
    """

    def __init__(self, p: float = 0.25, max_level: int = 32, seed: int = 0) -> None:
        if not 0.0 < p < 1.0:
            raise ValueError("p must be in (0, 1)")
        if max_level < 1:
            raise ValueError("max_level must be >= 1")
        self._p = p
        self._max_level = max_level
        self._rng = random.Random(seed)
        self._header = _SkipNode(None, None, max_level)
        self._level = 1  # highest level currently in use
        self._len = 0

    # -- internals ---------------------------------------------------------
    def _random_level(self) -> int:
        level = 1
        while level < self._max_level and self._rng.random() < self._p:
            level += 1
        return level

    def _find_path(self, key: Any) -> tuple[list[_SkipNode], list[int]]:
        """Predecessor at every level, plus rank of each predecessor."""
        update: list[_SkipNode] = [self._header] * self._max_level
        rank_at: list[int] = [0] * self._max_level
        node = self._header
        rank = 0
        for lvl in range(self._level - 1, -1, -1):
            while node.forward[lvl] is not None and node.forward[lvl].key < key:
                rank += node.span[lvl]
                node = node.forward[lvl]  # type: ignore[assignment]
            update[lvl] = node
            rank_at[lvl] = rank
        return update, rank_at

    def _node_for(self, key: Any) -> Optional[_SkipNode]:
        node = self._header
        for lvl in range(self._level - 1, -1, -1):
            while node.forward[lvl] is not None and node.forward[lvl].key < key:
                node = node.forward[lvl]  # type: ignore[assignment]
        cand = node.forward[0]
        if cand is not None and cand.key == key:
            return cand
        return None

    # -- mapping interface -------------------------------------------------
    def __setitem__(self, key: Any, value: Any) -> None:
        update, rank_at = self._find_path(key)
        cand = update[0].forward[0]
        if cand is not None and cand.key == key:
            cand.value = value
            return
        level = self._random_level()
        if level > self._level:
            for lvl in range(self._level, level):
                update[lvl] = self._header
                rank_at[lvl] = 0
                self._header.span[lvl] = self._len
            self._level = level
        node = _SkipNode(key, value, level)
        for lvl in range(level):
            node.forward[lvl] = update[lvl].forward[lvl]
            update[lvl].forward[lvl] = node
            # Split the predecessor's span around the new node.
            node.span[lvl] = update[lvl].span[lvl] - (rank_at[0] - rank_at[lvl])
            update[lvl].span[lvl] = (rank_at[0] - rank_at[lvl]) + 1
        for lvl in range(level, self._level):
            update[lvl].span[lvl] += 1
        self._len += 1

    def __getitem__(self, key: Any) -> Any:
        node = self._node_for(key)
        if node is None:
            raise KeyError(key)
        return node.value

    def __delitem__(self, key: Any) -> None:
        update, _ = self._find_path(key)
        node = update[0].forward[0]
        if node is None or node.key != key:
            raise KeyError(key)
        for lvl in range(self._level):
            if update[lvl].forward[lvl] is node:
                update[lvl].span[lvl] += node.span[lvl] - 1
                update[lvl].forward[lvl] = node.forward[lvl]
            else:
                update[lvl].span[lvl] -= 1
        while self._level > 1 and self._header.forward[self._level - 1] is None:
            self._level -= 1
        self._len -= 1

    def __contains__(self, key: Any) -> bool:
        return self._node_for(key) is not None

    def __len__(self) -> int:
        return self._len

    def get(self, key: Any, default: Any = None) -> Any:
        node = self._node_for(key)
        return node.value if node is not None else default

    def items(self) -> Iterator[tuple[Any, Any]]:
        node = self._header.forward[0]
        while node is not None:
            yield node.key, node.value
            node = node.forward[0]

    def keys(self) -> Iterator[Any]:
        for k, _ in self.items():
            yield k

    # -- order statistics --------------------------------------------------
    def rank(self, key: Any) -> int:
        """Number of stored keys strictly below ``key``."""
        node = self._header
        rank = 0
        for lvl in range(self._level - 1, -1, -1):
            while node.forward[lvl] is not None and node.forward[lvl].key < key:
                rank += node.span[lvl]
                node = node.forward[lvl]  # type: ignore[assignment]
        return rank

    def select(self, index: int) -> Any:
        """The ``index``-th smallest key (0-based)."""
        if not 0 <= index < self._len:
            raise IndexError(index)
        target = index + 1  # ranks here are 1-based from the header
        node = self._header
        traversed = 0
        for lvl in range(self._level - 1, -1, -1):
            while (
                node.forward[lvl] is not None
                and traversed + node.span[lvl] <= target
            ):
                traversed += node.span[lvl]
                node = node.forward[lvl]  # type: ignore[assignment]
            if traversed == target:
                return node.key
        raise AssertionError("span invariant broken")  # pragma: no cover

    def floor_key(self, key: Any) -> Optional[Any]:
        node = self._header
        for lvl in range(self._level - 1, -1, -1):
            while node.forward[lvl] is not None and node.forward[lvl].key <= key:
                node = node.forward[lvl]  # type: ignore[assignment]
        return node.key if node is not self._header else None

    def ceiling_key(self, key: Any) -> Optional[Any]:
        node = self._header
        for lvl in range(self._level - 1, -1, -1):
            while node.forward[lvl] is not None and node.forward[lvl].key < key:
                node = node.forward[lvl]  # type: ignore[assignment]
        cand = node.forward[0]
        return cand.key if cand is not None else None

    def range_items(self, lo: Any, hi: Any) -> list[tuple[Any, Any]]:
        if hi < lo:
            return []
        start = self.ceiling_key(lo)
        if start is None:
            return []
        node = self._node_for(start)
        out: list[tuple[Any, Any]] = []
        while node is not None and node.key <= hi:
            out.append((node.key, node.value))
            node = node.forward[0]
        return out

    # -- diagnostics -------------------------------------------------------
    @property
    def height(self) -> int:
        return self._level

    @property
    def total_pointers(self) -> int:
        """Forward pointers actually allocated (memory proxy)."""
        total = 0
        node = self._header.forward[0]
        while node is not None:
            total += len(node.forward)
            node = node.forward[0]
        return total


# --------------------------------------------------------------------------
# Treap
# --------------------------------------------------------------------------


class _TreapNode:
    __slots__ = ("key", "value", "priority", "left", "right", "size")

    def __init__(self, key: Any, value: Any, priority: float) -> None:
        self.key = key
        self.value = value
        self.priority = priority
        self.left: Optional["_TreapNode"] = None
        self.right: Optional["_TreapNode"] = None
        self.size = 1


def _size(node: Optional[_TreapNode]) -> int:
    return node.size if node is not None else 0


def _pull(node: _TreapNode) -> None:
    node.size = 1 + _size(node.left) + _size(node.right)


def _rotate_right(node: _TreapNode) -> _TreapNode:
    child = node.left
    assert child is not None
    node.left = child.right
    child.right = node
    _pull(node)
    _pull(child)
    return child


def _rotate_left(node: _TreapNode) -> _TreapNode:
    child = node.right
    assert child is not None
    node.right = child.left
    child.left = node
    _pull(node)
    _pull(child)
    return child


def _split(
    node: Optional[_TreapNode], key: Any
) -> tuple[Optional[_TreapNode], Optional[_TreapNode]]:
    """Split into (< key, >= key).  Destructive: reuses nodes."""
    if node is None:
        return None, None
    if node.key < key:
        left, right = _split(node.right, key)
        node.right = left
        _pull(node)
        return node, right
    left, right = _split(node.left, key)
    node.left = right
    _pull(node)
    return left, node


def _merge(
    a: Optional[_TreapNode], b: Optional[_TreapNode]
) -> Optional[_TreapNode]:
    """Merge two treaps where every key in ``a`` is below every key in ``b``."""
    if a is None:
        return b
    if b is None:
        return a
    if a.priority < b.priority:  # smaller = higher in the heap
        a.right = _merge(a.right, b)
        _pull(a)
        return a
    b.left = _merge(a, b.left)
    _pull(b)
    return b


class TreapMap:
    """Ordered map on a treap: BST by key, heap by random priority.

    Expected depth is O(log n) regardless of insertion order -- sorted
    input, which degenerates a plain BST into a linked list, is fine.
    Subtree sizes give rank/select; split/merge by key are O(log n).
    """

    def __init__(self, seed: int = 0) -> None:
        self._rng = random.Random(seed)
        self._root: Optional[_TreapNode] = None

    @classmethod
    def _from_root(cls, root: Optional[_TreapNode], seed: int = 0) -> "TreapMap":
        obj = cls(seed=seed)
        obj._root = root
        return obj

    # -- internals ---------------------------------------------------------
    def _insert(self, node: Optional[_TreapNode], key: Any, value: Any) -> _TreapNode:
        if node is None:
            return _TreapNode(key, value, self._rng.random())
        if key == node.key:
            node.value = value
            return node
        if key < node.key:
            node.left = self._insert(node.left, key, value)
            if node.left.priority < node.priority:
                return _rotate_right(node)
        else:
            node.right = self._insert(node.right, key, value)
            if node.right.priority < node.priority:
                return _rotate_left(node)
        _pull(node)
        return node

    def _erase(self, node: Optional[_TreapNode], key: Any) -> Optional[_TreapNode]:
        if node is None:
            raise KeyError(key)
        if key == node.key:
            # Rotate the victim down until it is a leaf-ish, or simply
            # merge its children: both children keep heap order because
            # every key on the left is below every key on the right.
            return _merge(node.left, node.right)
        if key < node.key:
            node.left = self._erase(node.left, key)
        else:
            node.right = self._erase(node.right, key)
        _pull(node)
        return node

    def _node_for(self, key: Any) -> Optional[_TreapNode]:
        node = self._root
        while node is not None:
            if key == node.key:
                return node
            node = node.left if key < node.key else node.right
        return None

    # -- mapping interface -------------------------------------------------
    def __setitem__(self, key: Any, value: Any) -> None:
        self._root = self._insert(self._root, key, value)

    def __getitem__(self, key: Any) -> Any:
        node = self._node_for(key)
        if node is None:
            raise KeyError(key)
        return node.value

    def __delitem__(self, key: Any) -> None:
        self._root = self._erase(self._root, key)

    def __contains__(self, key: Any) -> bool:
        return self._node_for(key) is not None

    def __len__(self) -> int:
        return _size(self._root)

    def get(self, key: Any, default: Any = None) -> Any:
        node = self._node_for(key)
        return node.value if node is not None else default

    def items(self) -> Iterator[tuple[Any, Any]]:
        stack: list[_TreapNode] = []
        node = self._root
        while stack or node is not None:
            while node is not None:
                stack.append(node)
                node = node.left
            node = stack.pop()
            yield node.key, node.value
            node = node.right

    def keys(self) -> Iterator[Any]:
        for k, _ in self.items():
            yield k

    # -- order statistics --------------------------------------------------
    def rank(self, key: Any) -> int:
        node = self._root
        rank = 0
        while node is not None:
            if key <= node.key:
                node = node.left
            else:
                rank += 1 + _size(node.left)
                node = node.right
        return rank

    def select(self, index: int) -> Any:
        if not 0 <= index < len(self):
            raise IndexError(index)
        node = self._root
        while node is not None:
            left = _size(node.left)
            if index == left:
                return node.key
            if index < left:
                node = node.left
            else:
                index -= left + 1
                node = node.right
        raise AssertionError("size invariant broken")  # pragma: no cover

    def floor_key(self, key: Any) -> Optional[Any]:
        node, best = self._root, None
        while node is not None:
            if node.key <= key:
                best = node.key
                node = node.right
            else:
                node = node.left
        return best

    def ceiling_key(self, key: Any) -> Optional[Any]:
        node, best = self._root, None
        while node is not None:
            if node.key >= key:
                best = node.key
                node = node.left
            else:
                node = node.right
        return best

    def range_items(self, lo: Any, hi: Any) -> list[tuple[Any, Any]]:
        if hi < lo:
            return []
        out: list[tuple[Any, Any]] = []
        stack: list[_TreapNode] = []
        node = self._root
        while stack or node is not None:
            while node is not None:
                if node.key < lo:
                    node = node.right  # whole left subtree is below lo
                    continue
                stack.append(node)
                node = node.left
            if not stack:
                break
            node = stack.pop()
            if node.key > hi:
                break
            out.append((node.key, node.value))
            node = node.right
        return out

    # -- split / merge -----------------------------------------------------
    def split(self, key: Any) -> tuple["TreapMap", "TreapMap"]:
        """Split into (< key, >= key).  Consumes ``self`` (nodes are reused)."""
        left, right = _split(self._root, key)
        self._root = None
        return TreapMap._from_root(left), TreapMap._from_root(right)

    def merge(self, other: "TreapMap") -> "TreapMap":
        """Merge ``other`` into ``self``; all keys here must be below other's.

        Consumes ``other``.  Raises ValueError if the key ranges overlap,
        because silently merging overlapping treaps corrupts the BST order.
        """
        if len(self) and len(other):
            max_self = self.select(len(self) - 1)
            min_other = other.select(0)
            if not max_self < min_other:
                raise ValueError("merge requires all keys in self < keys in other")
        self._root = _merge(self._root, other._root)
        other._root = None
        return self

    # -- diagnostics -------------------------------------------------------
    @property
    def height(self) -> int:
        def h(node: Optional[_TreapNode]) -> int:
            if node is None:
                return 0
            return 1 + max(h(node.left), h(node.right))

        return h(self._root)
