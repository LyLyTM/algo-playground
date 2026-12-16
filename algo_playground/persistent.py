"""Persistent (functional) segment trees: every version stays queryable.

Two structures, both built on immutable nodes stored in parallel arrays
(``left`` / ``right`` / ``total``); node 0 is the shared all-zero null node.

* ``PersistentSegmentTree`` — a versioned array.  ``update``/``add`` return a
  new root (the version handle) and create only O(log n) new nodes; every
  old root keeps answering ``range_sum`` / ``point_query`` forever, and
  versions may branch (update any old root, not just the latest).  Two
  versions can be ``merge``d (element-wise sum) and ``diff_positions``
  lists where they differ, pruning subtrees that are literally shared.

* ``KthInSubarray`` — the classic "chairman tree": one persistent
  frequency tree per prefix of a static array, coordinate-compressed.
  ``kth(l, r, k)`` finds the k-th smallest in ``a[l:r]`` in O(log sigma)
  by walking the difference of two prefix roots; ``count_leq`` /
  ``count_between`` answer value-range counts the same way.

Ranges are half-open ``[l, r)`` everywhere, like Python slices.
"""

from bisect import bisect_left, bisect_right


class PersistentSegmentTree:
    """Versioned array of length ``size`` with O(log n) nodes per update."""

    __slots__ = ("size", "_left", "_right", "_total")

    def __init__(self, size):
        if size <= 0:
            raise ValueError("size must be positive")
        self.size = size
        # Node 0: the shared null node (all zeros, children point to itself).
        self._left = [0]
        self._right = [0]
        self._total = [0]

    @property
    def node_count(self):
        """Total nodes ever created (excluding the shared null node)."""
        return len(self._total) - 1

    @property
    def empty_root(self):
        """Root of the all-zero version."""
        return 0

    def _new_node(self, left, right, total):
        self._left.append(left)
        self._right.append(right)
        self._total.append(total)
        return len(self._total) - 1

    # -- construction ----------------------------------------------------

    def build(self, values):
        """Root for ``values`` (length must equal ``size``).

        All-zero segments collapse to the shared null node, so sparse
        arrays cost O(k log(n/k)) nodes for k non-zero entries.
        """
        if len(values) != self.size:
            raise ValueError(f"expected {self.size} values, got {len(values)}")
        prefix = [0]
        nonzero = [0]
        for v in values:
            prefix.append(prefix[-1] + v)
            nonzero.append(nonzero[-1] + (v != 0))
        return self._build(0, self.size, values, prefix, nonzero)

    def _build(self, lo, hi, values, prefix, nonzero):
        total = prefix[hi] - prefix[lo]
        if nonzero[hi] == nonzero[lo]:
            return 0
        if hi - lo == 1:
            return self._new_node(0, 0, values[lo])
        mid = (lo + hi) // 2
        left = self._build(lo, mid, values, prefix, nonzero)
        right = self._build(mid, hi, values, prefix, nonzero)
        return self._new_node(left, right, total)

    # -- updates (each returns a new root; old roots are untouched) -------

    def _check_pos(self, pos):
        if not 0 <= pos < self.size:
            raise IndexError(f"position {pos} out of range [0, {self.size})")

    def add(self, root, pos, delta):
        """New version with ``a[pos] += delta``; O(log n) new nodes."""
        self._check_pos(pos)
        if delta == 0:
            return root
        return self._add(root, 0, self.size, pos, delta)

    def _add(self, node, lo, hi, pos, delta):
        if hi - lo == 1:
            return self._new_node(0, 0, self._total[node] + delta)
        mid = (lo + hi) // 2
        left, right = self._left[node], self._right[node]
        if pos < mid:
            left = self._add(left, lo, mid, pos, delta)
        else:
            right = self._add(right, mid, hi, pos, delta)
        return self._new_node(left, right, self._total[node] + delta)

    def update(self, root, pos, value):
        """New version with ``a[pos] = value``."""
        self._check_pos(pos)
        delta = value - self.point_query(root, pos)
        return self.add(root, pos, delta)

    # -- queries -----------------------------------------------------------

    def point_query(self, root, pos):
        self._check_pos(pos)
        node, lo, hi = root, 0, self.size
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if pos < mid:
                node, hi = self._left[node], mid
            else:
                node, lo = self._right[node], mid
        return self._total[node]

    def range_sum(self, root, l, r):
        """Sum of ``a[l:r]`` in the version named by ``root``."""
        if not 0 <= l <= r <= self.size:
            raise IndexError(f"range [{l}, {r}) out of bounds for size {self.size}")
        if l == r:
            return 0
        return self._range_sum(root, 0, self.size, l, r)

    def _range_sum(self, node, lo, hi, l, r):
        if node == 0 or r <= lo or hi <= l:
            return 0
        if l <= lo and hi <= r:
            return self._total[node]
        mid = (lo + hi) // 2
        return (self._range_sum(self._left[node], lo, mid, l, r)
                + self._range_sum(self._right[node], mid, hi, l, r))

    def to_list(self, root):
        """Materialize a version as a plain list (O(size))."""
        out = [0] * self.size
        stack = [(root, 0, self.size)]
        while stack:
            node, lo, hi = stack.pop()
            if node == 0:
                continue
            if hi - lo == 1:
                out[lo] = self._total[node]
                continue
            mid = (lo + hi) // 2
            stack.append((self._left[node], lo, mid))
            stack.append((self._right[node], mid, hi))
        return out

    # -- combining versions ------------------------------------------------

    def merge(self, root_a, root_b):
        """New version holding the element-wise sum of two versions.

        Costs O(number of node pairs visited): shared/null subtrees are
        reused as-is, so merging a sparse delta into a dense version is
        cheap; merging two unrelated dense versions is O(size).
        """
        return self._merge(root_a, root_b, 0, self.size)

    def _merge(self, a, b, lo, hi):
        if a == 0:
            return b
        if b == 0:
            return a
        if hi - lo == 1:
            return self._new_node(0, 0, self._total[a] + self._total[b])
        mid = (lo + hi) // 2
        left = self._merge(self._left[a], self._left[b], lo, mid)
        right = self._merge(self._right[a], self._right[b], mid, hi)
        return self._new_node(left, right, self._total[a] + self._total[b])

    def diff_positions(self, root_a, root_b):
        """Sorted positions where two versions hold different values.

        Subtrees that are the same shared node are pruned in O(1), so
        diffing versions that diverged by k point updates costs
        O(k log n), not O(n).  Versions built independently share no
        nodes and degrade to a full O(n) walk (still correct).
        """
        out = []
        self._diff(root_a, root_b, 0, self.size, out)
        return out

    def _diff(self, a, b, lo, hi, out):
        if a == b:
            return
        if hi - lo == 1:
            if self._total[a] != self._total[b]:
                out.append(lo)
            return
        mid = (lo + hi) // 2
        self._diff(self._left[a], self._left[b], lo, mid, out)
        self._diff(self._right[a], self._right[b], mid, hi, out)


class KthInSubarray:
    """k-th smallest / value-range counts in any subarray, O(log sigma).

    Builds one persistent frequency tree per prefix over the compressed
    values of ``values``; the difference of roots ``r`` and ``l`` is the
    frequency tree of ``values[l:r]``.
    """

    __slots__ = ("_values", "_sorted_unique", "_roots", "_left", "_right", "_count")

    def __init__(self, values):
        self._values = list(values)
        self._sorted_unique = sorted(set(self._values))
        self._left = [0]
        self._right = [0]
        self._count = [0]
        self._roots = [0]
        sigma = len(self._sorted_unique)
        for v in self._values:
            idx = bisect_left(self._sorted_unique, v)
            self._roots.append(self._insert(self._roots[-1], 0, sigma, idx))

    @property
    def node_count(self):
        return len(self._count) - 1

    def _insert(self, node, lo, hi, idx):
        self._left.append(self._left[node])
        self._right.append(self._right[node])
        self._count.append(self._count[node] + 1)
        new = len(self._count) - 1
        if hi - lo > 1:
            mid = (lo + hi) // 2
            if idx < mid:
                self._left[new] = self._insert(self._left[node], lo, mid, idx)
            else:
                self._right[new] = self._insert(self._right[node], mid, hi, idx)
        return new

    def _check_range(self, l, r):
        if not 0 <= l <= r <= len(self._values):
            raise IndexError(
                f"range [{l}, {r}) out of bounds for length {len(self._values)}")

    def kth(self, l, r, k):
        """k-th smallest (1-indexed) in ``values[l:r]``; duplicates count."""
        self._check_range(l, r)
        if not 1 <= k <= r - l:
            raise ValueError(f"k={k} out of range for subarray length {r - l}")
        node_l, node_r = self._roots[l], self._roots[r]
        lo, hi = 0, len(self._sorted_unique)
        while hi - lo > 1:
            mid = (lo + hi) // 2
            left_count = self._count[self._left[node_r]] - self._count[self._left[node_l]]
            if k <= left_count:
                node_l, node_r, hi = self._left[node_l], self._left[node_r], mid
            else:
                k -= left_count
                node_l, node_r, lo = self._right[node_l], self._right[node_r], mid
        return self._sorted_unique[lo]

    def _count_below(self, l, r, idx):
        """Occurrences in values[l:r] whose compressed index is < idx."""
        if idx <= 0:
            return 0
        return self._count_range(self._roots[l], self._roots[r],
                                 0, len(self._sorted_unique), 0, idx)

    def _count_range(self, node_l, node_r, lo, hi, ql, qr):
        if qr <= lo or hi <= ql:
            return 0
        if ql <= lo and hi <= qr:
            return self._count[node_r] - self._count[node_l]
        mid = (lo + hi) // 2
        return (self._count_range(self._left[node_l], self._left[node_r], lo, mid, ql, qr)
                + self._count_range(self._right[node_l], self._right[node_r], mid, hi, ql, qr))

    def count_leq(self, l, r, x):
        """How many values in ``values[l:r]`` are <= x."""
        self._check_range(l, r)
        return self._count_below(l, r, bisect_right(self._sorted_unique, x))

    def count_between(self, l, r, lo_value, hi_value):
        """How many values in ``values[l:r]`` lie in [lo_value, hi_value]."""
        self._check_range(l, r)
        if lo_value > hi_value:
            return 0
        return (self._count_below(l, r, bisect_right(self._sorted_unique, hi_value))
                - self._count_below(l, r, bisect_left(self._sorted_unique, lo_value)))
