"""Range-query data structures, from scratch, pure Python.

Four structures answering overlapping questions with different trade-offs.
All ranges are half-open ``[l, r)`` and indices are 0-based.

- ``FenwickTree`` (binary indexed tree): point update + prefix/range sum in
  O(log n), O(n) memory with a tiny constant, O(n) build.  With non-negative
  values it also finds the k-th one by binary lifting on the tree array.
- ``SegmentTree``: range add (lazy propagation) + range sum/min/max, all
  O(log n).  The generalist: any associative aggregate with a lazy tag.
- ``SparseTable``: static array, O(n log n) build, O(1) query -- but only
  for *idempotent* operations (min, max, gcd) where overlapping the two
  covering blocks is harmless.  No updates at all.
- ``SqrtDecomposition``: blocks of ~sqrt(n) with a per-block lazy add tag.
  O(sqrt n) per operation, but each step is a tight loop, so in CPython it
  often beats the segment tree's recursive O(log n) at moderate n.

The benchmark (``benchmarks/bench_range.py``) pits all four against the
honest CPython baselines: ``sum(a[l:r])`` / ``min(a[l:r])`` (C loops) and a
static prefix-sum array.
"""

from __future__ import annotations

import math
from typing import Callable, Iterable, List, Sequence


def _check_range(n: int, l: int, r: int) -> None:
    if not (0 <= l <= r <= n):
        raise IndexError(f"range [{l}, {r}) out of bounds for length {n}")


class FenwickTree:
    """Point update, prefix/range sum.  Build is O(n), not O(n log n)."""

    __slots__ = ("_n", "_bit")

    def __init__(self, values: Iterable[float] = ()) -> None:
        vals = list(values)
        self._n = len(vals)
        bit = [0] * (self._n + 1)
        for i, v in enumerate(vals, start=1):
            bit[i] += v
            j = i + (i & -i)
            if j <= self._n:
                bit[j] += bit[i]
        self._bit = bit

    def __len__(self) -> int:
        return self._n

    def add(self, index: int, delta: float) -> None:
        """Add ``delta`` to the element at ``index``.  O(log n)."""
        if not 0 <= index < self._n:
            raise IndexError(f"index {index} out of bounds for length {self._n}")
        i = index + 1
        bit, n = self._bit, self._n
        while i <= n:
            bit[i] += delta
            i += i & -i

    def prefix_sum(self, r: int) -> float:
        """Sum of ``[0, r)``.  O(log n)."""
        _check_range(self._n, 0, r)
        s = 0
        bit = self._bit
        while r > 0:
            s += bit[r]
            r -= r & -r
        return s

    def range_sum(self, l: int, r: int) -> float:
        _check_range(self._n, l, r)
        return self.prefix_sum(r) - self.prefix_sum(l)

    def total(self) -> float:
        return self.prefix_sum(self._n)

    def find_kth(self, k: int) -> int:
        """Smallest index whose prefix sum (inclusive) exceeds ``k``.

        Requires all values non-negative and ``0 <= k < total()``; with
        0/1 values this is the position of the (k+1)-th one.  Binary lifting
        on the BIT array: O(log n), no searching over prefix sums.
        """
        if k < 0 or k >= self.total():
            raise ValueError(f"k={k} out of range for total {self.total()}")
        idx = 0
        step = 1 << (self._n.bit_length())
        bit = self._bit
        while step:
            nxt = idx + step
            if nxt <= self._n and bit[nxt] <= k:
                k -= bit[nxt]
                idx = nxt
            step >>= 1
        return idx  # 0-based: BIT position idx+1 is the answer element


class SegmentTree:
    """Range add with lazy propagation; range sum/min/max queries.

    Iterative layout would not support lazy tags cleanly, so this is the
    classic recursive 4n-array version.  Each node stores sum, min, max and
    a pending add tag; pushing propagates the tag to children before going
    deeper, pulling recombines children after an update.
    """

    __slots__ = ("_n", "_sum", "_min", "_max", "_lazy")

    def __init__(self, values: Sequence[float]) -> None:
        vals = list(values)
        self._n = len(vals)
        size = 4 * max(1, self._n)
        self._sum = [0] * size
        self._min = [0] * size
        self._max = [0] * size
        self._lazy = [0] * size
        if self._n:
            self._build(1, 0, self._n, vals)

    def __len__(self) -> int:
        return self._n

    def _build(self, node: int, nl: int, nr: int, vals: List[float]) -> None:
        if nr - nl == 1:
            v = vals[nl]
            self._sum[node] = self._min[node] = self._max[node] = v
            return
        mid = (nl + nr) // 2
        self._build(node * 2, nl, mid, vals)
        self._build(node * 2 + 1, mid, nr, vals)
        self._pull(node)

    def _apply(self, node: int, nl: int, nr: int, delta: float) -> None:
        self._sum[node] += delta * (nr - nl)
        self._min[node] += delta
        self._max[node] += delta
        self._lazy[node] += delta

    def _push(self, node: int, nl: int, nr: int) -> None:
        tag = self._lazy[node]
        if tag and nr - nl > 1:
            mid = (nl + nr) // 2
            self._apply(node * 2, nl, mid, tag)
            self._apply(node * 2 + 1, mid, nr, tag)
        self._lazy[node] = 0

    def _pull(self, node: int) -> None:
        left, right = node * 2, node * 2 + 1
        self._sum[node] = self._sum[left] + self._sum[right]
        self._min[node] = min(self._min[left], self._min[right])
        self._max[node] = max(self._max[left], self._max[right])

    def range_add(self, l: int, r: int, delta: float) -> None:
        _check_range(self._n, l, r)
        if l < r:
            self._add(1, 0, self._n, l, r, delta)

    def _add(self, node, nl, nr, l, r, delta) -> None:
        if l <= nl and nr <= r:
            self._apply(node, nl, nr, delta)
            return
        self._push(node, nl, nr)
        mid = (nl + nr) // 2
        if l < mid:
            self._add(node * 2, nl, mid, l, r, delta)
        if r > mid:
            self._add(node * 2 + 1, mid, nr, l, r, delta)
        self._pull(node)

    def _query(self, node, nl, nr, l, r, kind):
        if l <= nl and nr <= r:
            return (self._sum, self._min, self._max)[kind][node]
        self._push(node, nl, nr)
        mid = (nl + nr) // 2
        parts = []
        if l < mid:
            parts.append(self._query(node * 2, nl, mid, l, r, kind))
        if r > mid:
            parts.append(self._query(node * 2 + 1, mid, nr, l, r, kind))
        if kind == 0:
            return sum(parts)
        return (min if kind == 1 else max)(parts)

    def range_sum(self, l: int, r: int) -> float:
        _check_range(self._n, l, r)
        return self._query(1, 0, self._n, l, r, 0) if l < r else 0

    def range_min(self, l: int, r: int) -> float:
        _check_range(self._n, l, r)
        if l == r:
            raise ValueError("range_min of an empty range")
        return self._query(1, 0, self._n, l, r, 1)

    def range_max(self, l: int, r: int) -> float:
        _check_range(self._n, l, r)
        if l == r:
            raise ValueError("range_max of an empty range")
        return self._query(1, 0, self._n, l, r, 2)

    def point_query(self, index: int) -> float:
        return self.range_sum(index, index + 1)


class SparseTable:
    """Static RMQ: O(n log n) build, O(1) query, idempotent ops only.

    ``query(l, r)`` overlaps two blocks of length ``2**floor(log2(r-l))``;
    the overlap is counted twice, which is harmless exactly when
    ``op(x, x) == x`` (min, max, gcd, bitwise and/or) and wrong for sum.
    """

    __slots__ = ("_n", "_op", "_logs", "_table")

    def __init__(self, values: Sequence[float],
                 op: Callable[[float, float], float] = min) -> None:
        vals = list(values)
        self._n = len(vals)
        self._op = op
        self._logs = [0] * (self._n + 1)
        for i in range(2, self._n + 1):
            self._logs[i] = self._logs[i // 2] + 1
        table = [vals]
        span = 1
        while span * 2 <= self._n:
            prev = table[-1]
            table.append([op(prev[i], prev[i + span])
                          for i in range(self._n - 2 * span + 1)])
            span *= 2
        self._table = table

    def __len__(self) -> int:
        return self._n

    @property
    def levels(self) -> int:
        return len(self._table)

    def query(self, l: int, r: int) -> float:
        _check_range(self._n, l, r)
        if l == r:
            raise ValueError("query of an empty range")
        k = self._logs[r - l]
        row = self._table[k]
        return self._op(row[l], row[r - (1 << k)])


class SqrtDecomposition:
    """Range add + range sum/min in O(sqrt n) with per-block lazy tags.

    Whole blocks are answered from precomputed aggregates in O(1) each;
    the at most two partial blocks are scanned element by element (and
    rebuilt after an update).  No recursion, tiny constants.
    """

    __slots__ = ("_n", "_a", "_block", "_lazy", "_sum", "_min")

    def __init__(self, values: Sequence[float]) -> None:
        self._a = list(values)
        self._n = len(self._a)
        self._block = max(1, int(math.isqrt(self._n)))
        nb = (self._n + self._block - 1) // self._block
        self._lazy = [0] * nb
        self._sum = [0] * nb
        self._min = [0] * nb
        for b in range(nb):
            self._rebuild(b)

    def __len__(self) -> int:
        return self._n

    @property
    def block_size(self) -> int:
        return self._block

    def _rebuild(self, b: int) -> None:
        lo = b * self._block
        hi = min(self._n, lo + self._block)
        chunk = self._a[lo:hi]
        # Stored elements exclude the block tag; aggregates include it.
        self._sum[b] = sum(chunk) + self._lazy[b] * len(chunk)
        self._min[b] = (min(chunk) + self._lazy[b]) if chunk else 0

    def range_add(self, l: int, r: int, delta: float) -> None:
        _check_range(self._n, l, r)
        if l >= r:
            return
        bl, br = l // self._block, (r - 1) // self._block
        if bl == br:
            for i in range(l, r):
                self._a[i] += delta
            self._rebuild(bl)
            return
        end_left = (bl + 1) * self._block
        for i in range(l, end_left):
            self._a[i] += delta
        self._rebuild(bl)
        for b in range(bl + 1, br):
            self._lazy[b] += delta
            self._sum[b] += delta * self._block
            self._min[b] += delta
        for i in range(br * self._block, r):
            self._a[i] += delta
        self._rebuild(br)

    def range_sum(self, l: int, r: int) -> float:
        _check_range(self._n, l, r)
        if l >= r:
            return 0
        bl, br = l // self._block, (r - 1) // self._block
        if bl == br:
            return sum(self._a[l:r]) + self._lazy[bl] * (r - l)
        total = 0
        end_left = (bl + 1) * self._block
        total += sum(self._a[l:end_left]) + self._lazy[bl] * (end_left - l)
        for b in range(bl + 1, br):
            total += self._sum[b]
        total += sum(self._a[br * self._block:r]) \
            + self._lazy[br] * (r - br * self._block)
        return total

    def range_min(self, l: int, r: int) -> float:
        _check_range(self._n, l, r)
        if l >= r:
            raise ValueError("range_min of an empty range")
        bl, br = l // self._block, (r - 1) // self._block
        if bl == br:
            return min(self._a[l:r]) + self._lazy[bl]
        best = min(self._a[l:(bl + 1) * self._block]) + self._lazy[bl]
        for b in range(bl + 1, br):
            if self._min[b] < best:
                best = self._min[b]
        cand = min(self._a[br * self._block:r]) + self._lazy[br]
        return min(best, cand)

    def point_query(self, index: int) -> float:
        if not 0 <= index < self._n:
            raise IndexError(f"index {index} out of bounds for length {self._n}")
        return self._a[index] + self._lazy[index // self._block]
