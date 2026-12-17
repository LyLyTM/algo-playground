"""Burrows-Wheeler transform and FM-index built from scratch.

The suffix array of v0.21 answers "where does this pattern occur?"
but costs one machine word per text position plus the text itself.
The FM-index (Ferragina & Manzini 2000, building on the
Burrows-Wheeler transform, 1994) answers the same question from a
structure whose size is close to the *compressed* text:

* Append a sentinel ``$`` smaller than every symbol.  The BWT is the
  last column of the sorted rotations, equivalently
  ``BWT[i] = T[SA[i] - 1]`` over the suffix array of ``T$``.  Equal
  contexts cluster together, so the BWT of repetitive text collapses
  into few runs -- it is both an index and a compression front-end
  (bzip2).
* ``C[c]`` counts symbols smaller than ``c``; ``Occ(c, i)`` counts
  ``c`` in ``BWT[:i]``.  The LF-mapping ``LF(i) = C[BWT[i]] +
  Occ(BWT[i], i)`` sends the row of suffix ``T[j:]`` to the row of
  ``T[j-1:]``.  Backward search walks a pattern right-to-left,
  shrinking a row interval with two LF-style updates per character:
  counting occurrences costs O(|pattern|) rank queries and never
  touches the text.
* ``Occ`` is answered from checkpoints every ``occ_step`` rows plus
  a short scan; the suffix array is sampled every ``sa_step``
  positions, and ``locate`` walks LF steps (at most ``sa_step``)
  from each matching row to the nearest sampled row.

The index deliberately does **not** keep the text: ``reconstruct``
rebuilds it from the BWT alone by LF-walking from the sentinel row.
Trade-offs are explicit parameters -- larger ``occ_step`` /
``sa_step`` shrink the index and slow queries down; the benchmark
measures exactly that exchange.

Symbols are remapped to small ints (sentinel = 0) so ``str`` and
``bytes`` share one implementation.  When the alphabet fits in a
byte the BWT is stored as ``bytes`` and rank scans run in C via
``bytes.count``; larger alphabets fall back to a Python scan.
"""

from __future__ import annotations

import sys
from array import array

from .suffix import SuffixArray, _check_pattern


def bwt_transform(text, sentinel="$"):
    """BWT of ``text`` as a string, sentinel included.

    ``bwt_transform("banana") == "annb$aa"``.  The sentinel must not
    occur in the text (it has to be unique and smallest).
    """
    if not isinstance(text, str):
        raise TypeError("text must be str")
    if len(sentinel) != 1:
        raise ValueError("sentinel must be a single character")
    if sentinel in text:
        raise ValueError("sentinel must not occur in text")
    if not text:
        return sentinel
    sa = SuffixArray(text).sa
    # SA of T$ is [len(T)] + SA of T: the sentinel suffix sorts first,
    # and "$ is smallest" makes a suffix that is a prefix of another
    # sort first, exactly as in the plain suffix order.
    rows = [len(text)] + sa
    return "".join(sentinel if r == 0 else text[r - 1] for r in rows)


def bwt_inverse(bwt, sentinel="$"):
    """Recover the original text from its BWT string."""
    if not isinstance(bwt, str):
        raise TypeError("bwt must be str")
    if bwt.count(sentinel) != 1:
        raise ValueError("bwt must contain exactly one sentinel")
    # LF-mapping over characters: row of suffix T[j:] -> row of
    # T[j-1:].  Sorting (char, row) pairs gives, for each row, the
    # row whose first column character is this row's BWT character
    # with the same occurrence rank.
    order = sorted(range(len(bwt)), key=lambda i: (bwt[i] != sentinel, bwt[i], i))
    lf = [0] * len(bwt)
    for rank, row in enumerate(order):
        lf[row] = rank
    # Row 0 is the sentinel suffix; walking LF from it emits the
    # text backwards.
    out = []
    row = 0
    for _ in range(len(bwt) - 1):
        out.append(bwt[row])
        row = lf[row]
    return "".join(reversed(out))


class FMIndex:
    """FM-index over a fixed ``str``/``bytes`` text (text not kept).

    ``occ_step``: rows between Occ checkpoints (rank scan length).
    ``sa_step``: sample every suffix-array entry whose position is a
    multiple of this (bounds LF steps per located occurrence).
    """

    __slots__ = (
        "_type", "_n", "_alphabet", "_code", "_bwt", "_bwt_bytes",
        "_c_table", "_occ_step", "_checkpoints", "_sa_step",
        "_sampled", "last_locate_steps",
    )

    def __init__(self, text, occ_step=128, sa_step=32):
        if not isinstance(text, (str, bytes)):
            raise TypeError("text must be str or bytes")
        if occ_step < 1 or sa_step < 1:
            raise ValueError("occ_step and sa_step must be >= 1")
        self._type = type(text)
        self._n = len(text)
        self._occ_step = occ_step
        self._sa_step = sa_step
        self.last_locate_steps = 0

        symbols = sorted(set(text))
        self._alphabet = symbols                    # code = index + 1
        self._code = {ch: i + 1 for i, ch in enumerate(symbols)}
        sigma = len(symbols) + 1                    # + sentinel (0)

        sa = SuffixArray(text).sa if text else []
        rows = [self._n] + sa                       # SA of T$
        code = self._code
        bwt = [0 if r == 0 else code[text[r - 1]] for r in rows]
        self._bwt = bwt
        self._bwt_bytes = bytes(bwt) if sigma <= 256 else None

        counts = [0] * sigma
        for c in bwt:
            counts[c] += 1
        c_table = [0] * sigma
        total = 0
        for c in range(sigma):
            c_table[c] = total
            total += counts[c]
        self._c_table = c_table

        # Occ checkpoints: flat array, checkpoint k covers rows
        # [0, k*occ_step); one extra checkpoint at the very end so
        # rank queries at i == len(bwt) stay in bounds.
        n_rows = len(bwt)
        n_ckpt = n_rows // occ_step + 1
        checkpoints = array("I", bytes(4 * n_ckpt * sigma))
        running = [0] * sigma
        for k in range(n_ckpt):
            base = k * sigma
            for c in range(sigma):
                checkpoints[base + c] = running[c]
            end = min((k + 1) * occ_step, n_rows)
            for i in range(k * occ_step, end):
                running[bwt[i]] += 1
        self._checkpoints = checkpoints

        self._sampled = {row: pos for row, pos in enumerate(rows)
                         if pos % sa_step == 0}

    # -- basics -------------------------------------------------------
    def __len__(self):
        return self._n

    @property
    def alphabet_size(self):
        return len(self._alphabet)

    @property
    def bwt_runs(self):
        """Number of equal-symbol runs in the BWT (compressibility)."""
        bwt = self._bwt
        return sum(1 for i, c in enumerate(bwt) if i == 0 or c != bwt[i - 1])

    def index_size_bytes(self):
        """Approximate resident size of the index structures.

        Counts the BWT storage, the Occ checkpoint array, the C table
        and the sampled suffix array (dict overhead included via
        ``sys.getsizeof``).  The original text is not stored.
        """
        size = sys.getsizeof(self._checkpoints) + sys.getsizeof(self._c_table)
        size += sys.getsizeof(self._sampled)
        size += (len(self._bwt_bytes) if self._bwt_bytes is not None
                 else sys.getsizeof(self._bwt))
        return size

    # -- rank / LF ------------------------------------------------------
    def _occ(self, c, i):
        """Occurrences of symbol ``c`` in BWT[:i]."""
        k = i // self._occ_step
        base = self._checkpoints[k * (len(self._alphabet) + 1) + c]
        start = k * self._occ_step
        if self._bwt_bytes is not None:
            return base + self._bwt_bytes.count(c, start, i)
        return base + self._bwt[start:i].count(c)

    def _lf(self, row):
        c = self._bwt[row]
        return self._c_table[c] + self._occ(c, row)

    # -- queries --------------------------------------------------------
    def _interval(self, pattern):
        """Row interval [lo, hi) of suffixes prefixed by pattern."""
        _check_pattern(self._type(), pattern)
        lo, hi = 0, self._n + 1
        for ch in reversed(pattern):
            c = self._code.get(ch)
            if c is None:
                return 0, 0
            lo = self._c_table[c] + self._occ(c, lo)
            hi = self._c_table[c] + self._occ(c, hi)
            if lo >= hi:
                return 0, 0
        return lo, hi

    def __contains__(self, pattern):
        lo, hi = self._interval(pattern)
        return hi > lo

    def count_occurrences(self, pattern):
        """Number of (overlapping) occurrences, O(|pattern|) ranks."""
        lo, hi = self._interval(pattern)
        return hi - lo

    def find_occurrences(self, pattern):
        """Sorted start positions of every (overlapping) occurrence.

        Each matching row LF-walks to the nearest sampled row; the
        walk length is at most ``sa_step`` and is recorded in
        ``last_locate_steps`` (maximum over this call's rows).
        """
        lo, hi = self._interval(pattern)
        positions = []
        worst = 0
        for row in range(lo, hi):
            steps = 0
            r = row
            while r not in self._sampled:
                r = self._lf(r)
                steps += 1
            worst = max(worst, steps)
            positions.append((self._sampled[r] + steps) % (self._n + 1))
        self.last_locate_steps = worst
        return sorted(positions)

    def reconstruct(self):
        """Rebuild the original text from the BWT alone, O(n) ranks."""
        if self._n == 0:
            return self._type()
        out = []
        row = 0                       # sentinel suffix row
        for _ in range(self._n):
            c = self._bwt[row]
            out.append(self._alphabet[c - 1])
            row = self._lf(row)
        out.reverse()
        if self._type is bytes:
            return bytes(out)
        return "".join(out)

    def extract(self, start, length):
        """``text[start:start+length]`` without storing the text.

        LF-walks backwards from the sentinel row, so the cost is
        O(n - start) rank queries -- cheap near the end of the text,
        a full reconstruction near the start.  (Production FM-indexes
        sample the text itself to bound this; here the cost is the
        lesson, so it is documented rather than hidden.)
        """
        if start < 0 or length < 0 or start + length > self._n:
            raise ValueError("extract range out of bounds")
        if length == 0:
            return self._type()
        # Walk back from the end collecting characters until the
        # window [start, start+length) is covered.
        need_from = start
        collected = []                # text[n-1], text[n-2], ...
        row = 0
        pos = self._n - 1
        while pos >= need_from:
            c = self._bwt[row]
            collected.append(self._alphabet[c - 1])
            row = self._lf(row)
            pos -= 1
        collected.reverse()           # now text[start:]
        window = collected[:length]
        if self._type is bytes:
            return bytes(window)
        return "".join(window)
