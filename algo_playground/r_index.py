"""r-index: a substring index whose size follows BWT runs, not n.

The FM-index of v0.22 stores the whole BWT (one byte per row) plus
Occ checkpoints and a sampled suffix array, so its size is Theta(n)
no matter how repetitive the text is.  Yet its own benchmark showed
the BWT of a Fibonacci word collapsing to 12 runs and periodic text
with 1% noise to 1,384 runs at n = 50,000, versus 37,346 runs for
random DNA.  The r-index (Gagie, Navarro & Prezza, SODA 2018 /
JACM 2020) turns that observation into the index itself: everything
stored is proportional to r, the number of equal-symbol runs in
BWT(T$), so repetitive text gets a tiny index and only incompressible
text pays Theta(n).

Three ingredients, each O(r):

* **Run-length BWT.**  Runs (symbol, length) plus, per symbol, the
  list of its runs with cumulative counts, so ``Occ(c, i)`` is a
  binary search instead of a checkpoint plus scan: O(log r).
* **Toehold backward search.**  Only the suffix-array values at the
  first and last row of every run are sampled (2r values).  Backward
  search maintains the row interval [lo, hi] *and* the toeholds
  SA[lo], SA[hi].  Extending by symbol c: if BWT[lo] == c then
  LF(lo) is the new lo, so the new toehold is SA[lo] - 1; otherwise
  the first c at or after lo starts a c-run, whose SA value is
  sampled.  Symmetrically for hi with run ends.  So one occurrence
  position is known the moment the interval is, with no LF walking
  and no ``sa_step`` trade-off.
* **Phi enumeration.**  The remaining occurrences are SA[lo+1],
  SA[lo+2], ...  The successor map psi(p) = SA[ISA[p] + 1] (cyclic)
  satisfies psi(p) = psi(p - 1) + 1 whenever BWT[ISA[p]] equals
  BWT[ISA[p] + 1], i.e. whenever row ISA[p] is not a run boundary.
  Hence psi(p) is determined by the predecessor of p among the r
  sampled keys {SA[j] : row j ends a run} (plus the wrap row): if
  that key is SA[j], then psi(p) = SA[j + 1] + (p - SA[j]).  One
  binary search per occurrence: locate is O(|pattern| log r +
  occ log r), and the per-occurrence cost does not depend on how
  far apart occurrences sit in the text.

The text is not stored, and neither is the full BWT: ``reconstruct``
expands the runs and LF-walks, O(n log r).  Symbols are remapped to
small ints (sentinel = 0) so ``str`` and ``bytes`` share one
implementation, as in the FM-index.
"""

from __future__ import annotations

import sys
from array import array
from bisect import bisect_right

from .suffix import SuffixArray, _check_pattern


class RIndex:
    """r-index over a fixed ``str``/``bytes`` text (text not kept).

    Space is O(r) in the number of BWT runs; there are no tuning
    parameters.  ``count_occurrences`` is O(|pattern| log r),
    ``find_occurrences`` adds O(occ log r) phi steps.
    """

    __slots__ = (
        "_type", "_n", "_alphabet", "_code", "_c_table",
        "_run_symbol", "_run_start", "_sa_first", "_sa_last",
        "_symbol_runs", "_phi_keys", "_phi_values",
        "last_locate_steps",
    )

    def __init__(self, text):
        if not isinstance(text, (str, bytes)):
            raise TypeError("text must be str or bytes")
        self._type = type(text)
        self._n = len(text)
        self.last_locate_steps = 0

        symbols = sorted(set(text))
        self._alphabet = symbols                    # code = index + 1
        self._code = {ch: i + 1 for i, ch in enumerate(symbols)}
        sigma = len(symbols) + 1                    # + sentinel (0)

        sa = SuffixArray(text).sa if text else []
        rows = [self._n] + sa                       # SA of T$
        code = self._code
        bwt = [0 if r == 0 else code[text[r - 1]] for r in rows]

        counts = [0] * sigma
        for c in bwt:
            counts[c] += 1
        c_table = [0] * sigma
        total = 0
        for c in range(sigma):
            c_table[c] = total
            total += counts[c]
        self._c_table = c_table

        # Runs of the BWT, with SA sampled at both boundary rows.
        run_symbol = []
        run_start = []
        sa_first = []
        sa_last = []
        for row, c in enumerate(bwt):
            if row == 0 or c != bwt[row - 1]:
                run_symbol.append(c)
                run_start.append(row)
                sa_first.append(rows[row])
                sa_last.append(rows[row])
            else:
                sa_last[-1] = rows[row]
        # Packed arrays, not lists of Python ints: at ~28 bytes per
        # int a list-based r-index would need r << n/29 to beat the
        # FM-index on size; array('I') brings that to ~36 byte/run.
        self._run_symbol = array("I", run_symbol)
        self._run_start = array("I", run_start)
        self._sa_first = array("I", sa_first)
        self._sa_last = array("I", sa_last)

        # Per symbol: (run start rows, cumulative count before run,
        # run indices) so Occ and first/last-c searches are bisects.
        symbol_runs = [([], [], []) for _ in range(sigma)]
        running = [0] * sigma
        n_rows = len(bwt)
        for idx, c in enumerate(run_symbol):
            start = run_start[idx]
            end = run_start[idx + 1] if idx + 1 < len(run_start) else n_rows
            starts, cums, idxs = symbol_runs[c]
            starts.append(start)
            cums.append(running[c])
            idxs.append(idx)
            running[c] += end - start
        self._symbol_runs = [
            (array("I", starts), array("I", cums), array("I", idxs))
            for starts, cums, idxs in symbol_runs
        ]

        # Phi samples: for every row j ending a run (the last row
        # wraps to row 0), key SA[j] -> SA[j + 1].  Sorted by key
        # for predecessor search; exactly r entries.
        pairs = []
        for idx in range(len(run_symbol)):
            end_row = (run_start[idx + 1] - 1
                       if idx + 1 < len(run_start) else n_rows - 1)
            nxt = rows[end_row + 1] if end_row + 1 < n_rows else rows[0]
            pairs.append((sa_last[idx], nxt))
        pairs.sort()
        self._phi_keys = array("I", [k for k, _ in pairs])
        self._phi_values = array("I", [v for _, v in pairs])

    # -- basics -------------------------------------------------------
    def __len__(self):
        return self._n

    @property
    def alphabet_size(self):
        return len(self._alphabet)

    @property
    def bwt_runs(self):
        """Number of equal-symbol runs r in the BWT (index size ~ r)."""
        return len(self._run_symbol)

    def index_size_bytes(self):
        """Approximate resident size of the index structures.

        Sums ``sys.getsizeof`` over every stored list (runs, boundary
        SA samples, per-symbol run lists, phi samples, C table).
        The original text and the full BWT are not stored.
        """
        size = sys.getsizeof(self._c_table)
        for lst in (self._run_symbol, self._run_start,
                    self._sa_first, self._sa_last,
                    self._phi_keys, self._phi_values):
            size += sys.getsizeof(lst)
        for starts, cums, idxs in self._symbol_runs:
            size += (sys.getsizeof(starts) + sys.getsizeof(cums)
                     + sys.getsizeof(idxs))
        return size

    # -- rank / access on the run-length BWT --------------------------
    def _occ(self, c, i):
        """Occurrences of symbol ``c`` in BWT[:i], O(log r)."""
        starts, cums, _ = self._symbol_runs[c]
        k = bisect_right(starts, i - 1) - 1
        if k < 0:
            return 0
        start = starts[k]
        run_end = self._run_end(self._symbol_runs[c][2][k])
        return cums[k] + min(i, run_end) - start

    def _run_end(self, idx):
        if idx + 1 < len(self._run_start):
            return self._run_start[idx + 1]
        return self._n + 1

    def _bwt_at(self, row):
        return self._run_symbol[bisect_right(self._run_start, row) - 1]

    def _lf(self, row):
        c = self._bwt_at(row)
        return self._c_table[c] + self._occ(c, row)

    def _successor(self, p):
        """SA[ISA[p] + 1] cyclically, via one phi predecessor search."""
        keys = self._phi_keys
        k = bisect_right(keys, p) - 1
        if k < 0:
            k = len(keys) - 1                       # wrap around
        return (self._phi_values[k] + (p - keys[k])) % (self._n + 1)

    # -- queries --------------------------------------------------------
    def _interval(self, pattern):
        """(lo, hi, SA[lo]) inclusive row interval, or None if absent.

        Toehold backward search: SA[lo] is maintained alongside the
        interval using only run-boundary samples.
        """
        _check_pattern(self._type(), pattern)
        lo, hi = 0, self._n                         # rows of T$
        sa_lo = self._n                             # SA[0], sentinel
        sa_hi = self._sa_last[-1]                   # SA[last row]
        for ch in reversed(pattern):
            c = self._code.get(ch)
            if c is None:
                return None
            new_lo = self._c_table[c] + self._occ(c, lo)
            new_hi = self._c_table[c] + self._occ(c, hi + 1) - 1
            if new_lo > new_hi:
                return None
            # New SA[new_lo]: LF(lo) if BWT[lo] == c, else LF of the
            # first c-run starting after lo (its SA is sampled).
            if self._bwt_at(lo) == c:
                new_sa_lo = (sa_lo - 1) % (self._n + 1)
            else:
                starts, _, idxs = self._symbol_runs[c]
                k = bisect_right(starts, lo)
                new_sa_lo = (self._sa_first[idxs[k]] - 1) % (self._n + 1)
            if self._bwt_at(hi) == c:
                new_sa_hi = (sa_hi - 1) % (self._n + 1)
            else:
                starts, _, idxs = self._symbol_runs[c]
                k = bisect_right(starts, hi) - 1
                new_sa_hi = (self._sa_last[idxs[k]] - 1) % (self._n + 1)
            lo, hi, sa_lo, sa_hi = new_lo, new_hi, new_sa_lo, new_sa_hi
        return lo, hi, sa_lo

    def __contains__(self, pattern):
        return self._interval(pattern) is not None

    def count_occurrences(self, pattern):
        """Number of (overlapping) occurrences, O(|pattern| log r)."""
        found = self._interval(pattern)
        if found is None:
            return 0
        lo, hi, _ = found
        return hi - lo + 1

    def find_occurrences(self, pattern):
        """Sorted start positions of every (overlapping) occurrence.

        The first position is the toehold SA[lo]; each next one is a
        single phi predecessor search, recorded in
        ``last_locate_steps`` (occ - 1, independent of text layout).
        """
        found = self._interval(pattern)
        if found is None:
            self.last_locate_steps = 0
            return []
        lo, hi, pos = found
        positions = [pos]
        for _ in range(hi - lo):
            pos = self._successor(pos)
            positions.append(pos)
        self.last_locate_steps = hi - lo
        return sorted(positions)

    def reconstruct(self):
        """Rebuild the original text from the runs alone, O(n log r)."""
        if self._n == 0:
            return self._type()
        out = []
        row = 0                       # sentinel suffix row
        for _ in range(self._n):
            c = self._bwt_at(row)
            out.append(self._alphabet[c - 1])
            row = self._lf(row)
        out.reverse()
        if self._type is bytes:
            return bytes(out)
        return "".join(out)
