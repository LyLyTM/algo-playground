"""Suffix automaton (SAM) and suffix array (SA) built from scratch.

Two classic indexes over a fixed text, answering substring questions
without rescanning the text:

* :class:`SuffixAutomaton` -- Blumer et al. (1985).  A minimal DFA
  recognising exactly the substrings of the text, built online in
  O(n): at most ``2n - 1`` states and ``3n - 4`` transitions.  Each
  state represents a set of substrings (endpos equivalence class);
  suffix links connect a state to the longest proper suffix in a
  different class.  Walking a pattern costs O(|pattern|), and
  precomputed endpos-set sizes give occurrence counts (overlapping
  included), the number of distinct substrings, the longest repeated
  substring, the k-th substring in lexicographic order, and the
  longest common substring with another text in O(|other|).

* :class:`SuffixArray` -- Manber & Myers (1990).  All suffixes sorted
  by prefix-doubling with counting (radix) sort, O(n log n), plus the
  Kasai LCP array.  A pattern's occurrences form one contiguous range
  found by binary search; distinct substrings are
  ``n(n+1)/2 - sum(lcp)``.

Both accept ``str`` or ``bytes``; patterns must match the text type.
The empty pattern is rejected with ``ValueError`` (it "occurs"
everywhere, which no caller actually wants).
"""

from __future__ import annotations


def _check_pattern(text, pattern):
    if type(pattern) is not type(text):
        raise TypeError("pattern type must match text type")
    if len(pattern) == 0:
        raise ValueError("pattern must not be empty")


class SuffixAutomaton:
    """Minimal DFA of all substrings of ``text`` (Blumer et al. 1985).

    States are stored in parallel lists: ``length`` (longest string of
    the class), ``link`` (suffix link, -1 for the root), ``next``
    (transition dict), ``occ`` (size of the endpos set = number of
    (overlapping) occurrences of every substring of the class) and
    ``first_pos`` (one end position, for recovering a witness).
    """

    __slots__ = ("text", "length", "link", "next", "occ", "first_pos",
                 "_last", "_order_desc")

    def __init__(self, text):
        if not isinstance(text, (str, bytes)):
            raise TypeError("text must be str or bytes")
        self.text = text
        self.length = [0]
        self.link = [-1]
        self.next = [{}]
        self.occ = [0]
        self.first_pos = [-1]
        self._last = 0
        for i, ch in enumerate(text):
            self._extend(ch, i)
        self._finish()

    # -- construction -------------------------------------------------
    def _extend(self, ch, pos):
        length, link, nxt = self.length, self.link, self.next
        cur = len(length)
        length.append(length[self._last] + 1)
        link.append(0)
        nxt.append({})
        self.occ.append(1)          # each prefix end is one endpos
        self.first_pos.append(pos)
        p = self._last
        while p != -1 and ch not in nxt[p]:
            nxt[p][ch] = cur
            p = link[p]
        if p == -1:
            link[cur] = 0
        else:
            q = nxt[p][ch]
            if length[p] + 1 == length[q]:
                link[cur] = q
            else:
                # Clone q: same transitions/link, shorter length,
                # occ 0 (it adds no new end position of its own).
                clone = len(length)
                length.append(length[p] + 1)
                link.append(link[q])
                nxt.append(dict(nxt[q]))
                self.occ.append(0)
                self.first_pos.append(self.first_pos[q])
                while p != -1 and nxt[p].get(ch) == q:
                    nxt[p][ch] = clone
                    p = link[p]
                link[q] = link[cur] = clone
        self._last = cur

    def _finish(self):
        # Counting sort states by length, then propagate occ from long
        # to short along suffix links: occ[state] becomes |endpos|.
        max_len = max(self.length) if self.length else 0
        bucket = [0] * (max_len + 1)
        for ln in self.length:
            bucket[ln] += 1
        for i in range(1, len(bucket)):
            bucket[i] += bucket[i - 1]
        order = [0] * len(self.length)
        for v in range(len(self.length) - 1, -1, -1):
            bucket[self.length[v]] -= 1
            order[bucket[self.length[v]]] = v
        self._order_desc = order[::-1]
        for v in self._order_desc:
            p = self.link[v]
            if p >= 0:
                self.occ[p] += self.occ[v]

    # -- basic facts --------------------------------------------------
    @property
    def state_count(self) -> int:
        return len(self.length)

    @property
    def transition_count(self) -> int:
        return sum(len(d) for d in self.next)

    def _walk(self, pattern):
        """State reached by ``pattern`` or -1 if absent."""
        v = 0
        for ch in pattern:
            v = self.next[v].get(ch, -1)
            if v == -1:
                return -1
        return v

    def __contains__(self, pattern) -> bool:
        _check_pattern(self.text, pattern)
        return self._walk(pattern) != -1

    def count_occurrences(self, pattern) -> int:
        """Number of (possibly overlapping) occurrences, O(|pattern|)."""
        _check_pattern(self.text, pattern)
        v = self._walk(pattern)
        return 0 if v == -1 else self.occ[v]

    def distinct_substrings(self) -> int:
        """sum over states of length[v] - length[link[v]]."""
        return sum(
            self.length[v] - self.length[self.link[v]]
            for v in range(1, len(self.length))
        )

    def longest_repeated_substring(self):
        """(length, witness) of the longest substring occurring >= 2x."""
        best_len, best_state = 0, -1
        for v in range(1, len(self.length)):
            if self.occ[v] >= 2 and self.length[v] > best_len:
                best_len, best_state = self.length[v], v
        if best_state == -1:
            return 0, self.text[:0]
        end = self.first_pos[best_state]
        return best_len, self.text[end - best_len + 1:end + 1]

    def longest_common_substring(self, other):
        """(length, witness) longest string common to text and other.

        Walks ``other`` through the automaton, following suffix links
        on mismatch: O(|other|) amortised.
        """
        if type(other) is not type(self.text):
            raise TypeError("other type must match text type")
        v, run = 0, 0
        best_len, best_end = 0, -1
        for i, ch in enumerate(other):
            if ch in self.next[v]:
                v = self.next[v][ch]
                run += 1
            else:
                while v != -1 and ch not in self.next[v]:
                    v = self.link[v]
                if v == -1:
                    v, run = 0, 0
                    continue
                run = self.length[v] + 1
                v = self.next[v][ch]
            if run > best_len:
                best_len, best_end = run, i
        if best_len == 0:
            return 0, self.text[:0]
        return best_len, other[best_end - best_len + 1:best_end + 1]

    def kth_substring(self, k):
        """k-th distinct substring in lexicographic order (1-indexed).

        DP over the transition DAG: ``paths[v]`` = number of distinct
        substrings starting from state v (each path = one substring).
        Counts are bounded by the number of distinct substrings
        (<= n(n+1)/2), so plain ints stay small.
        """
        total = self.distinct_substrings()
        if not 1 <= k <= total:
            raise ValueError(f"k must be in [1, {total}]")
        paths = [0] * len(self.length)
        for v in self._order_desc:
            s = 0
            for to in self.next[v].values():
                s += 1 + paths[to]
            paths[v] = s
        out = []
        v = 0
        while k > 0:
            for ch in sorted(self.next[v]):
                to = self.next[v][ch]
                block = 1 + paths[to]     # substrings starting with ch
                if k > block:
                    k -= block
                else:
                    out.append(ch)
                    k -= 1                  # the substring ending here
                    v = to
                    break
        if isinstance(self.text, bytes):
            return bytes(out)
        return "".join(out)


class SuffixArray:
    """Sorted suffixes of ``text`` + Kasai LCP (Manber & Myers 1990).

    Construction is prefix-doubling: sort by (rank[i], rank[i+k]) with
    counting sort, doubling k each round -- O(n log n) with small
    constants and no suffix materialisation.  ``sa[i]`` is the start
    of the i-th suffix in sorted order; ``lcp[i]`` is the longest
    common prefix of suffixes ``sa[i]`` and ``sa[i-1]`` (lcp[0] = 0).
    """

    __slots__ = ("text", "sa", "lcp", "rank")

    def __init__(self, text):
        if not isinstance(text, (str, bytes)):
            raise TypeError("text must be str or bytes")
        self.text = text
        n = len(text)
        if n == 0:
            self.sa, self.lcp, self.rank = [], [], []
            return
        # Initial ranks from the alphabet actually present.
        alphabet = {ch: i for i, ch in enumerate(sorted(set(text)))}
        rank = [alphabet[ch] for ch in text]
        sa = list(range(n))
        tmp = [0] * n
        k = 1
        while True:
            # Radix sort by (rank[i], rank[i+k] if i+k<n else -1):
            # second key first, then first key; counting sort with
            # keys shifted by +1 so -1 (past the end) sorts first.
            max_rank = max(rank) + 1        # keys live in [0, max_rank]
            for key_offset in (k, 0):
                bucket = [0] * (max_rank + 1)
                for i in range(n):
                    j = sa[i] + key_offset
                    bucket[rank[j] + 1 if j < n else 0] += 1
                total = 0
                for i in range(len(bucket)):
                    bucket[i], total = total, total + bucket[i]
                new_sa = [0] * n
                for i in range(n):
                    idx = sa[i]
                    j = idx + key_offset
                    key = rank[j] + 1 if j < n else 0
                    new_sa[bucket[key]] = idx
                    bucket[key] += 1
                sa = new_sa
            tmp[sa[0]] = 0
            r = 0
            for i in range(1, n):
                a, b = sa[i - 1], sa[i]
                pair_a = (rank[a], rank[a + k] if a + k < n else -1)
                pair_b = (rank[b], rank[b + k] if b + k < n else -1)
                if pair_a != pair_b:
                    r += 1
                tmp[b] = r
            rank = tmp[:]
            if r == n - 1:
                break
            k <<= 1
        self.sa = sa
        self.rank = rank
        # Kasai: LCP of adjacent suffixes in O(n) total comparisons.
        lcp = [0] * n
        h = 0
        for i in range(n):
            r = rank[i]
            if r == 0:
                continue
            j = sa[r - 1]
            while i + h < n and j + h < n and text[i + h] == text[j + h]:
                h += 1
            lcp[r] = h
            if h:
                h -= 1
        self.lcp = lcp

    def _range(self, pattern):
        """[lo, hi) slice of sa whose suffixes start with pattern."""
        text, sa, m = self.text, self.sa, len(pattern)
        lo, hi = 0, len(sa)
        while lo < hi:                      # first suffix >= pattern
            mid = (lo + hi) // 2
            if text[sa[mid]:sa[mid] + m] < pattern:
                lo = mid + 1
            else:
                hi = mid
        left = lo
        hi = len(sa)
        while lo < hi:                      # first suffix > pattern-prefix
            mid = (lo + hi) // 2
            if text[sa[mid]:sa[mid] + m] <= pattern:
                lo = mid + 1
            else:
                hi = mid
        return left, lo

    def __contains__(self, pattern) -> bool:
        _check_pattern(self.text, pattern)
        lo, hi = self._range(pattern)
        return hi > lo

    def count_occurrences(self, pattern) -> int:
        _check_pattern(self.text, pattern)
        lo, hi = self._range(pattern)
        return hi - lo

    def find_occurrences(self, pattern):
        """Sorted start positions of every (overlapping) occurrence."""
        _check_pattern(self.text, pattern)
        lo, hi = self._range(pattern)
        return sorted(self.sa[lo:hi])

    def distinct_substrings(self) -> int:
        n = len(self.text)
        return n * (n + 1) // 2 - sum(self.lcp)

    def longest_repeated_substring(self):
        if not self.lcp:
            return 0, self.text[:0]
        best = max(range(len(self.lcp)), key=lambda i: self.lcp[i])
        ln = self.lcp[best]
        if ln == 0:
            return 0, self.text[:0]
        start = self.sa[best]
        return ln, self.text[start:start + ln]
