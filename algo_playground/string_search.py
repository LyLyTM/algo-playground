"""Thuật toán tìm chuỗi (string matching) viết từ đầu, chỉ dùng thư viện chuẩn.

Mọi hàm trả về danh sách vị trí bắt đầu (0-based) của *mọi* lần xuất hiện,
kể cả chồng lấn (overlapping), theo thứ tự tăng dần.

Quy ước biên:
- ``pattern`` rỗng -> ``ValueError`` (vị trí của chuỗi rỗng không có nghĩa
  duy nhất; thà báo lỗi rõ còn hơn trả một danh sách tùy tiện).
- ``pattern`` dài hơn ``text`` -> ``[]``.
- Làm việc trên ``str`` (theo code point) và cả ``bytes``/``bytearray``.
"""

from __future__ import annotations

from collections import deque
from typing import Hashable, Iterable, Sequence, TypeVar

T = TypeVar("T", bound=Hashable)


def _validate(text: Sequence[T], pattern: Sequence[T]) -> bool:
    """Trả False nếu chắc chắn không có kết quả; raise nếu pattern rỗng."""
    if len(pattern) == 0:
        raise ValueError("pattern must not be empty")
    return len(pattern) <= len(text)


def naive_search(text: Sequence[T], pattern: Sequence[T]) -> list[int]:
    """Tìm kiếm ngây thơ O(n·m) — dùng làm oracle để kiểm chứng các bản nhanh."""
    if not _validate(text, pattern):
        return []
    n, m = len(text), len(pattern)
    out: list[int] = []
    for i in range(n - m + 1):
        for j in range(m):
            if text[i + j] != pattern[j]:
                break
        else:
            out.append(i)
    return out


def _prefix_function(pattern: Sequence[T]) -> list[int]:
    """Hàm tiền tố KMP: pi[i] = độ dài tiền tố thật dài nhất của pattern[:i+1]
    đồng thời là hậu tố của nó."""
    pi = [0] * len(pattern)
    k = 0
    for i in range(1, len(pattern)):
        while k > 0 and pattern[i] != pattern[k]:
            k = pi[k - 1]
        if pattern[i] == pattern[k]:
            k += 1
        pi[i] = k
    return pi


def kmp_search(text: Sequence[T], pattern: Sequence[T]) -> list[int]:
    """Knuth–Morris–Pratt: O(n + m), không bao giờ lùi con trỏ trên text.

    Đây là lựa chọn an toàn khi pattern tự lặp nhiều (vd. "aaaa...ab") —
    trường hợp làm bản naive suy biến thành O(n·m).
    """
    if not _validate(text, pattern):
        return []
    pi = _prefix_function(pattern)
    out: list[int] = []
    k = 0  # số ký tự của pattern đã khớp
    for i, ch in enumerate(text):
        while k > 0 and ch != pattern[k]:
            k = pi[k - 1]
        if ch == pattern[k]:
            k += 1
        if k == len(pattern):
            out.append(i - len(pattern) + 1)
            k = pi[k - 1]  # cho phép chồng lấn
    return out


def horspool_search(text: Sequence[T], pattern: Sequence[T]) -> list[int]:
    """Boyer–Moore–Horspool: nhảy theo ký tự cuối cửa sổ.

    Nhanh trên văn bản tự nhiên / bảng chữ cái lớn vì thường bỏ qua được
    nhiều ký tự; trường hợp xấu nhất vẫn O(n·m) (pattern tự lặp).
    """
    if not _validate(text, pattern):
        return []
    n, m = len(text), len(pattern)
    # shift[c] = khoảng nhảy khi ký tự cuối cửa sổ là c.
    shift: dict[T, int] = {}
    for j in range(m - 1):
        shift[pattern[j]] = m - 1 - j
    out: list[int] = []
    i = 0
    while i <= n - m:
        if text[i + m - 1] == pattern[m - 1] and text[i : i + m] == pattern:
            out.append(i)
        i += shift.get(text[i + m - 1], m)
    return out


def rabin_karp_search(
    text: Sequence[T], pattern: Sequence[T], *, base: int = 257, mod: int = (1 << 61) - 1
) -> list[int]:
    """Rabin–Karp với rolling hash (mod nguyên tố Mersenne 2^61-1).

    Mỗi cửa sổ khớp hash đều được kiểm chứng trực tiếp nên kết quả luôn
    chính xác (không có dương tính giả); hash chỉ để lọc nhanh.
    Hữu ích nhất khi mở rộng sang tìm nhiều pattern cùng độ dài.
    """
    if not _validate(text, pattern):
        return []
    n, m = len(text), len(pattern)

    def code(x: T) -> int:
        if isinstance(x, int):
            return x
        if isinstance(x, str) and len(x) == 1:
            return ord(x)
        return hash(x) % mod

    pat_hash = 0
    for ch in pattern:
        pat_hash = (pat_hash * base + code(ch) + 1) % mod
    win_hash = 0
    for ch in text[:m]:
        win_hash = (win_hash * base + code(ch) + 1) % mod
    high = pow(base, m - 1, mod)
    out: list[int] = []
    for i in range(n - m + 1):
        if win_hash == pat_hash and text[i : i + m] == pattern:
            out.append(i)
        if i < n - m:
            win_hash = (
                (win_hash - (code(text[i]) + 1) * high) * base + code(text[i + m]) + 1
            ) % mod
    return out


class AhoCorasick:
    """Tìm nhiều pattern trong một lượt quét O(n + tổng độ dài pattern + số kết quả).

    Dùng cho: lọc từ khóa, quét log, tìm motif DNA, kiểm duyệt nội dung.
    Pattern trùng nhau được gộp (mỗi vị trí chỉ báo một lần cho mỗi pattern
    phân biệt). Pattern rỗng bị từ chối.
    """

    def __init__(self, patterns: Iterable[Sequence[T]]):
        self._patterns: list[Sequence[T]] = []
        # Trie: mỗi nút là dict ký tự -> nút con; link: failure link;
        # out_link: các pattern kết thúc tại nút (kể cả qua failure link).
        self._next: list[dict[T, int]] = [{}]
        self._link: list[int] = [0]
        self._out: list[list[int]] = [[]]
        seen: set[tuple[T, ...]] = set()
        for pat in patterns:
            if len(pat) == 0:
                raise ValueError("pattern must not be empty")
            key = tuple(pat)
            if key in seen:
                continue
            seen.add(key)
            pid = len(self._patterns)
            self._patterns.append(pat)
            node = 0
            for ch in pat:
                nxt = self._next[node].get(ch)
                if nxt is None:
                    nxt = len(self._next)
                    self._next[node][ch] = nxt
                    self._next.append({})
                    self._link.append(0)
                    self._out.append([])
                node = nxt
            self._out[node].append(pid)
        self._build_failure_links()

    def _build_failure_links(self) -> None:
        queue: deque[int] = deque()
        for node in self._next[0].values():
            self._link[node] = 0
            queue.append(node)
        while queue:
            node = queue.popleft()
            # Kế thừa output của failure link để không phải leo chuỗi khi quét.
            self._out[node].extend(self._out[self._link[node]])
            for ch, child in self._next[node].items():
                fallback = self._link[node]
                while fallback and ch not in self._next[fallback]:
                    fallback = self._link[fallback]
                self._link[child] = self._next[fallback].get(ch, 0)
                queue.append(child)

    @property
    def patterns(self) -> list[Sequence[T]]:
        return list(self._patterns)

    def search(self, text: Sequence[T]) -> list[tuple[int, int]]:
        """Trả về [(vị_trí_bắt_đầu, pattern_id), ...] sắp xếp theo vị trí
        kết thúc tăng dần (thứ tự tự nhiên khi quét); cùng vị trí kết thúc
        thì pattern dài hơn được báo trước."""
        results: list[tuple[int, int]] = []
        node = 0
        for i, ch in enumerate(text):
            while node and ch not in self._next[node]:
                node = self._link[node]
            node = self._next[node].get(ch, 0)
            for pid in self._out[node]:
                results.append((i - len(self._patterns[pid]) + 1, pid))
        return results


__all__ = [
    "naive_search",
    "kmp_search",
    "horspool_search",
    "rabin_karp_search",
    "AhoCorasick",
]
