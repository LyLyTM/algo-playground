"""Chính sách thay thế cache (cache replacement) viết từ đầu.

Mọi cache ở đây mô phỏng cùng một giao diện: ``access(key) -> bool``
(True = hit). Khi miss, key được nạp vào cache (có thể đẩy key khác ra).
Nhờ vậy cùng một *trace* truy cập chạy được qua mọi chính sách để so
sánh hit-rate công bằng, và chính sách tối ưu ngoại tuyến Belady đóng
vai oracle: không chính sách trực tuyến nào vượt được nó trên cùng trace.

Chính sách:
- ``FIFOCache``  — vào trước ra trước, mù quáng với tần suất.
- ``LRUCache``   — đẩy key lâu nhất không dùng.
- ``LFUCache``   — đẩy key ít dùng nhất (hòa thì lâu nhất không dùng).
- ``ClockCache`` — xấp xỉ LRU bằng bit "đã dùng gần đây" + kim đồng hồ.
- ``SieveCache`` — SIEVE (NSDI'24): chèn ở đầu, hit chỉ bật bit visited,
  kim quét từ đuôi xóa bit và đẩy phần tử chưa từng được hit lại.
  Đơn giản hơn LRU mà chống scan tốt hơn.
- ``BeladyCache``— oracle ngoại tuyến: đẩy key có lần dùng kế tiếp xa nhất.
- ``TieredCache``— hai tầng loại trừ nhau (L1 nhỏ/nhanh, L2 lớn/chậm):
  hit ở L2 thì thăng lên L1, phần tử bị đẩy khỏi L1 giáng xuống L2.
  Mô phỏng nạp weight SSD -> RAM -> VRAM theo chi phí từng tầng.
"""

from __future__ import annotations

from collections import OrderedDict
from typing import Hashable, Iterable, Optional

__all__ = [
    "FIFOCache",
    "LRUCache",
    "LFUCache",
    "ClockCache",
    "SieveCache",
    "BeladyCache",
    "TieredCache",
    "simulate",
]

Key = Hashable


def _check_capacity(capacity: int) -> int:
    if not isinstance(capacity, int) or capacity < 1:
        raise ValueError("capacity phải là số nguyên >= 1")
    return capacity


class _Base:
    def __init__(self, capacity: int) -> None:
        self.capacity = _check_capacity(capacity)
        self.hits = 0
        self.misses = 0

    @property
    def hit_rate(self) -> float:
        total = self.hits + self.misses
        return self.hits / total if total else 0.0

    def __len__(self) -> int:  # pragma: no cover - ghi đè ở lớp con
        raise NotImplementedError

    def __contains__(self, key: Key) -> bool:  # pragma: no cover
        raise NotImplementedError


class FIFOCache(_Base):
    """Vào trước ra trước; hit không đổi thứ tự."""

    def __init__(self, capacity: int) -> None:
        super().__init__(capacity)
        self._od: "OrderedDict[Key, None]" = OrderedDict()

    def __len__(self) -> int:
        return len(self._od)

    def __contains__(self, key: Key) -> bool:
        return key in self._od

    def access(self, key: Key) -> bool:
        if key in self._od:
            self.hits += 1
            return True
        self.misses += 1
        if len(self._od) >= self.capacity:
            self._od.popitem(last=False)
        self._od[key] = None
        return False


class LRUCache(_Base):
    """Đẩy key lâu nhất không được truy cập (least recently used)."""

    def __init__(self, capacity: int) -> None:
        super().__init__(capacity)
        self._od: "OrderedDict[Key, None]" = OrderedDict()

    def __len__(self) -> int:
        return len(self._od)

    def __contains__(self, key: Key) -> bool:
        return key in self._od

    def access(self, key: Key) -> bool:
        if key in self._od:
            self._od.move_to_end(key)
            self.hits += 1
            return True
        self.misses += 1
        if len(self._od) >= self.capacity:
            self._od.popitem(last=False)
        self._od[key] = None
        return False


class LFUCache(_Base):
    """Đẩy key ít được dùng nhất; hòa tần suất thì đẩy key cũ nhất.

    Điểm yếu kinh điển: key từng hot trong quá khứ "bám" cache mãi
    (cache pollution) vì tần suất không bao giờ giảm — benchmark
    kịch bản hotset dịch chuyển cho thấy rõ điều này.
    """

    def __init__(self, capacity: int) -> None:
        super().__init__(capacity)
        self._freq: dict[Key, int] = {}
        self._order: "OrderedDict[Key, None]" = OrderedDict()  # cũ -> mới

    def __len__(self) -> int:
        return len(self._freq)

    def __contains__(self, key: Key) -> bool:
        return key in self._freq

    def access(self, key: Key) -> bool:
        if key in self._freq:
            self._freq[key] += 1
            self._order.move_to_end(key)
            self.hits += 1
            return True
        self.misses += 1
        if len(self._freq) >= self.capacity:
            victim = min(self._order, key=lambda k: self._freq[k])
            del self._freq[victim]
            del self._order[victim]
        self._freq[key] = 1
        self._order[key] = None
        return False


class ClockCache(_Base):
    """CLOCK / second-chance: vòng tròn + bit tham chiếu.

    Hit chỉ bật bit (không dời vị trí như LRU). Khi cần chỗ, kim quét
    xóa bit của phần tử được cho "cơ hội thứ hai" và đẩy phần tử đầu
    tiên có bit 0.
    """

    def __init__(self, capacity: int) -> None:
        super().__init__(capacity)
        self._slots: list[Optional[Key]] = [None] * capacity
        self._ref: list[int] = [0] * capacity
        self._pos: dict[Key, int] = {}
        self._hand = 0
        self._size = 0

    def __len__(self) -> int:
        return self._size

    def __contains__(self, key: Key) -> bool:
        return key in self._pos

    def access(self, key: Key) -> bool:
        pos = self._pos.get(key)
        if pos is not None:
            self._ref[pos] = 1
            self.hits += 1
            return True
        self.misses += 1
        while True:
            cur = self._slots[self._hand]
            if cur is None or self._ref[self._hand] == 0:
                if cur is not None:
                    del self._pos[cur]
                else:
                    self._size += 1
                self._slots[self._hand] = key
                self._ref[self._hand] = 1
                self._pos[key] = self._hand
                self._hand = (self._hand + 1) % self.capacity
                return False
            self._ref[self._hand] = 0
            self._hand = (self._hand + 1) % self.capacity


class SieveCache(_Base):
    """SIEVE (Zhang et al., NSDI 2024).

    - Phần tử mới chèn ở *đầu* hàng đợi với visited = 0.
    - Hit chỉ đặt visited = 1, không dời vị trí (rẻ hơn LRU, thân thiện
      với khóa đồng thời).
    - Cần chỗ: kim ``hand`` quét từ đuôi về đầu; gặp visited = 1 thì xóa
      bit và đi tiếp, gặp visited = 0 thì đẩy ra. Hết hàng thì quay vòng.

    Hệ quả: phần tử nạp vào mà không ai dùng lại (scan một lượt) bị đẩy
    nhanh, trong khi phần tử hot được "tha" mỗi vòng quét.
    """

    def __init__(self, capacity: int) -> None:
        super().__init__(capacity)
        # OrderedDict theo thứ tự đuôi (cũ) -> đầu (mới); giá trị = visited.
        self._od: "OrderedDict[Key, int]" = OrderedDict()
        self._hand: Optional[Key] = None  # key kim đang chỉ, None = ở đuôi

    def __len__(self) -> int:
        return len(self._od)

    def __contains__(self, key: Key) -> bool:
        return key in self._od

    def _evict_one(self) -> None:
        keys = list(self._od)  # đuôi -> đầu
        idx = keys.index(self._hand) if self._hand in self._od else 0
        while True:
            if idx >= len(keys):  # quét hết hàng -> quay về đuôi
                idx = 0
                keys = list(self._od)
            key = keys[idx]
            if self._od[key] == 1:
                self._od[key] = 0
                idx += 1
                continue
            # visited == 0: đẩy ra, kim dừng ở phần tử kế tiếp phía đầu
            del self._od[key]
            rest = keys[idx + 1 :]
            self._hand = rest[0] if rest else None
            return

    def access(self, key: Key) -> bool:
        if key in self._od:
            self._od[key] = 1
            self.hits += 1
            return True
        self.misses += 1
        if len(self._od) >= self.capacity:
            self._evict_one()
        self._od[key] = 0  # chèn ở đầu (cuối OrderedDict)
        return False


class BeladyCache(_Base):
    """Oracle ngoại tuyến của Belady (1966): biết trước toàn bộ trace.

    Khi miss và cache đầy, đẩy key mà lần dùng kế tiếp xa nhất (hoặc
    không bao giờ dùng nữa). Đây là giới hạn trên của mọi chính sách
    trực tuyến trên cùng trace — dùng làm mốc "còn cách tối ưu bao xa".
    Trace phải được cấp trước và ``access`` gọi đúng thứ tự của trace.
    """

    def __init__(self, capacity: int, trace: Iterable[Key]) -> None:
        super().__init__(capacity)
        self._trace = list(trace)
        # next_use[i] = vị trí lần xuất hiện kế tiếp của trace[i], inf nếu hết
        self._next: list[float] = [float("inf")] * len(self._trace)
        last: dict[Key, int] = {}
        for i in range(len(self._trace) - 1, -1, -1):
            k = self._trace[i]
            if k in last:
                self._next[i] = last[k]
            last[k] = i
        self._i = 0
        self._resident: dict[Key, float] = {}  # key -> next use từ lần dùng gần nhất

    def __len__(self) -> int:
        return len(self._resident)

    def __contains__(self, key: Key) -> bool:
        return key in self._resident

    def access(self, key: Key) -> bool:
        if self._i >= len(self._trace) or self._trace[self._i] != key:
            raise ValueError("BeladyCache phải được truy cập đúng thứ tự trace đã cấp")
        nxt = self._next[self._i]
        self._i += 1
        if key in self._resident:
            self._resident[key] = nxt
            self.hits += 1
            return True
        self.misses += 1
        if len(self._resident) >= self.capacity:
            victim = max(self._resident, key=lambda k: self._resident[k])
            del self._resident[victim]
        self._resident[key] = nxt
        return False


class TieredCache:
    """Cache hai tầng loại trừ nhau (exclusive): L1 nhỏ, L2 lớn.

    - Hit L1: chi phí ``cost_l1``.
    - Hit L2: thăng key lên L1 (key bị đẩy khỏi L1 giáng xuống L2),
      chi phí ``cost_l2``.
    - Miss cả hai: nạp vào L1, key bị đẩy khỏi L1 giáng xuống L2,
      key bị đẩy khỏi L2 rời hệ thống; chi phí ``cost_miss``.

    Cả hai tầng dùng LRU. Một key không bao giờ nằm ở cả hai tầng —
    tổng dung lượng hữu dụng = l1 + l2, đúng mô hình VRAM/RAM/SSD
    khi nạp weight cho inference phân tầng.
    """

    def __init__(
        self,
        l1_capacity: int,
        l2_capacity: int,
        cost_l1: float = 1.0,
        cost_l2: float = 10.0,
        cost_miss: float = 100.0,
    ) -> None:
        self.l1_capacity = _check_capacity(l1_capacity)
        self.l2_capacity = _check_capacity(l2_capacity)
        self.cost_l1 = cost_l1
        self.cost_l2 = cost_l2
        self.cost_miss = cost_miss
        self._l1: "OrderedDict[Key, None]" = OrderedDict()
        self._l2: "OrderedDict[Key, None]" = OrderedDict()
        self.l1_hits = 0
        self.l2_hits = 0
        self.misses = 0
        self.total_cost = 0.0

    def __len__(self) -> int:
        return len(self._l1) + len(self._l2)

    def __contains__(self, key: Key) -> bool:
        return key in self._l1 or key in self._l2

    @property
    def mean_cost(self) -> float:
        total = self.l1_hits + self.l2_hits + self.misses
        return self.total_cost / total if total else 0.0

    def _insert_l1(self, key: Key) -> None:
        """Đưa key vào đầu nóng của L1, giáng phần tử bị đẩy xuống L2."""
        self._l1[key] = None
        self._l1.move_to_end(key)
        if len(self._l1) > self.l1_capacity:
            demoted, _ = self._l1.popitem(last=False)
            self._l2[demoted] = None
            self._l2.move_to_end(demoted)
            if len(self._l2) > self.l2_capacity:
                self._l2.popitem(last=False)

    def access(self, key: Key) -> str:
        """Trả về tầng phục vụ: 'l1', 'l2' hoặc 'miss'."""
        if key in self._l1:
            self._l1.move_to_end(key)
            self.l1_hits += 1
            self.total_cost += self.cost_l1
            return "l1"
        if key in self._l2:
            del self._l2[key]
            self._insert_l1(key)
            self.l2_hits += 1
            self.total_cost += self.cost_l2
            return "l2"
        self._insert_l1(key)
        self.misses += 1
        self.total_cost += self.cost_miss
        return "miss"


def simulate(cache, trace: Iterable[Key]) -> float:
    """Chạy trace qua cache một tầng, trả về hit-rate."""
    for key in trace:
        cache.access(key)
    return cache.hit_rate
