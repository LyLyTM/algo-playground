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
- ``WindowTinyLFUCache`` — W-TinyLFU: window LRU + admission policy đấu
  tần suất bằng Count-Min Sketch; thuốc cho loop/scan.
- ``AdaptiveWindowTinyLFUCache`` — W-TinyLFU tự chỉnh kích thước window
  bằng hill-climbing trên tín hiệu "hối tiếc" từ ghost list (kiểu
  Caffeine): không tỉ lệ window cố định nào thắng mọi trace.
- ``ARCCache``   — ARC (FAST'03): T1 recency + T2 frequency + ghost
  list B1/B2, tham số p tự dịch theo hối tiếc; không admission policy.
- ``LIRSCache``  — LIRS (SIGMETRICS'02): đo khoảng cách giữa hai lần
  dùng (IRR) bằng stack lịch sử gồm cả ghost; LIR ~99% gần như không
  bị đẩy, HIR ~1% là nơi eviction thật duy nhất.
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
    "CountMinSketch",
    "WindowTinyLFUCache",
    "AdaptiveWindowTinyLFUCache",
    "ARCCache",
    "LIRSCache",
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


class CountMinSketch:
    """Count-Min Sketch với bộ đếm 4-bit bão hòa + aging kiểu TinyLFU.

    Ước lượng tần suất của mọi key từng thấy (kể cả key chưa/không còn
    trong cache) trong bộ nhớ cố định: ``width`` bộ đếm, mỗi key băm tới
    ``depth`` vị trí, ước lượng = min các bộ đếm (không bao giờ thấp hơn
    tần suất thật nếu chưa aging, có thể cao hơn do va chạm băm).

    Hai chi tiết của TinyLFU (Einziger et al., 2017) làm nên khác biệt:
    - Bộ đếm bão hòa ở 15 (4 bit): key siêu hot không cần đếm chính xác.
    - Sau mỗi ``sample_size`` lần tăng, mọi bộ đếm bị chia đôi (aging):
      tần suất quá khứ phai dần nên hotset dịch chuyển không bị key hot
      cũ chặn cửa mãi như LFU thuần.
    """

    def __init__(self, width: int = 1024, depth: int = 4, sample_size: int = 10_000) -> None:
        if width < 8 or depth < 1 or sample_size < 1:
            raise ValueError("width >= 8, depth >= 1, sample_size >= 1")
        self.width = width
        self.depth = depth
        self.sample_size = sample_size
        self._counters = [0] * width
        self._added = 0
        self.resets = 0

    def _indices(self, key: Key):
        # Băm ổn định giữa các lần chạy (không dùng hash() của Python,
        # vốn ngẫu nhiên hóa theo tiến trình với str/bytes).
        import hashlib

        digest = hashlib.blake2b(repr(key).encode(), digest_size=16).digest()
        h1 = int.from_bytes(digest[:8], "little")
        h2 = int.from_bytes(digest[8:], "little") | 1  # lẻ để bước nhảy tốt
        for i in range(self.depth):
            yield (h1 + i * h2) % self.width

    def increment(self, key: Key) -> None:
        for idx in self._indices(key):
            if self._counters[idx] < 15:
                self._counters[idx] += 1
        self._added += 1
        if self._added >= self.sample_size:
            self._counters = [c // 2 for c in self._counters]
            self._added //= 2
            self.resets += 1

    def estimate(self, key: Key) -> int:
        return min(self._counters[idx] for idx in self._indices(key))


class WindowTinyLFUCache(_Base):
    """W-TinyLFU (Einziger et al. 2017; nền của Caffeine cache).

    Ba đoạn LRU: *window* nhỏ (~1%) hấp thụ burst/recency, *probation*
    (~20% phần chính) là phòng chờ, *protected* (~80%) giữ key đã chứng
    minh được dùng lại. Điểm quyết định nằm ở **admission policy**: khi
    key bị đẩy khỏi window muốn vào main, nó phải "đấu" tần suất ước
    lượng (Count-Min Sketch) với nạn nhân ở đuôi probation — thua thì
    bị loại thẳng, không được phá cache.

    Đây là thuốc cho điểm mù loop ở v0.2.0: mọi key trong vòng lặp có
    tần suất ngang nhau nên ứng viên mới không thắng được key đang giữ
    chỗ, cache giữ nguyên ~capacity key và hit ~capacity/working-set
    thay vì 0% như LRU/FIFO/SIEVE. Scan dùng-một-lần cũng thua đấu
    tần suất nên không quét sạch hotset. Aging của sketch giúp hotset
    dịch chuyển vẫn vào được sau một thời gian.
    """

    def __init__(self, capacity: int, window_ratio: float = 0.01) -> None:
        super().__init__(capacity)
        if not 0.0 < window_ratio < 1.0:
            raise ValueError("window_ratio phải trong (0, 1)")
        self.window_capacity = max(1, round(capacity * window_ratio))
        if self.window_capacity >= capacity:
            self.window_capacity = capacity
        main = capacity - self.window_capacity
        self.probation_capacity = max(1, round(main * 0.2)) if main else 0
        self.protected_capacity = main - self.probation_capacity
        self._window: "OrderedDict[Key, None]" = OrderedDict()
        self._probation: "OrderedDict[Key, None]" = OrderedDict()
        self._protected: "OrderedDict[Key, None]" = OrderedDict()
        self.sketch = CountMinSketch(
            width=max(64, capacity * 8), depth=4, sample_size=max(100, capacity * 10)
        )
        self.admissions = 0
        self.rejections = 0
        self.window_hits = 0
        self.main_hits = 0

    def __len__(self) -> int:
        return len(self._window) + len(self._probation) + len(self._protected)

    def __contains__(self, key: Key) -> bool:
        return key in self._window or key in self._probation or key in self._protected

    def access(self, key: Key) -> bool:
        self.sketch.increment(key)
        if key in self._window:
            self._window.move_to_end(key)
            self.hits += 1
            self.window_hits += 1
            return True
        if key in self._protected:
            self._protected.move_to_end(key)
            self.hits += 1
            self.main_hits += 1
            return True
        if key in self._probation:
            self.hits += 1
            self.main_hits += 1
            del self._probation[key]
            if self.protected_capacity == 0:
                self._probation[key] = None
                return True
            self._protected[key] = None
            if len(self._protected) > self.protected_capacity:
                demoted, _ = self._protected.popitem(last=False)
                self._probation[demoted] = None  # giáng xuống đầu nóng probation
            return True
        self.misses += 1
        self._window[key] = None
        if len(self._window) > self.window_capacity:
            candidate, _ = self._window.popitem(last=False)
            self._admit(candidate)
        return False

    def _admit(self, candidate: Key) -> None:
        main_size = len(self._probation) + len(self._protected)
        main_capacity = self.probation_capacity + self.protected_capacity
        if main_capacity == 0:
            self.rejections += 1
            return
        if main_size < main_capacity:
            self._probation[candidate] = None
            self.admissions += 1
            return
        if not self._probation:  # main toàn protected: lấy đuôi protected làm nạn nhân
            victim = next(iter(self._protected))
            victim_seg = self._protected
        else:
            victim = next(iter(self._probation))
            victim_seg = self._probation
        if self.sketch.estimate(candidate) > self.sketch.estimate(victim):
            del victim_seg[victim]
            self._probation[candidate] = None
            self.admissions += 1
            self._on_evict_main(victim)
        else:
            self.rejections += 1
            self._on_reject(candidate)

    # Hook cho lớp con (adaptive): mặc định không làm gì.
    def _on_reject(self, candidate: Key) -> None:
        pass

    def _on_evict_main(self, victim: Key) -> None:
        pass


class AdaptiveWindowTinyLFUCache(WindowTinyLFUCache):
    """W-TinyLFU tự chỉnh kích thước window (hill-climbing kiểu Caffeine).

    Quét tỉ lệ cố định cho thấy không có con số đúng cho mọi trace:
    Zipf/loop/scan tối ưu ở window ~1%, nhưng trace *burst* (key mới
    xuất hiện, lặp dồn dập một lúc rồi biến mất) tối ưu ở ~70% —
    window 1% gần như không giữ được key burst nào đủ lâu, admission
    lại từ chối chúng vì tần suất tích lũy chưa kịp cao. Caffeine giải
    quyết bằng cách tự chỉnh tỉ lệ window theo workload; bản này làm
    điều tương tự với tín hiệu đo được tại chỗ:

    - **Ghost list hối tiếc**: key bị từ chối admission và key bị đẩy
      khỏi main được ghi vào hai ghost list kèm mốc thời gian (chỉ giữ
      key, không giữ dữ liệu, mỗi list tối đa ``capacity`` key — ý
      tưởng ghost list của ARC). Key bị từ chối mà quay lại *nhanh*
      (trong vòng ``capacity`` truy cập, tức window lớn hơn đã giữ
      được nó) = window quá nhỏ; key bị đẩy khỏi main mà quay lại
      nhanh = main quá nhỏ. Trọng số hối tiếc giảm tuyến tính theo
      khoảng cách quay lại và bằng 0 sau ``capacity`` truy cập: ở
      trace loop, key bị từ chối luôn quay lại nhưng sau 160 truy cập
      (> dung lượng 128) nên không tính là hối tiếc — window nào cũng
      không giữ nổi nó, mở rộng window chỉ phá main. (Bản đầu đếm hối
      tiếc thô không trọng số đã sụp loop 79% -> 11% vì đúng lý do
      này; benchmark giữ lại để thấy.)
    - Mỗi ``sample_size`` truy cập, so **mật độ hit mỗi slot**:
      hit của window / kích thước window với hit của main / kích
      thước main. Slot window năng suất hơn slot main -> mở rộng
      window; kém hơn một nửa -> thu hẹp. Đo thật: tỉ lệ mật độ này
      ở Zipf/scan/loop là 0-0,3 (window nhỏ là đúng), ở burst/shift
      là 1,2-3,7 (window lớn là đúng) — tín hiệu tách bạch. Vùng
      chết [0,5, 1] giữ nguyên để tránh dao động, trừ khi hối tiếc
      ghost vượt 1% số truy cập của mẫu (bằng chứng mạnh) thì phá
      vùng chết theo hướng hối tiếc. Hối tiếc đẩy-ra gần như luôn
      ~0 trong đo thật (nạn nhân probation quay lại sau hơn
      ``capacity`` truy cập) nên mật độ hit mới là tín hiệu thu hẹp
      chính, hối tiếc từ chối là tín hiệu mở rộng dự phòng.
    ``window_history`` ghi (số truy cập, kích thước window) sau mỗi
    lần chỉnh để vẽ/đo quá trình thích ứng.
    """

    def __init__(
        self,
        capacity: int,
        window_ratio: float = 0.01,
        sample_size: Optional[int] = None,
    ) -> None:
        super().__init__(capacity, window_ratio=window_ratio)
        self.sample_size = sample_size or max(1000, capacity * 10)
        if self.sample_size < 1:
            raise ValueError("sample_size phải >= 1")
        self._ghost_rejected: "OrderedDict[Key, int]" = OrderedDict()
        self._ghost_evicted: "OrderedDict[Key, int]" = OrderedDict()
        # Mốc truy cập cuối của key đang cư trú: khoảng cách hối tiếc
        # phải tính từ lần dùng cuối, không phải từ lúc bị đẩy ra —
        # key loop nằm trong window suốt hàng trăm lượt hit của main
        # nên tính từ lúc bị từ chối sẽ ra khoảng cách ngắn giả tạo.
        self._last_seen: dict[Key, int] = {}
        self._regret_reject = 0.0
        self._regret_evict = 0.0
        self._since_sample = 0
        self._step = max(1, capacity // 32)
        self._max_step = max(1, capacity // 8)
        self._direction = 0  # +1 mở rộng, -1 thu hẹp, 0 chưa chỉnh
        self.adaptations = 0
        self._prev_window_hits = 0
        self._prev_main_hits = 0
        self.window_history: list[tuple[int, int]] = [(0, self.window_capacity)]

    @property
    def window_ratio_now(self) -> float:
        return self.window_capacity / self.capacity

    def _ghost_add(self, ghost: "OrderedDict[Key, int]", key: Key) -> None:
        ghost[key] = self._last_seen.pop(key, self.hits + self.misses)
        ghost.move_to_end(key)
        while len(ghost) > self.capacity:
            ghost.popitem(last=False)

    def _on_reject(self, candidate: Key) -> None:
        self._ghost_add(self._ghost_rejected, candidate)

    def _on_evict_main(self, victim: Key) -> None:
        self._ghost_add(self._ghost_evicted, victim)

    def access(self, key: Key) -> bool:
        if key not in self:
            # Miss mà key còn trong ghost = quyết định cũ gây hối tiếc,
            # trọng số theo độ nhanh của lần quay lại (xem docstring).
            now = self.hits + self.misses
            for ghost, attr in (
                (self._ghost_rejected, "_regret_reject"),
                (self._ghost_evicted, "_regret_evict"),
            ):
                if key in ghost:
                    distance = now - ghost.pop(key)
                    weight = max(0.0, 1.0 - distance / self.capacity)
                    setattr(self, attr, getattr(self, attr) + weight)
                    break
        hit = super().access(key)
        if key in self:
            self._last_seen[key] = self.hits + self.misses
        self._since_sample += 1
        if self._since_sample >= self.sample_size:
            self._since_sample = 0
            self._adapt()
        return hit

    def _adapt(self) -> None:
        reject, evict = self._regret_reject, self._regret_evict
        self._regret_reject = self._regret_evict = 0.0
        window_hits = self.window_hits - self._prev_window_hits
        main_hits = self.main_hits - self._prev_main_hits
        self._prev_window_hits = self.window_hits
        self._prev_main_hits = self.main_hits
        main_capacity = max(1, self.capacity - self.window_capacity)
        density_ratio = (window_hits / self.window_capacity) / max(
            1e-9, main_hits / main_capacity
        )
        strong = 0.01 * self.sample_size
        if density_ratio > 1.0 or (reject > strong and reject > evict):
            direction = 1
        elif density_ratio < 0.5 or (evict > strong and evict > reject):
            direction = -1
        else:
            return  # vùng chết: tín hiệu yếu, giữ nguyên tránh dao động
        if direction == self._direction:
            self._step = min(self._max_step, self._step * 2)
        elif self._direction != 0:
            self._step = max(1, self._step // 2)
        self._direction = direction
        max_window = max(1, int(self.capacity * 0.9))
        new_window = min(max_window, max(1, self.window_capacity + direction * self._step))
        if new_window != self.window_capacity:
            self._resize(new_window)
            self.adaptations += 1
            self.window_history.append((self.hits + self.misses, self.window_capacity))
        else:
            # Chạm biên: đừng để bước nhảy phình trong lúc đứng yên,
            # kẻo pha workload sau nhảy vọt ngay mẫu đầu tiên.
            self._step = max(1, self.capacity // 32)

    def _resize(self, new_window: int) -> None:
        """Đổi kích thước window, cân bằng lại các đoạn, không mất key oan.

        Window thu hẹp: key LRU của window đi qua admission như thường
        (đấu tần suất với nạn nhân probation). Window mở rộng: main
        thừa chỗ thì đẩy LRU của probation trước, protected sau, nạn
        nhân vào ghost list để tín hiệu hối tiếc vẫn đo được.
        """
        self.window_capacity = new_window
        main = self.capacity - new_window
        self.probation_capacity = max(1, round(main * 0.2)) if main else 0
        self.protected_capacity = main - self.probation_capacity
        while len(self._window) > self.window_capacity:
            candidate, _ = self._window.popitem(last=False)
            self._admit(candidate)
        while len(self._protected) > self.protected_capacity:
            demoted, _ = self._protected.popitem(last=False)
            self._probation[demoted] = None
        while len(self._probation) > self.probation_capacity:
            victim, _ = self._probation.popitem(last=False)
            self._on_evict_main(victim)


class ARCCache(_Base):
    """ARC — Adaptive Replacement Cache (Megiddo & Modha, FAST 2003).

    Tổ tiên của mọi cơ chế "ghost list" trong file này: ARC giữ hai danh
    sách LRU thật — ``T1`` cho key mới thấy một lần (recency) và ``T2``
    cho key đã thấy từ hai lần (frequency) — cộng hai *ghost list*
    ``B1``/``B2`` chỉ giữ key (không giữ dữ liệu) của phần tử vừa bị đẩy
    khỏi T1/T2. Tham số ``p`` là kích thước mục tiêu của T1; nó tự dịch
    chuyển theo bằng chứng hối tiếc: key trong B1 quay lại nghĩa là T1
    bị cắt quá tay (tăng ``p``), key trong B2 quay lại nghĩa là T2 bị
    cắt quá tay (giảm ``p``). Bước dịch tỉ lệ nghịch với kích thước
    ghost list phía bên kia, đúng công thức bài báo gốc:
    ``delta = max(1, |B2|/|B1|)`` (và đối xứng).

    Khác W-TinyLFU ở triết lý: ARC không có admission policy — mọi key
    miss đều vào T1, key scan dùng-một-lần vẫn chiếm chỗ thật, chỉ là
    bị đẩy nhanh vì ``p`` co lại khi chúng không quay lại. Benchmark
    ``bench_arc.py`` đặt hai triết lý cạnh nhau trên cùng trace, gồm cả
    trace đổi pha nơi bản adaptive ở v0.7.0 thắng mọi tỉ lệ cố định.

    Bất biến (kiểm trong test): ``|T1|+|T2| <= capacity``,
    ``|T1|+|B1| <= capacity``, tổng bốn danh sách ``<= 2*capacity``,
    bốn danh sách rời nhau, ``0 <= p <= capacity``.
    """

    def __init__(self, capacity: int) -> None:
        super().__init__(capacity)
        self._t1: "OrderedDict[Key, None]" = OrderedDict()  # LRU -> MRU
        self._t2: "OrderedDict[Key, None]" = OrderedDict()
        self._b1: "OrderedDict[Key, None]" = OrderedDict()
        self._b2: "OrderedDict[Key, None]" = OrderedDict()
        self.p = 0.0  # kích thước mục tiêu của T1, tự thích ứng
        self.ghost_hits_b1 = 0
        self.ghost_hits_b2 = 0
        self.p_history: list[tuple[int, float]] = [(0, 0.0)]

    def __len__(self) -> int:
        return len(self._t1) + len(self._t2)

    def __contains__(self, key: Key) -> bool:
        return key in self._t1 or key in self._t2

    @property
    def t1_size(self) -> int:
        return len(self._t1)

    @property
    def t2_size(self) -> int:
        return len(self._t2)

    def _replace(self, key: Key) -> None:
        """Đẩy một phần tử thật sang ghost list theo phía ``p`` chỉ định."""
        if self._t1 and (
            (key in self._b2 and len(self._t1) == self.p) or len(self._t1) > self.p
        ):
            victim, _ = self._t1.popitem(last=False)
            self._b1[victim] = None
        elif self._t2:
            victim, _ = self._t2.popitem(last=False)
            self._b2[victim] = None
        elif self._t1:  # T2 rỗng nhưng vẫn phải nhường chỗ
            victim, _ = self._t1.popitem(last=False)
            self._b1[victim] = None

    def access(self, key: Key) -> bool:
        c = self.capacity
        # Ca 1: hit thật — key chứng minh được dùng lại, thăng lên T2.
        if key in self._t1 or key in self._t2:
            self._t1.pop(key, None)
            self._t2[key] = None
            self._t2.move_to_end(key)
            self.hits += 1
            return True
        self.misses += 1
        # Ca 2: ghost hit B1 — T1 bị cắt quá tay, nới mục tiêu T1.
        if key in self._b1:
            self.ghost_hits_b1 += 1
            delta = max(1.0, len(self._b2) / len(self._b1))
            self.p = min(float(c), self.p + delta)
            self._replace(key)
            del self._b1[key]
            self._t2[key] = None
            self.p_history.append((self.hits + self.misses, self.p))
            return False
        # Ca 3: ghost hit B2 — T2 bị cắt quá tay, thu mục tiêu T1.
        if key in self._b2:
            self.ghost_hits_b2 += 1
            delta = max(1.0, len(self._b1) / len(self._b2))
            self.p = max(0.0, self.p - delta)
            self._replace(key)
            del self._b2[key]
            self._t2[key] = None
            self.p_history.append((self.hits + self.misses, self.p))
            return False
        # Ca 4: key hoàn toàn mới.
        l1 = len(self._t1) + len(self._b1)
        total = l1 + len(self._t2) + len(self._b2)
        if l1 == c:
            if len(self._t1) < c:
                self._b1.popitem(last=False)  # quên ghost cũ nhất của B1
                self._replace(key)
            else:
                self._t1.popitem(last=False)  # T1 chiếm hết: đẩy thẳng, không ghost
        elif l1 < c and total >= c:
            if total == 2 * c:
                self._b2.popitem(last=False)
            self._replace(key)
        self._t1[key] = None
        return False


class LIRSCache(_Base):
    """LIRS — Low Inter-reference Recency Set (Jiang & Zhang, SIGMETRICS 2002).

    Ý tưởng cốt lõi khác hẳn LRU/ARC: đừng đo "lâu rồi chưa dùng"
    (recency) mà đo *khoảng cách giữa hai lần dùng liên tiếp* tính bằng
    số key phân biệt chen giữa (inter-reference recency, IRR). Key nào
    quay lại sau một khoảng IRR ngắn thì gần như chắc chắn sẽ quay lại
    nữa — giữ nó gần như vĩnh viễn. Cache chia hai tầng cố định:

    - **LIR** (~99% dung lượng): key IRR thấp, gần như không bao giờ bị
      đẩy thẳng ra ngoài; chỉ bị *giáng* xuống HIR khi một key khác
      chứng minh IRR thấp hơn.
    - **HIR** (~1%): key IRR cao/mới, quay vòng LRU trong hàng ``Q``;
      đây là nơi duy nhất xảy ra eviction thật.

    Cơ chế đo IRR là một *stack lịch sử* ``S`` (MRU ở đỉnh) chứa mọi
    key LIR, một số key HIR còn resident, và cả key HIR đã bị đẩy ra
    (ghost — chỉ giữ tên). Vị trí trong ``S`` chính là IRR gần nhất:
    key HIR/ghost được truy cập lại khi còn nằm trong ``S`` nghĩa là
    IRR của nó nhỏ hơn độ sâu stack, nên nó được *thăng* lên LIR, và
    key LIR ở đáy ``S`` (IRR lớn nhất trong đám LIR) bị giáng xuống
    HIR. ``S`` luôn được *prune* để đáy là LIR: HIR/ghost trượt xuống
    đáy thì bị quên hẳn (đó là lúc IRR của chúng bị coi là vô hạn).

    Khác ARC ở chỗ tỉ lệ LIR/HIR cố định (không tự chỉnh) và không có
    admission policy kiểu W-TinyLFU — nhưng ghost trong ``S`` đóng vai
    trò "bằng chứng quay lại" giống hệt ghost list của ARC. Benchmark
    ``bench_lirs.py`` đặt LIRS cạnh ARC/W-TinyLFU/adaptive trên cùng
    trace, gồm cả loop nơi ARC mù hoàn toàn (0%) còn W-TinyLFU đạt
    79,25% nhờ admission.

    Bất biến (kiểm trong test): ``lir_size <= lir_capacity``,
    ``hir_size <= hir_capacity``, tổng resident ``<= capacity``, đáy
    stack ``S`` luôn là LIR (hoặc stack rỗng), LIR không nằm trong
    ``Q``, ghost không nằm trong ``Q``.
    """

    def __init__(
        self,
        capacity: int,
        lir_ratio: float = 0.99,
        stack_limit: int | None = None,
    ) -> None:
        super().__init__(capacity)
        if not 0.0 < lir_ratio < 1.0:
            raise ValueError("lir_ratio phải nằm trong (0, 1)")
        if stack_limit is not None and stack_limit < 1:
            raise ValueError("stack_limit phải >= 1 hoặc None (không chặn)")
        # v0.18.0: chặn độ sâu stack S. Bản gốc để S phình không giới
        # hạn (đo được 20.266 mục ở capacity 128 trên trace scan —
        # metadata không còn O(capacity)). Khi |S| vượt stack_limit,
        # cắt từ đáy: HIR/ghost bị quên hẳn, còn LIR ở đáy chuyển
        # thành "LIR mồ côi" — vẫn resident, vẫn hit, nhưng tạm rời
        # stack lịch sử cho tới lần truy cập kế (lúc đó nó vào lại
        # đỉnh S). Tổng metadata <= stack_limit + lir_capacity.
        self.stack_limit = stack_limit
        if capacity == 1:
            self.lir_capacity = 1
            self.hir_capacity = 0
        else:
            self.lir_capacity = min(
                capacity - 1, max(1, int(capacity * lir_ratio))
            )
            self.hir_capacity = capacity - self.lir_capacity
        # Stack S: đáy (LRU) -> đỉnh (MRU); giá trị là trạng thái key.
        self._s: "OrderedDict[Key, str]" = OrderedDict()
        # Hàng Q: key HIR resident, LRU -> MRU; eviction thật chỉ ở đây.
        self._q: "OrderedDict[Key, None]" = OrderedDict()
        self._lir_count = 0
        # LIR resident nhưng đã bị cắt khỏi S bởi stack_limit (chỉ có
        # khi stack_limit không phải None); thứ tự mồ côi cũ -> mới.
        self._orphan_lir: "OrderedDict[Key, None]" = OrderedDict()
        self.promotions = 0   # HIR/ghost -> LIR
        self.demotions = 0    # LIR đáy stack -> HIR
        self.ghost_hits = 0   # miss nhưng key còn là ghost trong S
        self.pruned = 0       # HIR/ghost bị quên ở đáy S
        self.capped_orphans = 0    # LIR bị cắt khỏi S thành mồ côi
        self.capped_forgotten = 0  # HIR/ghost bị quên do chặn stack
        self.peak_stack_size = 0   # |S| lớn nhất sau mỗi access

    def __len__(self) -> int:
        return self._lir_count + len(self._q)

    def __contains__(self, key: Key) -> bool:
        return (
            self._s.get(key) == "LIR"
            or key in self._orphan_lir
            or key in self._q
        )

    @property
    def lir_size(self) -> int:
        return self._lir_count

    @property
    def hir_size(self) -> int:
        return len(self._q)

    @property
    def stack_size(self) -> int:
        return len(self._s)

    @property
    def ghost_size(self) -> int:
        return sum(1 for st in self._s.values() if st == "GHOST")

    @property
    def orphan_lir_size(self) -> int:
        return len(self._orphan_lir)

    @property
    def metadata_size(self) -> int:
        """Số mục metadata lịch sử: stack S + LIR mồ côi.

        Không chặn: phình theo trace (20.266 ở capacity 128, trace
        scan). Có chặn: <= stack_limit + lir_capacity, tức O(capacity)
        khi stack_limit là bội số cố định của capacity.
        """
        return len(self._s) + len(self._orphan_lir)

    def _enforce_stack_limit(self) -> None:
        if self.stack_limit is None:
            return
        while len(self._s) > self.stack_limit:
            bottom_key, bottom_state = next(iter(self._s.items()))
            del self._s[bottom_key]
            if bottom_state == "LIR":
                self._orphan_lir[bottom_key] = None
                self.capped_orphans += 1
            else:
                self.capped_forgotten += 1

    def _prune(self) -> None:
        """Cắt đáy S cho tới khi đáy là LIR (HIR resident vẫn ở trong Q)."""
        while self._s:
            bottom_key, bottom_state = next(iter(self._s.items()))
            if bottom_state == "LIR":
                break
            del self._s[bottom_key]
            self.pruned += 1

    def _evict_hir(self) -> None:
        """Đẩy key HIR LRU nhất khỏi Q; còn trong S thì thành ghost."""
        victim, _ = self._q.popitem(last=False)
        if victim in self._s:
            self._s[victim] = "GHOST"

    def _promote(self, key: Key) -> None:
        """Thăng key (HIR resident hoặc ghost, đang trong S) lên LIR.

        Key LIR ở đáy S bị giáng xuống HIR (vào MRU của Q, rời S) để
        giữ nguyên số lượng LIR; sau đó prune lại đáy.
        """
        self._q.pop(key, None)
        self._orphan_lir.pop(key, None)
        self._s[key] = "LIR"
        self._s.move_to_end(key)
        self._lir_count += 1
        self.promotions += 1
        if self._lir_count > self.lir_capacity:
            # Giáng LIR "lạnh" nhất: LIR ở đáy S nhất; nếu S không còn
            # LIR nào (mọi LIR đều mồ côi do chặn stack) thì giáng
            # LIR mồ côi lâu nhất.
            victim = None
            for cand, cand_state in self._s.items():
                if cand_state == "LIR":
                    victim = cand
                    break
            if victim is not None:
                del self._s[victim]
            else:
                victim, _ = self._orphan_lir.popitem(last=False)
            self._q[victim] = None
            self._lir_count -= 1
            self.demotions += 1
        self._prune()

    def access(self, key: Key) -> bool:
        hit = self._access(key)
        self._enforce_stack_limit()
        if len(self._s) > self.peak_stack_size:
            self.peak_stack_size = len(self._s)
        return hit

    def _access(self, key: Key) -> bool:
        if key in self._orphan_lir:
            # LIR mồ côi được dùng lại: hit, và vào lại đỉnh S để
            # tiếp tục đo IRR (một LIR khác ở đáy có thể thành mồ côi
            # khi _enforce_stack_limit chạy ngay sau).
            self.hits += 1
            del self._orphan_lir[key]
            self._s[key] = "LIR"
            return True
        state = self._s.get(key)
        if state == "LIR":
            self.hits += 1
            was_bottom = next(iter(self._s)) == key
            self._s.move_to_end(key)
            if was_bottom:
                self._prune()
            return True
        if key in self._q:  # HIR resident
            self.hits += 1
            if state == "HIR":
                # Quay lại khi còn trong S -> IRR ngắn -> thăng LIR.
                self._promote(key)
            else:
                # Không còn trong S: IRR dài, chỉ làm mới vị trí Q
                # và đưa lại vào đỉnh S để đo IRR lần tới.
                self._q.move_to_end(key)
                self._s[key] = "HIR"
            return True
        self.misses += 1
        if state == "GHOST":
            # Bị đẩy khỏi Q nhưng quay lại khi còn trong S: IRR vẫn
            # ngắn hơn độ sâu stack -> nạp lại thẳng lên LIR. Cần một
            # chỗ resident: đẩy HIR LRU nhất khỏi Q trước.
            self.ghost_hits += 1
            if len(self) >= self.capacity and self._q:
                self._evict_hir()
            self._promote(key)
            return False
        # Key hoàn toàn mới (hoặc đã bị prune quên hẳn).
        if self._lir_count < self.lir_capacity:
            # Giai đoạn lấp đầy: chưa đủ LIR thì key mới vào thẳng LIR.
            self._s[key] = "LIR"
            self._lir_count += 1
            return False
        if self.hir_capacity == 0:  # capacity == 1: thoái hóa thành LRU
            if self._s:
                bottom_key, _ = next(iter(self._s.items()))
                del self._s[bottom_key]
            else:
                self._orphan_lir.popitem(last=False)
            self._lir_count -= 1
            self._s[key] = "LIR"
            self._lir_count += 1
            return False
        if len(self._q) >= self.hir_capacity:
            self._evict_hir()
        self._q[key] = None
        self._s[key] = "HIR"
        return False
