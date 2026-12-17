"""Mô phỏng bộ nhớ ngữ cảnh phân tầng kiểu SpillKV (arXiv:2612.24831).

Đây là mô phỏng cơ chế bằng Python thuần, KHÔNG tái lập mô hình/paper gốc:
một dòng "fact" (khóa -> giá trị, giá trị bị ghi đè theo thời gian) chảy qua
bốn tầng bộ nhớ:

- **L0** — các segment gần nhất, giữ nguyên văn trên GPU (cửa sổ trượt).
- **L1** — tóm tắt hồi quy dung lượng cố định: mỗi fact rời L0 tranh một
  slot theo độ nổi bật (salience); slot giữ (khóa, giá trị) của fact thắng.
  Fact mới của cùng khóa chỉ thay slot cũ nếu nổi bật ít nhất bằng — nên
  một bản cập nhật "lặng lẽ" có thể thua slot cũ và tóm tắt trả lời *cũ*
  (stale), đúng kiểu lỗi "mờ" mà cơ chế nhận biết của SpillKV nhắm tới.
- **L2** — một số segment nguyên văn được chọn giữ lại trên GPU theo chính
  sách (nổi bật / gần đây / ngẫu nhiên / FIFO).
- **L3** — toàn văn ở host: luôn đúng và đầy đủ, nhưng đọc lại một segment
  tốn một lượt fetch (token nạp lại + round-trip). Hệ thống chỉ fetch khi
  nó *nhận biết* câu trả lời trên GPU thiếu/cũ — tham số ``awareness`` là
  xác suất nhận biết đúng; ``false_fetch`` là xác suất fetch thừa khi câu
  trả lời trên GPU đã đúng.

Bất biến trung tâm: token trên GPU (L0 + L1 + L2) bị chặn bởi cấu hình,
không tăng theo độ dài dòng; cái giá phải trả nằm ở recall khi không fetch
và số lượt fetch L3 khi có fetch. Baseline đối chứng: cửa sổ trượt thuần
(chỉ L0), tóm tắt thuần (L0+L1), và ngữ cảnh đầy đủ (GPU tăng tuyến tính,
recall tuyệt đối, không fetch).

Giả định mô phỏng ghi rõ: salience của fact biết trước khi nén (ngoài đời
là tín hiệu học được), L3 có index khóa -> segment của lần xuất hiện mới
nhất nên fetch một segment là đủ, và awareness là một xác suất độc lập cho
mỗi truy vấn cần fetch.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field

__all__ = [
    "MemoryFact",
    "QueryResult",
    "TieredMemory",
    "generate_stream",
    "latest_truth",
    "run_queries",
]

_L2_POLICIES = ("salience", "recency", "random", "fifo")


@dataclass(frozen=True)
class MemoryFact:
    """Một fact trong dòng: ``key`` nhận ``value`` tại ``segment``.

    ``salience`` trong [0, 1]: độ nổi bật dùng để tranh slot tóm tắt L1 và
    segment L2. Giá trị mới nhất của một khóa là đáp án đúng duy nhất.
    """

    key: int
    value: int
    segment: int
    salience: float
    position: int = 0  # thứ tự toàn cục, phân biệt hai fact cùng segment


@dataclass(frozen=True)
class QueryResult:
    """Kết quả một truy vấn: giá trị trả về (None nếu không biết), tầng
    nguồn (``l0``/``l2``/``l1``/``l3``/``miss``), có fetch L3 hay không,
    và số token nạp lại từ L3."""

    value: int | None
    source: str
    fetched: bool
    tokens_reloaded: int


@dataclass
class TieredMemory:
    """Bộ nhớ bốn tầng L0/L1/L2 (GPU, dung lượng cố định) + L3 (host).

    ``segment_tokens`` là chi phí token của một segment nguyên văn;
    ``l1_slots`` slot tóm tắt mỗi slot tốn ``slot_tokens``. Đặt
    ``l1_slots=0`` và ``l2_segments=0`` được cửa sổ trượt thuần;
    ``l2_segments=0, awareness=0`` được tóm tắt thuần không fetch.
    """

    l0_segments: int = 4
    l1_slots: int = 128
    l2_segments: int = 16
    segment_tokens: int = 128
    slot_tokens: int = 8
    l2_policy: str = "salience"
    awareness: float = 1.0
    false_fetch: float = 0.0
    seed: int = 0

    _l0: list[list[MemoryFact]] = field(default_factory=list, init=False)
    _l1: dict[int, MemoryFact] = field(default_factory=dict, init=False)
    _l2: dict[int, list[MemoryFact]] = field(default_factory=dict, init=False)
    _l3: dict[int, list[MemoryFact]] = field(default_factory=dict, init=False)
    _latest_at: dict[int, tuple[int, int]] = field(default_factory=dict, init=False)
    _rng: random.Random = field(init=False)
    segments_seen: int = field(default=0, init=False)
    fetches: int = field(default=0, init=False)
    tokens_reloaded: int = field(default=0, init=False)

    def __post_init__(self) -> None:
        if self.l0_segments < 0 or self.l1_slots < 0 or self.l2_segments < 0:
            raise ValueError("dung lượng tầng không được âm")
        if self.segment_tokens <= 0 or self.slot_tokens <= 0:
            raise ValueError("chi phí token phải dương")
        if self.l2_policy not in _L2_POLICIES:
            raise ValueError(f"l2_policy phải thuộc {_L2_POLICIES}")
        if not 0.0 <= self.awareness <= 1.0:
            raise ValueError("awareness phải trong [0, 1]")
        if not 0.0 <= self.false_fetch <= 1.0:
            raise ValueError("false_fetch phải trong [0, 1]")
        self._rng = random.Random(self.seed)

    # -- nạp dòng ---------------------------------------------------------

    def ingest(self, segment: list[MemoryFact]) -> None:
        """Nạp một segment: vào L3 (host) và L0; segment bị đẩy khỏi L0
        được nén vào L1 và tranh chỗ L2."""
        if not segment:
            return
        seg_id = segment[0].segment
        self._l3[seg_id] = list(segment)
        for fact in segment:
            self._latest_at[fact.key] = (seg_id, fact.position)
        self.segments_seen += 1
        if self.l0_segments == 0:
            self._evict_from_l0(segment)
            return
        self._l0.append(list(segment))
        while len(self._l0) > self.l0_segments:
            self._evict_from_l0(self._l0.pop(0))

    def _evict_from_l0(self, segment: list[MemoryFact]) -> None:
        self._compress_to_l1(segment)
        self._offer_to_l2(segment)

    def _compress_to_l1(self, segment: list[MemoryFact]) -> None:
        if self.l1_slots == 0:
            return
        for fact in segment:
            current = self._l1.get(fact.key)
            if current is not None:
                # Cập nhật lặng lẽ (kém nổi bật hơn slot cũ) thua: slot giữ
                # giá trị cũ -> nguồn stale. Cập nhật nổi bật bằng/hơn thắng.
                if fact.salience >= current.salience:
                    self._l1[fact.key] = fact
                continue
            if len(self._l1) < self.l1_slots:
                self._l1[fact.key] = fact
                continue
            weakest_key = min(self._l1, key=lambda k: self._l1[k].salience)
            if fact.salience > self._l1[weakest_key].salience:
                del self._l1[weakest_key]
                self._l1[fact.key] = fact

    def _offer_to_l2(self, segment: list[MemoryFact]) -> None:
        if self.l2_segments == 0:
            return
        seg_id = segment[0].segment
        if len(self._l2) < self.l2_segments:
            self._l2[seg_id] = list(segment)
            return
        if self.l2_policy == "fifo":
            return  # giữ các segment đầu tiên, không nhận thêm
        if self.l2_policy == "recency":
            del self._l2[min(self._l2)]
            self._l2[seg_id] = list(segment)
            return
        if self.l2_policy == "random":
            # Reservoir sampling: segment thứ t vào với xác suất B/t.
            t = self.segments_seen
            if self._rng.random() < self.l2_segments / max(t, 1):
                victim = self._rng.choice(list(self._l2))
                del self._l2[victim]
                self._l2[seg_id] = list(segment)
            return
        # salience: điểm segment = salience lớn nhất trong segment
        score = max(f.salience for f in segment)
        weakest_id = min(
            self._l2, key=lambda s: max(f.salience for f in self._l2[s])
        )
        if score > max(f.salience for f in self._l2[weakest_id]):
            del self._l2[weakest_id]
            self._l2[seg_id] = list(segment)

    # -- truy vấn ---------------------------------------------------------

    @property
    def gpu_tokens(self) -> int:
        """Token đang giữ trên GPU: L0 + L1 + L2. Bị chặn bởi cấu hình,
        không phụ thuộc độ dài dòng đã nạp."""
        return (
            len(self._l0) * self.segment_tokens
            + len(self._l1) * self.slot_tokens
            + len(self._l2) * self.segment_tokens
        )

    @property
    def gpu_token_bound(self) -> int:
        """Trần token GPU theo cấu hình (bất biến O(1) theo độ dài dòng)."""
        return (
            self.l0_segments * self.segment_tokens
            + self.l1_slots * self.slot_tokens
            + self.l2_segments * self.segment_tokens
        )

    def _gpu_answer(self, key: int) -> tuple[int | None, str, tuple[int, int]]:
        """Đáp án tốt nhất trên GPU kèm segment của fact nguồn (-1 nếu miss).

        Ưu tiên fact mới nhất trong số các tầng giữ nguyên văn/tóm tắt —
        nhưng hệ thống không biết có bản mới hơn đã tràn xuống L3 hay không.
        """
        best: MemoryFact | None = None
        source = "miss"
        for seg in self._l0:
            for fact in seg:
                if fact.key == key and (best is None or (fact.segment, fact.position) >= (best.segment, best.position)):
                    best, source = fact, "l0"
        for seg in self._l2.values():
            for fact in seg:
                if fact.key == key and (best is None or (fact.segment, fact.position) >= (best.segment, best.position)):
                    best, source = fact, "l2"
        fact = self._l1.get(key)
        if fact is not None and (
            best is None
            or (fact.segment, fact.position) > (best.segment, best.position)
        ):
            best, source = fact, "l1"
        if best is None:
            return None, "miss", (-1, -1)
        return best.value, source, (best.segment, best.position)

    def query(self, key: int) -> QueryResult:
        """Trả lời giá trị hiện tại của ``key``.

        Nếu đáp án GPU thiếu hoặc cũ hơn lần xuất hiện mới nhất (đã tràn
        xuống L3), hệ thống fetch segment chứa bản mới nhất từ L3 với xác
        suất ``awareness``; không nhận biết thì trả đáp án GPU (miss/stale).
        Nếu đáp án GPU đã đúng, fetch thừa xảy ra với xác suất
        ``false_fetch``.
        """
        value, source, source_at = self._gpu_answer(key)
        latest = self._latest_at.get(key)
        needs_fetch = latest is not None and source_at < latest
        if needs_fetch:
            if self._rng.random() < self.awareness:
                return self._fetch(key)
            return QueryResult(value, source, False, 0)
        if latest is not None and self._rng.random() < self.false_fetch:
            return self._fetch(key)
        return QueryResult(value, source, False, 0)

    def _fetch(self, key: int) -> QueryResult:
        seg_id = self._latest_at[key][0]
        value = None
        best_position = -1
        for fact in self._l3[seg_id]:
            if fact.key == key and fact.position >= best_position:
                value, best_position = fact.value, fact.position
        self.fetches += 1
        self.tokens_reloaded += self.segment_tokens
        return QueryResult(value, "l3", True, self.segment_tokens)


def latest_truth(segments: list[list[MemoryFact]]) -> dict[int, MemoryFact]:
    """Oracle: fact mới nhất của mỗi khóa trên toàn dòng (đáp án đúng)."""
    truth: dict[int, MemoryFact] = {}
    for segment in segments:
        for fact in segment:
            truth[fact.key] = fact
    return truth


def generate_stream(
    n_segments: int,
    facts_per_segment: int = 8,
    keys_per_epoch: int = 60,
    epoch_segments: int = 50,
    seed: int = 0,
    rare_fraction: float = 0.20,
    global_fraction: float = 0.15,
    quiet_update_fraction: float = 0.05,
) -> list[list[MemoryFact]]:
    """Sinh dòng fact tổng hợp theo epoch (chủ đề dịch chuyển).

    Mỗi epoch có một pool khóa riêng với salience cố định theo khóa; fact
    trong epoch lấy từ pool hiện tại (khóa nổi bật xuất hiện thường hơn),
    một phần là khóa toàn cục Zipf luôn tái xuất hiện, một phần là khóa
    hiếm xuất hiện đúng một lần (salience thấp), và một phần là *cập nhật
    lặng lẽ*: khóa của epoch cũ nhận giá trị mới với salience rất thấp —
    nguồn stale cho tóm tắt L1/segment L2 giữ bản cũ. Giá trị = vị trí
    toàn cục nên đáp án cũ luôn phân biệt được với đáp án đúng.
    """
    rng = random.Random(seed)
    n_global = 50
    global_weights = [1.0 / (rank + 1) for rank in range(n_global)]
    epoch_salience: dict[int, float] = {}
    epoch_keys: dict[int, list[int]] = {}
    past_epoch_keys: list[int] = []
    segments: list[list[MemoryFact]] = []
    position = 0
    next_rare_key = 10_000_000
    for seg_id in range(n_segments):
        epoch = seg_id // epoch_segments
        if epoch not in epoch_keys:
            keys = [1000 + epoch * 1000 + i for i in range(keys_per_epoch)]
            epoch_keys[epoch] = keys
            for key in keys:
                epoch_salience[key] = rng.random() ** 2
            if epoch > 0:
                past_epoch_keys.extend(epoch_keys[epoch - 1])
        pool = epoch_keys[epoch]
        pool_weights = [0.05 + epoch_salience[k] for k in pool]
        segment: list[MemoryFact] = []
        for _ in range(facts_per_segment):
            roll = rng.random()
            if roll < rare_fraction:
                key = next_rare_key
                next_rare_key += 1
                salience = rng.uniform(0.0, 0.05)
            elif roll < rare_fraction + global_fraction:
                key = rng.choices(range(n_global), weights=global_weights)[0]
                salience = 1.0 / (key + 1)
            elif (
                roll < rare_fraction + global_fraction + quiet_update_fraction
                and past_epoch_keys
            ):
                key = rng.choice(past_epoch_keys)
                salience = rng.uniform(0.0, 0.02)
            else:
                key = rng.choices(pool, weights=pool_weights)[0]
                salience = epoch_salience[key]
            segment.append(MemoryFact(key, position, seg_id, salience, position))
            position += 1
        segments.append(segment)
    return segments


def run_queries(
    memory: TieredMemory,
    keys: list[int],
    truth: dict[int, MemoryFact],
) -> dict[str, float]:
    """Chạy một loạt truy vấn, trả exact-recall, tỉ lệ stale (có đáp án
    nhưng sai), tỉ lệ miss, fetch/truy vấn và token nạp lại/truy vấn."""
    exact = stale = miss = 0
    fetches_before = memory.fetches
    tokens_before = memory.tokens_reloaded
    for key in keys:
        result = memory.query(key)
        expected = truth[key].value if key in truth else None
        if result.value is None:
            miss += 1
        elif result.value == expected:
            exact += 1
        else:
            stale += 1
    n = max(len(keys), 1)
    return {
        "exact": exact / n,
        "stale": stale / n,
        "miss": miss / n,
        "fetches_per_query": (memory.fetches - fetches_before) / n,
        "tokens_per_query": (memory.tokens_reloaded - tokens_before) / n,
    }
