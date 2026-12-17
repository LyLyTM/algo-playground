"""Cache expert MoE ngoài bộ nhớ nhanh: chính sách giữ expert + prefetch.

Tiếp nối v0.36 (định tuyến): router đã chọn top-k expert cho mỗi token,
nhưng trên máy biên toàn bộ expert không vừa VRAM/RAM — expert nằm trên
SSD, chỉ một phần ``capacity`` expert được giữ ở tầng nhanh. Mỗi bước
(token, một lớp MoE) cần đúng k expert; expert không có trong cache phải
nạp từ SSD và bước đó *đứng chờ* (stall) trong lúc nạp. Đây là bài toán
llama.cpp v1.2.0 nhắm tới bằng MoE cache + direct I/O pipeline (ghi nhận
2026-12-16), và là mặt còn lại của định tuyến: cân bằng tải trên giấy
không nói gì về việc expert được chọn có đang nằm trong bộ nhớ hay không.

Ba họ trace, vì kết luận phụ thuộc hoàn toàn vào hình dạng truy cập:

- ``make_popularity_trace``: expert có độ phổ biến Zipf, token độc lập;
  tùy chọn xoay phân phối giữa chừng (phase shift — chủ đề hội thoại đổi).
- ``make_locality_trace``: chủ đề ẩn bền theo thời gian (topic Markov),
  mỗi chủ đề có k expert nhà; nhiễu thay expert nhà bằng expert ngẫu
  nhiên. Đây là trace mà prefetch có cơ hội thắng.
- ``make_loop_trace``: chu trình đều qua một working set — kẻ thù kinh
  điển của LRU.

Chính sách giữ expert (``simulate_cache``): ``lru``, ``fifo``, ``lfu``
(đếm tần suất toàn lịch sử), ``lfu_aging`` (chia đôi bộ đếm định kỳ),
``static_oracle`` (ghim top-capacity theo tần suất toàn trace — trần của
ghim tĩnh, nạp sẵn), ``static_profile`` (ghim theo đoạn đầu trace, như
profile lúc khởi động rồi không đổi nữa) và ``belady`` (đuổi expert dùng
lại xa nhất trong tương lai — trần của mọi chính sách *nạp theo nhu cầu*,
tức miss bắt buộc chèn vào cache; chính sách từ chối nạp như ghim tĩnh
có thể vượt Belady trên loop, vì không nạp cũng là một quyết định).

Prefetch (``simulate_prefetch``): trong lúc tính bước t, nạp trước expert
dự đoán cho bước t+lookahead. Nạp một expert tốn ``load_ms``; nếu thời
gian tính của các bước trung gian không đủ che, phần còn lại vẫn thành
stall — prefetch một bước phía trước vô ích khi load chậm hơn compute
nhiều lần, phải nhìn xa ``ceil(load_ms/compute_ms)`` bước và dự đoán càng
xa càng sai. Bộ dự đoán: ``oracle`` (biết tương lai thật — trần),
``markov`` (học chuyển đổi expert -> expert online: điểm dự đoán là tổng
số lần expert ứng viên xuất hiện ngay sau các expert hiện tại, lặp lại
cho lookahead > 1), ``popularity`` (luôn đoán expert hay dùng nhất tính tới
hiện tại). Expert nạp trước nằm ở buffer riêng (``buffer_size``) hoặc
thẳng vào cache chính (``into_cache=True``, chiếm chỗ và có thể đuổi
expert sắp dùng — ô nhiễm cache). Đếm riêng prefetch hữu ích / lãng phí:
prefetch không giảm byte nạp, nó chỉ dời thời điểm nạp; đoán sai còn
tăng byte.

Mô hình thời gian cố ý đơn giản và ghi rõ: các miss trong một bước nạp
tuần tự (băng thông chia sẻ), stall cộng dồn, thời điểm nhu cầu của bước
t là t*compute_ms (stall không dời lịch các bước sau — xấp xỉ lạc quan
cho prefetch). ``batch_trace`` gộp B token thành một bước hợp expert để
đo đánh đổi batch: hợp càng lớn càng chạm nhiều expert mỗi bước nhưng
chi phí nạp chia cho nhiều token hơn.
"""

from __future__ import annotations

import math
import random
from collections import Counter, OrderedDict
from dataclasses import dataclass

Trace = tuple[tuple[int, ...], ...]


@dataclass(frozen=True)
class CacheStats:
    """Kết quả một lần mô phỏng cache/prefetch."""

    accesses: int
    hits: int
    misses: int
    loads: int  # nạp theo nhu cầu (demand) + nạp trước, kể cả lãng phí
    evictions: int
    prefetches: int = 0
    useful_prefetches: int = 0
    wasted_prefetches: int = 0
    stall_ms: float = 0.0
    compute_ms: float = 0.0

    @property
    def hit_rate(self) -> float:
        return self.hits / self.accesses if self.accesses else 0.0

    @property
    def total_ms(self) -> float:
        return self.compute_ms + self.stall_ms


def _zipf_weights(n: int, exponent: float) -> list[float]:
    return [1.0 / (i + 1) ** exponent for i in range(n)]


def _sample_distinct(rng: random.Random, weights: list[float], k: int) -> tuple[int, ...]:
    """Lấy k chỉ số phân biệt theo trọng số, không hoàn lại."""
    pool = list(range(len(weights)))
    w = list(weights)
    out = []
    for _ in range(k):
        total = sum(w)
        r = rng.random() * total
        acc = 0.0
        for i, wi in enumerate(w):
            acc += wi
            if r <= acc:
                out.append(pool.pop(i))
                w.pop(i)
                break
    return tuple(sorted(out))


def make_popularity_trace(
    steps: int = 20000,
    experts: int = 64,
    k: int = 2,
    zipf: float = 1.0,
    seed: int = 1,
    shift_at: float | None = None,
    shift_rotate: int = 32,
) -> Trace:
    """Token độc lập, expert phổ biến theo Zipf; tùy chọn xoay hạng giữa chừng.

    ``shift_at`` là tỉ lệ bước tại đó thứ hạng phổ biến xoay ``shift_rotate``
    vị trí (expert nóng nhất thành nguội và ngược lại) — mô hình đổi chủ đề.
    """
    rng = random.Random(seed)
    weights = _zipf_weights(experts, zipf)
    trace = []
    for t in range(steps):
        if shift_at is not None and t >= shift_at * steps:
            cur = [0.0] * experts
            for rank, expert in enumerate(
                (i + shift_rotate) % experts for i in range(experts)
            ):
                cur[expert] = weights[rank]
            trace.append(_sample_distinct(rng, cur, k))
        else:
            trace.append(_sample_distinct(rng, weights, k))
    return tuple(trace)


def make_locality_trace(
    steps: int = 20000,
    experts: int = 64,
    k: int = 2,
    topics: int = 16,
    stay: float = 0.9,
    noise: float = 0.05,
    zipf: float = 0.8,
    seed: int = 1,
) -> Trace:
    """Chủ đề ẩn bền: mỗi chủ đề có k expert nhà, chủ đề giữ nguyên với
    xác suất ``stay`` mỗi bước, đổi thì chọn chủ đề mới theo Zipf. Mỗi
    expert nhà bị thay bằng expert ngẫu nhiên với xác suất ``noise``."""
    rng = random.Random(seed)
    homes = [
        tuple(sorted({(topic * k + j) % experts for j in range(k)}))
        for topic in range(topics)
    ]
    topic_weights = _zipf_weights(topics, zipf)
    topic = _sample_distinct(rng, topic_weights, 1)[0]
    trace = []
    for _ in range(steps):
        if rng.random() >= stay:
            topic = _sample_distinct(rng, topic_weights, 1)[0]
        chosen = set()
        for expert in homes[topic]:
            if rng.random() < noise:
                chosen.add(rng.randrange(experts))
            else:
                chosen.add(expert)
        while len(chosen) < k:
            chosen.add(rng.randrange(experts))
        trace.append(tuple(sorted(chosen))[:k] if len(chosen) > k else tuple(sorted(chosen)))
    return tuple(trace)


def make_loop_trace(steps: int = 20000, working_set: int = 24, k: int = 2) -> Trace:
    """Chu trình đều: bước t dùng expert (t*k .. t*k+k-1) mod working_set."""
    return tuple(
        tuple((t * k + j) % working_set for j in range(k)) for t in range(steps)
    )


def batch_trace(trace: Trace, batch: int) -> Trace:
    """Gộp ``batch`` bước liên tiếp thành một bước hợp các expert phân biệt."""
    if batch < 1:
        raise ValueError("batch phải >= 1")
    out = []
    for i in range(0, len(trace), batch):
        union: set[int] = set()
        for step in trace[i : i + batch]:
            union.update(step)
        out.append(tuple(sorted(union)))
    return tuple(out)


def simulate_cache(
    trace: Trace,
    capacity: int,
    policy: str = "lru",
    profile_fraction: float = 0.1,
    aging_interval: int = 1000,
    load_ms: float = 10.0,
    compute_ms_per_step: float = 2.0,
) -> CacheStats:
    """Mô phỏng cache expert dung lượng ``capacity`` (đơn vị: số expert).

    Miss nạp tuần tự: stall mỗi miss ``load_ms``. Expert ghim tĩnh được
    nạp sẵn trước khi chạy (không stall, nhưng tính vào ``loads``).
    """
    if capacity < 1:
        raise ValueError("capacity phải >= 1")
    accesses = sum(len(s) for s in trace)
    compute = compute_ms_per_step * len(trace)

    if policy in ("static_oracle", "static_profile"):
        if policy == "static_oracle":
            counts = Counter(e for step in trace for e in step)
        else:
            cut = max(1, int(profile_fraction * len(trace)))
            counts = Counter(e for step in trace[:cut] for e in step)
        pinned = {e for e, _ in counts.most_common(capacity)}
        hits = sum(1 for step in trace for e in step if e in pinned)
        misses = accesses - hits
        return CacheStats(
            accesses=accesses,
            hits=hits,
            misses=misses,
            loads=len(pinned) + misses,
            evictions=0,
            stall_ms=misses * load_ms,
            compute_ms=compute,
        )

    if policy == "belady":
        # Vị trí dùng kế tiếp của mỗi lần truy cập, duyệt ngược.
        flat = [e for step in trace for e in step]
        next_use = [math.inf] * len(flat)
        seen: dict[int, float] = {}
        for i in range(len(flat) - 1, -1, -1):
            next_use[i] = seen.get(flat[i], math.inf)
            seen[flat[i]] = i
        cache: dict[int, float] = {}  # expert -> lần dùng kế tiếp
        hits = misses = evictions = 0
        for i, expert in enumerate(flat):
            if expert in cache:
                hits += 1
            else:
                misses += 1
                if len(cache) >= capacity:
                    victim = max(cache, key=lambda e: cache[e])
                    del cache[victim]
                    evictions += 1
                cache[expert] = next_use[i]
            cache[expert] = next_use[i]
        return CacheStats(
            accesses=accesses,
            hits=hits,
            misses=misses,
            loads=misses,
            evictions=evictions,
            stall_ms=misses * load_ms,
            compute_ms=compute,
        )

    if policy not in ("lru", "fifo", "lfu", "lfu_aging"):
        raise ValueError(f"policy không biết: {policy}")

    cache: OrderedDict[int, None] = OrderedDict()
    freq: Counter[int] = Counter()
    hits = misses = evictions = 0
    since_aging = 0
    for step in trace:
        for expert in step:
            freq[expert] += 1
            since_aging += 1
            if policy == "lfu_aging" and since_aging >= aging_interval:
                for e in list(freq):
                    freq[e] //= 2
                    if freq[e] == 0:
                        del freq[e]
                since_aging = 0
            if expert in cache:
                hits += 1
                if policy == "lru":
                    cache.move_to_end(expert)
                continue
            misses += 1
            if len(cache) >= capacity:
                if policy in ("lfu", "lfu_aging"):
                    victim = min(cache, key=lambda e: (freq.get(e, 0), e))
                    del cache[victim]
                else:  # lru / fifo: đuổi đầu hàng
                    cache.popitem(last=False)
                evictions += 1
            cache[expert] = None
    return CacheStats(
        accesses=accesses,
        hits=hits,
        misses=misses,
        loads=misses,
        evictions=evictions,
        stall_ms=misses * load_ms,
        compute_ms=compute,
    )


def simulate_prefetch(
    trace: Trace,
    capacity: int,
    predictor: str = "markov",
    budget: int = 2,
    lookahead: int = 1,
    buffer_size: int = 4,
    into_cache: bool = False,
    load_ms: float = 10.0,
    compute_ms_per_step: float = 2.0,
) -> CacheStats:
    """Cache LRU + prefetch dự đoán bước ``t + lookahead`` sau mỗi bước t.

    Mỗi bước phát tối đa ``budget`` lệnh nạp trước cho expert dự đoán chưa
    có trong cache/buffer. Lệnh phát ở đầu bước t (dự đoán trong lúc tính
    bước t) sẵn sàng tại t*compute + load_ms; nhu cầu ở bước t+lookahead
    đến sớm hơn thì stall phần còn lại, nên lookahead phải đạt
    ``required_lookahead(load_ms, compute_ms)`` mới che hết.
    Buffer riêng chứa tối đa ``buffer_size`` expert nạp trước (đuổi cũ
    nhất, tính là lãng phí); ``into_cache=True`` bỏ buffer, nạp thẳng vào
    cache chính ở vị trí MRU (đuổi LRU nếu đầy — ô nhiễm). Prefetch được
    tính hữu ích khi expert của nó thật sự được dùng trước khi bị đuổi;
    còn lại là lãng phí (kể cả còn nằm trong buffer lúc hết trace).
    """
    if predictor not in ("none", "oracle", "markov", "popularity"):
        raise ValueError(f"predictor không biết: {predictor}")
    accesses = sum(len(s) for s in trace)
    cache: OrderedDict[int, None] = OrderedDict()
    # buffer: expert -> thời điểm sẵn sàng (ms); thứ tự chèn = cũ -> mới
    buffer: OrderedDict[int, float] = OrderedDict()
    transitions: dict[int, Counter] = {}
    freq: Counter[int] = Counter()
    hits = misses = evictions = 0
    prefetches = useful = 0
    stall = 0.0
    prev: tuple[int, ...] | None = None

    def insert_cache(expert: int) -> None:
        nonlocal evictions
        if expert in cache:
            cache.move_to_end(expert)
            return
        if len(cache) >= capacity:
            victim, _ = cache.popitem(last=False)
            buffer.pop(victim, None)
            evictions += 1
        cache[expert] = None

    def predict(t: int) -> tuple[int, ...]:
        target = t + lookahead
        if predictor == "oracle":
            return trace[target] if target < len(trace) else ()
        if predictor == "popularity":
            return tuple(e for e, _ in freq.most_common(budget))
        # markov: điểm ứng viên = tổng chuyển đổi từ các expert hiện tại;
        # lookahead > 1 thì lấy tập dự đoán làm đầu vào vòng tiếp theo
        cur = trace[t]
        for _ in range(lookahead):
            scores: Counter = Counter()
            for expert in cur:
                scores.update(transitions.get(expert, ()))
            if not scores:
                break  # chưa học được gì: đoán giữ nguyên (bền chủ đề)
            cur = tuple(e for e, _ in scores.most_common(budget))
        return cur

    for t, step in enumerate(trace):
        now = t * compute_ms_per_step
        for expert in step:
            freq[expert] += 1
            if expert in buffer:
                ready = buffer.pop(expert)
                useful += 1
                hits += 1
                if ready > now:
                    stall += ready - now
                insert_cache(expert)
            elif expert in cache:
                hits += 1
                cache.move_to_end(expert)
            else:
                misses += 1
                stall += load_ms
                insert_cache(expert)
        if prev is not None:
            for a in prev:
                transitions.setdefault(a, Counter()).update(step)
        prev = step
        if predictor == "none" or budget <= 0 or t + lookahead >= len(trace):
            continue
        issued = 0
        for expert in predict(t):
            if issued >= budget:
                break
            if expert in cache or expert in buffer:
                continue
            prefetches += 1
            issued += 1
            if into_cache:
                # Nạp thẳng vào cache; coi như sẵn sàng khi tới hạn nhu cầu
                # nếu lookahead đủ che, ngược lại vẫn stall phần thiếu —
                # xấp xỉ bằng cách ghi vào buffer với buffer_size vô hạn
                # nhưng chiếm chỗ cache ngay từ lúc phát lệnh.
                buffer[expert] = t * compute_ms_per_step + load_ms
                insert_cache(expert)
            else:
                if len(buffer) >= buffer_size:
                    buffer.popitem(last=False)  # đuổi = lãng phí
                buffer[expert] = t * compute_ms_per_step + load_ms

    wasted = prefetches - useful
    return CacheStats(
        accesses=accesses,
        hits=hits,
        misses=misses,
        loads=misses + prefetches,
        evictions=evictions,
        prefetches=prefetches,
        useful_prefetches=useful,
        wasted_prefetches=wasted,
        stall_ms=stall,
        compute_ms=compute_ms_per_step * len(trace),
    )


def required_lookahead(load_ms: float, compute_ms_per_step: float) -> int:
    """Số bước phải nhìn xa để một lần nạp được che hoàn toàn bởi compute."""
    if compute_ms_per_step <= 0:
        raise ValueError("compute_ms_per_step phải > 0")
    return max(1, math.ceil(load_ms / compute_ms_per_step))
