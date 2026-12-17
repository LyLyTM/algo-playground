"""Chia sẻ prefix cache KV có bảo đảm riêng tư (mô phỏng DP-Prefix).

Bối cảnh: "DP-Prefix" (arXiv:2612.23651, 2026-12-15) chỉ ra chia sẻ
prefix cache KV giữa người dùng tạo kênh rò rỉ thời gian: hit cache làm
TTFT nhanh hơn nên kẻ tấn công đo thời gian để đoán prefix của người
khác có trong cache hay không. Thay vì cách ly hoàn toàn (mất tái dùng
chéo người dùng) hay heuristic không bảo đảm, cơ chế admission dựa trên
sparse histogram chỉ đưa prefix vào cache dùng chung khi mức phổ biến
đủ lớn *dưới nhiễu*, cho bảo đảm differential privacy chính thức ở mức
query hoặc mức user. Tác giả báo TTFT giảm tới 31,61x so cách ly ở
epsilon=1, giữ trung bình 78% cache hit của chia sẻ không hạn chế
(số liệu tác giả công bố, chưa tự tái lập).

Mô hình đồ chơi giữ đúng cơ chế quyết định:

- Dòng query nhiều user: mỗi query hoặc dùng prefix phổ biến (Zipf trên
  ``n_popular`` prefix dùng chung) hoặc prefix riêng tư của chính user
  đó (mỗi user vài prefix riêng, lặp lại theo thời gian — đúng loại
  prefix mà kẻ tấn công muốn suy luận thành viên).
- Chính sách đối chứng trên cùng tổng ngân sách cache:
  ``isolated`` (mỗi user một LRU riêng, dung lượng chia đều — sàn rò
  rỉ, mất tái dùng chéo), ``shared`` (một LRU dùng chung, nạp mọi
  prefix — trần hit, rò rỉ tối đa), ``k_anon`` (chỉ nạp vào cache dùng
  chung khi prefix đã được >= k user *khác nhau* dùng — heuristic phổ
  biến, không bảo đảm hình thức), ``noisy`` (sparse-histogram thu nhỏ:
  đếm số user khác nhau, cộng một nhiễu Laplace thang 1/epsilon vẽ một
  lần cho mỗi prefix, admit khi đếm nhiễu vượt ngưỡng
  ``ln(1/delta)/epsilon``; admission dính — đã admit thì ở lại).
- Đếm theo user khác nhau (``count_mode="distinct"``, bản user-level)
  vs đếm theo query (``count_mode="query"``): bản query bị một user
  lặp lại tự thổi phồng qua ngưỡng. ``user_clip`` chặn tổng số prefix
  một user được đóng góp vào bộ đếm (contribution bounding mức user).
- Kẻ tấn công suy luận thành viên: nạn nhân có/không query một prefix
  riêng tư hiếm, sau đó kẻ tấn công query đúng prefix đó và quan sát
  hit/miss (kênh thời gian). Lợi thế = P(hit | nạn nhân đã query) -
  P(hit | nạn nhân không query). Sybil: kẻ tấn công dùng nhiều danh
  tính giả để đẩy prefix qua ngưỡng k-anonymity.
- Dạng đóng: xác suất admit ở đếm thật c là đuôi Laplace
  ``admission_probability(c, epsilon, threshold)``; tỉ lệ xác suất
  giữa hai dataset kề nhau (c và c+1) bị chặn bởi e^epsilon — tính
  chất làm nên bảo đảm DP của cơ chế ngưỡng nhiễu, kiểm bằng lưới số
  và Monte Carlo.

Giới hạn ghi rõ: một nhiễu Laplace vẽ một lần + ngưỡng cố định là bản
thu nhỏ của sparse histogram (bản thật còn quản lý cache quanh tín
hiệu admission nhiễu/giới hạn, composition theo thời gian, delta theo
N); TTFT mô hình hóa tuyến tính hit=1/miss=10; prefix riêng tư lặp lại
của cùng user không bao giờ được admit ở bản distinct trừ khi nhiễu
lớn — đó là cái giá riêng tư đo được, không phải lỗi cài đặt.
"""

from __future__ import annotations

import bisect
import math
import random
from collections import OrderedDict, defaultdict
from dataclasses import dataclass, field

# Prefix phổ biến: ("pop", i). Prefix riêng tư: ("priv", user, j).
Prefix = tuple


def make_stream(seed: int = 1, n_users: int = 50, n_popular: int = 200,
                zipf_s: float = 1.0, private_frac: float = 0.3,
                n_queries: int = 20000, private_per_user: int = 3
                ) -> list[tuple[int, Prefix]]:
    """Dòng query (user, prefix): phổ biến Zipf + riêng tư lặp lại."""
    rng = random.Random(seed)
    weights = [1.0 / (i + 1) ** zipf_s for i in range(n_popular)]
    total = sum(weights)
    cum, acc = [], 0.0
    for w in weights:
        acc += w / total
        cum.append(acc)
    stream = []
    for _ in range(n_queries):
        user = rng.randrange(n_users)
        if rng.random() < private_frac:
            prefix: Prefix = ("priv", user, rng.randrange(private_per_user))
        else:
            prefix = ("pop", bisect.bisect_left(cum, rng.random()))
        stream.append((user, prefix))
    return stream


def threshold_for(epsilon: float, delta: float = 1e-4) -> float:
    """Ngưỡng sparse-histogram thu nhỏ: ln(1/delta) / epsilon."""
    if epsilon <= 0:
        return math.inf
    return math.log(1.0 / delta) / epsilon


def admission_probability(count: float, epsilon: float,
                          threshold: float) -> float:
    """P(count + Laplace(1/epsilon) > threshold), dạng đóng."""
    b = 1.0 / epsilon
    x = threshold - count
    if x >= 0:
        return 0.5 * math.exp(-x / b)
    return 1.0 - 0.5 * math.exp(x / b)


def laplace(rng: random.Random, scale: float) -> float:
    x = rng.random() - 0.5
    if x == 0.0:
        return 0.0
    return -scale * math.copysign(math.log(1.0 - 2.0 * abs(x)), x)


class _LRU:
    def __init__(self, capacity: int) -> None:
        self.capacity = max(1, capacity)
        self.d: OrderedDict = OrderedDict()

    def access(self, key) -> bool:
        if key in self.d:
            self.d.move_to_end(key)
            return True
        self.d[key] = 1
        if len(self.d) > self.capacity:
            self.d.popitem(last=False)
        return False

    def __contains__(self, key) -> bool:
        return key in self.d


@dataclass
class PrefixStats:
    hit_rate: float
    hit_popular: float
    hit_private: float
    ttft: float                      # mô hình hóa: hit=1, miss=10
    admitted: frozenset = frozenset()
    cache_contents: frozenset = frozenset()
    hits: list = field(default_factory=list)   # chỉ khi record_hits=True
    admission_time: dict = field(default_factory=dict)  # prefix -> chỉ số query


def simulate(stream, capacity: int = 128, policy: str = "shared",
             k: int = 5, epsilon: float = 1.0, delta: float = 1e-4,
             count_mode: str = "distinct", user_clip: int | None = None,
             seed: int = 0, n_users: int = 50,
             record_hits: bool = False) -> PrefixStats:
    """Chạy một chính sách admission trên dòng query.

    ``isolated`` chia đều tổng dung lượng cho từng user (cùng ngân sách
    bộ nhớ với ``shared``). ``k_anon``/``noisy`` chỉ nạp prefix đã admit
    vào cache dùng chung; prefix chưa admit luôn miss (không có cache
    riêng dự phòng — cái giá của cổng admission đo ở hit_private).
    """
    if policy not in ("isolated", "shared", "k_anon", "noisy"):
        raise ValueError(policy)
    rng = random.Random(seed)
    threshold = threshold_for(epsilon, delta)
    cache = _LRU(capacity)
    iso: dict[int, _LRU] = {}
    counts: dict[Prefix, int] = defaultdict(int)
    seen_users: dict[Prefix, set] = defaultdict(set)
    user_counted: dict[int, set] = defaultdict(set)
    noise: dict[Prefix, float] = {}
    admitted: set = set()
    admission_time: dict = {}
    hits = n_pop = n_priv = hit_pop = hit_priv = 0
    hit_list: list[bool] = []

    for idx, (user, prefix) in enumerate(stream):
        is_priv = prefix[0] == "priv"
        if is_priv:
            n_priv += 1
        else:
            n_pop += 1
        if policy == "isolated":
            per_user = max(1, capacity // max(1, n_users))
            hit = iso.setdefault(user, _LRU(per_user)).access(prefix)
        elif policy == "shared":
            hit = cache.access(prefix)
        else:
            if prefix not in admitted:
                if count_mode == "distinct":
                    if user not in seen_users[prefix] and (
                            user_clip is None
                            or len(user_counted[user]) < user_clip
                            or prefix in user_counted[user]):
                        seen_users[prefix].add(user)
                        user_counted[user].add(prefix)
                    count = len(seen_users[prefix])
                elif count_mode == "query":
                    counts[prefix] += 1
                    count = counts[prefix]
                else:
                    raise ValueError(count_mode)
                if policy == "k_anon":
                    if count >= k:
                        admitted.add(prefix)
                        admission_time[prefix] = idx
                else:  # noisy
                    if prefix not in noise:
                        noise[prefix] = laplace(rng, 1.0 / epsilon)
                    if count + noise[prefix] > threshold:
                        admitted.add(prefix)
                        admission_time[prefix] = idx
            hit = cache.access(prefix) if prefix in admitted else False
        hits += hit
        if is_priv:
            hit_priv += hit
        else:
            hit_pop += hit
        if record_hits:
            hit_list.append(hit)

    n = len(stream)
    return PrefixStats(
        hit_rate=hits / n if n else 0.0,
        hit_popular=hit_pop / n_pop if n_pop else 0.0,
        hit_private=hit_priv / n_priv if n_priv else 0.0,
        ttft=(hits * 1.0 + (n - hits) * 10.0) / n if n else 0.0,
        admitted=frozenset(admitted),
        cache_contents=frozenset(cache.d),
        hits=hit_list,
        admission_time=admission_time,
    )


def attacker_probe_probability(policy: str, trials: int = 200,
                               victim_queried: bool = True, sybil: int = 0,
                               capacity: int = 128, background: int = 3000,
                               seed0: int = 1000, **kw) -> float:
    """P(kẻ tấn công probe prefix riêng tư của nạn nhân -> hit).

    Nạn nhân (user 0) query prefix riêng hiếm một lần ở đầu (nếu
    ``victim_queried``), rồi ``background`` query nền chạy qua, kẻ tấn
    công (user 999) probe đúng prefix đó ở cuối; ``sybil`` danh tính
    giả query prefix đó ngay trước probe để thổi đếm distinct.
    """
    target: Prefix = ("priv", 0, 99)
    probe_hits = 0
    for t in range(trials):
        stream: list[tuple[int, Prefix]] = []
        if victim_queried:
            stream.append((0, target))
        stream += make_stream(seed=seed0 + t, n_queries=background)
        for s in range(sybil):
            stream.append((900 + s, target))
        stream.append((999, target))
        stats = simulate(stream, capacity=capacity, policy=policy,
                         seed=seed0 + t, record_hits=True, **kw)
        probe_hits += stats.hits[-1]
    return probe_hits / trials


def attacker_advantage(policy: str, **kw) -> float:
    """Lợi thế suy luận thành viên: P(hit|nạn nhân query) - P(hit|không)."""
    return (attacker_probe_probability(policy, victim_queried=True, **kw)
            - attacker_probe_probability(policy, victim_queried=False, **kw))
