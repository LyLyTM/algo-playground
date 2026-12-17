"""Nhiều peer nghiên cứu qua bảng tin chung: trùng lặp, lease và đầu độc (mô phỏng Hydra).

Hydra / Hydra 1 Flash (Perplexity, model card 2026-12-16,
https://huggingface.co/perplexity-ai/hydra-1-flash) hậu huấn luyện thuần RL một
MoE 321B để nhiều *peer* chung trọng số tìm web / chạy code sandbox phối hợp
bất đồng bộ qua một bảng tin chung mà nội dung tin không được giám sát. Hãng
báo WANDR K=1->4 mean reward 65,5%->80,6% với latency mô hình hóa giảm
97->69,3 phút, và Legal Research Bench v2 đạt 55,77% ở 0,09 USD/task so với
47,60% / 0,23 USD của model gốc.

Mô phỏng này rút giao thức xuống dạng kiểm chứng được. Một câu hỏi nghiên cứu
cần thu thập các *mảnh bằng chứng* (shard): mỗi mảnh có giá trị ``value``, khối
lượng việc ``work`` và chủ đề ``topic``. Mỗi peer có tốc độ, đơn giá chi phí,
kỹ năng theo chủ đề và xác suất trích xuất hỏng (corruption). Peer tham lam
chọn mảnh có mật độ giá trị kỳ vọng cao nhất theo hiểu biết của mình. Bốn giao
thức phối hợp:

- ``independent`` -- không giao tiếp; peer chỉ biết mảnh mình đã lấy. Cùng một
  thứ tự tham lam khiến các peer giẫm chân nhau.
- ``board``       -- bảng tin chung: mảnh lấy xong được đăng lên bảng, peer
  khác thấy sau độ trễ ``board_delay`` và bỏ qua. Nhưng hai peer đang làm dở
  cùng một mảnh thì không ai biết: trùng lặp *in-flight* vẫn xảy ra.
- ``lease``       -- board + claim-lease: peer nhận (claim) mảnh trước khi làm,
  claim hết hạn sau ``lease_ttl``. Lease vô hạn + độ trễ 0 loại bỏ hoàn toàn
  trùng lặp; lease quá ngắn sinh trùng lặp, lease quá dài để peer chậm
  (straggler) giữ mảnh giá trị cao trong khi peer khác rảnh.
- ``lease_verify``-- lease + kiểm chứng: mảnh đã đăng được một peer khác kiểm
  chứng (tốn một phần việc) trước khi làm việc mới; bản hỏng bị phát hiện và
  mảnh được mở lại. Đây là cái giá của bảng tin không giám sát: bản đăng đầu
  tiên là bản chính thức (first-post-wins), nên một peer hỏng có thể *đầu độc*
  bảng -- mọi peer khác bỏ qua mảnh đó và giá trị mất vĩnh viễn nếu không ai
  kiểm chứng.

Ngân sách là tổng chi phí (``budget``) hoặc hạn chót (``deadline``); hai chế độ
cho kết luận khác nhau về việc thêm peer: ở hạn chót cố định, thêm peer mua
thêm việc bằng thêm chi phí; ở ngân sách cố định, thêm peer chỉ đáng nhờ đa
dạng kỹ năng / phòng straggler, còn trùng lặp là thuế thuần.

``oracle_bound`` là cận trên fractional-knapsack (mỗi mảnh tính theo chi phí kỳ
vọng rẻ nhất trong các peer, không lỗi, không trùng lặp) -- không chính sách
nào vượt được nó ở chế độ ngân sách.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field

POLICIES = ("independent", "board", "lease", "lease_verify")


@dataclass(frozen=True)
class Shard:
    value: float
    work: float
    topic: int


@dataclass(frozen=True)
class Peer:
    speed: float = 1.0
    cost_rate: float = 1.0
    skills: tuple[float, ...] = ()  # hệ số kỹ năng theo chủ đề; rỗng = 1.0
    error: float = 0.0  # xác suất trích xuất hỏng (đăng bản hỏng lên bảng)

    def skill(self, topic: int) -> float:
        return self.skills[topic] if self.skills else 1.0

    def expected_duration(self, shard: Shard) -> float:
        return shard.work / (self.speed * self.skill(shard.topic))

    def expected_cost(self, shard: Shard) -> float:
        return self.expected_duration(shard) * self.cost_rate


def make_shards(rng: random.Random, n: int = 120, topics: int = 6,
                value_sigma: float = 0.8, work_sigma: float = 0.5) -> list[Shard]:
    """Mảnh bằng chứng: giá trị và khối lượng việc lognormal độc lập."""
    shards = []
    for i in range(n):
        value = math.exp(rng.gauss(0.0, value_sigma))
        work = math.exp(rng.gauss(0.0, work_sigma))
        shards.append(Shard(value=value, work=work, topic=i % topics))
    return shards


def make_peers(rng: random.Random, k: int, topics: int = 6,
               skill_sigma: float = 0.0, speed_sigma: float = 0.0,
               error: float = 0.0, cost_rates: tuple[float, ...] | None = None,
               speeds: tuple[float, ...] | None = None) -> list[Peer]:
    peers = []
    for i in range(k):
        skills = tuple(math.exp(rng.gauss(0.0, skill_sigma))
                       for _ in range(topics)) if skill_sigma else ()
        speed = speeds[i] if speeds else math.exp(rng.gauss(0.0, speed_sigma))
        rate = cost_rates[i] if cost_rates else 1.0
        peers.append(Peer(speed=speed, cost_rate=rate, skills=skills,
                          error=error))
    return peers


def oracle_bound(shards: list[Shard], peers: list[Peer], budget: float) -> float:
    """Cận trên fractional-knapsack ở chế độ ngân sách chi phí.

    Mỗi mảnh tính theo chi phí kỳ vọng rẻ nhất trong các peer và giả định
    không lỗi, không trùng lặp, được lấy một phần. Mọi chính sách thật đều
    nằm dưới cận này (khi thời lượng thực bằng kỳ vọng; với nhiễu thời lượng
    một lần chạy may mắn có thể vượt nhẹ -- cận là cho kỳ vọng).
    """
    items = []
    for s in shards:
        cheapest = min(p.expected_cost(s) for p in peers)
        items.append((s.value / cheapest, s.value, cheapest))
    items.sort(reverse=True)
    total, remaining = 0.0, budget
    for _, value, cost in items:
        if remaining <= 0:
            break
        take = min(1.0, remaining / cost)
        total += take * value
        remaining -= take * cost
    return total


@dataclass
class Result:
    reward: float = 0.0          # tổng giá trị mảnh chính thức còn tốt
    cost: float = 0.0            # tổng chi phí đã tiêu
    makespan: float = 0.0        # thời điểm peer cuối cùng dừng
    extractions: int = 0         # số lần trích xuất đã bắt đầu
    duplicates: int = 0          # lần trích xuất mảnh đã có bản chính thức
    duplicate_cost: float = 0.0  # chi phí của các lần trùng lặp đó
    corrupted: int = 0           # mảnh chính thức bị hỏng (mất giá trị)
    verified: int = 0            # số lần kiểm chứng
    reopened: int = 0            # mảnh hỏng được mở lại nhờ kiểm chứng
    idle_peers: int = 0          # peer không còn việc khả thi mà dừng sớm
    hung: int = 0                # lần trích xuất treo hẳn (peer không quay lại)
    collected: set = field(default_factory=set)  # mảnh chính thức còn tốt


def simulate(shards: list[Shard], peers: list[Peer], policy: str = "lease",
             budget: float | None = 40.0, deadline: float | None = None,
             board_delay: float = 0.0, lease_ttl: float = math.inf,
             verify_fraction: float = 0.25, verify_threshold: float = 0.0,
             duration_sigma: float = 0.0, hang_prob: float = 0.0,
             min_efficiency_ratio: float = 0.0,
             seed: int = 0) -> Result:
    """Mô phỏng sự kiện rời rạc các peer thu thập mảnh bằng chứng.

    Đúng một trong ``budget`` / ``deadline`` phải được cho. Peer bắt đầu một
    mảnh chỉ khi chi phí kỳ vọng còn vừa ngân sách đã cam kết (hoặc thời điểm
    kết thúc kỳ vọng còn trong hạn chót); thời lượng thực = kỳ vọng nhân nhiễu
    lognormal ``duration_sigma``, chi phí thực tính theo thời lượng thực nên
    có thể vượt ngân sách một chút. Hạn chót là cứng: bản đăng sau hạn chót
    không tính thưởng.

    Số ngẫu nhiên dùng chung (common random numbers): nhiễu thời lượng và lỗi
    của cặp (peer, mảnh, lần thử) sinh từ seed theo chỉ số, nên các chính
    sách đối đầu trên cùng một môi trường. Quyết định của peer tại thời điểm
    ``now`` chỉ dùng thông tin đã tới được mình: bản đăng/claim tại ``t`` chỉ
    nhìn thấy từ ``t + board_delay``.
    """
    if policy not in POLICIES:
        raise ValueError(f"policy không rõ: {policy}")
    if (budget is None) == (deadline is None):
        raise ValueError("cho đúng một trong budget / deadline")
    use_board = policy != "independent"
    use_lease = policy in ("lease", "lease_verify")
    use_verify = policy == "lease_verify"

    def stream(peer_i: int, shard_i: int, attempt: int, kind: int) -> random.Random:
        return random.Random(
            (seed, peer_i, shard_i, attempt, kind).__hash__() & 0xFFFFFFFF)

    n = len(shards)
    # posts: (thời điểm đăng, shard, còn tốt, peer, chi phí trích xuất)
    posts: list[tuple[float, int, bool, int, float]] = []
    # removals: (thời điểm hiệu lực, shard, thời điểm đăng của bản bị gỡ)
    removals: list[tuple[float, int, float]] = []
    verified: list[tuple[float, int]] = []  # (thời điểm xong, shard) bản tốt
    claims: list[tuple[int, int, float, float]] = []  # shard, peer, đầu, hết hạn
    attempts: dict[tuple[int, int], int] = {}
    own_done: list[set[int]] = [set() for _ in peers]

    result = Result()
    spent = 0.0  # chi phí đã cam kết (tính lúc bắt đầu việc)

    def official_visible(now: float) -> dict[int, float]:
        """shard -> thời điểm đăng của bản chính thức mà peer thấy lúc now."""
        removed = {(s, at) for (eff, s, at) in removals
                   if eff + board_delay <= now}
        out: dict[int, float] = {}
        for (at, s, _good, _p, _c) in sorted(posts):
            if at + board_delay <= now and (s, at) not in removed \
                    and s not in out:
                out[s] = at
        return out

    def claimed_by_other(now: float, peer_i: int) -> set[int]:
        return {s for (s, p, start, expiry) in claims
                if p != peer_i and start + board_delay <= now < expiry}

    # Ở chế độ ngân sách, peer hiệu quả chi phí (speed/cost_rate) thấp hơn hẳn
    # peer tốt nhất có thể ngồi ngoài: mật độ của nó thấp hơn trên mọi mảnh,
    # nên mỗi đồng nó tiêu là đồng peer rẻ tiêu hiệu quả hơn (đổi lấy makespan).
    active = [True] * len(peers)
    if budget is not None and min_efficiency_ratio > 0:
        eff = [p.speed / p.cost_rate for p in peers]
        active = [e >= min_efficiency_ratio * max(eff) for e in eff]
    import heapq
    heap = [(0.0, i) for i in range(len(peers)) if active[i]]
    heapq.heapify(heap)
    while heap:
        now, peer_i = heapq.heappop(heap)
        peer = peers[peer_i]
        if deadline is not None and now >= deadline:
            continue
        if budget is not None and spent >= budget:
            continue

        def fits(est_cost: float, est_dur: float) -> bool:
            if budget is not None:
                return spent + est_cost <= budget
            return now + est_dur <= deadline

        action = None  # ("verify", shard) | ("extract", shard)
        if use_verify:
            known = official_visible(now)
            done_verify = {s for (at, s) in verified if at + board_delay <= now}
            busy = claimed_by_other(now, peer_i)
            candidates = []
            for s, at in known.items():
                if shards[s].value < verify_threshold:
                    continue
                if s in done_verify or s in busy:
                    continue
                poster = next(p for (a, sh, _g, p, _c) in posts
                              if sh == s and a == at)
                if poster == peer_i:
                    continue  # không tự kiểm chứng bản của mình
                candidates.append(s)
            if candidates:
                s = max(candidates, key=lambda x: shards[x].value)
                if fits(peer.expected_cost(shards[s]) * verify_fraction,
                        peer.expected_duration(shards[s]) * verify_fraction):
                    action = ("verify", s)

        if action is None:
            blocked = set(own_done[peer_i])
            if use_board:
                blocked |= set(official_visible(now))
            if use_lease:
                blocked |= claimed_by_other(now, peer_i)
            best, best_density = None, -1.0
            for s in range(n):
                if s in blocked:
                    continue
                if not fits(peer.expected_cost(shards[s]),
                            peer.expected_duration(shards[s])):
                    continue
                # Mật độ theo ràng buộc đang binding: ngân sách -> giá trị
                # trên chi phí; hạn chót -> giá trị trên thời gian.
                denom = (peer.expected_cost(shards[s]) if budget is not None
                         else peer.expected_duration(shards[s]))
                density = shards[s].value * (1.0 - peer.error) / denom
                if density > best_density:
                    best, best_density = s, density
            if best is not None:
                action = ("extract", best)

        if action is None:
            result.idle_peers += 1
            continue

        kind, s = action
        shard = shards[s]
        attempt = attempts.get((peer_i, s), 0)
        attempts[(peer_i, s)] = attempt + 1
        frac = verify_fraction if kind == "verify" else 1.0
        noise = 1.0
        if duration_sigma:
            noise = math.exp(stream(peer_i, s, attempt, 7).gauss(
                -0.5 * duration_sigma ** 2, duration_sigma))
        duration = peer.expected_duration(shard) * frac * noise
        hung = (kind == "extract" and hang_prob > 0
                and stream(peer_i, s, attempt, 11).random() < hang_prob)
        if hung:
            # Peer treo hẳn giữa chừng: chi phí kỳ vọng đã chìm, không bản
            # đăng, peer không quay lại. Chỉ TTL mới mở lại được mảnh.
            cost = peer.expected_cost(shard)
            spent += cost
            result.cost += cost
            result.extractions += 1
            result.hung += 1
            own_done[peer_i].add(s)
            if use_lease:
                claims.append((s, peer_i, now, now + lease_ttl))
            continue
        cost = duration * peer.cost_rate
        spent += cost
        result.cost += cost
        finish = now + duration
        result.makespan = max(result.makespan, finish)
        heapq.heappush(heap, (finish, peer_i))
        if use_lease:
            # Claim giữ tới khi bản đăng tới được peer khác, trừ khi TTL ngắn
            # hơn (mở đường cứu straggler nhưng sinh trùng lặp).
            claims.append((s, peer_i, now,
                           min(now + lease_ttl, finish + board_delay)))

        if kind == "verify":
            result.verified += 1
            shard_posts = sorted((at, good) for (at, sh, good, _p, _c) in posts
                                 if sh == s and at <= finish)
            removed = {(sh, at) for (_eff, sh, at) in removals}
            live = [(at, good) for (at, good) in shard_posts
                    if (s, at) not in removed]
            if live and not live[0][1]:
                removals.append((finish, s, live[0][0]))
                result.reopened += 1
            elif live:
                verified.append((finish, s))
            continue

        result.extractions += 1
        own_done[peer_i].add(s)
        good = stream(peer_i, s, attempt, 3).random() >= peer.error
        posts.append((finish, s, good, peer_i, cost))

    # Tổng kết: bản đăng đầu tiên chưa bị gỡ là chính thức (first-post-wins);
    # mọi bản đăng khác là trùng lặp và chi phí của chúng là lãng phí.
    removed = {(s, at) for (_eff, s, at) in removals}
    by_shard: dict[int, list[tuple[float, bool, float]]] = {}
    for (at, s, good, _p, cost) in posts:
        if (s, at) in removed:
            result.duplicates += 1
            result.duplicate_cost += cost
            continue
        by_shard.setdefault(s, []).append((at, good, cost))
    for s, shard_posts in by_shard.items():
        shard_posts.sort()
        for (_at, _good, cost) in shard_posts[1:]:
            result.duplicates += 1
            result.duplicate_cost += cost
        at, good, _cost = shard_posts[0]
        if deadline is not None and at > deadline:
            continue  # đăng muộn quá hạn chót cứng: không tính thưởng
        if good:
            result.reward += shards[s].value
            result.collected.add(s)
        else:
            result.corrupted += 1
    return result
