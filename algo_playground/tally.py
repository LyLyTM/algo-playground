"""Heavy-hitter cho streaming attention: bảo đảm giữ fact (mô phỏng Tally).

Bối cảnh: suy luận streaming giữ cửa sổ trượt các token gần nhất; token bị
đẩy khỏi cửa sổ thường mất hẳn, kể cả khi nó chứa "fact" quan trọng (tên,
số, ràng buộc) sẽ bị hỏi lại sau hàng chục nghìn token. Họ SnapKV chấm
điểm salience một lần lúc quan sát rồi giữ top-k tĩnh. Tally (arXiv:
2612.23871, 2026-12-15) coi token bị đẩy ra là fact có trọng số salience
và giữ chúng trong M slot bằng weighted Misra–Gries kèm forward decay:
cập nhật ghi đè KV mới nhất thay vì trung bình, đọc thì refresh. Tác giả
báo cáo stream 128K token trên Llama-3.1-8B-Instruct hơn SnapKV 7,5 điểm
LongMemEval và 19,3 điểm ở fact đã cập nhật, throughput thấp hơn 3%,
trạng thái GPU bằng 3,3% full cache (số liệu tác giả công bố, chưa tự tái
lập ở đây; ngày nộp chưa xác minh trực tiếp ở trang gốc).

Điểm khác biệt về cơ chế là **bảo đảm**: weighted Misra–Gries với M bộ đếm
giữ chắc chắn mọi fact có trọng số (đã decay) vượt ``total / (M + 1)``,
trong đó ``total`` là tổng trọng số đã decay của toàn dòng. Decay áp đều
cho mọi bộ đếm và cho total nên bảo đảm sống sót qua decay; refresh cộng
thêm trọng số nhân tạo và được tính vào cả hai phía (fact và total) nên
bảo đảm vẫn đúng trên dòng đã tăng cường. Từ bảo đảm suy ra **horizon giữ
lại dạng đóng**: một fact nhắc một lần với trọng số w0, cạnh tranh với
dòng nền tốc độ R/bước, được bảo đảm còn trong slot ít nhất tới khi
``w0 * d**t = T_t / (M + 1)`` với ``T_t`` là total đã decay — giải được
bằng ``guaranteed_horizon`` và đối chiếu với thời điểm bị đẩy ra thật.

Mô phỏng tách bốn trục đo được:

- **Chính sách giữ slot**: ``lru`` (gần nhất), ``top_salience`` (kiểu
  SnapKV: điểm salience lúc bị đẩy ra, giữ top-M tĩnh, không decay, không
  refresh — fact cũ nặng ngồi lì), ``tally`` (weighted MG + decay +
  refresh + ghi đè), ``tally_avg`` (như tally nhưng giá trị fact là trung
  bình mọi lần nhắc — ablation của ghi đè), ``oracle`` (top-M theo trọng
  số decay thật tại thời điểm hỏi — trần).
- **Decay**: nhanh quá thì fact hiếm-quan trọng decay xuống dưới ngưỡng
  trước khi bị hỏi; chậm quá thì sau đổi pha, fact pha cũ ngồi lì chặn
  fact pha mới. Không decay nào thắng mọi chế độ dòng.
- **Cập nhật giá trị**: fact đổi giá trị giữa dòng (số điện thoại mới).
  Giữ được slot mà trả giá trị cũ/trung bình vẫn sai — đo riêng
  ``updated_accuracy`` tách khỏi recall.
- **Refresh khi đọc**: đọc fact cộng ``refresh_boost`` vào bộ đếm, kéo dài
  horizon; nhưng boost cũng thổi total lên, nâng ngưỡng bảo đảm cho mọi
  fact khác — refresh là tài nguyên tranh chấp, không miễn phí.

Dòng fact: mỗi bước một lần nhắc fact chọn theo Zipf trên ``n_facts``
fact, trọng số salience log-normal quanh độ quan trọng của fact; tùy chọn
đổi pha (hoán vị độ phổ biến ở giữa dòng) và cập nhật giá trị. Trọng số
decay thật của từng fact được theo dõi chính xác (lười, theo timestamp)
làm oracle và để kiểm chứng bảo đảm ``1/(M+1)`` không bao giờ bị vi phạm.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field


# ---------------------------------------------------------------------------
# Weighted Misra-Gries với forward decay lười (epoch renormalization)
# ---------------------------------------------------------------------------


class WeightedMG:
    """M bộ đếm weighted Misra–Gries, decay đều ``decay`` mỗi bước.

    Bộ đếm lưu ở thang epoch: giá trị thật = ``counter * decay**(t-epoch)``.
    Khi ``(t-epoch) * -log(decay)`` vượt 20 thì gấp epoch lại (nhân mọi bộ
    đếm với hệ số decay tích lũy) để số không tràn. ``total`` cũng lưu
    cùng thang, nên tỉ lệ counter/total — thứ bảo đảm dựa vào — không đổi
    theo epoch.

    Cập nhật trọng số w cho fact x: x có bộ đếm thì cộng; còn slot trống
    thì nạp; đầy thì trừ ``delta = min(w, bộ đếm nhỏ nhất)`` khỏi mọi bộ
    đếm, bỏ bộ đếm về 0, và nếu còn dư ``w - delta`` thì nạp x với phần dư
    (một slot vừa trống). Đây là dạng weighted MG giữ bảo đảm: mọi fact
    có trọng số decay thật > total/(M+1) đều có bộ đếm.
    """

    def __init__(self, slots: int, decay: float = 1.0):
        if slots < 1:
            raise ValueError("slots phải >= 1")
        if not 0.0 < decay <= 1.0:
            raise ValueError("decay phải trong (0, 1]")
        self.slots = slots
        self.decay = decay
        self.counters: dict[int, float] = {}
        self.total = 0.0  # thang epoch
        self.t = 0
        self._epoch = 0

    # -- decay lười -----------------------------------------------------
    def _scale(self) -> float:
        """Hệ số đổi thang epoch -> giá trị thật tại thời điểm hiện tại."""
        return self.decay ** (self.t - self._epoch)

    def _maybe_renormalize(self) -> None:
        if self.decay < 1.0 and (self.t - self._epoch) * -math.log(self.decay) > 20.0:
            s = self._scale()
            self.counters = {k: v * s for k, v in self.counters.items()}
            self.total *= s
            self._epoch = self.t

    def advance(self, steps: int = 1) -> None:
        self.t += steps
        self._maybe_renormalize()

    def advance_to(self, t: int) -> None:
        if t > self.t:
            self.t = t
            self._maybe_renormalize()

    # -- cập nhật --------------------------------------------------------
    def offer(self, fact: int, weight: float) -> None:
        """Nạp trọng số ``weight`` (giá trị thật, tại thời điểm hiện tại)."""
        if weight <= 0:
            return
        w = weight / self._scale()  # sang thang epoch
        self.total += w
        if fact in self.counters:
            self.counters[fact] += w
            return
        if len(self.counters) < self.slots:
            self.counters[fact] = w
            return
        delta = min(w, min(self.counters.values()))
        self.counters = {
            k: v - delta for k, v in self.counters.items() if v - delta > 0.0
        }
        if w > delta:
            self.counters[fact] = w - delta

    def boost(self, fact: int, amount: float) -> bool:
        """Refresh: cộng trọng số nhân tạo cho fact đang giữ.

        Tính vào cả total nên bảo đảm 1/(M+1) vẫn đúng trên dòng tăng
        cường. Trả False nếu fact không còn trong slot (không cứu được
        thứ đã mất).
        """
        if fact not in self.counters or amount <= 0:
            return False
        a = amount / self._scale()
        self.counters[fact] += a
        self.total += a
        return True

    # -- đọc -------------------------------------------------------------
    def __contains__(self, fact: int) -> bool:
        return fact in self.counters

    def __len__(self) -> int:
        return len(self.counters)

    def estimate(self, fact: int) -> float:
        """Ước lượng trọng số decay thật của fact (0 nếu không giữ)."""
        return self.counters.get(fact, 0.0) * self._scale()

    def total_decayed(self) -> float:
        return self.total * self._scale()

    def guarantee_threshold(self) -> float:
        """Ngưỡng bảo đảm: fact nặng hơn mức này chắc chắn được giữ."""
        return self.total_decayed() / (self.slots + 1)


def guaranteed_horizon(
    w0: float,
    rate: float,
    decay: float,
    slots: int,
    total0: float = 0.0,
) -> float:
    """Số bước một fact nhắc một lần được bảo đảm còn trong slot.

    Fact trọng số ``w0`` tại t=0, không nhắc lại, không refresh; dòng nền
    nạp trọng số ``rate`` mỗi bước; mọi thứ decay ``decay``/bước. Total đã
    decay tại t: ``T(t) = total0*d**t + rate*(1-d**t)/(1-d)`` (decay=1:
    ``total0 + rate*t``). Bảo đảm còn hiệu lực khi ``w0*d**t > T(t)/(M+1)``;
    hàm trả t lớn nhất còn thỏa (``inf`` nếu thỏa mãi, 0 nếu ngay từ đầu
    đã dưới ngưỡng).

    Decay=1: bất đẳng thức tuyến tính, horizon hữu hạn trừ khi rate=0.
    Decay<1: cả hai phía cùng decay về trạng thái dừng — nếu
    ``w0 > rate/((1-d)*(M+1))`` fact nặng hơn ngưỡng dừng và được bảo đảm
    vĩnh viễn trong mô hình này; ngược lại horizon hữu hạn dạng đóng.
    """
    if w0 <= 0 or slots < 1:
        return 0.0
    m1 = slots + 1
    if decay >= 1.0:
        if w0 * m1 <= total0:
            return 0.0
        if rate <= 0:
            return math.inf
        return (w0 * m1 - total0) / rate
    # decay < 1: đặt u = d**t, bất đẳng thức tuyến tính theo u:
    # w0*u*m1 > total0*u + rate*(1-u)/(1-d)
    # u * (w0*m1 - total0 + rate/(1-d)) > rate/(1-d)
    steady = rate / (1.0 - decay)  # total dừng
    coef = w0 * m1 - total0 + steady
    if coef <= 0:
        return 0.0
    u_star = steady / coef
    if u_star >= 1.0:
        return 0.0  # ngay t=0 đã dưới ngưỡng
    if u_star <= 0.0:
        return math.inf
    return math.log(u_star) / math.log(decay)


# ---------------------------------------------------------------------------
# Dòng fact và chính sách giữ slot
# ---------------------------------------------------------------------------


@dataclass
class FactStream:
    """Dòng lần nhắc fact: (fact, salience, giá trị) theo từng bước."""

    mentions: list[tuple[int, float, float]]
    n_facts: int
    final_value: dict[int, float]  # giá trị đúng cuối dòng
    updated: set[int]  # fact từng đổi giá trị


def make_fact_stream(
    steps: int = 20000,
    n_facts: int = 2000,
    zipf: float = 1.0,
    seed: int = 0,
    phase_shift_at: float | None = None,
    update_frac: float = 0.0,
    salience_sigma: float = 0.5,
) -> FactStream:
    """Sinh dòng nhắc fact Zipf; tùy chọn đổi pha và cập nhật giá trị.

    Độ phổ biến Zipf theo hạng; ``phase_shift_at`` (tỉ lệ dòng) hoán vị
    hạng phổ biến ngẫu nhiên tại điểm đó (chủ đề đổi hẳn). Mỗi fact có giá
    trị số; với xác suất ``update_frac`` mỗi lần nhắc, giá trị bị thay bằng
    giá trị mới (fact "đã cập nhật" — trả giá trị cũ là sai).
    """
    rng = random.Random(seed)
    ranks = list(range(n_facts))
    weights = [1.0 / (r + 1) ** zipf for r in ranks]
    importance = [math.exp(rng.gauss(0.0, 0.7)) for _ in range(n_facts)]
    value = {f: rng.uniform(-1.0, 1.0) for f in range(n_facts)}
    updated: set[int] = set()
    mentions: list[tuple[int, float, float]] = []
    shift_step = int(steps * phase_shift_at) if phase_shift_at else None
    order = list(range(n_facts))  # order[hạng] = fact
    cum: list[float] = []
    total_w = 0.0
    for w in weights:
        total_w += w
        cum.append(total_w)

    def pick() -> int:
        x = rng.random() * total_w
        lo, hi = 0, n_facts - 1
        while lo < hi:
            mid = (lo + hi) // 2
            if cum[mid] < x:
                lo = mid + 1
            else:
                hi = mid
        return order[lo]

    for t in range(steps):
        if shift_step is not None and t == shift_step:
            rng.shuffle(order)
        f = pick()
        if update_frac and rng.random() < update_frac:
            value[f] = rng.uniform(-1.0, 1.0)
            updated.add(f)
        salience = importance[f] * math.exp(rng.gauss(0.0, salience_sigma))
        mentions.append((f, salience, value[f]))
    return FactStream(mentions, n_facts, dict(value), updated)


@dataclass
class SlotReport:
    policy: str
    slots: int
    weighted_recall: float  # phần trọng số decay thật nằm trong slot
    heavy_recall: float  # recall trên fact vượt ngưỡng bảo đảm
    updated_accuracy: float  # fact đã cập nhật: giữ được + giá trị đúng
    stale_rate: float  # fact giữ được nhưng giá trị sai (cũ/trung bình)
    guarantee_violations: int
    kept: int


class _TrueWeights:
    """Trọng số decay thật từng fact, cập nhật lười theo timestamp."""

    def __init__(self, decay: float):
        self.decay = decay
        self.w: dict[int, float] = {}
        self.at: dict[int, int] = {}
        self.total = 0.0
        self.total_at = 0

    def _decayed(self, fact: int, t: int) -> float:
        if fact not in self.w:
            return 0.0
        return self.w[fact] * self.decay ** (t - self.at[fact])

    def add(self, fact: int, weight: float, t: int) -> None:
        self.w[fact] = self._decayed(fact, t) + weight
        self.at[fact] = t
        self.total = self.total * self.decay ** (t - self.total_at) + weight
        self.total_at = t

    def snapshot(self, t: int) -> tuple[dict[int, float], float]:
        ws = {f: self._decayed(f, t) for f in self.w}
        tot = self.total * self.decay ** (t - self.total_at)
        return ws, tot


def simulate_slots(
    stream: FactStream,
    policy: str,
    slots: int = 64,
    decay: float = 0.9995,
    eval_decay: float | None = None,
    refresh_boost: float = 0.0,
    read_every: int = 0,
    seed: int = 0,
    check_guarantee_every: int = 0,
) -> SlotReport:
    """Chạy một chính sách giữ slot trên dòng fact, đo ở cuối dòng.

    ``read_every`` > 0: mỗi ``read_every`` bước, một fact được "đọc" chọn
    theo trọng số decay thật (câu hỏi đến fact quan trọng); tally refresh
    fact đó nếu còn giữ (cộng ``refresh_boost``), lru chạm vào nó. Trọng số
    thật cho oracle/bảo đảm tính cả boost refresh (dòng tăng cường).
    """
    rng = random.Random(seed + 7919)
    true = _TrueWeights(decay)
    # Trọng số đánh giá dùng decay cố định riêng: đo recall bằng chính
    # decay của policy thì decay nhanh tự làm metric dễ (trọng số gần
    # hiện tại áp đảo) — so sánh decay phải ở cùng thước đo.
    eval_true = _TrueWeights(decay if eval_decay is None else eval_decay)
    mg = WeightedMG(slots, decay) if policy.startswith("tally") else None
    kept_value: dict[int, float] = {}  # fact -> giá trị đang lưu
    value_sum: dict[int, float] = {}
    value_n: dict[int, int] = {}
    lru_order: list[int] = []  # cũ -> mới (slots nhỏ, list là đủ)
    top_score: dict[int, float] = {}  # top_salience: điểm tĩnh lúc nạp
    violations = 0
    last_seen: dict[int, float] = {}

    def store_value(fact: int, val: float) -> None:
        if policy == "tally_avg":
            value_sum[fact] = value_sum.get(fact, 0.0) + val
            value_n[fact] = value_n.get(fact, 0) + 1
            kept_value[fact] = value_sum[fact] / value_n[fact]
        else:  # ghi đè giá trị mới nhất
            kept_value[fact] = val

    def drop_values(kept: set[int]) -> None:
        for f in list(kept_value):
            if f not in kept:
                del kept_value[f]
                value_sum.pop(f, None)
                value_n.pop(f, None)

    for t, (fact, salience, val) in enumerate(stream.mentions):
        true.add(fact, salience, t)
        eval_true.add(fact, salience, t)
        last_seen[fact] = val
        if mg is not None:
            mg.advance_to(t)
            mg.offer(fact, salience)
            if fact in mg:
                store_value(fact, val)
            drop_values(set(mg.counters))
        elif policy == "lru":
            if fact in lru_order:
                lru_order.remove(fact)
            lru_order.append(fact)
            if len(lru_order) > slots:
                lru_order.pop(0)
            store_value(fact, val)
            drop_values(set(lru_order))
        elif policy == "top_salience":
            # Điểm salience tĩnh: chỉ nạp khi điểm lần nhắc này thắng
            # điểm nhỏ nhất đang giữ; không decay, không cộng dồn.
            if fact in top_score:
                top_score[fact] = max(top_score[fact], salience)
                store_value(fact, val)
            elif len(top_score) < slots:
                top_score[fact] = salience
                store_value(fact, val)
            else:
                worst = min(top_score, key=lambda f: top_score[f])
                if salience > top_score[worst]:
                    del top_score[worst]
                    top_score[fact] = salience
                    store_value(fact, val)
                    drop_values(set(top_score))
        elif policy == "oracle":
            store_value(fact, val)  # giữ mọi giá trị, chọn slot ở cuối
        else:
            raise ValueError(f"policy không biết: {policy}")

        if read_every and t > 0 and t % read_every == 0:
            ws, tot = true.snapshot(t)
            if tot > 0:
                x = rng.random() * tot
                acc = 0.0
                chosen = None
                for f, w in ws.items():
                    acc += w
                    if acc >= x:
                        chosen = f
                        break
                if chosen is not None:
                    if mg is not None and refresh_boost > 0:
                        if mg.boost(chosen, refresh_boost):
                            true.add(chosen, refresh_boost, t)
                    elif policy == "lru" and chosen in lru_order:
                        lru_order.remove(chosen)
                        lru_order.append(chosen)

        if (
            check_guarantee_every
            and mg is not None
            and t > 0
            and t % check_guarantee_every == 0
        ):
            ws, tot = true.snapshot(t)
            threshold = tot / (slots + 1)
            for f, w in ws.items():
                if w > threshold * (1.0 + 1e-9) and f not in mg:
                    violations += 1

    t_end = len(stream.mentions)
    ws, tot = eval_true.snapshot(t_end)
    if mg is not None:
        kept = set(mg.counters)
    elif policy == "lru":
        kept = set(lru_order)
    elif policy == "top_salience":
        kept = set(top_score)
    else:  # oracle
        kept = set(sorted(ws, key=lambda f: -ws[f])[:slots])

    weighted_recall = sum(ws.get(f, 0.0) for f in kept) / tot if tot else 0.0
    threshold = tot / (slots + 1)
    heavy = [f for f, w in ws.items() if w > threshold]
    heavy_recall = (
        sum(1 for f in heavy if f in kept) / len(heavy) if heavy else 1.0
    )
    upd = [f for f in stream.updated if f in ws]
    upd_ok = sum(
        1
        for f in upd
        if f in kept and abs(kept_value.get(f, 1e9) - stream.final_value.get(f, last_seen.get(f, 0.0))) < 1e-9
    )
    kept_with_value = [f for f in kept if f in kept_value]
    stale = sum(
        1
        for f in kept_with_value
        if abs(kept_value[f] - stream.final_value.get(f, last_seen.get(f, 0.0))) >= 1e-9
    )
    return SlotReport(
        policy=policy,
        slots=slots,
        weighted_recall=weighted_recall,
        heavy_recall=heavy_recall,
        updated_accuracy=upd_ok / len(upd) if upd else 1.0,
        stale_rate=stale / len(kept_with_value) if kept_with_value else 0.0,
        guarantee_violations=violations,
        kept=len(kept),
    )
