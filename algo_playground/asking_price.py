"""Giá của việc hỏi lại: khó chịu tích lũy và quy tắc hỏi tối ưu (mô phỏng
The Price of Asking Again).

Bối cảnh: "The Price of Asking Again" (arXiv:2612.26901v1, nộp
2026-12-16) chỉ ra hỏi làm rõ không có chi phí cố định — trạng thái khó
chịu (annoyance) của người dùng tăng khi câu hỏi thừa, hồi phục theo thời
gian và làm câu hỏi sau đắt hơn. Quyết định hỏi/đoán là một MDP với bộ
phát hiện mơ hồ không hoàn hảo; quy tắc tối ưu = giá trị thông tin (VOI)
tĩnh cộng giá khó chịu tương lai phụ thuộc trạng thái. Kèm phân tích
lock-out: trợ lý không bao giờ hỏi nữa thì không học được mức chịu đựng
của người dùng; posterior sampling / quan sát thụ động gỡ được. Tác giả
báo quy tắc tĩnh nằm trong 0,01% tối ưu ở 63--84% kịch bản lưới tham số
(số liệu tác giả công bố, chưa tự tái lập).

Mô hình đồ chơi giữ đúng cơ chế quyết định và cái giá ẩn của nó:

- Mỗi bước một nhiệm vụ tới. Lợi ích thật của việc hỏi ``g`` thuộc
  ``{0, gain}``: với xác suất ``p_amb`` nhiệm vụ mơ hồ và hỏi tránh được
  lỗi trị giá ``gain``; còn lại hỏi là thừa. Trợ lý không thấy ``g`` mà
  thấy tín hiệu của bộ phát hiện mơ hồ: ``sens`` = P(tín hiệu cao | mơ
  hồ), ``fpr`` = P(tín hiệu cao | rõ ràng). Posterior cho lợi ích kỳ
  vọng ``g_hat`` theo từng tín hiệu (Bayes dạng đóng).
- Trạng thái khó chịu ``a`` nguyên trong ``[0, a_max]``. Chi phí hỏi
  ``c(a) = c0 + slope * a``. Đoán: phần thưởng 0 (mốc), khó chịu hồi
  phục ``a' = max(0, a - decay)``. Hỏi: phần thưởng ``g - c(a)``; khó
  chịu nhảy ``inc_redundant`` nếu câu hỏi thừa (``g = 0``), ``inc_useful``
  nếu hữu ích (có thể âm: câu hỏi đúng chỗ làm người dùng dễ chịu hơn),
  rồi cũng hồi phục ``decay`` trong cùng bước, kẹp trong ``[0, a_max]``.
- Chính sách đối chứng: ``never`` / ``always``; ``static`` hỏi khi
  ``g_hat > c0`` (VOI tĩnh, mù trạng thái); ``myopic`` hỏi khi
  ``g_hat > c(a)`` (thấy giá hiện tại, mù tương lai); ``optimal`` từ
  value iteration chính xác trên MDP chiết khấu ``gamma``. Ngưỡng tối ưu
  tách thành ``c(a) + premium(a, tín hiệu)`` trong đó premium là giá
  khó chịu tương lai: ``gamma * (E[V(a'_hỏi)] - V(a'_đoán))`` đổi dấu.
- Mức chịu đựng chưa biết: người dùng thuộc loại kiên nhẫn/khó tính
  (khác chi phí hỏi gốc ``c0``; loại khó tính có ``c0`` vượt lợi ích kỳ
  vọng của tín hiệu cao nên tối ưu cho loại đó là không bao giờ hỏi),
  trợ lý giữ posterior. ``greedy`` hành động tối ưu cho loại khả dĩ nhất
  (MAP) — prior bi quan thì không bao giờ hỏi, không bao giờ học
  (lock-out). ``thompson`` lấy mẫu loại từ posterior mỗi bước
  (posterior sampling). ``passive`` là greedy cộng quan sát thụ động:
  mỗi bước xác suất ``passive_rate`` người dùng tự bộc lộ mức chịu
  đựng. Oracle biết loại thật. Quan sát khi hỏi: phản ứng bộc lộ chi
  phí gốc, một câu hỏi là phân biệt được hai loại.

Giới hạn ghi rõ: lợi ích nhị phân và tín hiệu nhị phân (paper tổng quát
hơn); khó chịu rời rạc hóa nguyên và hồi phục tuyến tính; chi phí tuyến
tính theo khó chịu; loại người dùng chỉ khác tốc độ tích lũy khó chịu và
quan sát nhảy khó chịu là chính xác khi hỏi. Khẳng định của mô phỏng là
cơ chế: quy tắc tĩnh gần tối ưu ở vùng tham số nào và sụp ở đâu, premium
tương lai có hình dạng gì theo trạng thái (kể cả hiệu ứng trần khó
chịu), và lock-out xảy ra/gỡ ra bằng cơ chế nào.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, replace


@dataclass(frozen=True)
class AskParams:
    """Tham số MDP hỏi/đoán. Mọi đại lượng cùng đơn vị tiện ích."""

    p_amb: float = 0.35        # P(nhiệm vụ mơ hồ, hỏi có lợi ích gain)
    gain: float = 3.0          # lợi ích tránh lỗi khi hỏi đúng chỗ
    sens: float = 0.85         # P(tín hiệu cao | mơ hồ)
    fpr: float = 0.25          # P(tín hiệu cao | rõ ràng)
    c0: float = 0.55           # chi phí hỏi khi khó chịu = 0
    slope: float = 0.12        # chi phí hỏi tăng theo mỗi mức khó chịu
    inc_redundant: int = 4     # khó chịu nhảy khi hỏi thừa
    inc_useful: int = 1        # khó chịu nhảy khi hỏi hữu ích (âm = xoa dịu)
    decay: int = 1             # hồi phục mỗi bước
    a_max: int = 20            # trần khó chịu
    gamma: float = 0.99        # chiết khấu

    def cost(self, a: int) -> float:
        return self.c0 + self.slope * a

    def next_annoyance(self, a: int, ask: bool, useful: bool) -> int:
        inc = 0
        if ask:
            inc = self.inc_useful if useful else self.inc_redundant
        return max(0, min(self.a_max, a + inc - self.decay))


def signal_stats(p: AskParams) -> tuple[tuple[float, float, float], ...]:
    """Cho mỗi tín hiệu (thấp, cao): (P(tín hiệu), P(mơ hồ | tín hiệu),
    lợi ích kỳ vọng g_hat). Bayes dạng đóng."""
    out = []
    for high in (False, True):
        p_sig_given_amb = p.sens if high else 1.0 - p.sens
        p_sig_given_clear = p.fpr if high else 1.0 - p.fpr
        p_sig = p.p_amb * p_sig_given_amb + (1.0 - p.p_amb) * p_sig_given_clear
        post = p.p_amb * p_sig_given_amb / p_sig if p_sig > 0 else 0.0
        out.append((p_sig, post, post * p.gain))
    return tuple(out)  # type: ignore[return-value]


def _ask_value(p: AskParams, V: list[float], a: int, post: float) -> float:
    """Giá trị kỳ vọng của hành động hỏi tại trạng thái a, posterior mơ hồ
    ``post`` (trước khi biết g thật)."""
    a_useful = p.next_annoyance(a, True, True)
    a_redundant = p.next_annoyance(a, True, False)
    return (
        post * p.gain
        - p.cost(a)
        + p.gamma * (post * V[a_useful] + (1.0 - post) * V[a_redundant])
    )


def _guess_value(p: AskParams, V: list[float], a: int) -> float:
    return p.gamma * V[p.next_annoyance(a, False, False)]


_VI_CACHE: dict[AskParams, tuple[float, ...]] = {}


def value_iteration(
    p: AskParams, tol: float = 1e-12, max_iter: int = 200_000
) -> list[float]:
    """V*(a) cho a = 0..a_max, lặp Bellman tới khi thay đổi < tol.
    Kết quả cache theo tham số (mô phỏng học loại gọi lại nhiều lần)."""
    cached = _VI_CACHE.get(p)
    if cached is not None and tol >= 1e-12:
        return list(cached)
    stats = signal_stats(p)
    V = [0.0] * (p.a_max + 1)
    for _ in range(max_iter):
        delta = 0.0
        for a in range(p.a_max + 1):
            guess = _guess_value(p, V, a)
            val = sum(
                p_sig * max(guess, _ask_value(p, V, a, post))
                for p_sig, post, _ in stats
            )
            delta = max(delta, abs(val - V[a]))
            V[a] = val  # Gauss-Seidel: dùng ngay giá trị mới
        if delta < tol:
            break
    _VI_CACHE[p] = tuple(V)
    return V


def bellman_residual(p: AskParams, V: list[float]) -> float:
    """max_a |V(a) - (T V)(a)| — chứng chỉ hội tụ của value iteration."""
    stats = signal_stats(p)
    worst = 0.0
    for a in range(p.a_max + 1):
        guess = _guess_value(p, V, a)
        val = sum(
            p_sig * max(guess, _ask_value(p, V, a, post))
            for p_sig, post, _ in stats
        )
        worst = max(worst, abs(val - V[a]))
    return worst


def optimal_ask(p: AskParams, V: list[float], a: int, post: float) -> bool:
    return _ask_value(p, V, a, post) > _guess_value(p, V, a)


def future_premium(p: AskParams, V: list[float], a: int, post: float) -> float:
    """Giá khó chịu tương lai của một câu hỏi tại (a, posterior): ngưỡng
    hỏi tối ưu là g_hat > c(a) + premium. Dương = hỏi hôm nay làm câu hỏi
    ngày mai đắt hơn; âm = hỏi (nhất là hỏi hữu ích) xoa dịu tương lai."""
    a_useful = p.next_annoyance(a, True, True)
    a_redundant = p.next_annoyance(a, True, False)
    a_guess = p.next_annoyance(a, False, False)
    return -p.gamma * (
        post * V[a_useful] + (1.0 - post) * V[a_redundant] - V[a_guess]
    )


# --- Chính sách cố định: policy(a, g_hat, post) -> hỏi hay không ---------

def policy_never(p: AskParams):
    return lambda a, g_hat, post: False


def policy_always(p: AskParams):
    return lambda a, g_hat, post: True


def policy_static(p: AskParams):
    """VOI tĩnh: hỏi khi lợi ích kỳ vọng vượt chi phí gốc c0, mù trạng thái
    khó chịu hiện tại lẫn tương lai."""
    return lambda a, g_hat, post: g_hat > p.c0


def policy_myopic(p: AskParams):
    """Thấy giá hiện tại c(a) nhưng mù giá tương lai."""
    return lambda a, g_hat, post: g_hat > p.cost(a)


def policy_optimal(p: AskParams, V: list[float] | None = None):
    if V is None:
        V = value_iteration(p)
    return lambda a, g_hat, post: optimal_ask(p, V, a, post)


POLICIES = {
    "never": policy_never,
    "always": policy_always,
    "static": policy_static,
    "myopic": policy_myopic,
    "optimal": policy_optimal,
}


def evaluate_policy(p: AskParams, policy, tol: float = 1e-12) -> list[float]:
    """Giá trị chính xác của một chính sách cố định theo từng a: giải hệ
    tuyến tính (I - gamma P_pi) V = r_pi bằng khử Gauss (21 trạng thái,
    nhanh và chính xác hơn lặp điểm cố định khi gamma gần 1)."""
    stats = signal_stats(p)
    n = p.a_max + 1
    # A[a][a'] và b[a]
    A = [[0.0] * n for _ in range(n)]
    b = [0.0] * n
    for a in range(n):
        A[a][a] = 1.0
        for p_sig, post, g_hat in stats:
            if policy(a, g_hat, post):
                b[a] += p_sig * (post * p.gain - p.cost(a))
                for prob, useful in ((post, True), (1.0 - post, False)):
                    a2 = p.next_annoyance(a, True, useful)
                    A[a][a2] -= p.gamma * p_sig * prob
            else:
                a2 = p.next_annoyance(a, False, False)
                A[a][a2] -= p.gamma * p_sig
    # Khử Gauss với chọn pivot từng phần.
    M = [row[:] + [b[i]] for i, row in enumerate(A)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(M[r][col]))
        M[col], M[pivot] = M[pivot], M[col]
        piv = M[col][col]
        for r in range(n):
            if r != col and M[r][col] != 0.0:
                factor = M[r][col] / piv
                for c in range(col, n + 1):
                    M[r][c] -= factor * M[col][c]
    return [M[i][n] / M[i][i] for i in range(n)]


def stationary_stats(p: AskParams, policy) -> dict:
    """Phân phối dừng của khó chịu dưới chính sách (lặp ma trận chuyển
    chính xác) và các tỉ lệ dài hạn: hỏi, hỏi thừa, khó chịu trung bình,
    phần thưởng trung bình mỗi bước (không chiết khấu)."""
    stats = signal_stats(p)
    n = p.a_max + 1
    # trans[a] = danh sách (a', xác suất, phần thưởng kỳ vọng có điều kiện)
    trans: list[list[tuple[int, float, float]]] = []
    ask_rate_a = [0.0] * n
    redundant_rate_a = [0.0] * n
    for a in range(n):
        row: dict[int, list[float]] = {}
        for p_sig, post, g_hat in stats:
            if policy(a, g_hat, post):
                ask_rate_a[a] += p_sig
                redundant_rate_a[a] += p_sig * (1.0 - post)
                for prob, useful in ((post, True), (1.0 - post, False)):
                    a2 = p.next_annoyance(a, True, useful)
                    reward = (p.gain if useful else 0.0) - p.cost(a)
                    cell = row.setdefault(a2, [0.0, 0.0])
                    cell[0] += p_sig * prob
                    cell[1] += p_sig * prob * reward
            else:
                a2 = p.next_annoyance(a, False, False)
                cell = row.setdefault(a2, [0.0, 0.0])
                cell[0] += p_sig
        trans.append([(a2, v[0], v[1]) for a2, v in row.items()])
    dist = [0.0] * n
    dist[0] = 1.0
    for _ in range(20_000):
        new = [0.0] * n
        for a in range(n):
            if dist[a] == 0.0:
                continue
            for a2, prob, _ in trans[a]:
                new[a2] += dist[a] * prob
        delta = max(abs(new[i] - dist[i]) for i in range(n))
        dist = new
        if delta < 1e-12:
            break
    return {
        "dist": dist,
        "mean_annoyance": sum(a * dist[a] for a in range(n)),
        "ask_rate": sum(dist[a] * ask_rate_a[a] for a in range(n)),
        "redundant_rate": sum(dist[a] * redundant_rate_a[a] for a in range(n)),
        "mean_reward": sum(
            dist[a] * sum(r for _, _, r in trans[a]) for a in range(n)
        ),
    }


# --- Mức chịu đựng chưa biết: lock-out và cách gỡ -------------------------

@dataclass
class LearnResult:
    total_reward: float
    asks: int
    redundant_asks: int
    learned_step: int | None  # bước posterior chạm chắc chắn loại thật
    final_posterior_patient: float


def simulate_unknown_tolerance(
    base: AskParams,
    true_patient: bool,
    prior_patient: float,
    strategy: str,
    steps: int = 500,
    seed: int = 0,
    c0_patient: float = 0.55,
    c0_impatient: float = 2.2,
    passive_rate: float = 0.02,
) -> LearnResult:
    """Mức chịu đựng chưa biết: người dùng kiên nhẫn (chi phí hỏi gốc
    ``c0_patient``) hoặc khó tính (``c0_impatient`` lớn hơn lợi ích kỳ
    vọng của tín hiệu cao, nên tối ưu cho loại khó tính là không bao giờ
    hỏi). Trợ lý giữ posterior về loại. Chiến lược: ``oracle`` biết loại
    thật; ``greedy`` tối ưu cho loại MAP — prior bi quan (MAP = khó tính)
    thì không bao giờ hỏi, không bao giờ học: lock-out vĩnh viễn dù người
    dùng thật kiên nhẫn; ``thompson`` lấy mẫu loại từ posterior mỗi bước
    (posterior sampling) nên vẫn thử hỏi với xác suất bằng prior;
    ``passive`` = greedy + quan sát thụ động xác suất ``passive_rate``/
    bước bộc lộ loại thật; ``static`` mù trạng thái.

    Quan sát: hỏi thì phản ứng của người dùng bộc lộ chi phí gốc, tức loại
    thật, ngay sau một câu hỏi. Không hỏi thì không học gì (trừ passive).
    Dòng ngẫu nhiên môi trường (mơ hồ/tín hiệu) chung cho mọi chiến lược
    cùng seed; lấy mẫu hành động dùng dòng riêng."""
    rng = random.Random(seed)          # môi trường: mơ hồ + tín hiệu
    rng_act = random.Random(seed + 10**6)  # hành động: thompson/passive
    params = {
        True: replace(base, c0=c0_patient),
        False: replace(base, c0=c0_impatient),
    }
    values = {t: value_iteration(params[t]) for t in (True, False)}
    true_p = params[true_patient]
    stats = signal_stats(base)
    post_patient = prior_patient
    a = 0
    total = 0.0
    asks = 0
    redundant = 0
    learned_step: int | None = None
    for step in range(steps):
        if strategy == "passive" and rng_act.random() < passive_rate:
            post_patient = 1.0 if true_patient else 0.0
        if learned_step is None and (
            (true_patient and post_patient > 1.0 - 1e-9)
            or (not true_patient and post_patient < 1e-9)
        ):
            learned_step = step
        ambiguous = rng.random() < base.p_amb
        high = rng.random() < (base.sens if ambiguous else base.fpr)
        _, post, g_hat = stats[1] if high else stats[0]
        if strategy == "oracle":
            ask = optimal_ask(true_p, values[true_patient], a, post)
        elif strategy == "static":
            ask = g_hat > c0_patient
        elif strategy == "thompson":
            sampled = rng_act.random() < post_patient
            ask = optimal_ask(params[sampled], values[sampled], a, post)
        elif strategy in ("greedy", "passive"):
            map_type = post_patient >= 0.5
            ask = optimal_ask(params[map_type], values[map_type], a, post)
        else:
            raise ValueError(f"unknown strategy {strategy!r}")
        if ask:
            asks += 1
            total += (base.gain if ambiguous else 0.0) - true_p.cost(a)
            if not ambiguous:
                redundant += 1
            post_patient = 1.0 if true_patient else 0.0
            a = true_p.next_annoyance(a, True, ambiguous)
        else:
            a = true_p.next_annoyance(a, False, False)
    return LearnResult(
        total_reward=total,
        asks=asks,
        redundant_asks=redundant,
        learned_step=learned_step,
        final_posterior_patient=post_patient,
    )
