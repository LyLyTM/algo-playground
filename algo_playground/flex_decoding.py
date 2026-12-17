"""Ngoại suy logits thất bại (Failure Logit Extrapolation, FLEx).

Nguồn cảm hứng: Thanks for Failing: Better Test-Time Search from Wrong
Attempts (arXiv:2612.21487v1, nộp 2026-12-14). Hai nguyên thủy sinh mẫu
lúc kiểm thử: *independent* (mẫu độc lập từ cùng ngữ cảnh — đa dạng
nhưng không học từ thất bại) và *sequential* (điều kiện hóa trên các
lần thử sai trước — học được nhưng kém đa dạng, dễ kẹt trong lối suy
luận sai). FLEx là giải mã tương phản không huấn luyện: ngoại suy hiệu
logits giữa hai nguyên thủy. Tác giả báo solve@8 hơn independent
+3,3 điểm % và hơn sequential +11,5 điểm % trung bình trên sáu
benchmark toán/code/làm-theo-chỉ-dẫn, tám mô hình 4B–235B; đa dạng đáp
án +5,9 điểm %; lợi ích tăng khi giữ nhiều lần thử sai hơn và ngân
sách mẫu lớn hơn (số liệu tác giả công bố, chưa tự tái lập ở đây).
Abstract không nêu dấu/hệ số ngoại suy cụ thể, nên module này quét hệ
số có dấu cả hai chiều và để dữ liệu đồ chơi tự nói.

Mô hình đồ chơi, cô lập cơ chế:

- **Bài toán**: ``K`` cách tiếp cận (đáp án ứng viên), đúng một cách
  đúng (chỉ số 0), một *họ bẫy* gồm vài cách sai nhưng hấp dẫn (logits
  nền cao, cùng họ suy luận), còn lại trung tính mỗi cách một họ.
  Logits nền ``z`` là của nguyên thủy independent.
- **Sequential shift**: khi một cách đã thử và sai, logits tuần tự
  dịch theo hai lực đối nghịch: *tránh lặp* (``-avoid`` cho chính cách
  đã thử — phần "học từ thất bại" tốt) và *neo họ* (``+anchor`` cho
  mọi cách cùng họ với một thất bại, bão hòa ở ``anchor_cap`` thất
  bại — phần "kẹt trong lối sai"). ``z_seq = z + shift``.
- **FLEx có dấu**: ``z(alpha) = z + alpha * shift``. ``alpha = 0`` là
  independent, ``alpha = 1`` là sequential, ``0 < alpha < 1`` là nội
  suy (trung bình logits), ``alpha > 1`` khuếch đại hướng tuần tự,
  ``alpha < 0`` ngoại suy *ngược* hướng tuần tự (đẩy khỏi họ đã thất
  bại nhưng cũng mời thử lại chính cách đã sai). Câu hỏi trung tâm:
  dấu nào thắng, và nó phụ thuộc tỉ lệ ``avoid/anchor`` ra sao.
- **Oracle chính xác**: shift chỉ phụ thuộc *tập* cách đã thất bại
  (không thứ tự) nên solve@k, số đáp án khác nhau kỳ vọng, số lần lặp
  và tỉ lệ lần thử rơi vào họ bẫy đều tính đúng bằng DP trên bitmask
  tập thất bại — không nhiễu Monte Carlo. Bản giữ ``m`` thất bại gần
  nhất (thứ tự quan trọng) dùng mô phỏng Monte Carlo có seed.
- **Đối chứng nhiệt độ**: independent ở nhiệt độ ``T`` chỉnh để khớp
  độ đa dạng của FLEx — kiểm tra lợi ích có chỉ là "đa dạng hơn" hay
  là hướng dịch chuyển mang thông tin thật.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from functools import lru_cache


@dataclass(frozen=True)
class FlexProblem:
    """Một bài toán đồ chơi: logits nền + họ của từng cách tiếp cận.

    Cách đúng luôn là chỉ số 0; họ bẫy là họ 1 (nếu có).
    """

    logits: tuple[float, ...]
    families: tuple[int, ...]

    @property
    def k(self) -> int:
        return len(self.logits)


def make_problem(
    rng: random.Random,
    *,
    trap_size: int = 3,
    neutral_size: int = 4,
    mu_correct: float = 0.0,
    mu_trap: float = 1.2,
    mu_neutral: float = -0.5,
    sd_correct: float = 0.7,
    sd_trap: float = 0.4,
    sd_neutral: float = 0.7,
) -> FlexProblem:
    """Sinh bài toán: 1 cách đúng, họ bẫy hấp dẫn, phần còn lại trung tính."""
    logits = [rng.gauss(mu_correct, sd_correct)]
    logits += [rng.gauss(mu_trap, sd_trap) for _ in range(trap_size)]
    logits += [rng.gauss(mu_neutral, sd_neutral) for _ in range(neutral_size)]
    families = [0] + [1] * trap_size + [2 + i for i in range(neutral_size)]
    return FlexProblem(tuple(logits), tuple(families))


def make_problems(n: int, seed: int = 7, **kwargs) -> list[FlexProblem]:
    rng = random.Random(seed)
    return [make_problem(rng, **kwargs) for _ in range(n)]


def sequential_shift(
    problem: FlexProblem,
    failed: frozenset[int] | set[int] | tuple[int, ...],
    *,
    avoid: float = 1.0,
    anchor: float = 0.5,
    anchor_cap: int = 2,
) -> tuple[float, ...]:
    """Dịch chuyển logits tuần tự do các thất bại đã giữ trong ngữ cảnh."""
    fam_failures: dict[int, int] = {}
    failed_set = set(failed)
    for i in failed_set:
        fam = problem.families[i]
        fam_failures[fam] = fam_failures.get(fam, 0) + 1
    shift = []
    for i in range(problem.k):
        s = anchor * min(fam_failures.get(problem.families[i], 0), anchor_cap)
        if i in failed_set:
            s -= avoid
        shift.append(s)
    return tuple(shift)


def flex_logits(
    problem: FlexProblem,
    failed,
    alpha: float,
    *,
    avoid: float = 1.0,
    anchor: float = 0.5,
    anchor_cap: int = 2,
    temperature: float = 1.0,
) -> tuple[float, ...]:
    """Logits FLEx có dấu: ``(z + alpha * shift) / temperature``."""
    shift = sequential_shift(
        problem, failed, avoid=avoid, anchor=anchor, anchor_cap=anchor_cap
    )
    return tuple(
        (z + alpha * s) / temperature for z, s in zip(problem.logits, shift)
    )


@lru_cache(maxsize=None)
def _shift_table(
    problem: FlexProblem, avoid: float, anchor: float, anchor_cap: int
) -> tuple[tuple[float, ...], ...]:
    """Shift tuần tự cho mọi mặt nạ thất bại; cache theo bài toán/tham số."""
    table = []
    for mask in range(1 << (problem.k - 1)):
        failed = {i for i in range(1, problem.k) if mask >> (i - 1) & 1}
        table.append(
            sequential_shift(
                problem,
                failed,
                avoid=avoid,
                anchor=anchor,
                anchor_cap=anchor_cap,
            )
        )
    return tuple(table)


@lru_cache(maxsize=None)
def _transitions(
    problem: FlexProblem,
) -> tuple[tuple[tuple[int, int, float, float], ...], ...]:
    """Chuyển trạng thái DP: (chỉ số cách, mặt nạ kế, mới?, họ bẫy?)."""
    table = []
    for mask in range(1 << (problem.k - 1)):
        row = []
        for i in range(1, problem.k):
            bit = 1 << (i - 1)
            row.append(
                (
                    i,
                    mask | bit,
                    0.0 if mask & bit else 1.0,
                    1.0 if problem.families[i] == 1 else 0.0,
                )
            )
        table.append(tuple(row))
    return tuple(table)


def softmax(logits) -> tuple[float, ...]:
    m = max(logits)
    exps = [math.exp(x - m) for x in logits]
    total = sum(exps)
    return tuple(e / total for e in exps)


def exact_metrics(
    problem: FlexProblem,
    alpha: float,
    budget: int = 8,
    *,
    avoid: float = 1.0,
    anchor: float = 0.5,
    anchor_cap: int = 2,
    temperature: float = 1.0,
    ban_tried: bool = False,
) -> dict[str, float]:
    """solve@budget + đa dạng/lặp/bẫy kỳ vọng, đúng bằng DP bitmask.

    Trạng thái là bitmask các cách sai đã thử (cách đúng kết thúc quá
    trình). ``ban_tried`` là đối chứng "học hoàn hảo": cấm thử lại
    cách đã sai, không neo họ (alpha bị bỏ qua).
    """
    k = problem.k
    shifts = _shift_table(problem, avoid, anchor, anchor_cap)
    # Xác suất chọn từng cách tại mỗi mặt nạ thất bại, tiền tính một lần.
    probs_by_mask: list[tuple[float, ...]] = []
    for mask in range(1 << (k - 1)):
        if ban_tried:
            logits = tuple(
                z - (1e9 if i >= 1 and mask >> (i - 1) & 1 else 0.0)
                for i, z in enumerate(problem.logits)
            )
        else:
            logits = tuple(
                (z + alpha * s) / temperature
                for z, s in zip(problem.logits, shifts[mask])
            )
        probs_by_mask.append(softmax(logits))

    # DP ngược theo số lần thử còn lại; bốn mảng song song giữ
    # (solve, unique, repeats, trap_attempts) kỳ vọng từ mỗi mặt nạ.
    # unique đếm cách đúng khi nó được chọn (nó luôn mới).
    n_masks = 1 << (k - 1)
    transitions = _transitions(problem)
    solve_arr = [0.0] * n_masks
    unique_arr = [0.0] * n_masks
    repeats_arr = [0.0] * n_masks
    trap_arr = [0.0] * n_masks
    masks_by_popcount: list[list[int]] = [[] for _ in range(k)]
    for mask in range(n_masks):
        masks_by_popcount[bin(mask).count("1")].append(mask)
    for remaining in range(1, budget + 1):
        new_solve = [0.0] * n_masks
        new_unique = [0.0] * n_masks
        new_repeats = [0.0] * n_masks
        new_trap = [0.0] * n_masks
        # Mặt nạ có nhiều thất bại hơn số lần thử đã dùng là không tới được.
        reachable = [
            mask
            for popcount in range(min(budget - remaining, k - 1) + 1)
            for mask in masks_by_popcount[popcount]
        ]
        for mask in reachable:
            p = probs_by_mask[mask]
            solve = p[0]
            unique = p[0]
            repeats = 0.0
            trap = 0.0
            for i, nxt_mask, is_new, is_trap in transitions[mask]:
                pi = p[i]
                solve += pi * solve_arr[nxt_mask]
                unique += pi * (is_new + unique_arr[nxt_mask])
                repeats += pi * ((1.0 - is_new) + repeats_arr[nxt_mask])
                trap += pi * (is_trap + trap_arr[nxt_mask])
            new_solve[mask] = solve
            new_unique[mask] = unique
            new_repeats[mask] = repeats
            new_trap[mask] = trap
        solve_arr, unique_arr = new_solve, new_unique
        repeats_arr, trap_arr = new_repeats, new_trap
    solve, unique, repeats, trap = (
        solve_arr[0],
        unique_arr[0],
        repeats_arr[0],
        trap_arr[0],
    )
    return {
        "solve": solve,
        "unique": unique,
        "repeats": repeats,
        "trap_attempts": trap,
    }


def average_metrics(
    problems: list[FlexProblem], alpha: float, budget: int = 8, **kwargs
) -> dict[str, float]:
    """Trung bình exact_metrics trên một tập bài toán."""
    totals: dict[str, float] = {}
    for problem in problems:
        m = exact_metrics(problem, alpha, budget, **kwargs)
        for key, value in m.items():
            totals[key] = totals.get(key, 0.0) + value
    return {key: value / len(problems) for key, value in totals.items()}


def best_alpha(
    problems: list[FlexProblem],
    alphas,
    budget: int = 8,
    **kwargs,
) -> tuple[float, dict[str, float]]:
    """Alpha cho solve@budget trung bình cao nhất trên lưới cho trước."""
    best_a, best_m = None, None
    for alpha in alphas:
        m = average_metrics(problems, alpha, budget, **kwargs)
        if best_m is None or m["solve"] > best_m["solve"]:
            best_a, best_m = alpha, m
    return best_a, best_m


def simulate_retained(
    problems: list[FlexProblem],
    alpha: float,
    *,
    budget: int = 8,
    retained: int = 8,
    trials_per_problem: int = 200,
    seed: int = 11,
    avoid: float = 1.0,
    anchor: float = 0.5,
    anchor_cap: int = 2,
) -> dict[str, float]:
    """Monte Carlo khi chỉ giữ ``retained`` thất bại gần nhất trong ngữ cảnh.

    ``retained=0`` thoái hóa thành independent bất kể alpha.
    """
    rng = random.Random(seed)
    solved = 0
    unique_total = 0
    runs = 0
    for problem in problems:
        for _ in range(trials_per_problem):
            failed: list[int] = []
            seen: set[int] = set()
            for _attempt in range(budget):
                context = failed[-retained:] if retained > 0 else []
                p = softmax(
                    flex_logits(
                        problem,
                        context,
                        alpha,
                        avoid=avoid,
                        anchor=anchor,
                        anchor_cap=anchor_cap,
                    )
                )
                r = rng.random()
                acc = 0.0
                choice = problem.k - 1
                for i, pi in enumerate(p):
                    acc += pi
                    if r < acc:
                        choice = i
                        break
                seen.add(choice)
                if choice == 0:
                    solved += 1
                    break
                failed.append(choice)
            unique_total += len(seen)
            runs += 1
    return {"solve": solved / runs, "unique": unique_total / runs}


def temperature_for_unique(
    problems: list[FlexProblem],
    target_unique: float,
    budget: int = 8,
    *,
    lo: float = 0.05,
    hi: float = 50.0,
    iterations: int = 40,
) -> float:
    """Nhiệt độ independent khớp số đáp án khác nhau kỳ vọng cho trước.

    Unique tăng đơn điệu theo nhiệt độ (giới hạn trên là lấy mẫu đều),
    nên chia đôi được. Nếu mục tiêu vượt giới hạn đều, trả ``hi``.
    """
    def unique_at(t: float) -> float:
        return average_metrics(problems, 0.0, budget, temperature=t)["unique"]

    if unique_at(hi) <= target_unique:
        return hi
    for _ in range(iterations):
        mid = math.sqrt(lo * hi)
        if unique_at(mid) < target_unique:
            lo = mid
        else:
            hi = mid
    return math.sqrt(lo * hi)
