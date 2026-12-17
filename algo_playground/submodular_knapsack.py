"""Submodular knapsack: tỉ lệ 1-1/e tốn bao nhiêu value query
(mô phỏng arXiv:2612.21633).

Paper "Faster Greedy Algorithms and a Query Lower Bound for
Knapsack-Constrained Monotone Submodular Maximization" (Jiang, Chen,
Zhang, Yang, Chen, nộp 2026-12-14) hỏi: cần bao nhiêu lần truy vấn giá
trị (value query ``f(S)``) để đạt tỉ lệ xấp xỉ tối ưu ``1-1/e`` cho
hàm submodular đơn điệu không âm dưới một ràng buộc knapsack? Greedy
trước đó tốn ``O(n^4)`` query; paper cho thuật toán xác định
``O(n^3)`` (khớp độ chính xác mỗi lần mở rộng greedy với thang của tập
liệt kê) và ``O(n^2)`` (bỏ liệt kê cặp), và chứng minh mọi thuật toán
xác định bảo đảm ``1-1/e`` cần ``Omega(n^{4/3})`` query worst-case,
ngay cả unit cost với ngân sách ``floor(n^{2/3})`` — bằng cách dựng
câu trả lời oracle thừa nhận một mở rộng submodular với tập tối ưu ẩn.

Abstract không nêu construction cụ thể, nên bản mô phỏng này đo cơ chế
bằng họ thuật toán greedy cổ điển trên hàm coverage có trọng số, với
oracle brute-force ``2^n`` và đếm query trung thực:

- ``f(S)`` = tổng trọng số phần tử vũ trụ được ít nhất một item trong
  ``S`` phủ. Đây là hàm submodular đơn điệu chuẩn; mọi marginal tính
  qua một lần gọi oracle đếm 1 query (kể cả khi cài đặt thật có thể
  tính nhanh hơn — đó chính là mô hình query của paper).
- Thuật toán: density greedy (marginal/cost), gain greedy (marginal),
  density + best singleton (modified greedy), enumerated greedy
  (liệt kê seed tới ``s`` item rồi density-fill — họ Sviridenko),
  lazy density greedy (hàng đợi ưu tiên với bound cũ, chọn y hệt
  density greedy nhờ marginal không tăng), threshold greedy một lượt
  quét theo ngưỡng mật độ (kiểu streaming/guess-OPT).
- Instance đối kháng dạng đóng: bẫy mật độ (một item rẻ mật độ cao
  chặn item lớn), bẫy gain (item đắt trung bình chặn nhiều item rẻ),
  bẫy cần liệt kê (density+singleton kẹt ~0,52, seed 1 item cứu),
  và instance chặt 1-1/e cho cardinality (bait phủ lát cắt của mọi
  tập tối ưu, tỉ số đúng ``1-(1-1/k)^k``).
- Nhiễu oracle: marginal ước lượng có nhiễu nhân, lặp query lấy trung
  bình — đo giá query của nhiễu.

Câu hỏi đo: thuật toán nào đạt gần 1-1/e trên instance nào, và mỗi
mức tỉ lệ tốn bao nhiêu query khi n tăng?
"""

from __future__ import annotations

import heapq
import math
import random
from dataclasses import dataclass, field

__all__ = [
    "CoverageInstance",
    "Result",
    "brute_force_optimum",
    "density_greedy",
    "gain_greedy",
    "density_plus_singleton",
    "enumerated_greedy",
    "lazy_density_greedy",
    "threshold_greedy",
    "random_instance",
    "density_trap",
    "gain_trap",
    "enumeration_trap",
    "tight_cardinality",
    "ratio",
    "ONE_MINUS_INV_E",
]

ONE_MINUS_INV_E = 1.0 - 1.0 / math.e


@dataclass
class CoverageInstance:
    """Hàm coverage có trọng số + cost từng item + ngân sách.

    ``sets[i]`` là tập chỉ số phần tử vũ trụ item ``i`` phủ;
    ``weights[e]`` trọng số phần tử; ``costs[i]`` chi phí; ``budget``
    ngân sách knapsack. ``queries`` đếm số lần gọi oracle giá trị.
    """

    sets: list[frozenset[int]]
    weights: list[float]
    costs: list[float]
    budget: float
    queries: int = field(default=0, repr=False)

    def __post_init__(self) -> None:
        if len(self.sets) != len(self.costs):
            raise ValueError("sets và costs phải cùng độ dài")
        if self.budget < 0:
            raise ValueError("budget âm")
        if any(c <= 0 for c in self.costs):
            raise ValueError("cost phải dương")
        if any(w < 0 for w in self.weights):
            raise ValueError("weight âm")
        for s in self.sets:
            for e in s:
                if not 0 <= e < len(self.weights):
                    raise ValueError("chỉ số phần tử ngoài vũ trụ")
        self._masks = []
        for s in self.sets:
            mask = 0
            for e in s:
                mask |= 1 << e
            self._masks.append(mask)

    @property
    def n(self) -> int:
        return len(self.sets)

    def _mask_value(self, chosen) -> float:
        mask = 0
        for i in chosen:
            mask |= self._masks[i]
        total = 0.0
        weights = self.weights
        while mask:
            lsb = mask & -mask
            total += weights[lsb.bit_length() - 1]
            mask ^= lsb
        return total

    def value(self, chosen: frozenset[int] | set[int] | tuple[int, ...]) -> float:
        """Một value query: f(S) đếm 1 query."""
        self.queries += 1
        return self._mask_value(chosen)

    def value_free(self, chosen) -> float:
        """Giá trị không đếm query (chỉ cho oracle/kiểm chứng nội bộ)."""
        return self._mask_value(chosen)

    def cost_of(self, chosen) -> float:
        return sum(self.costs[i] for i in chosen)

    def mask_of(self, chosen) -> int:
        mask = 0
        for i in chosen:
            mask |= self._masks[i]
        return mask

    def mask_weight(self, mask: int) -> float:
        total = 0.0
        weights = self.weights
        while mask:
            lsb = mask & -mask
            total += weights[lsb.bit_length() - 1]
            mask ^= lsb
        return total

    def query_marginal(self, covered_mask: int, i: int) -> float:
        """Marginal f(S+i)-f(S) qua một value query (đếm 1).

        Tính nhanh từ mask đã phủ; về mặt mô hình query đây vẫn là một
        lần hỏi oracle giá trị, nên bộ đếm tăng đúng như ``value``.
        """
        self.queries += 1
        return self.mask_weight(self._masks[i] & ~covered_mask)

    def reset_queries(self) -> None:
        self.queries = 0


@dataclass
class Result:
    chosen: tuple[int, ...]
    value: float
    cost: float
    queries: int


def _result(inst: CoverageInstance, chosen: list[int], queries: int) -> Result:
    return Result(
        chosen=tuple(sorted(chosen)),
        value=inst.value_free(chosen),
        cost=inst.cost_of(chosen),
        queries=queries,
    )


def brute_force_optimum(inst: CoverageInstance) -> Result:
    """Oracle liệt kê 2^n (DP mask tăng dần), không đếm query thuật toán."""
    size = 1 << inst.n
    covered = [0] * size
    cost = [0.0] * size
    best_mask, best_val = 0, 0.0
    for mask in range(1, size):
        lsb = mask & -mask
        i = lsb.bit_length() - 1
        prev = mask ^ lsb
        covered[mask] = covered[prev] | inst._masks[i]
        cost[mask] = cost[prev] + inst.costs[i]
        if cost[mask] > inst.budget + 1e-12:
            continue
        val = inst.mask_weight(covered[mask])
        if val > best_val + 1e-12:
            best_val, best_mask = val, mask
    best = [i for i in range(inst.n) if best_mask >> i & 1]
    return _result(inst, best, 0)


def _greedy_fill(
    inst: CoverageInstance,
    seed: list[int],
    key: str,
    noise: float = 0.0,
    rng: random.Random | None = None,
    repeats: int = 1,
) -> list[int]:
    """Greedy mở rộng từ seed; key='density' hoặc 'gain'.

    Mỗi marginal ứng viên tốn ``repeats`` query (lấy trung bình khi có
    nhiễu nhân ``noise``). Item không vừa ngân sách còn lại bị bỏ qua
    (skip, không dừng hẳn) — biến thể chuẩn của density greedy.
    """
    chosen = list(seed)
    chosen_set = set(chosen)
    spent = inst.cost_of(chosen)
    covered = inst.mask_of(chosen)
    inst.queries += 1  # query f(seed)
    while True:
        best_i, best_score, best_gain = -1, 0.0, 0.0
        for i in range(inst.n):
            if i in chosen_set or spent + inst.costs[i] > inst.budget + 1e-12:
                continue
            gain = 0.0
            for _ in range(repeats):
                g = inst.query_marginal(covered, i)
                if noise > 0 and rng is not None:
                    g *= math.exp(rng.gauss(0.0, noise))
                gain += g / repeats
            score = gain / inst.costs[i] if key == "density" else gain
            if score > best_score + 1e-15:
                best_i, best_score, best_gain = i, score, gain
        if best_i < 0 or best_gain <= 1e-15:
            return chosen
        chosen.append(best_i)
        chosen_set.add(best_i)
        spent += inst.costs[best_i]
        covered |= inst._masks[best_i]
        inst.queries += 1  # query f(S) sau khi thêm


def density_greedy(inst: CoverageInstance, **kw) -> Result:
    inst.reset_queries()
    chosen = _greedy_fill(inst, [], "density", **kw)
    return _result(inst, chosen, inst.queries)


def gain_greedy(inst: CoverageInstance, **kw) -> Result:
    inst.reset_queries()
    chosen = _greedy_fill(inst, [], "gain", **kw)
    return _result(inst, chosen, inst.queries)


def density_plus_singleton(inst: CoverageInstance) -> Result:
    """Modified greedy: max(density greedy, item đơn tốt nhất vừa ngân sách)."""
    inst.reset_queries()
    greedy = _greedy_fill(inst, [], "density")
    best_single, best_val = -1, 0.0
    for i in range(inst.n):
        if inst.costs[i] <= inst.budget + 1e-12:
            val = inst.value({i})
            if val > best_val:
                best_single, best_val = i, val
    if best_single >= 0 and best_val > inst.value_free(greedy):
        greedy = [best_single]
    return _result(inst, greedy, inst.queries)


def enumerated_greedy(inst: CoverageInstance, seed_size: int = 3) -> Result:
    """Liệt kê mọi seed <= seed_size item vừa ngân sách, density-fill từng seed.

    Đây là họ thuật toán Sviridenko: seed 3 cho bảo đảm 1-1/e nhưng
    số query bùng nổ theo n (seed O(n^3), mỗi fill O(n^2)).
    """
    from itertools import combinations

    inst.reset_queries()
    best: list[int] = []
    best_val = -1.0
    for s in range(seed_size + 1):
        for seed in combinations(range(inst.n), s):
            if inst.cost_of(seed) > inst.budget + 1e-12:
                continue
            chosen = _greedy_fill(inst, list(seed), "density")
            val = inst.value_free(chosen)
            if val > best_val + 1e-12:
                best_val, best = val, chosen
    return _result(inst, best, inst.queries)


def lazy_density_greedy(inst: CoverageInstance) -> Result:
    """Lazy greedy (Minoux): bound mật độ cũ là cận trên vì marginal
    không tăng khi tập lớn dần, nên chọn y hệt density greedy với ít
    query hơn. Mỗi lần tính lại marginal tốn 1 query."""
    inst.reset_queries()
    chosen: list[int] = []
    chosen_set: set[int] = set()
    spent = 0.0
    covered = 0
    inst.queries += 1  # query f(rỗng)
    heap: list[tuple[float, int, int]] = []  # (-density bound, item, version)
    version = 0
    for i in range(inst.n):
        if inst.costs[i] <= inst.budget + 1e-12:
            gain = inst.query_marginal(covered, i)
            heapq.heappush(heap, (-gain / inst.costs[i], i, version))
    while heap:
        neg_bound, i, ver = heapq.heappop(heap)
        if i in chosen_set or spent + inst.costs[i] > inst.budget + 1e-12:
            continue
        if ver < version:
            gain = inst.query_marginal(covered, i)
            heapq.heappush(heap, (-gain / inst.costs[i], i, version))
            continue
        # bound đã tươi và đứng đầu hàng đợi -> đúng lựa chọn density greedy
        if -neg_bound <= 1e-15:
            break
        chosen.append(i)
        chosen_set.add(i)
        spent += inst.costs[i]
        covered |= inst._masks[i]
        inst.queries += 1  # query f(S) sau khi thêm
        version += 1
    return _result(inst, chosen, inst.queries)


def threshold_greedy(
    inst: CoverageInstance, tau: float, passes: int = 1
) -> Result:
    """Quét một lượt theo thứ tự cho trước: nhận item nếu mật độ
    marginal >= tau và vừa ngân sách. Nhiều pass với tau giảm dần là
    họ streaming/guess-OPT; ở đây một tau cố định, ``passes`` lượt quét
    lại các item bị bỏ (marginal chỉ giảm nên pass sau chỉ có ích khi
    tau giảm — giữ nguyên tau thì pass thừa tốn query vô ích, cố tình
    đo điều đó)."""
    inst.reset_queries()
    chosen: list[int] = []
    chosen_set: set[int] = set()
    spent = 0.0
    covered = 0
    inst.queries += 1  # query f(rỗng)
    for _ in range(passes):
        for i in range(inst.n):
            if i in chosen_set or spent + inst.costs[i] > inst.budget + 1e-12:
                continue
            gain = inst.query_marginal(covered, i)
            if gain / inst.costs[i] >= tau and gain > 1e-15:
                chosen.append(i)
                chosen_set.add(i)
                spent += inst.costs[i]
                covered |= inst._masks[i]
                inst.queries += 1  # query f(S) sau khi thêm
    return _result(inst, chosen, inst.queries)


def ratio(result: Result, optimum: Result) -> float:
    if optimum.value <= 0:
        return 1.0
    return result.value / optimum.value


# ---------------------------------------------------------------- instances


def random_instance(
    rng: random.Random,
    n: int = 18,
    universe: int = 30,
    density: float = 0.18,
    budget_frac: float = 0.35,
    cost_lo: float = 0.5,
    cost_hi: float = 2.0,
    weight_hi: float = 1.0,
) -> CoverageInstance:
    weights = [rng.uniform(0.1, weight_hi) for _ in range(universe)]
    sets = []
    for _ in range(n):
        s = frozenset(e for e in range(universe) if rng.random() < density)
        sets.append(s)
    costs = [rng.uniform(cost_lo, cost_hi) for _ in range(n)]
    return CoverageInstance(sets, weights, costs, budget_frac * sum(costs))


def density_trap(eps: float = 0.01) -> CoverageInstance:
    """Item rẻ mật độ 2 chặn item lớn giá trị 1: density greedy -> 2*eps,
    OPT = 1. Singleton cứu hoàn toàn."""
    # phần tử 0: trọng số 2eps (item rẻ), phần tử 1: trọng số 1 (item lớn)
    return CoverageInstance(
        sets=[frozenset({0}), frozenset({1})],
        weights=[2 * eps, 1.0],
        costs=[eps, 1.0],
        budget=1.0,
    )


def gain_trap(m: int = 10) -> CoverageInstance:
    """Item đắt giá trị 1,01 chặn m item rẻ mỗi giá trị 1/m... tổng 1:
    gain greedy lấy item đắt (1,01) rồi hết chỗ cho phần lớn item rẻ;
    density greedy lấy hết item rẻ."""
    # item 0: cost 1, giá trị 1.01; item 1..m: cost 1/m, giá trị 1/m * 1.5
    weights = [1.01] + [1.5 / m] * m
    sets = [frozenset({0})] + [frozenset({i + 1}) for i in range(m)]
    costs = [1.0] + [1.0 / m] * m
    return CoverageInstance(sets, weights, costs, budget=1.0)


def enumeration_trap() -> CoverageInstance:
    """Density+singleton kẹt 0,52: item a cost 0,51 giá trị 0,52 (mật độ
    cao nhất), b/c cost 0,5 giá trị 0,5 rời nhau. Density lấy a rồi
    không item nào vừa phần còn lại 0,49; singleton tốt nhất cũng là a;
    OPT = b+c = 1. Seed liệt kê {b} rồi fill thêm c cứu hoàn toàn."""
    return CoverageInstance(
        sets=[frozenset({0}), frozenset({1}), frozenset({2})],
        weights=[0.52, 0.5, 0.5],
        costs=[0.51, 0.5, 0.5],
        budget=1.0,
    )


def tight_cardinality(k: int, eps: float = 1e-6) -> CoverageInstance:
    """Instance chặt 1-1/e cho unit cost, ngân sách k.

    k tập tối ưu O_j rời nhau, mỗi tập tổng trọng số 1, chia thành k
    lát cắt: lát i của O_j nặng (1/k)(1-1/k)^{i-1} cộng phần dư cuối.
    Bait G_i phủ lát i của mọi O_j cộng một phần tử riêng nặng eps,
    nên marginal G_i = (1-1/k)^{i-1} + eps luôn nhỉnh hơn marginal còn
    lại của bất kỳ O_j nào. Greedy lấy hết k bait, tổng đúng
    k(1-(1-1/k)^k) + k*eps; OPT = k. Tỉ số -> 1-1/e khi k lớn.
    """
    # phần tử lát (j, i): chỉ số j*k + i ; phần dư của O_j: k*k + j ;
    # phần tử riêng của G_i: k*k + k + i
    weights: list[float] = []
    for j in range(k):
        for i in range(k):
            weights.append((1.0 / k) * (1.0 - 1.0 / k) ** i)
    for j in range(k):
        weights.append((1.0 - 1.0 / k) ** k)
    for i in range(k):
        weights.append(eps)
    sets: list[frozenset[int]] = []
    for i in range(k):  # bait G_i
        sets.append(
            frozenset([j * k + i for j in range(k)] + [k * k + k + i])
        )
    for j in range(k):  # tập tối ưu O_j
        sets.append(
            frozenset([j * k + i for i in range(k)] + [k * k + j])
        )
    return CoverageInstance(sets, weights, [1.0] * (2 * k), budget=float(k))
