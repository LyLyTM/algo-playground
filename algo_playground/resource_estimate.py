"""Ước lượng tài nguyên lượng tử ba mức: estimate / analyze / track.

Nguồn cảm hứng: PennyLane 2.0 open beta (Xanadu, blog chính thức
2026-12-16). Framework lượng tử viết lại cho FTQC đưa ba mức hồ sơ tài
nguyên: ``qp.estimate`` ước lượng qua phân tích đường phân rã mà không
thay cổng thật, ``qp.analyze`` trên biểu diễn đã biên dịch, ``qp.track``
đếm chính xác lúc chạy; đầu vào trừu tượng chỉ shape/dtype. Hãng báo
ước lượng workload 101 qubit ~2 giây trên laptop (483.484 CNOT,
258.849 RZ, 2.093 T), ép một đường phân rã khác tăng đúng 30.240 CNOT,
estimate nhanh hơn analyze ~6 lần (số liệu hãng công bố, chưa tự tái
lập ở đây).

Module cô lập cơ chế bằng đồ thị phân rã toán tử đồ chơi có oracle vét
cạn, và hỏi: mỗi mức *nói dối* ở đâu?

- **Đồ thị phân rã**: mỗi toán tử có nhiều quy tắc phân rã (rule), mỗi
  rule gồm các toán tử con kèm số lần gọi, cổng nguyên thủy cộng thêm,
  và số ancilla sạch nó giữ trong lúc con chạy. ``estimate`` là DP có
  memo chọn rule tối ưu theo trọng số vô hướng hóa (scalarization) trên
  các loại cổng — thăm mỗi toán tử một lần. ``analyze`` mở rộng đầy đủ
  theo lựa chọn đã chốt: số node mở rộng phình hàm mũ theo độ sâu khi
  subcircuit được chia sẻ (DAG), trong khi DP chỉ tuyến tính. Ép một
  rule khác (forced path) cho chênh lệch đếm cổng chính xác.
- **Pareto vs vô hướng hóa**: đếm cổng là vector (T, CNOT, ...), không
  có rule "tốt nhất" duy nhất. Frontier Pareto tính đúng bằng cách kết
  hợp frontier của con và cắt điểm bị trội. Điểm Pareto nằm trên đoạn
  thẳng nối hai điểm khác (non-convex) không bao giờ là tối ưu của bất
  kỳ trọng số vô hướng nào — estimate theo một trọng số duy nhất mù
  hẳn với nó, dù nó là lựa chọn đúng dưới ràng buộc cứng (ví dụ trần
  CNOT).
- **Ngân sách ancilla**: rule rẻ thường đòi ancilla sạch. DP bỏ qua
  ngân sách sẽ chọn rule rẻ ở mọi nơi; khi ngân sách thật bị chặn, chi
  phí nhảy bậc thang. DP có chiều ngân sách (ancilla rule giữ lại,
  con dùng phần còn lại, anh em chạy tuần tự tái dùng) khôi phục đúng
  chi phí khả thi.
- **Track vs estimate danh nghĩa**: chương trình có vòng lặp
  repeat-until-success (số vòng hình học, estimate chỉ biết kỳ vọng
  1/p — đuôi P(vòng > k) = (1-p)^k), rẽ nhánh theo xác suất (estimate
  báo kỳ vọng, track là một mẫu; worst-case có thể gấp nhiều lần), và
  song song (ancilla thật cộng dồn, giả định tuần tự lấy max).
- **Hủy cổng kề nhau**: estimate cộng đếm từng toán tử nên đếm thừa
  khi cổng kề nhau hủy/gộp được (H·H = I, RZ(a)·RZ(b) = RZ(a+b),
  S·S = Z, T·T = S). Track chạy peephole reduction trên dãy cổng thật.
- **Ngân sách lỗi tổng hợp rotation**: T-count tổng hợp một RZ tới sai
  số eps xấp xỉ 3·log2(1/eps). N rotation chia nhau ngân sách lỗi tổng
  eps_tot thì mỗi cái phải đạt eps_tot/N; estimate ngây thơ nhân
  N × T(eps_tot) thiếu đúng ~3N·log2(N) cổng T.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from itertools import product

Counts = dict  # dict[str, float|int]: loại cổng -> số lượng


# ---------------------------------------------------------------- counts

def add_counts(*parts: Counts) -> Counts:
    out: Counts = {}
    for part in parts:
        for gate, n in part.items():
            out[gate] = out.get(gate, 0) + n
    return {g: n for g, n in out.items() if n != 0}


def scale_counts(counts: Counts, k: float) -> Counts:
    return {g: n * k for g, n in counts.items() if n * k != 0}


def scalar_cost(counts: Counts, weights: Counts) -> float:
    return sum(weights.get(g, 0.0) * n for g, n in counts.items())


def dominates(a: Counts, b: Counts) -> bool:
    """a trội b: không tệ hơn ở mọi cổng và tốt hơn hẳn ở ít nhất một."""
    gates = set(a) | set(b)
    return all(a.get(g, 0) <= b.get(g, 0) for g in gates) and any(
        a.get(g, 0) < b.get(g, 0) for g in gates
    )


def prune_dominated(points: list[Counts]) -> list[Counts]:
    uniq: list[Counts] = []
    for p in points:
        if p not in uniq:
            uniq.append(p)
    return [p for p in uniq if not any(dominates(q, p) for q in uniq if q is not p)]


# ------------------------------------------------------- đồ thị phân rã

@dataclass(frozen=True)
class Rule:
    name: str
    children: tuple = ()          # tuple[(op_name, số lần gọi)]
    gates: tuple = ()             # tuple[(gate, count)] cổng nguyên thủy
    ancilla: int = 0              # ancilla sạch giữ trong lúc con chạy

    def gate_counts(self) -> Counts:
        return dict(self.gates)


@dataclass(frozen=True)
class Op:
    name: str
    rules: tuple                  # tuple[Rule, ...]


def validate_registry(registry: dict) -> None:
    for op in registry.values():
        if not op.rules:
            raise ValueError(f"op {op.name} không có rule")
        for rule in op.rules:
            for child, k in rule.children:
                if child not in registry:
                    raise ValueError(f"op con không tồn tại: {child}")
                if k <= 0:
                    raise ValueError("số lần gọi phải dương")
    # phát hiện chu trình phân rã
    state: dict[str, int] = {}

    def visit(name: str) -> None:
        state[name] = 1
        for rule in registry[name].rules:
            for child, _ in rule.children:
                if state.get(child) == 1:
                    raise ValueError(f"chu trình phân rã tại {child}")
                if state.get(child, 0) == 0:
                    visit(child)
        state[name] = 2

    for name in registry:
        if state.get(name, 0) == 0:
            visit(name)


@dataclass
class Estimate:
    counts: Counts
    choices: dict                 # op -> tên rule đã chọn
    ops_visited: int              # số trạng thái DP đã tính (memo miss)


def estimate(registry: dict, root: str, weights: Counts,
             ancilla_budget: int | None = None,
             forced: dict | None = None) -> Estimate:
    """DP chọn rule tối ưu vô hướng hóa; memo theo (op, ngân sách còn lại).

    ``ancilla_budget=None`` nghĩa là bỏ qua ràng buộc ancilla (estimate
    lạc quan). ``forced`` ép rule cho một số op (forced decomposition
    path). Anh em chạy tuần tự nên tái dùng cùng ngân sách còn lại.
    """
    validate_registry(registry)
    forced = forced or {}
    memo: dict = {}
    visited = 0

    def solve(name: str, budget: int | None):
        nonlocal visited
        key = (name, budget)
        if key in memo:
            return memo[key]
        visited += 1
        op = registry[name]
        best = None
        for rule in op.rules:
            if name in forced and rule.name != forced[name]:
                continue
            if budget is not None and rule.ancilla > budget:
                continue
            child_budget = None if budget is None else budget - rule.ancilla
            total = rule.gate_counts()
            choices = {name: rule.name}
            feasible = True
            for child, k in rule.children:
                sub = solve(child, child_budget)
                if sub is None:
                    feasible = False
                    break
                total = add_counts(total, scale_counts(sub[0], k))
                choices.update(sub[1])
            if not feasible:
                continue
            cand = (scalar_cost(total, weights), total, choices)
            if best is None or cand[0] < best[0]:
                best = cand
        result = None if best is None else (best[1], best[2])
        memo[key] = result
        return result

    solved = solve(root, ancilla_budget)
    if solved is None:
        raise ValueError("không có đường phân rã khả thi dưới ngân sách ancilla")
    return Estimate(counts=solved[0], choices=solved[1], ops_visited=visited)


def pareto_frontier(registry: dict, root: str, cap: int = 4096) -> list[Counts]:
    """Frontier Pareto đúng của vector đếm cổng cho ``root``.

    Kết hợp frontier của các con (tích Descartes theo số lần gọi) rồi
    cắt điểm bị trội sau mỗi bước. ``cap`` chặn phình tổ hợp. Ngữ nghĩa
    theo *vị trí gọi*: hai lần gọi cùng một op được phân rã khác nhau
    (như compiler thật chọn theo ngữ cảnh), nên frontier này chứa cả
    điểm trộn mà lựa chọn toàn cục một-rule-mỗi-op không chạm tới —
    tối ưu vô hướng thì hai ngữ nghĩa trùng nhau vì mỗi vị trí gọi độc
    lập cùng tối thiểu một hàm tuyến tính.
    """
    validate_registry(registry)
    memo: dict[str, list[Counts]] = {}

    def frontier(name: str) -> list[Counts]:
        if name in memo:
            return memo[name]
        points: list[Counts] = []
        for rule in registry[name].rules:
            combos: list[Counts] = [rule.gate_counts()]
            for child, k in rule.children:
                child_points = [scale_counts(p, k) for p in frontier(child)]
                combos = [add_counts(a, b) for a in combos for b in child_points]
                combos = prune_dominated(combos)
                if len(combos) > cap:
                    raise ValueError("frontier phình quá cap")
            points.extend(combos)
        memo[name] = prune_dominated(points)
        return memo[name]

    return frontier(root)


def scalar_reachable(frontier: list[Counts], gate_a: str, gate_b: str) -> list[Counts]:
    """Điểm frontier là tối ưu của ít nhất một trọng số w·A + (1-w)·B.

    Quét các điểm gãy nơi hai điểm hòa nhau (cộng epsilon hai phía) —
    tối ưu vô hướng chỉ đổi tại các điểm gãy đó.
    """
    pts = [(p.get(gate_a, 0), p.get(gate_b, 0)) for p in frontier]
    breaks = {0.0, 1.0}
    for (a1, b1), (a2, b2) in product(pts, pts):
        denom = (a1 - b1) - (a2 - b2)
        if denom != 0:
            w = (b2 - b1) / denom
            if 0.0 < w < 1.0:
                breaks.add(w)
    reachable: list[Counts] = []
    for w0 in breaks:
        for w in (w0, min(1.0, w0 + 1e-9), max(0.0, w0 - 1e-9)):
            costs = [w * a + (1 - w) * b for a, b in pts]
            best = min(costs)
            for p, c in zip(frontier, costs):
                if c <= best + 1e-9 and p not in reachable:
                    reachable.append(p)
    return reachable


@dataclass
class Analysis:
    counts: Counts
    nodes_expanded: int           # node mở rộng đầy đủ (có nhân bản chia sẻ)
    distinct_ops: int


def analyze(registry: dict, root: str, choices: dict) -> Analysis:
    """Mở rộng đầy đủ theo lựa chọn rule đã chốt (mức analyze/track tĩnh).

    Số node tính bằng số học nhân bản — đúng bằng số node một lần mở
    rộng vật chất hóa sẽ sinh ra, kể cả khi nó phình hàm mũ.
    """
    validate_registry(registry)

    def rule_of(name: str) -> Rule:
        for rule in registry[name].rules:
            if rule.name == choices[name]:
                return rule
        raise ValueError(f"rule {choices[name]} không thuộc op {name}")

    def expand(name: str):
        rule = rule_of(name)
        total = rule.gate_counts()
        nodes = 1
        distinct = {name}
        for child, k in rule.children:
            sub_counts, sub_nodes, sub_distinct = expand(child)
            total = add_counts(total, scale_counts(sub_counts, k))
            nodes += k * sub_nodes
            distinct |= sub_distinct
        return total, nodes, distinct

    counts, nodes, distinct = expand(root)
    return Analysis(counts=counts, nodes_expanded=nodes, distinct_ops=len(distinct))


def brute_force_counts(registry: dict, root: str) -> list[Counts]:
    """Oracle: liệt kê mọi tổ hợp lựa chọn rule, trả mọi vector đếm."""
    validate_registry(registry)
    reachable_ops: list[str] = []
    seen: set[str] = set()

    def collect(name: str) -> None:
        if name in seen:
            return
        seen.add(name)
        reachable_ops.append(name)
        for rule in registry[name].rules:
            for child, _ in rule.children:
                collect(child)

    collect(root)
    results: list[Counts] = []
    rule_lists = [registry[name].rules for name in reachable_ops]
    for combo in product(*rule_lists):
        choices = {name: rule.name for name, rule in zip(reachable_ops, combo)}
        results.append(analyze(registry, root, choices).counts)
    return results


# ------------------------------------------------------------- chương trình

@dataclass
class Seq:
    items: list


@dataclass
class Par:
    """Chạy song song: cổng cộng dồn, ancilla cũng cộng dồn."""
    items: list


@dataclass
class Call:
    op: str


@dataclass
class Repeat:
    """Vòng lặp: estimate dùng ``nominal`` vòng; track dùng ``actual``
    nếu cho, hoặc rút hình học repeat-until-success với ``success_p``."""
    body: object
    nominal: float
    actual: int | None = None
    success_p: float | None = None


@dataclass
class Choice:
    p: float                      # xác suất nhánh then
    then: object
    otherwise: object


@dataclass
class Gates:
    """Dãy cổng nguyên thủy: token (tên, qubits, góc|None)."""
    tokens: list


_SELF_INVERSE = {"H", "X", "Z", "CNOT", "CZ", "SWAP"}
_MERGE = {("S", "S"): "Z", ("T", "T"): "S", ("Sdg", "S"): None, ("S", "Sdg"): None,
          ("Tdg", "T"): None, ("T", "Tdg"): None}


def peephole(tokens: list) -> list:
    """Rút gọn dãy cổng kề nhau: tự nghịch đảo hủy, RZ gộp góc, S·S=Z..."""
    stack: list = []
    for tok in tokens:
        name, qubits = tok[0], tok[1]
        angle = tok[2] if len(tok) > 2 else None
        stack.append((name, qubits, angle))
        # gộp dây chuyền: T·T -> S rồi S·S -> Z phải rút tiếp
        while len(stack) >= 2 and stack[-1][1] == stack[-2][1]:
            (a_name, qubits, a_angle), (b_name, _, b_angle) = stack[-2], stack[-1]
            if a_name == "RZ" and b_name == "RZ":
                merged = (a_angle + b_angle) % (2 * math.pi)
                stack[-2:] = ([("RZ", qubits, merged)]
                              if min(merged, 2 * math.pi - merged) > 1e-12 else [])
            elif a_name == b_name and a_name in _SELF_INVERSE:
                stack[-2:] = []
            elif (a_name, b_name) in _MERGE:
                merged_name = _MERGE[(a_name, b_name)]
                stack[-2:] = [(merged_name, qubits, None)] if merged_name else []
            else:
                break
    return stack


def _gate_token_counts(tokens: list) -> Counts:
    out: Counts = {}
    for tok in tokens:
        out[tok[0]] = out.get(tok[0], 0) + 1
    return out


def estimate_program(node, registry: dict, weights: Counts) -> Counts:
    """Estimate danh nghĩa: vòng lặp = nominal, rẽ nhánh = kỳ vọng,
    cổng nguyên thủy đếm thô (không hủy kề nhau)."""
    cache: dict[str, Counts] = {}

    def op_counts(name: str) -> Counts:
        if name not in cache:
            cache[name] = estimate(registry, name, weights).counts
        return cache[name]

    def walk(n) -> Counts:
        if isinstance(n, (Seq, Par)):
            return add_counts(*[walk(i) for i in n.items]) if n.items else {}
        if isinstance(n, Call):
            return dict(op_counts(n.op))
        if isinstance(n, Repeat):
            return scale_counts(walk(n.body), n.nominal)
        if isinstance(n, Choice):
            return add_counts(scale_counts(walk(n.then), n.p),
                              scale_counts(walk(n.otherwise), 1 - n.p))
        if isinstance(n, Gates):
            return _gate_token_counts(n.tokens)
        raise TypeError(type(n))

    return walk(node)


def track_program(node, registry: dict, weights: Counts,
                  rng: random.Random | None = None) -> Counts:
    """Đếm chính xác lúc chạy: vòng lặp/rẽ nhánh thật, peephole hủy cổng."""
    rng = rng or random.Random(0)
    cache: dict[str, Counts] = {}

    def op_counts(name: str) -> Counts:
        if name not in cache:
            cache[name] = estimate(registry, name, weights).counts
        return cache[name]

    def walk(n) -> Counts:
        if isinstance(n, (Seq, Par)):
            return add_counts(*[walk(i) for i in n.items]) if n.items else {}
        if isinstance(n, Call):
            return dict(op_counts(n.op))
        if isinstance(n, Repeat):
            if n.success_p is not None:
                trips = 1
                while rng.random() >= n.success_p:
                    trips += 1
            elif n.actual is not None:
                trips = n.actual
            else:
                trips = round(n.nominal)
            return scale_counts(walk(n.body), trips)
        if isinstance(n, Choice):
            return walk(n.then if rng.random() < n.p else n.otherwise)
        if isinstance(n, Gates):
            return _gate_token_counts(peephole(n.tokens))
        raise TypeError(type(n))

    return walk(node)


def program_scalar_bounds(node, registry: dict, weights: Counts) -> tuple:
    """(min, max) chi phí vô hướng trên mọi kết quả rẽ nhánh/vòng lặp
    bị chặn (Repeat dùng actual nếu có, ngược lại nominal; RUS không
    bị chặn trên nên max = inf)."""
    cache: dict[str, float] = {}

    def op_cost(name: str) -> float:
        if name not in cache:
            cache[name] = scalar_cost(estimate(registry, name, weights).counts, weights)
        return cache[name]

    def walk(n) -> tuple:
        if isinstance(n, (Seq, Par)):
            lo = hi = 0.0
            for i in n.items:
                a, b = walk(i)
                lo += a
                hi += b
            return lo, hi
        if isinstance(n, Call):
            c = op_cost(n.op)
            return c, c
        if isinstance(n, Repeat):
            a, b = walk(n.body)
            if n.success_p is not None:
                return a, math.inf
            trips = n.actual if n.actual is not None else n.nominal
            return a * trips, b * trips
        if isinstance(n, Choice):
            a1, b1 = walk(n.then)
            a2, b2 = walk(n.otherwise)
            return min(a1, a2), max(b1, b2)
        if isinstance(n, Gates):
            c = scalar_cost(_gate_token_counts(peephole(n.tokens)), weights)
            return c, c
        raise TypeError(type(n))

    return walk(node)


def ancilla_need(node, registry: dict, weights: Counts,
                 assume_sequential: bool = False) -> int:
    """Ancilla sạch đỉnh cần giữ đồng thời.

    Rule giữ ancilla của nó trong lúc con chạy (con tuần tự tái dùng
    phần còn lại nên nhu cầu = ancilla rule + max nhu cầu con). ``Par``
    cộng dồn trừ khi ``assume_sequential`` — giả định estimate hay mắc.
    """
    choice_cache: dict[str, dict] = {}

    def op_need(name: str) -> int:
        if name not in choice_cache:
            choice_cache[name] = estimate(registry, name, weights).choices
        choices = choice_cache[name]
        rule = next(r for r in registry[name].rules if r.name == choices[name])
        child_need = max((op_need(c) for c, _ in rule.children), default=0)
        return rule.ancilla + child_need

    def walk(n) -> int:
        if isinstance(n, Seq):
            return max((walk(i) for i in n.items), default=0)
        if isinstance(n, Par):
            needs = [walk(i) for i in n.items]
            return max(needs, default=0) if assume_sequential else sum(needs)
        if isinstance(n, Call):
            return op_need(n.op)
        if isinstance(n, Repeat):
            return walk(n.body)
        if isinstance(n, Choice):
            return max(walk(n.then), walk(n.otherwise))
        if isinstance(n, Gates):
            return 0
        raise TypeError(type(n))

    return walk(node)


# ------------------------------------------- repeat-until-success & synthesis

def rus_mean_trips(p: float) -> float:
    return 1.0 / p


def rus_tail(p: float, k: int) -> float:
    """P(số vòng > k) cho repeat-until-success xác suất thành công p."""
    return (1.0 - p) ** k


def rus_quantile(p: float, q: float) -> int:
    """Số vòng nhỏ nhất k với P(vòng <= k) >= q."""
    if q <= 0:
        return 1
    return max(1, math.ceil(math.log(1.0 - q) / math.log(1.0 - p)))


def rz_t_count(eps: float) -> int:
    """T-count tổng hợp RZ tới sai số eps, xấp xỉ 3·log2(1/eps)."""
    if eps >= 1.0:
        return 0
    return math.ceil(3.0 * math.log2(1.0 / eps))


def synthesis_t_total(n_rotations: int, eps_total: float, mode: str) -> int:
    """Tổng T cho n rotation chia ngân sách lỗi eps_total.

    ``naive``: mỗi rotation tổng hợp tới eps_total (estimate thiếu).
    ``split``: mỗi rotation eps_total/n (đúng ngân sách tổng).
    """
    if mode == "naive":
        return n_rotations * rz_t_count(eps_total)
    if mode == "split":
        return n_rotations * rz_t_count(eps_total / n_rotations)
    raise ValueError(mode)


# ------------------------------------------------------------- registry mẫu

def make_demo_registry() -> dict:
    """Registry đồ chơi: toffoli/adder nhiều đường phân rã, mcx đệ quy
    theo bậc thang ancilla, và một op Pareto non-convex dựng tay."""
    reg: dict[str, Op] = {}
    reg["toffoli"] = Op("toffoli", (
        Rule("ancilla", gates=(("T", 4), ("CNOT", 6), ("H", 2)), ancilla=1),
        Rule("no-ancilla", gates=(("T", 7), ("CNOT", 6), ("H", 2))),
        Rule("cnot-light", gates=(("T", 12), ("CNOT", 3), ("H", 2))),
    ))
    reg["adder"] = Op("adder", (
        Rule("ripple", children=(("toffoli", 16),), gates=(("CNOT", 16),)),
        Rule("lookahead", children=(("toffoli", 8),), gates=(("CNOT", 6),),
             ancilla=6),
        Rule("hybrid", children=(("toffoli", 12),), gates=(("CNOT", 11),),
             ancilla=2),
    ))
    # mcx_k: cổng X điều khiển k qubit; thang ancilla đệ quy vs trực tiếp
    reg["mcx2"] = Op("mcx2", (Rule("toffoli", children=(("toffoli", 1),)),))
    for k in range(3, 11):
        reg[f"mcx{k}"] = Op(f"mcx{k}", (
            Rule("ladder", children=(("toffoli", 2), (f"mcx{k - 1}", 1)),
                 gates=(("CNOT", 2),), ancilla=1),
            Rule("direct", children=(("toffoli", 2 * k - 3),),
                 gates=(("CNOT", 4 * k),)),
        ))
    # Pareto non-convex: điểm giữa bị trội bởi tổ hợp lồi của hai đầu
    reg["pareto-op"] = Op("pareto-op", (
        Rule("cnot-heavy", gates=(("T", 0), ("CNOT", 100))),
        Rule("middle", gates=(("T", 40), ("CNOT", 70))),
        Rule("t-heavy", gates=(("T", 100), ("CNOT", 0))),
    ))
    reg["workload"] = Op("workload", (
        Rule("standard", children=(("adder", 12), ("mcx8", 4), ("toffoli", 30)),
             gates=(("RZ", 200), ("H", 90))),
        Rule("compact", children=(("adder", 12), ("mcx8", 4)),
             gates=(("RZ", 200), ("H", 90), ("CNOT", 100), ("T", 150))),
    ))
    return reg


def make_chain_registry(depth: int, branching: int = 2) -> dict:
    """op_i gọi op_{i-1} ``branching`` lần: analyze phình branching^depth,
    estimate thăm depth+1 op."""
    reg = {"op0": Op("op0", (Rule("leaf", gates=(("T", 1),)),))}
    for i in range(1, depth + 1):
        reg[f"op{i}"] = Op(f"op{i}", (
            Rule("recurse", children=((f"op{i - 1}", branching),),
                 gates=(("T", 1),)),
        ))
    return reg


def make_random_registry(seed: int, layers: int = 4, width: int = 3) -> dict:
    """DAG phân rã ngẫu nhiên theo tầng để đối chiếu oracle vét cạn."""
    rng = random.Random(seed)
    reg: dict[str, Op] = {}
    prev: list[str] = []
    for layer in range(layers):
        names = []
        for j in range(width):
            name = f"L{layer}_{j}"
            rules = []
            for r in range(rng.randint(1, 3)):
                children = []
                if prev:
                    for child in rng.sample(prev, rng.randint(1, min(2, len(prev)))):
                        children.append((child, rng.randint(1, 3)))
                gates = tuple(
                    (g, rng.randint(0, 9)) for g in ("T", "CNOT", "H")
                    if rng.random() < 0.8
                )
                rules.append(Rule(f"r{r}", children=tuple(children), gates=gates,
                                  ancilla=rng.randint(0, 2)))
            reg[name] = Op(name, tuple(rules))
            names.append(name)
        prev = names
    reg["root"] = Op("root", (
        Rule("all", children=tuple((n, 1) for n in prev)),
        Rule("flat", gates=(("T", 25), ("CNOT", 25), ("H", 5))),
    ))
    return reg
