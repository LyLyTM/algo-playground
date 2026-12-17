"""Benchmark chèn cạnh thoát nhóm phân cực (mô phỏng arXiv:2612.26490).

Chạy: python benchmarks/bench_walk_escape.py
"""

import statistics
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from algo_playground.walk_escape import (
    apply_insertions,
    brute_force_escape,
    brute_force_hitting,
    brute_force_ppr,
    conductance,
    degree_insertions,
    escape_probability,
    greedy_escape,
    greedy_hitting,
    greedy_ppr,
    hitting_score,
    make_sbm,
    random_insertions,
)


def upstream_graph():
    n = 22
    adj = [set() for _ in range(n)]
    groups = [0] * 12 + [1] * 10
    for i in range(10):
        adj[i].add((i + 1) % 10)
        adj[i].add(10)
    adj[10] = set(range(10))
    adj[11] = {0}
    for i in range(12, 22):
        adj[i] = {13} if i == 12 else {12}
    return adj, groups


def part1_greedy_is_exact_and_fast():
    print("== 1. Có hướng: greedy = oracle vét cạn, và nhanh ==")
    max_gap = 0.0
    trials = 0
    for seed in range(40):
        adj, groups = make_sbm(4, 0.5, 0.1, seed)
        for budget in (2, 3):
            gap = (
                brute_force_escape(adj, groups, budget).objective
                - greedy_escape(adj, groups, budget).objective
            )
            max_gap = max(max_gap, gap)
            trials += 1
    print(f"  {trials} đồ thị nhỏ: khoảng cách greedy-oracle lớn nhất = {max_gap:.2e}")
    adj, groups = make_sbm(1000, 0.004, 0.0004, 1)
    start = time.perf_counter()
    result = greedy_escape(adj, groups, 250)
    elapsed = time.perf_counter() - start
    print(
        f"  n=2.000, ngân sách 250: greedy {elapsed * 1000:.1f} ms, "
        f"escape {result.baseline:.4f} -> {result.objective:.4f} "
        f"(vét cạn cần chọn 250 trong ~10^6 ứng viên: không thể)"
    )


def part2_allocation_vs_heuristics():
    print("== 2. Phân bổ ngân sách: greedy vs ngẫu nhiên vs heuristic bậc ==")
    for p_out in (0.0, 0.01, 0.05):
        adj, groups = make_sbm(60, 0.08, p_out, 7)
        print(
            f"  p_out={p_out}: escape gốc {escape_probability(adj, groups):.4f}, "
            f"conductance {conductance(adj, groups):.4f}"
        )
        for budget in (5, 20, 60, 120):
            greedy = greedy_escape(adj, groups, budget)
            random_mean = statistics.mean(
                random_insertions(adj, groups, budget, s).objective for s in range(20)
            )
            high = degree_insertions(adj, groups, budget, "high").objective
            low = degree_insertions(adj, groups, budget, "low").objective
            print(
                f"    b={budget:>3}: greedy {greedy.objective:.4f} | ngẫu nhiên "
                f"{random_mean:.4f} | bậc cao {high:.4f} | bậc thấp {low:.4f} | "
                f"nguồn được dùng {len({u for u, _ in greedy.edges})}"
            )
        greedy = greedy_escape(adj, groups, 60)
        counts = Counter(u for u, _ in greedy.edges)
        print(
            f"    b=60: bậc trung bình của nguồn được chọn "
            f"{statistics.mean(len(adj[u]) for u in counts):.2f} vs toàn đồ thị "
            f"{statistics.mean(len(x) for x in adj):.2f}; tối đa "
            f"{max(counts.values())} cạnh/nguồn"
        )


def part3_undirected_coupling():
    print("== 3. Vô hướng: ghép cặp hai đầu mút phá tính tối ưu (nhưng hiếm) ==")
    adj = [set(x) for x in
           [[2, 3, 4, 7], [2, 7], [0, 1, 3], [0, 2, 6],
            [0, 5, 7], [4, 6, 7], [3, 5, 7], [0, 1, 4, 5, 6]]]
    groups = [0, 0, 0, 0, 1, 1, 1, 1]
    greedy = greedy_escape(adj, groups, 3, undirected=True)
    brute = brute_force_escape(adj, groups, 3, undirected=True)
    print(
        f"  phản ví dụ dựng sẵn: greedy {greedy.objective:.6f} {greedy.edges} "
        f"vs oracle {brute.objective:.6f} {brute.edges}"
    )
    suboptimal = 0
    gaps = []
    for seed in range(80):
        adj, groups = make_sbm(4, 0.55, 0.08, 3000 + seed, directed=False)
        for budget in (2, 3):
            gap = (
                brute_force_escape(adj, groups, budget, undirected=True).objective
                - greedy_escape(adj, groups, budget, undirected=True).objective
            )
            gaps.append(gap)
            if gap > 1e-9:
                suboptimal += 1
    print(
        f"  SBM vô hướng 160 trường hợp: greedy thua oracle {suboptimal} lần, "
        f"khoảng cách trung bình {statistics.mean(gaps):.2e}, lớn nhất {max(gaps):.2e}"
    )


def part4_hitting_mismatch():
    print("== 4. Mục tiêu một bước mù thượng nguồn; hitting time thì không ==")
    adj, groups = upstream_graph()
    escape_edges = greedy_escape(adj, groups, 1).edges
    hit_edges = brute_force_hitting(adj, groups, 1)
    print(
        f"  đồ thị thượng nguồn, b=1: tối ưu một bước chọn {escape_edges} "
        f"(escape {escape_probability(apply_insertions(adj, escape_edges), groups):.4f}, "
        f"hitting {hitting_score(apply_insertions(adj, escape_edges), groups)})"
    )
    print(
        f"    tối ưu hitting chọn {hit_edges} "
        f"(escape {escape_probability(apply_insertions(adj, hit_edges), groups):.4f}, "
        f"hitting {hitting_score(apply_insertions(adj, hit_edges), groups)})"
    )
    escape_sub = 0
    greedy_hit_sub = 0
    hit_gaps = []
    escape_gaps = []
    trials = 30
    for seed in range(trials):
        adj, groups = make_sbm(4, 0.45, 0.08, 1000 + seed)
        escape_edges = greedy_escape(adj, groups, 2).edges
        hit_brute = brute_force_hitting(adj, groups, 2)
        hit_greedy = greedy_hitting(adj, groups, 2)
        score_escape = hitting_score(apply_insertions(adj, escape_edges), groups)
        score_brute = hitting_score(apply_insertions(adj, hit_brute), groups)
        score_greedy = hitting_score(apply_insertions(adj, hit_greedy), groups)
        if score_escape > score_brute:
            escape_sub += 1
        if score_greedy > score_brute:
            greedy_hit_sub += 1
        if score_escape[0] == score_brute[0] == 0:
            hit_gaps.append(score_escape[1] - score_brute[1])
        escape_gaps.append(
            escape_probability(apply_insertions(adj, escape_edges), groups)
            - escape_probability(apply_insertions(adj, hit_brute), groups)
        )
    print(
        f"  SBM nhỏ b=2, {trials} seed: cạnh tối ưu một bước thua hitting tối ưu "
        f"{escape_sub}/{trials} lần"
        + (f", thua trung bình {statistics.mean(hit_gaps):.3f} bước khi cả hai hữu hạn"
           if hit_gaps else "")
    )
    print(
        f"    ngược lại cạnh tối ưu hitting thua escape tối ưu trung bình "
        f"{statistics.mean(escape_gaps):.4f}; greedy hitting (thử mọi ứng viên, "
        f"giải hệ tuyến tính mỗi lần) thua oracle {greedy_hit_sub}/{trials} lần"
    )


def part5_ppr():
    print("== 5. Personalized PageRank: greedy gần oracle, alpha điều khiển tầm lan ==")
    for alpha in (0.5, 0.15, 0.05):
        gaps = []
        suboptimal = 0
        for seed in range(20):
            adj, groups = make_sbm(4, 0.45, 0.08, 2000 + seed)
            gap = (
                brute_force_ppr(adj, groups, 3, alpha).objective
                - greedy_ppr(adj, groups, 3, alpha).objective
            )
            gaps.append(gap)
            if gap > 1e-9:
                suboptimal += 1
        print(
            f"  alpha={alpha}, b=3: greedy thua oracle {suboptimal}/20, khoảng cách "
            f"trung bình {statistics.mean(gaps):.5f}, lớn nhất {max(gaps):.5f}"
        )
    # Greedy PPR thử mọi ứng viên, mỗi ứng viên một lần giải hệ tuyến tính
    # n x n, nên chỉ chạy ở quy mô này; cạnh tối ưu một bước là đối chứng rẻ.
    from algo_playground.walk_escape import ppr_escape_mass

    adj, groups = make_sbm(12, 0.15, 0.01, 6)
    escape_edges = greedy_escape(adj, groups, 5).edges
    for alpha in (0.85, 0.5, 0.15, 0.05):
        result = greedy_ppr(adj, groups, 5, alpha)
        via_escape = ppr_escape_mass(
            apply_insertions(adj, escape_edges), groups, alpha
        )
        print(
            f"  SBM 12/nhóm alpha={alpha}: khối lượng PPR đối diện "
            f"{result.baseline:.4f} -> greedy PPR {result.objective:.4f} vs "
            f"cạnh tối ưu một bước {via_escape:.4f} (5 cạnh)"
        )


def part6_budget_curve():
    print("== 6. Đường cong ngân sách: lợi ích biên cạn dần ==")
    adj, groups = make_sbm(60, 0.08, 0.01, 7)
    previous = escape_probability(adj, groups)
    previous_budget = 0
    print(f"  b=0: escape {previous:.4f}, conductance {conductance(adj, groups):.4f}")
    for budget in (10, 30, 60, 120, 240, 480):
        result = greedy_escape(adj, groups, budget)
        after = apply_insertions(adj, result.edges)
        print(
            f"  b={budget:>3}: escape {result.objective:.4f} "
            f"(+{(result.objective - previous) / (budget - previous_budget):.5f}/cạnh), "
            f"conductance {conductance(after, groups):.4f}"
        )
        previous = result.objective
        previous_budget = budget


if __name__ == "__main__":
    part1_greedy_is_exact_and_fast()
    part2_allocation_vs_heuristics()
    part3_undirected_coupling()
    part4_hitting_mismatch()
    part5_ppr()
    part6_budget_curve()
