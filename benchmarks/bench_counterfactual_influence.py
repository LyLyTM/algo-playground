"""Benchmark Circuit counterfactual influence routing (arXiv:2612.21581).

Chạy: python benchmarks/bench_counterfactual_influence.py
Trace tổng hợp liệt kê chính xác: influence/JSD/MI đều là oracle tuyệt đối,
chỉ phần probe hữu hạn mới có nhiễu lấy mẫu (seed cố định).
"""

import math
import random
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from algo_playground.counterfactual_influence import (  # noqa: E402
    aggregate_families,
    and_fn,
    bernoulli_entropy,
    conditional_influence,
    estimate_influence_mc,
    estimate_paired_flip_mc,
    greedy_set_selection,
    knapsack_exact,
    knapsack_greedy_ratio,
    make_trace,
    mutual_information,
    or_fn,
    pair_scan_selection,
    paired_flip_rate,
    recovery,
    set_influence,
    single_influence,
    synergy,
    topk,
    xor_fn,
)

LN2 = math.log(2.0)


def part1_stress():
    print("== 1. Stress 20 bước / 5 slot: influence chính xác vs entropy ==")
    for label, pp, dp in [
        ("pivotal chắc, decoy bất định", (0.05, 0.3), (0.35, 0.65)),
        ("entropy chồng lấp hoàn toàn", (0.3, 0.5), (0.3, 0.7)),
    ]:
        rng = random.Random(0)
        rec_i, rec_e, rec_r = [], [], []
        for _ in range(300):
            p, f, piv = make_trace(rng, pivotal_p=pp, decoy_p=dp)
            infl = [single_influence(p, f, i) for i in range(20)]
            ent = [bernoulli_entropy(q) for q in p]
            rec_i.append(recovery(topk(infl, 5), piv))
            rec_e.append(recovery(topk(ent, 5), piv))
            rec_r.append(recovery(rng.sample(range(20), 5), piv))
        print(f"  {label}: influence {statistics.mean(rec_i):.3f}  "
              f"entropy {statistics.mean(rec_e):.3f}  "
              f"ngẫu nhiên {statistics.mean(rec_r):.3f}")


def part2_xor():
    print("== 2. Phản ví dụ XOR: JSD biên mù, paired flip thấy ==")
    p, f = [0.5, 0.5, 0.5], xor_fn((0, 1))
    print(f"  influence đơn {single_influence(p, f, 0):.4f}  "
          f"I(x0;y) {mutual_information(p, f, (0,)):.4f}  "
          f"paired flip {paired_flip_rate(p, f, 0):.4f}")
    print(f"  influence cặp {set_influence(p, f, (0, 1)):.4f} (=ln2 {LN2:.4f})  "
          f"I(cặp;y) {mutual_information(p, f, (0, 1)):.4f}  "
          f"synergy {synergy(p, f, 0, 1):.4f}")
    print(f"  influence có điều kiện lên bạn cặp "
          f"{conditional_influence(p, f, 0, (1,)):.4f}, "
          f"lên decoy {conditional_influence(p, f, 0, (2,)):.4f}")
    print("  bạn cặp lệch dần thì influence đơn lộ dần (paired flip đứng yên 1):")
    for q in (0.5, 0.6, 0.7, 0.8, 0.9, 0.99):
        print(f"    P(x1=1)={q:.2f}: influence đơn "
              f"{single_influence([0.5, q], xor_fn((0, 1)), 0):.4f}")
    # Cặp XOR chìm trong trace có pivotal thường: top-5 đơn bỏ sót cả cặp.
    from algo_playground.counterfactual_influence import majority_fn
    base = majority_fn((2, 3, 4))
    g = lambda x: base(x) ^ x[5] ^ x[6]  # noqa: E731
    g.relevant = (2, 3, 4, 5, 6)
    p7 = [0.5] * 7
    infl = [single_influence(p7, g, i) for i in range(7)]
    paired = [paired_flip_rate(p7, g, i) for i in range(7)]
    print(f"  majority XOR cặp (decoy đứng trước): influence đơn mọi bước "
          f"max {max(infl):.2e} — một cặp XOR đều đầu độc cả trace; "
          f"top-5 JSD khôi phục {recovery(topk(infl, 5), {2, 3, 4, 5, 6}):.2f}, "
          f"paired flip {recovery(topk(paired, 5), {2, 3, 4, 5, 6}):.2f}")


def part3_dilution():
    print("== 3. Loãng influence: cổng AND theo bạn cặp, OR dư thừa ==")
    for q in (0.1, 0.3, 0.5, 0.7, 0.9):
        print(f"  AND P(bạn cặp=1)={q:.1f}: influence "
              f"{single_influence([0.5, q], and_fn((0, 1)), 0):.4f}  "
              f"paired {paired_flip_rate([0.5, q], and_fn((0, 1)), 0):.4f}")
    for k in (1, 2, 3, 5, 8, 12):
        p = [0.5] * k
        f = or_fn(tuple(range(k)))
        print(f"  OR {k:2d} bước: influence/bước "
              f"{single_influence(p, f, 0):.4f}  "
              f"paired {paired_flip_rate(p, f, 0):.4f}")


def part4_probe():
    print("== 4. Probe hữu hạn m rollout/nhánh: JSD plug-in vs paired ==")
    rng = random.Random(1)
    p, f, piv = make_trace(random.Random(3))
    decoy = [i for i in range(20) if i not in piv][0]
    print("  sàn nhiễu JSD plug-in trên decoy (influence thật = 0):")
    for m in (4, 16, 64, 256):
        floor = statistics.mean(
            estimate_influence_mc(p, f, decoy, m, rng) for _ in range(300))
        print(f"    m={m:4d}: E[ước lượng] = {floor:.4f}")
    print(f"  influence pivotal thật trong trace này: "
          f"{[round(single_influence(p, f, i), 3) for i in sorted(piv)]}")
    print("  khôi phục pivotal theo m (60 trace, entropy chồng lấp):")
    for m in (2, 4, 8, 16, 32, 64):
        rng = random.Random(7)
        rec_j, rec_p = [], []
        for _ in range(60):
            p, f, piv = make_trace(rng, pivotal_p=(0.2, 0.45),
                                   decoy_p=(0.3, 0.7))
            est = [estimate_influence_mc(p, f, i, m, rng) for i in range(20)]
            estp = [estimate_paired_flip_mc(p, f, i, m, rng)
                    for i in range(20)]
            rec_j.append(recovery(topk(est, 5), piv))
            rec_p.append(recovery(topk(estp, 5), piv))
        print(f"    m={m:3d}: JSD plug-in {statistics.mean(rec_j):.3f}  "
              f"paired flip {statistics.mean(rec_p):.3f}")


def part5_families():
    print("== 5. Gom lá theo family: sum để trùng lặp chi phối ==")
    for dup in (1, 3, 10, 30):
        leaves = [("decoy", 0.1)] * dup + [("pivotal", 0.5)]
        row = {mode: aggregate_families(leaves, mode)
               for mode in ("sum", "max", "mean", "dedup")}
        print(f"  decoy x{dup:2d} lá: " + "  ".join(
            f"{mode} decoy={row[mode]['decoy']:.2f}/piv={row[mode]['pivotal']:.2f}"
            for mode in row))


def part6_budget():
    print("== 6. Ngân sách mở rộng chi phí không đều ==")
    rng = random.Random(11)
    gaps, wins = [], 0
    for _ in range(300):
        p, f, piv = make_trace(rng, pivotal_p=(0.2, 0.45),
                               decoy_p=(0.3, 0.7))
        scores = [single_influence(p, f, i) for i in range(20)]
        costs = [rng.randint(1, 6) for _ in range(20)]
        _, exact = knapsack_exact(scores, costs, 10)
        _, greedy = knapsack_greedy_ratio(scores, costs, 10)
        gaps.append(exact - greedy)
        wins += exact > greedy + 1e-12
    print(f"  knapsack chính xác hơn greedy tỉ lệ ở {wins}/300 instance, "
          f"khoảng cách điểm TB {statistics.mean(gaps):.4f} "
          f"max {max(gaps):.4f}")


def part7_scan_cost():
    print("== 7. Giá của việc thấy cặp XOR: quét cặp O(n^2) ==")
    for n in (6, 10, 14, 20):
        p = [0.5] * n
        f = xor_fn((n - 2, n - 1))
        greedy, g_evals = greedy_set_selection(p, f, 2)
        scanned, s_evals = pair_scan_selection(p, f, 2)
        print(f"  n={n:2d}: greedy-tập chọn {greedy} ({g_evals} đánh giá, "
              f"khôi phục {recovery(greedy, {n - 2, n - 1}):.1f})  "
              f"quét cặp chọn {sorted(scanned)} ({s_evals} cặp, "
              f"khôi phục {recovery(scanned, {n - 2, n - 1}):.1f})  "
              f"đơn {n} đánh giá")


if __name__ == "__main__":
    part1_stress()
    part2_xor()
    part3_dilution()
    part4_probe()
    part5_families()
    part6_budget()
    part7_scan_cost()
