"""Benchmark Steiner tree / rào ln 4 (mô phỏng arXiv:2612.21415).

Chạy: python benchmarks/bench_steiner_tree.py
"""

import math
import random
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from algo_playground.steiner_tree import (  # noqa: E402
    LN4,
    component_local_search,
    euclidean_instance,
    grid_instance,
    gw_primal_dual,
    hill_climb_trap,
    mst_heuristic,
    mst_lower_bound,
    one_steiner,
    oracle,
    planted_tree,
    random_graph,
    sph,
    star_tight,
    two_center,
)


def fmt(vals):
    return (
        f"mean {statistics.mean(vals):.4f} max {max(vals):.4f} "
        f">ln4 {sum(v > LN4 for v in vals) / len(vals):.2f}"
    )


def main():
    print(f"ln 4 = {LN4:.4f}\n")

    print("== 1. Họ sao chặt: MST/SPH/GW tiến tới 2, 1-Steiner tối ưu ==")
    for k in (3, 5, 10, 20, 40):
        inst = star_tight(k)
        opt = float(k)  # dạng đóng; oracle DW không chạy k=40
        print(
            f"k={k:2d} OPT={opt:.1f} MST={mst_heuristic(inst).cost / opt:.4f} "
            f"SPH={sph(inst).cost / opt:.4f} "
            f"GW={gw_primal_dual(inst).cost / opt:.4f} "
            f"1-Steiner={one_steiner(inst).cost / opt:.4f} "
            f"dualLB={gw_primal_dual(inst).extra['dual_lower_bound']:.2f}"
        )

    print("\n== 2. Phân phối tỉ lệ trên họ ngẫu nhiên (oracle DW) ==")
    families = [
        ("random uniform n=14 k=6", lambda r: random_graph(14, 0.3, 6, r)),
        ("random loguniform", lambda r: random_graph(14, 0.3, 6, r, "loguniform")),
        ("random bimodal", lambda r: random_graph(14, 0.3, 6, r, "bimodal")),
        ("euclidean n=14 k=6", lambda r: euclidean_instance(14, 6, r)),
        ("grid 4x4 jitter k=6", lambda r: grid_instance(4, 4, r.sample(range(16), 6), r, 0.5)),
        ("planted tree + shortcut", lambda r: planted_tree(16, 6, r, shortcuts=10)),
    ]
    for name, gen in families:
        rng = random.Random(1)
        data = {h: [] for h in ("MST", "SPH", "GWsym", "GWroot", "1S", "LS3")}
        dual_gap, mstlb_gap = [], []
        for _ in range(40):
            inst = gen(rng)
            opt = oracle(inst).cost
            m = mst_heuristic(inst)
            data["MST"].append(m.cost / opt)
            data["SPH"].append(sph(inst).cost / opt)
            g = gw_primal_dual(inst)
            data["GWsym"].append(g.cost / opt)
            data["GWroot"].append(
                gw_primal_dual(inst, root=inst.terminals[0]).cost / opt
            )
            dual_gap.append(opt / g.extra["dual_lower_bound"])
            mstlb_gap.append(opt / mst_lower_bound(inst))
            data["1S"].append(one_steiner(inst).cost / opt)
            data["LS3"].append(
                component_local_search(inst, m.edges, 3).cost / opt
            )
        print(name)
        for h, vals in data.items():
            print(f"  {h:4s} {fmt(vals)}")
        print(
            f"  OPT/dualLB mean {statistics.mean(dual_gap):.4f} "
            f"max {max(dual_gap):.4f} | OPT/MST-LB mean "
            f"{statistics.mean(mstlb_gap):.4f} max {max(mstlb_gap):.4f}"
        )

    print("\n== 3. Tỉ lệ terminal tăng: bài toán tự dễ đi ==")
    for k in (3, 5, 7, 9):
        rng = random.Random(2)
        mst_r, gw_r, cert = [], [], []
        for _ in range(25):
            inst = random_graph(16, 0.25, k, rng)
            opt = oracle(inst).cost
            m = mst_heuristic(inst)
            g = gw_primal_dual(inst)
            mst_r.append(m.cost / opt)
            gw_r.append(g.cost / opt)
            cert.append(min(m.cost, g.cost) / g.extra["dual_lower_bound"])
        print(
            f"k={k} MST {fmt(mst_r)} | GWsym mean {statistics.mean(gw_r):.4f} "
            f"| chứng nhận dual mean {statistics.mean(cert):.4f} "
            f"max {max(cert):.4f}"
        )

    print("\n== 4. Bounded-component local search: K mua gì, giá bao nhiêu ==")
    inst = two_center(6)
    opt = oracle(inst).cost
    start = mst_heuristic(inst)
    print(
        f"two-center k=12 OPT={opt:.2f} MST={start.cost:.2f} "
        f"({start.cost / opt:.4f}) SPH={sph(inst).cost:.2f} "
        f"GW={gw_primal_dual(inst).cost:.2f} 1S={one_steiner(inst).cost:.2f}"
    )
    for K in (2, 3, 4, 5):
        ls = component_local_search(inst, start.edges, K)
        print(
            f"  LS K={K}: cost {ls.cost:.2f} tỉ lệ {ls.cost / opt:.4f} "
            f"candidate {ls.evaluations} vòng {ls.extra['rounds']}"
        )
    rng = random.Random(3)
    for K in (2, 3, 4):
        ratios, evals = [], []
        rng = random.Random(3)
        for _ in range(25):
            inst = random_graph(14, 0.3, 7, rng, "loguniform")
            opt = oracle(inst).cost
            ls = component_local_search(
                inst, mst_heuristic(inst).edges, K
            )
            ratios.append(ls.cost / opt)
            evals.append(ls.evaluations)
        print(
            f"  ngẫu nhiên loguniform k=7 LS K={K}: {fmt(ratios)} "
            f"candidate mean {statistics.mean(evals):.0f}"
        )

    print("\n== 5. SPH nhạy điểm bắt đầu tới đâu ==")
    rng = random.Random(4)
    spreads, best_r, worst_r, default_r = [], [], [], []
    for _ in range(40):
        inst = random_graph(14, 0.3, 6, rng, "loguniform")
        opt = oracle(inst).cost
        costs = [sph(inst, start=t).cost for t in inst.terminals]
        spreads.append(max(costs) / min(costs))
        best_r.append(min(costs) / opt)
        worst_r.append(max(costs) / opt)
        default_r.append(costs[0] / opt)
    print(
        f"max/min theo start: mean {statistics.mean(spreads):.4f} "
        f"max {max(spreads):.4f}"
    )
    print(f"SPH start mặc định {fmt(default_r)}")
    print(f"SPH best-of-starts {fmt(best_r)}")
    print(f"SPH worst start    {fmt(worst_r)}")

    print("\n== 6. Săn bẫy đối kháng hill-climbing trọng số (n=10, k=5) ==")
    for name, h in [
        ("MST", mst_heuristic),
        ("SPH", sph),
        ("GWsym", gw_primal_dual),
        ("1-Steiner", one_steiner),
    ]:
        rng = random.Random(5)
        worst = 0.0
        rescue = []
        for _ in range(6):
            inst = random_graph(10, 0.45, 5, rng, "loguniform")
            trap = hill_climb_trap(inst, h, rng, steps=250)
            worst = max(worst, trap.cost)
            t_inst = trap.extra["instance"]
            ls = component_local_search(
                t_inst, h(t_inst).edges, 3
            )
            rescue.append(ls.cost / oracle(t_inst).cost)
        print(
            f"{name:9s} tỉ lệ bẫy tệ nhất {worst:.4f} | "
            f"LS K=3 trên bẫy: mean {statistics.mean(rescue):.4f} "
            f"max {max(rescue):.4f}"
        )

    print("\n== 6b. Săn bẫy từ cấu trúc sao / hai tâm ==")
    for name, base in [("star k=7", star_tight(7)), ("two-center k=8", two_center(4))]:
        for hname, h in [
            ("MST", mst_heuristic),
            ("GWroot", lambda i: gw_primal_dual(i, root=i.terminals[0])),
            ("1-Steiner", one_steiner),
        ]:
            rng = random.Random(7)
            trap = hill_climb_trap(base, h, rng, steps=200)
            start = h(base).cost / oracle(base).cost
            print(f"{name} {hname:9s} tỉ lệ đầu {start:.4f} -> bẫy {trap.cost:.4f}")

    print("\n== 7. Chi phí heuristic theo thang + candidate LS theo k ==")
    for n in (20, 40, 80, 160):
        rng = random.Random(6)
        inst = random_graph(n, 6 / n, n // 2, rng)
        row = []
        for name, h in [
            ("MST", mst_heuristic),
            ("SPH", sph),
            ("GWsym", gw_primal_dual),
            ("1S", one_steiner),
        ]:
            t0 = time.perf_counter()
            res = h(inst)
            row.append(f"{name} {res.cost:.2f}/{(time.perf_counter() - t0) * 1000:.0f}ms")
        print(f"n={n:3d} k={n // 2:3d} m={len(inst.edges):4d} " + " ".join(row))
    for k in (10, 20, 40, 80):
        c2 = math.comb(k, 2)
        c3 = c2 + math.comb(k, 3)
        c4 = c3 + math.comb(k, 4)
        print(f"k={k:2d} candidate/vòng K=2: {c2} K=3: {c3} K=4: {c4}")


if __name__ == "__main__":
    main()
