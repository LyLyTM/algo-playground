"""Benchmark kiểm chứng an toàn policy ensemble cây bằng BDD
(mô phỏng arXiv:2612.20649). 7 phần, hạt giống cố định."""

import random
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from algo_playground.safety_bdd import (
    BDD,
    GridWorld,
    checkerboard_cells,
    equality_bdd,
    explicit_reachable,
    frontier_constrained_stats,
    parity_bdd,
    random_ensemble,
    region_bdds,
    stripes_cells,
    symbolic_reachable,
    transition_relation_bdds,
)


def part1_bdd_basics():
    print("== 1. BDD cơ bản: parity tuyến tính, equality phụ thuộc thứ tự biến ==")
    for n in (8, 16, 32, 64):
        bdd, f = parity_bdd(n)
        print(f"  parity n={n}: node={bdd.node_count(f)} (=2n-1), sat=2^{n-1}")
    for n in (4, 6, 8, 10, 12):
        bi, fi = equality_bdd(n, interleaved=True)
        bb, fb = equality_bdd(n, interleaved=False)
        print(
            f"  x==y {n} bit: xen kẽ {bi.node_count(fi)} node, "
            f"chặn khối {bb.node_count(fb)} node "
            f"(x{bb.node_count(fb)/bi.node_count(fi):.1f})"
        )


def part2_construction_and_sets():
    print("== 2. Dựng BDD: Shannon so OR từng cube; hình dạng tập ==")
    for size in (16, 32):
        w = GridWorld(size, size)
        pol = random_ensemble(random.Random(3), w, 10, 4)
        cells = [w.encode(c) for c in w.cells() if pol.action(c) == 0]
        for name, fn in [("Shannon", "from_assignments"), ("cube-OR", "from_assignments_cube_or")]:
            bdd = BDD(w.n_vars)
            t = time.time()
            f = getattr(bdd, fn)(cells)
            print(
                f"  vùng {size}x{size} {name}: ô={len(cells)} node={bdd.node_count(f)} "
                f"manager={len(bdd._var)-2} apply={bdd.apply_calls} t={time.time()-t:.3f}s"
            )
    for size in (16, 32, 64):
        for interleaved in (False, True):
            w = GridWorld(size, size, interleaved=interleaved)
            rng = random.Random(7)
            sets = {
                "checker": checkerboard_cells(w),
                "stripes": stripes_cells(w),
                "diag x==y": [c for c in w.cells() if c[0] == c[1]],
                "x<y": [c for c in w.cells() if c[0] < c[1]],
                "disk": [c for c in w.cells() if (c[0]-size/2)**2 + (c[1]-size/2)**2 < (size/3)**2],
                "border": [c for c in w.cells() if c[0] in (0, size-1) or c[1] in (0, size-1)],
                "randhalf": [c for c in w.cells() if rng.random() < 0.5],
            }
            out = {}
            for name, cells in sets.items():
                bdd = BDD(w.n_vars)
                f = bdd.from_assignments([w.encode(c) for c in cells])
                out[name] = bdd.node_count(f)
            order = "xen kẽ" if interleaved else "chặn khối"
            print(f"  tập {size}x{size} {order}: " + ", ".join(f"{k}={v}" for k, v in out.items()))


def part3_region_scaling():
    print("== 3. Vùng quyết định theo cỡ ensemble (32x32, mean 5 seed) ==")
    for trees, depth in [(1, 2), (1, 4), (1, 6), (5, 3), (10, 2), (10, 4), (20, 4), (40, 5)]:
        totals, combos = [], None
        for seed in range(5):
            w = GridWorld(32, 32)
            pol = random_ensemble(random.Random(seed), w, trees, depth)
            bdd, regions, _ = region_bdds(w, pol)
            totals.append(sum(bdd.node_count(r) for r in regions))
            combos = pol.leaf_combinations()
        print(
            f"  {trees} cây depth {depth}: node vùng mean={statistics.mean(totals):.1f} "
            f"(ô=1024), tổ hợp lá={combos:.3g}"
        )


def part4_symbolic_vs_explicit():
    print("== 4. Reachable symbolic so tường minh (policy hướng goal, có trượt) ==")
    for size in (16, 32, 64):
        w = GridWorld(size, size, goal=(size-1, size-1))
        pol = random_ensemble(random.Random(5), w, 10, 4, goal=(size-1, size-1), goal_weight=2.0)
        layers, _ = explicit_reachable(w, pol, (0, 0))
        t = time.time()
        sym = symbolic_reachable(w, pol, (0, 0), set())
        dt = time.time() - t
        assert sym["layer_sizes"] == [len(l) for l in layers]
        print(
            f"  {size}x{size}: reached={sym['reached_count']}/{size*size}, "
            f"lớp lớn nhất={max(len(l) for l in layers)} ô, "
            f"peak frontier={sym['peak_frontier_nodes']} node, "
            f"peak image={sym['peak_image_nodes']}, vùng={sum(sym['region_nodes'])}, "
            f"relation={sum(sym['relation_nodes'])}, apply={sym['apply_calls']}, "
            f"manager={sym['manager_nodes']} node, t={dt:.2f}s"
        )


def part5_relation_order():
    print("== 5. Transition relation: thứ tự biến current/next ==")
    for size in (16, 32):
        w = GridWorld(size, size)
        for pair in (True, False):
            bdd, rels, _, _ = transition_relation_bdds(w, interleaved_pair=pair)
            print(
                f"  {size}x{size} {'xen kẽ cặp' if pair else 'chặn khối'}: "
                f"node T_a={[bdd.node_count(r) for r in rels]}, manager={len(bdd._var)-2}"
            )


def part6_frontier_constrained():
    print("== 6. Dựng vùng giới hạn theo frontier: tiết kiệm đánh giá policy ==")
    for slip in (False, True):
        for walls in (False, True):
            obstacles = {(16, y) for y in range(28)} if walls else set()
            w = GridWorld(32, 32, obstacles=obstacles, goal=(31, 31))
            pol = random_ensemble(random.Random(5), w, 10, 4, goal=(31, 31), goal_weight=2.0)
            s = frontier_constrained_stats(w, pol, (0, 0), slip=slip)
            print(
                f"  slip={slip} tường={walls}: đánh giá {s['evaluations_frontier']}/"
                f"{s['evaluations_full']}, node vùng {s['region_nodes_frontier']}/"
                f"{s['region_nodes_full']}, reached={s['reached']}"
            )


def part7_verdicts():
    print("== 7. Verdict unsafe: symbolic trùng tường minh, trượt tạo unsafe ẩn ==")
    agree = slip_only = unsafe_count = 0
    total = 60
    for seed in range(total):
        size = 12
        w = GridWorld(size, size, goal=(size-1, size-1))
        pol = random_ensemble(
            random.Random(100+seed), w, 8, 3, goal=(size-1, size-1), goal_weight=1.5
        )
        rng = random.Random(seed)
        unsafe = {(rng.randrange(size), rng.randrange(size)) for _ in range(6)} - {(0, 0)}
        layers, _ = explicit_reachable(w, pol, (0, 0), slip=True)
        reached = set().union(*layers)
        reached_det = set().union(*explicit_reachable(w, pol, (0, 0), slip=False)[0])
        first = next((i for i, l in enumerate(layers) if l & unsafe), None)
        sym = symbolic_reachable(w, pol, (0, 0), unsafe, slip=True)
        agree += (
            sym["unsafe"] == bool(reached & unsafe)
            and sym["first_unsafe_layer"] == first
            and sym["reached_count"] == len(reached)
        )
        unsafe_count += bool(reached & unsafe)
        slip_only += bool(reached & unsafe) and not (reached_det & unsafe)
    print(f"  symbolic trùng tường minh {agree}/{total} (verdict + lớp đầu + |reached|)")
    print(f"  unsafe dưới trượt: {unsafe_count}/{total}; trong đó an toàn nếu chỉ xét "
          f"chuyển động dự định (unsafe ẩn do trượt): {slip_only}/{total}")


if __name__ == "__main__":
    start = time.time()
    part1_bdd_basics()
    part2_construction_and_sets()
    part3_region_scaling()
    part4_symbolic_vs_explicit()
    part5_relation_order()
    part6_frontier_constrained()
    part7_verdicts()
    print(f"Tổng thời gian: {time.time()-start:.1f}s")
