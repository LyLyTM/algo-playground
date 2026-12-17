"""Benchmark sparse attention có bound (mô phỏng Canopy, arXiv:2612.21620).

Chạy: python benchmarks/bench_canopy.py
Cấu hình chính: n=4096 key, dim=32, 64 cụm, sigma=0,3, scale=10,
query hỗn hợp 2 chủ đề, trung bình 12 query, leaf 16 key.
"""

import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from algo_playground.canopy import (  # noqa: E402
    CanopyIndex,
    exact_attention,
    flat_chunk_attention,
    generate_clustered,
    generate_query,
    local_window_attention,
    oracle_topk,
    output_error,
    random_selection,
    retained_mass,
)

SCALE = 10.0
N_QUERIES = 12


def queries(data):
    return [generate_query(data.centers, seed=100 + i, n_topics=2)
            for i in range(N_QUERIES)]


def budget_table(data):
    index = CanopyIndex(data.keys, leaf_size=16)
    print("== Ngân sách key: khối lượng giữ được / sai số đầu ra tương đối ==")
    print(f"{'budget':>7} {'canopy':>15} {'flat':>15} {'oracle':>15} "
          f"{'local':>15} {'random':>15} {'nút bound':>10}")
    for budget in (64, 128, 256, 512, 1024):
        rows = {name: [] for name in ("canopy", "flat", "oracle", "local", "rand")}
        nodes = []
        for qi, q in enumerate(queries(data)):
            ref, w = exact_attention(q, data.keys, data.values, SCALE)
            results = {
                "canopy": index.attend_budget(q, data.values, budget, SCALE),
                "flat": flat_chunk_attention(q, data.keys, data.values, budget, 64, SCALE),
                "oracle": oracle_topk(q, data.keys, data.values, budget, SCALE),
                "local": local_window_attention(q, data.keys, data.values, budget, SCALE),
                "rand": random_selection(q, data.keys, data.values, budget, SCALE, seed=qi),
            }
            for name, r in results.items():
                rows[name].append((retained_mass(w, r.selected),
                                   output_error(r.output, ref)))
            nodes.append(results["canopy"].nodes_visited)
        cells = " ".join(
            f"{st.mean(x[0] for x in rows[n]):.3f}/{st.mean(x[1] for x in rows[n]):.3f}"
            .rjust(15)
            for n in ("canopy", "flat", "oracle", "local", "rand")
        )
        print(f"{budget:>7} {cells} {st.mean(nodes):>10.0f}")


def certified_table(data):
    index = CanopyIndex(data.keys, leaf_size=16)
    print("\n== Chứng nhận epsilon: chọn bao nhiêu để bound bảo đảm ==")
    print(f"{'eps':>7} {'key chọn':>9} {'bỏ thật':>9} {'độ lỏng':>9} {'nút bound':>10}")
    for eps in (0.1, 0.03, 0.01, 0.003):
        sel, dropped, nodes = [], [], []
        for q in queries(data):
            _, w = exact_attention(q, data.keys, data.values, SCALE)
            r = index.attend_certified(q, data.values, eps, SCALE)
            sel.append(len(r.selected) / len(data.keys))
            dropped.append(1.0 - retained_mass(w, r.selected))
            nodes.append(r.nodes_visited)
        slack = eps / max(st.mean(dropped), 1e-12)
        print(f"{eps:>7} {st.mean(sel):>9.3f} {st.mean(dropped):>9.4f} "
              f"{slack:>8.1f}x {st.mean(nodes):>10.0f}")


def leaf_gap(data, index, q):
    leaves, stack = [], [index.root]
    while stack:
        node = stack.pop()
        if node.is_leaf:
            leaves.append(node)
        else:
            stack.extend([node.left, node.right])
    gaps = []
    for node in leaves[::16]:
        _, hi = index.node_bounds(q, node, SCALE)
        true_max = max(
            SCALE * sum(a * b for a, b in zip(q, data.keys[i]))
            for i in range(node.start, node.end)
        )
        gaps.append(hi - true_max)
    return st.mean(gaps)


def sweep(label, configs):
    print(f"\n== Quét {label} (budget 512, chứng nhận eps=0,03) ==")
    print(f"{label:>10} {'canopy':>8} {'flat':>8} {'oracle':>8} "
          f"{'cert chọn':>10} {'bỏ thật':>9} {'gap lá':>8}")
    for name, data in configs:
        index = CanopyIndex(data.keys, leaf_size=16)
        can, flat, orc, sel, dropped, gaps = [], [], [], [], [], []
        for q in queries(data):
            _, w = exact_attention(q, data.keys, data.values, SCALE)
            can.append(retained_mass(
                w, index.attend_budget(q, data.values, 512, SCALE).selected))
            flat.append(retained_mass(
                w, flat_chunk_attention(q, data.keys, data.values, 512, 64, SCALE).selected))
            orc.append(retained_mass(
                w, oracle_topk(q, data.keys, data.values, 512, SCALE).selected))
            r = index.attend_certified(q, data.values, 0.03, SCALE)
            sel.append(len(r.selected) / len(data.keys))
            dropped.append(1.0 - retained_mass(w, r.selected))
            gaps.append(leaf_gap(data, index, q))
        print(f"{name:>10} {st.mean(can):>8.3f} {st.mean(flat):>8.3f} "
              f"{st.mean(orc):>8.3f} {st.mean(sel):>10.3f} "
              f"{st.mean(dropped):>9.4f} {st.mean(gaps):>8.2f}")


def needle():
    print("\n== Needle trong chunk đối nghịch (budget 16, scale 6) ==")
    dim = 8
    query = [1.0] + [0.0] * (dim - 1)
    keys, values = [], []
    for _ in range(15 * 16):
        keys.append([0.3, 0.9539392014169457] + [0.0] * (dim - 2))
        values.append([0.0])
    needle_at = len(keys)
    keys.append([1.0] + [0.0] * (dim - 1))
    values.append([1.0])
    for _ in range(15):
        keys.append([-1.0] + [0.0] * (dim - 1))
        values.append([0.0])
    index = CanopyIndex(keys, leaf_size=16)
    _, w = exact_attention(query, keys, values, 6.0)
    canopy = index.attend_budget(query, values, 16, 6.0)
    flat = flat_chunk_attention(query, keys, values, 16, 16, 6.0)
    print(f"canopy: needle={'có' if needle_at in canopy.selected else 'không'}, "
          f"khối lượng={retained_mass(w, canopy.selected):.3f}, "
          f"nút bound={canopy.nodes_visited}")
    print(f"flat  : needle={'có' if needle_at in flat.selected else 'không'}, "
          f"khối lượng={retained_mass(w, flat.selected):.3f}")


def main():
    data = generate_clustered(seed=1, sigma=0.3)
    budget_table(data)
    certified_table(data)
    sweep("sigma", [(f"{s}", generate_clustered(seed=1, sigma=s))
                    for s in (0.1, 0.3, 0.6, 1.0)])
    sweep("dim", [(f"{d}", generate_clustered(seed=1, dim=d, sigma=0.3))
                  for d in (8, 32, 128)])
    sweep("thứ tự", [("cụm liền", generate_clustered(seed=1, sigma=0.3)),
                      ("xáo trộn", generate_clustered(seed=1, sigma=0.3, shuffle=True))])
    needle()


if __name__ == "__main__":
    main()
