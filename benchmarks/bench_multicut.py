"""Benchmark gán danh tính đa góc nhìn = Minimum Cost Multicut.

Mô phỏng "Learning Affinities, Optimizing Identities" (arXiv:2612.23742):
affinity hai kênh ngoại hình/hình học, thiên lệch hệ thống, cặp song sinh
giống hệt ngoại hình, mask lạc, cạnh thiếu; bộ giải ngưỡng CC / gộp tham
lam single-average-complete / tìm kiếm cục bộ / oracle vét cạn phân hoạch.

Chạy: python benchmarks/bench_multicut.py
"""

import statistics as st
import time

from algo_playground.multicut import (
    agglomerative,
    bell_number,
    exact_multicut,
    local_search,
    make_multicut_scene,
    multicut_objective,
    n_clusters,
    pairwise_prf,
    threshold_cc,
)

SOLVERS = [
    ("cc", lambda w: threshold_cc(w)),
    ("agg_single", lambda w: agglomerative(w, "single")),
    ("agg_average", lambda w: agglomerative(w)),
    ("agg_complete", lambda w: agglomerative(w, "complete")),
    ("local_cc", local_search),
    ("local_single", lambda w: local_search(w, init=list(range(len(w))))),
]


def run(make_scene, weights_kw=None, seeds=range(16)):
    weights_kw = weights_kw or {}
    rows = {}
    for name, solver in SOLVERS:
        f1s, cls = [], []
        for s in seeds:
            sc = make_scene(s)
            assign = solver(sc.weights(**weights_kw))
            f1s.append(pairwise_prf(sc.labels, assign)[2])
            cls.append(n_clusters(assign))
        rows[name] = (st.mean(f1s), st.mean(cls))
    return rows


def show(title, rows):
    print(title)
    for name, (f1, cl) in rows.items():
        print(f"  {name:14s} F1={f1:.3f}  cum={cl:5.1f}")


def main():
    print("== 1. Nhieu affinity (40 mask, 8 vat the, tin hieu tong +-3,2) ==")
    for noise in (0.6, 1.0, 1.4, 2.0):
        show(f"noise={noise}",
             run(lambda s, n=noise: make_multicut_scene(noise=n, seed=s)))

    print("\n== 2. Thien lech he thong bias cong vao moi cap ==")
    for bias in (-3.5, -1.5, 0.0, 1.5, 2.5, 3.5):
        show(f"bias={bias:+.1f}",
             run(lambda s: make_multicut_scene(seed=s),
                 weights_kw=dict(bias=bias), seeds=range(12)))

    print("\n== 3. Cap song sinh giong het ngoai hinh (4 cap), trong so hinh hoc ==")
    for gw in (0.0, 0.5, 1.0, 2.0, 3.0):
        show(f"geo_weight={gw}",
             run(lambda s: make_multicut_scene(lookalike_pairs=4, seed=s),
                 weights_kw=dict(geo_weight=gw), seeds=range(12)))

    print("\n== 4. Canh thieu (cap khong quan sat duoc: affinity 0) ==")
    for p in (1.0, 0.5, 0.25, 0.1):
        show(f"observe_prob={p}",
             run(lambda s, p=p: make_multicut_scene(observe_prob=p, seed=s),
                 seeds=range(12)))

    print("\n== 5. Mask lac (moi mask mot vat the rieng) ==")
    for out in (0, 5, 10, 20):
        show(f"outliers={out}",
             run(lambda s, o=out: make_multicut_scene(outliers=o, seed=s),
                 seeds=range(12)))

    print("\n== 6. Khoang cach muc tieu so oracle exact (n=10, 2 vat the) ==")
    for noise in (0.6, 1.0, 1.6, 2.4):
        gaps = {name: [] for name, _ in SOLVERS}
        f1s = {name: [] for name, _ in SOLVERS}
        exact_f1 = []
        for s in range(30):
            sc = make_multicut_scene(n_objects=2, masks_per_object=5,
                                     noise=noise, seed=s)
            w = sc.weights()
            exact_assign, opt = exact_multicut(w)
            exact_f1.append(pairwise_prf(sc.labels, exact_assign)[2])
            for name, solver in SOLVERS:
                assign = solver(w)
                gaps[name].append(opt - multicut_objective(w, assign))
                f1s[name].append(pairwise_prf(sc.labels, assign)[2])
        print(f"noise={noise}  exact F1={st.mean(exact_f1):.3f}")
        for name, _ in SOLVERS:
            print(f"  {name:14s} gap={st.mean(gaps[name]):8.3f}  "
                  f"F1={st.mean(f1s[name]):.3f}")

    print("\n== 7. Quy mo: heuristic theo n, oracle theo so Bell ==")
    for n_objects in (8, 20, 40):
        sc = make_multicut_scene(n_objects=n_objects, seed=1)
        w = sc.weights()
        for name in ("agg_average", "local_cc"):
            solver = dict(SOLVERS)[name]
            t = time.perf_counter()
            assign = solver(w)
            dt = (time.perf_counter() - t) * 1000
            print(f"  n={sc.n:4d} {name:12s} {dt:7.0f} ms  "
                  f"F1={pairwise_prf(sc.labels, assign)[2]:.3f}  "
                  f"cum={n_clusters(assign)}")
    for n in (8, 9, 10, 11, 12):
        sc = make_multicut_scene(n_objects=2, masks_per_object=6, seed=1)
        w = [row[:n] for row in sc.weights()[:n]]
        t = time.perf_counter()
        exact_multicut(w)
        print(f"  exact n={n:2d}  Bell={bell_number(n):>9,}  "
              f"{time.perf_counter() - t:.2f} s")


if __name__ == "__main__":
    main()
