"""Benchmark sparse attention dùng chung danh sách key (CubeSA, arXiv:2612.25814).

Chạy: python benchmarks/bench_cube_sa.py
Mọi số liệu xác định theo seed. Ba trục chi phí đếm tách bạch:
loads/query (key phân biệt phải nạp), pairs/query (cặp attention tính),
indexer/query (điểm indexer chấm). Kết luận đổi theo trục được giữ
bằng nhau, nên benchmark luôn nói rõ trục nào đang bằng.
"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from algo_playground.cube_sa import (
    evaluate,
    full_attention,
    make_scene,
    select_adaptive,
    select_block,
    select_cube,
    select_per_query,
)


def mean(xs):
    return sum(xs) / len(xs)


_CACHE = {}


def run(seeds, make_sel, **scene_kw):
    reports = []
    for seed in seeds:
        key = (seed, tuple(sorted(scene_kw.items())))
        if key not in _CACHE:
            sc = make_scene(seed=seed, **scene_kw)
            _CACHE[key] = (sc, full_attention(sc))
        sc, full = _CACHE[key]
        reports.append(evaluate(sc, make_sel(sc), full))
    return reports


def show(label, reports):
    print(f"  {label:<34} err={mean([r.rel_error for r in reports]):.3f} "
          f"mass={mean([r.retained_mass for r in reports]):.3f} "
          f"needle={mean([r.needle_recall for r in reports]):.3f} "
          f"loads/q={mean([r.loads_per_query for r in reports]):6.1f} "
          f"pairs/q={mean([r.pairs_per_query for r in reports]):6.1f} "
          f"idx/q={mean([r.indexer_per_query for r in reports]):6.1f}")


def main():
    t0 = time.time()
    seeds = (1, 2, 3)
    print("== 1. Cùng k=16: dùng chung thua riêng, nhưng nạp ít hơn 8x ==")
    print("   (lưới 4x8x8=256 query, 520 key, heterogeneity=0,35, 3 seed)")
    show("per-query k=16", run(seeds, lambda sc: select_per_query(sc, 16)))
    show("block 16, k=16", run(seeds, lambda sc: select_block(sc, 16, 16)))
    for agg in ("mean", "max", "logsumexp"):
        show(f"cube 2x2x2 {agg} k=16",
             run(seeds, lambda sc, a=agg: select_cube(sc, 16, (2, 2, 2), agg=a)))
    show("cube 2x4x4 mean k=16",
         run(seeds, lambda sc: select_cube(sc, 16, (2, 4, 4))))

    print("\n== 2. Cùng loads/query=16: cube được k lớn gấp cỡ cube ==")
    show("per-query k=16 (loads 16)",
         run(seeds, lambda sc: select_per_query(sc, 16)))
    show("cube 2x2x2 mean k=128 (loads 16)",
         run(seeds, lambda sc: select_cube(sc, 128, (2, 2, 2))))
    show("cube 2x2x2 max k=128 (loads 16)",
         run(seeds, lambda sc: select_cube(sc, 128, (2, 2, 2), agg="max")))
    show("cube 2x4x4 max k=128 (loads 4)",
         run(seeds, lambda sc: select_cube(sc, 128, (2, 4, 4), agg="max")))
    show("block 16 k=16 (loads ~19)",
         run(seeds, lambda sc: select_block(sc, 16, 16)))

    print("\n== 3. Heterogeneity: query trong cube càng khác, dùng chung càng sụp ==")
    for het in (0.0, 0.35, 0.8, 1.5):
        print(f"  heterogeneity={het}")
        show("  per-query k=16",
             run(seeds, lambda sc: select_per_query(sc, 16),
                 heterogeneity=het))
        show("  cube 2x2x2 mean k=16",
             run(seeds, lambda sc: select_cube(sc, 16, (2, 2, 2)),
                 heterogeneity=het))
        show("  cube 2x2x2 max k=128 (loads 16)",
             run(seeds, lambda sc: select_cube(sc, 128, (2, 2, 2), agg="max"),
                 heterogeneity=het))

    print("\n== 4. Gộp điểm trong cube: mean pha loãng needle, max cứu ==")
    for agg in ("mean", "logsumexp", "max"):
        for k in (16, 64, 128):
            show(f"cube 2x2x2 {agg} k={k}",
                 run(seeds, lambda sc, a=agg, kk=k:
                     select_cube(sc, kk, (2, 2, 2), agg=a)))

    print("\n== 5. Indexer low-rank (cơ sở PCA của key): lỗi chọn và đệm k ==")
    for rank in (None, 16, 8, 4, 2):
        show(f"per-query k=16 rank={rank}",
             run(seeds, lambda sc, r=rank: select_per_query(sc, 16, rank=r)))
        show(f"cube 2x2x2 max k=128 rank={rank}",
             run(seeds, lambda sc, r=rank:
                 select_cube(sc, 128, (2, 2, 2), agg="max", rank=r)))

    print("\n== 6. Cube thích ứng theo phương sai (tự thêm) vs cube cố định ==")
    for het in (0.0, 0.35, 0.8):
        print(f"  heterogeneity={het}")
        show("  cube 2x4x4 max k=64",
             run(seeds, lambda sc: select_cube(sc, 64, (2, 4, 4), agg="max"),
                 heterogeneity=het))
        for thr in (0.3, 0.2, 0.1):
            show(f"  adaptive 2x4x4 thr={thr} max k=64",
                 run(seeds, lambda sc, t=thr:
                     select_adaptive(sc, 64, (2, 4, 4), t, agg="max"),
                     heterogeneity=het))
        show("  per-query k=64",
             run(seeds, lambda sc: select_per_query(sc, 64),
                 heterogeneity=het))

    print(f"\nTổng thời gian: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
