"""Benchmark false merge tham chiếu phụ thuộc ngữ cảnh (mô phỏng arXiv:2612.25673).

Chạy: python benchmarks/bench_false_merge.py
"""

import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from algo_playground.false_merge import (
    ConsistencyStore,
    NamedOnlyStore,
    PhraseStore,
    ProvenanceStore,
    RecencyStore,
    SpeakerStore,
    World,
    coincidence_probability,
    evaluate,
    nested_false_merge_probability,
    run_store,
)

SEEDS = range(5)


def avg(vals):
    return sum(vals) / len(vals)


def bench_stores():
    print("== 1. Store đối chứng (4 speaker, 4 quan hệ, mention tương đối) ==")
    for name, make in [
        ("phrase (khóa cụm từ)", PhraseStore),
        ("speaker (oracle)", SpeakerStore),
        ("consistency lỏng", ConsistencyStore),
        ("consistency require_match", lambda: ConsistencyStore(require_match=True)),
    ]:
        acc, swap, purity, keys = [], [], [], []
        for seed in SEEDS:
            world = World.generate(4, seed=seed)
            store = run_store(make(), world.mentions(seed=seed + 10))
            r = evaluate(store, world)
            acc.append(r.accuracy); swap.append(r.swap_rate)
            purity.append(store.purity); keys.append(r.n_keys)
        print(f"  {name:28s} acc={avg(acc):.3f} swap={avg(swap):.3f} "
              f"purity={avg(purity):.3f} keys={avg(keys):.1f} (thật 16)")


def bench_named():
    print("== 2. Nêu tên cứu phía ghi, không cứu phía đọc tương đối ==")
    for named in (0.0, 0.5, 1.0):
        rel, nam, purity = [], [], []
        for seed in SEEDS:
            world = World.generate(4, seed=seed)
            store = run_store(NamedOnlyStore(),
                              world.mentions(named_fraction=named, seed=seed + 10))
            rel.append(evaluate(store, world).accuracy)
            purity.append(store.purity)
            ok = tot = 0
            for (s, r), facts in world.facts.items():
                for attr, value in facts.items():
                    tot += 1
                    ok += store.query(s, r, attr, named=True) == value
            nam.append(ok / tot)
        print(f"  named={named:.1f}  hỏi tương đối={avg(rel):.3f}  "
              f"hỏi nêu tên={avg(nam):.3f}  purity={avg(purity):.3f}")


def bench_speakers():
    print("== 3. Thêm speaker: accuracy phrase store sụp về phía 1/n ==")
    for n in (2, 3, 4, 6, 8, 12, 16):
        acc, swap = [], []
        for seed in SEEDS:
            world = World.generate(n, seed=seed)
            store = run_store(PhraseStore(), world.mentions(seed=seed + 10))
            r = evaluate(store, world)
            acc.append(r.accuracy); swap.append(r.swap_rate)
        print(f"  n={n:2d}  acc={avg(acc):.3f}  1/n={1/n:.3f}  swap={avg(swap):.3f}")


def bench_pool():
    print("== 4. Pool giá trị nhỏ thổi phồng accuracy (purity vẫn 0) ==")
    for pool in (2, 3, 4, 8):
        acc = []
        for seed in SEEDS:
            world = World.generate(4, seed=seed, pool_size=pool)
            store = run_store(PhraseStore(), world.mentions(seed=seed + 10))
            acc.append(evaluate(store, world).accuracy)
        print(f"  pool={pool}  acc={avg(acc):.3f}  purity=0.000  "
              f"P(trùng 1 thuộc tính)={coincidence_probability(pool, 1):.3f}")


def bench_recency():
    print("== 5. Mất metadata speaker: đoán recency cần bao nhiêu % biết thật ==")
    for known in (0.0, 0.25, 0.5, 0.75, 1.0):
        acc = []
        for seed in SEEDS:
            world = World.generate(4, seed=seed)
            rng = random.Random(seed)
            store = RecencyStore()
            for m in world.mentions(seed=seed + 10):
                store.write(m, speaker_known=rng.random() < known)
            acc.append(evaluate(store, world).accuracy)
        print(f"  known={known:.2f}  acc={avg(acc):.3f}")


def bench_repair_and_nested():
    print("== 6. Sửa chữa bằng provenance + chuỗi quan hệ lồng nhau ==")
    world = World.generate(4, seed=2)
    mentions = world.mentions(seed=3)
    with_log = run_store(ProvenanceStore(), mentions)
    without = run_store(ProvenanceStore(keep_log=False), mentions)
    print(f"  purity trước sửa={with_log.purity:.3f}; repair có nhật ký "
          f"khớp ground truth: {with_log.repair() == world.facts}; "
          f"không nhật ký khôi phục được {len(without.repair())} thực thể")
    for depth in (1, 2, 3):
        print(f"  chuỗi lồng depth={depth} (4 speaker): "
              f"P(>=1 mắt gộp nhầm)={nested_false_merge_probability(depth, 4):.3f}")


if __name__ == "__main__":
    bench_stores()
    bench_named()
    bench_speakers()
    bench_pool()
    bench_recency()
    bench_repair_and_nested()
