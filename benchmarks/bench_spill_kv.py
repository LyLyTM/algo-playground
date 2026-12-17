"""Benchmark mô phỏng bộ nhớ phân tầng kiểu SpillKV (arXiv:2612.24831).

Dòng fact theo epoch (chủ đề dịch chuyển, cập nhật lặng lẽ, khóa hiếm một
lần) chảy qua L0 cửa sổ trượt + L1 tóm tắt cố định + L2 segment nguyên văn
chọn lọc + L3 toàn văn ở host. Truy vấn cuối dòng chia 4 loại: gần đây,
cũ-nổi-bật, cũ-thường, hiếm-một-lần. Mọi chính sách dùng chung một dòng
(common random numbers); ngân sách GPU bằng nhau khi so cấu hình.

Chạy: python benchmarks/bench_spill_kv.py
"""

import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from algo_playground.spill_kv import (
    TieredMemory,
    generate_stream,
    latest_truth,
    run_queries,
)


def query_sets(segments, n_segments, cap=500):
    truth = latest_truth(segments)
    first, max_salience, counts = {}, defaultdict(float), Counter()
    for segment in segments:
        for f in segment:
            first.setdefault(f.key, f.segment)
            max_salience[f.key] = max(max_salience[f.key], f.salience)
            counts[f.key] += 1

    def pick(pred):
        keys = [k for k, f in truth.items() if pred(k, f)]
        random.Random(7).shuffle(keys)
        return keys[:cap]

    return truth, {
        "recent": pick(lambda k, f: n_segments - 1 - f.segment < 4),
        "old_salient": pick(
            lambda k, f: first[k] < n_segments // 2
            and n_segments - 1 - f.segment >= 100
            and max_salience[k] >= 0.5
        ),
        "old_ordinary": pick(
            lambda k, f: first[k] < n_segments // 2
            and n_segments - 1 - f.segment >= 100
            and max_salience[k] < 0.5
            and counts[k] > 1
        ),
        "rare": pick(
            lambda k, f: counts[k] == 1 and n_segments - 1 - f.segment >= 100
        ),
    }


def trial(segments, truth, sets, **kwargs):
    memory = TieredMemory(seed=2, **kwargs)
    for segment in segments:
        memory.ingest(segment)
    return memory, {name: run_queries(memory, keys, truth) for name, keys in sets.items()}


def fmt(results, field):
    return " | ".join(f"{name} {r[field] * 100:5.1f}%" for name, r in results.items())


def main():
    n = 1000
    segments = generate_stream(n, seed=1)
    truth, sets = query_sets(segments, n)
    print(f"Dòng {n} segment x 8 fact, {len(truth)} khóa; truy vấn/loại:",
          {k: len(v) for k, v in sets.items()})
    print("Cấu hình mặc định: L0=4 segment, L1=128 slot x 8 token, "
          "L2=16 segment x 128 token -> trần GPU 3.584 token; "
          f"ngữ cảnh đầy đủ = {n * 128:,} token\n")

    print("== Ngân sách GPU bằng nhau (3.584 token), không fetch L3 ==")
    configs = [
        ("sliding thuần (L0=28)", dict(l0_segments=28, l1_slots=0, l2_segments=0, awareness=0.0)),
        ("summary thuần (L1=384)", dict(l0_segments=4, l1_slots=384, l2_segments=0, awareness=0.0)),
        ("spill L0+L1+L2", dict(awareness=0.0)),
    ]
    for name, kwargs in configs:
        memory, results = trial(segments, truth, sets, **kwargs)
        print(f"{name:26s} GPU {memory.gpu_tokens:5d}  exact: {fmt(results, 'exact')}")
        print(f"{'':26s} {'':9s}  stale: {fmt(results, 'stale')}")

    print("\n== Awareness: xác suất nhận biết thiếu/cũ để fetch L3 (cấu hình spill) ==")
    for awareness in (0.0, 0.25, 0.5, 0.75, 0.9, 1.0):
        _, results = trial(segments, truth, sets, awareness=awareness)
        fetches = " | ".join(
            f"{name} {r['fetches_per_query']:.2f}" for name, r in results.items()
        )
        print(f"awareness {awareness:.2f}  exact: {fmt(results, 'exact')}")
        print(f"{'':14s}fetch/truy vấn: {fetches}")

    print("\n== Fetch thừa (false_fetch) khi awareness=1: exact giữ nguyên, giá tăng ==")
    for false_fetch in (0.0, 0.05, 0.2):
        _, results = trial(segments, truth, sets, awareness=1.0, false_fetch=false_fetch)
        recent = results["recent"]
        print(f"false_fetch {false_fetch:.2f}  recent exact {recent['exact'] * 100:.1f}%  "
              f"fetch/truy vấn {recent['fetches_per_query']:.2f}  "
              f"token nạp lại/truy vấn {recent['tokens_per_query']:.0f}")

    print("\n== Chính sách chọn segment L2 (không fetch) ==")
    for policy in ("salience", "recency", "random", "fifo"):
        _, results = trial(segments, truth, sets, awareness=0.0, l2_policy=policy)
        print(f"{policy:10s} exact: {fmt(results, 'exact')}  stale: {fmt(results, 'stale')}")

    print("\n== Kích thước tóm tắt L1 (không L2, không fetch), truy vấn old_salient ==")
    for slots in (0, 32, 128, 384, 1024):
        memory, results = trial(
            segments, truth, sets, l1_slots=slots, l2_segments=0, awareness=0.0
        )
        r = results["old_salient"]
        print(f"L1 {slots:5d} slot  GPU {memory.gpu_tokens:6d}  "
              f"exact {r['exact'] * 100:5.1f}%  stale {r['stale'] * 100:5.1f}%  "
              f"miss {r['miss'] * 100:5.1f}%")

    print("\n== Độ dài dòng: GPU bị chặn, ngữ cảnh đầy đủ tăng tuyến tính ==")
    for length in (250, 1000, 4000):
        segs = generate_stream(length, seed=1)
        truth_l, sets_l = query_sets(segs, length)
        memory, results = trial(segs, truth_l, sets_l, awareness=0.9)
        old = results["old_salient"]
        print(f"{length:5d} segment  GPU {memory.gpu_tokens:5d} token  "
              f"đầy đủ {length * 128:7,} token  "
              f"old_salient exact {old['exact'] * 100:5.1f}%  "
              f"fetch/truy vấn {old['fetches_per_query']:.2f}")


if __name__ == "__main__":
    main()
