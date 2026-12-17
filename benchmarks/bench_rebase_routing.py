"""Benchmark rebase exact route reuse (arXiv:2612.23896).

Chạy: python benchmarks/bench_rebase_routing.py
Đơn vị chi phí: số lần chấm thật một chunk (full scoring = N mỗi bước).
"""

import random
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from algo_playground.rebase_routing import (  # noqa: E402
    add,
    branch_and_bound,
    break_even_horizon,
    centered_keys,
    chunk_branch_and_bound,
    chunk_center_bounds,
    chunk_maxnorm_bounds,
    chunk_scores,
    direct_bounds,
    dist,
    norm,
    path_bounds,
    random_keys,
    random_walk,
    scale,
    scores,
    simulate_rebase_pool,
    simulate_stream,
)


def part1_drift_and_dim():
    print("== 1. Số chunk chấm thật theo độ trôi và chiều (N=500, top-10) ==")
    rng = random.Random(7)
    for dim in (4, 8, 32, 128):
        keys = random_keys(500, dim, rng)
        anchor = tuple(rng.gauss(0, 1) for _ in range(dim))
        asc = scores(keys, anchor)
        row = []
        for drift in (0.1, 0.5, 1.0, 2.0):
            delta = tuple(rng.gauss(0, 1) for _ in range(dim))
            q = add(anchor, scale(delta, drift / norm(delta)))
            row.append(
                branch_and_bound(keys, q, 10, direct_bounds(keys, asc, anchor, q)).evaluated
            )
        print(f"  dim={dim:>3} |q|~{norm(anchor):5.2f} trôi 0.1/0.5/1/2 -> {row}")


def part2_stream_strategies():
    print("== 2. Dòng 200 query random walk: tổng lần chấm (N=500, top-10) ==")
    for step in (0.05, 0.2, 0.5):
        rng = random.Random(11)
        keys = random_keys(500, 16, rng)
        queries = random_walk(16, 200, step, rng)
        direct = simulate_stream(keys, queries, 10, strategy="direct").total_evaluated
        naive = simulate_stream(keys, queries, 10, strategy="rebase", drift_budget=1.0).total_evaluated
        reanchor = min(
            simulate_stream(keys, queries, 10, strategy="reanchor", drift_budget=b).total_evaluated
            for b in (0.5, 1.0, 2.0)
        )
        pool = simulate_rebase_pool(keys, queries, 10, max_refs=4).total_evaluated
        print(
            f"  step={step}: direct={direct} rebase-toàn-cục={naive} "
            f"reanchor-tốt-nhất={reanchor} pool-4-ref={pool} "
            f"(pool {pool/200:.1f}/bước = {pool/200/5:.1f}% của full)"
        )


def part3_reference_count():
    print("== 3. Số reference giữ lại vs chi phí (step=0.2) ==")
    rng = random.Random(11)
    keys = random_keys(500, 16, rng)
    queries = random_walk(16, 200, 0.2, rng)
    for max_refs in (1, 2, 4, 8, None):
        r = simulate_rebase_pool(keys, queries, 10, max_refs=max_refs)
        label = "không giới hạn" if max_refs is None else str(max_refs)
        print(
            f"  max_refs={label:>13}: tổng={r.total_evaluated} "
            f"({r.total_evaluated/200:.1f}/bước), bước đắt nhất={r.max_step_evaluated}, "
            f"chính xác {r.exact_steps}/200"
        )


def part4_lookahead():
    print("== 4. Lookahead chấm trước: san việc hay lãng phí? (pool 4 ref, step=0.2) ==")
    rng = random.Random(11)
    keys = random_keys(500, 16, rng)
    queries = random_walk(16, 200, 0.2, rng)
    for lookahead in (0.0, 0.1, 0.3, 1.0):
        r = simulate_rebase_pool(keys, queries, 10, max_refs=4, lookahead=lookahead)
        print(
            f"  lookahead={lookahead}: tổng={r.total_evaluated} "
            f"({r.total_evaluated/200:.1f}/bước), bước đắt nhất={r.max_step_evaluated}"
        )


def part5_path_slack():
    print("== 5. Slack đường đi: rebase chuỗi thẳng vs đi vòng ==")
    rng = random.Random(5)
    keys = random_keys(500, 16, rng)
    walk = random_walk(16, 50, 0.3, rng)
    asc = scores(keys, walk[0])
    q = walk[-1]
    path_len = sum(dist(walk[i], walk[i + 1]) for i in range(len(walk) - 1))
    direct = branch_and_bound(keys, q, 10, direct_bounds(keys, asc, walk[0], q)).evaluated
    path = branch_and_bound(keys, q, 10, path_bounds(keys, asc, walk, q)).evaluated
    print(
        f"  random walk 50 bước: |q-a|={dist(q, walk[0]):.2f} nhưng đường đi={path_len:.2f} "
        f"-> direct chấm {direct}, bound đường đi chấm {path}/500"
    )
    rng = random.Random(11)
    keys = random_keys(500, 16, rng)
    queries = random_walk(16, 200, 0.2, rng)
    print(
        "  hòa vốn re-anchor trả N ngay vs rebase một lần: reference ở bước 50 "
        f"-> {break_even_horizon(keys, queries[0], queries[50], queries[51:], 10)} query; "
        f"bước 5 -> {break_even_horizon(keys, queries[0], queries[5], queries[6:], 10)} query"
    )


def part6_key_geometry():
    print("== 6. Hình học key: thành phần chung, centering, phân tán chuẩn ==")
    for cluster in (0.0, 5.0, 10.0, 20.0):
        rng = random.Random(9)
        keys = random_keys(500, 16, rng, cluster=cluster)
        anchor = tuple(rng.gauss(0, 1) for _ in range(16))
        delta = tuple(rng.gauss(0, 1) for _ in range(16))
        q = add(anchor, scale(delta, 0.5 / norm(delta)))
        raw = branch_and_bound(keys, q, 10, direct_bounds(keys, scores(keys, anchor), anchor, q)).evaluated
        cen_keys = centered_keys(keys)
        cen = branch_and_bound(
            cen_keys, q, 10, direct_bounds(cen_keys, scores(cen_keys, anchor), anchor, q)
        ).evaluated
        print(
            f"  cluster={cluster:>4}: chuẩn TB {statistics.mean(norm(k) for k in keys):5.2f} "
            f"raw chấm {raw}, centered chấm {cen} (top-k hệt nhau)"
        )
    for spread in (0.0, 0.5, 1.0, 1.5):
        rng = random.Random(9)
        keys = random_keys(500, 16, rng, norm_spread=spread)
        anchor = tuple(rng.gauss(0, 1) for _ in range(16))
        delta = tuple(rng.gauss(0, 1) for _ in range(16))
        q = add(anchor, scale(delta, 0.5 / norm(delta)))
        ev = branch_and_bound(keys, q, 10, direct_bounds(keys, scores(keys, anchor), anchor, q)).evaluated
        print(
            f"  norm_spread={spread}: chuẩn max {max(norm(k) for k in keys):7.2f} chấm {ev}"
        )


def part7_chunks():
    print("== 7. Chunk nhiều token: bound max-norm vs tâm+bán kính (200 chunk) ==")
    for ntok in (1, 4, 16, 64):
        rng = random.Random(4)
        chunks = [
            [tuple(rng.gauss(0, 1) for _ in range(16)) for _ in range(ntok)]
            for _ in range(200)
        ]
        anchor = tuple(rng.gauss(0, 1) for _ in range(16))
        delta = tuple(rng.gauss(0, 1) for _ in range(16))
        q = add(anchor, scale(delta, 0.5 / norm(delta)))
        maxnorm = chunk_branch_and_bound(
            chunks, q, 10, chunk_maxnorm_bounds(chunks, chunk_scores(chunks, anchor), anchor, q)
        ).evaluated
        center = chunk_branch_and_bound(chunks, q, 10, chunk_center_bounds(chunks, q)).evaluated
        print(f"  token/chunk={ntok:>2}: max-norm chấm {maxnorm}, tâm+bán kính chấm {center}/200")


if __name__ == "__main__":
    part1_drift_and_dim()
    part2_stream_strategies()
    part3_reference_count()
    part4_lookahead()
    part5_path_slack()
    part6_key_geometry()
    part7_chunks()
