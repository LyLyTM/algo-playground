"""Benchmark zero entropy speculative decoding (arXiv:2612.25280).

Chạy: python benchmarks/bench_zero_entropy.py
"""

import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from algo_playground.zero_entropy import (  # noqa: E402
    acceptance_standard,
    bits_match,
    cdf_overlap,
    entropy,
    expected_tokens_per_round,
    generate,
    generate_standard,
    gumbel_match_mc,
    hedged_match,
    make_pair,
    make_scene,
    match_unconditioned,
    mze_step,
    sequential_ze,
    sorted_order,
)


def avg(fn, seeds=range(12)):
    return sum(fn(s) for s in seeds) / len(list(seeds))


print("== 1. Một bước: draft điều kiện trên bit vs không điều kiện (V=32) ==")
print(f"{'sigma':>6} {'H(p)':>6} {'ZE cdf':>8} {'cdf sortq':>10} {'gumbel':>8} "
      f"{'trần 1-TV':>10} {'không đk':>9}")
for sigma in (0.0, 0.3, 0.6, 1.0, 1.5):
    ze = avg(lambda s: cdf_overlap(*make_pair(sigma=sigma, seed=s)))
    sq = avg(lambda s: cdf_overlap(*make_pair(sigma=sigma, seed=s),
                                   sorted_order(make_pair(sigma=sigma, seed=s)[1])))
    gu = avg(lambda s: gumbel_match_mc(*make_pair(sigma=sigma, seed=s),
                                       trials=8000, seed=s), seeds=range(6))
    al = avg(lambda s: acceptance_standard(*make_pair(sigma=sigma, seed=s)))
    un = avg(lambda s: match_unconditioned(*make_pair(sigma=sigma, seed=s)))
    h = avg(lambda s: entropy(make_pair(sigma=sigma, seed=s)[0]))
    print(f"{sigma:>6} {h:>6.3f} {ze:>8.4f} {sq:>10.4f} {gu:>8.4f} {al:>10.4f} {un:>9.4f}")

print("\n== 2. Entropy target quét thang logit (sigma draft = 0,5) ==")
for scale in (0.3, 0.7, 1.2, 2.0, 3.5):
    ze = avg(lambda s: cdf_overlap(*make_pair(scale=scale, sigma=0.5, seed=s)))
    al = avg(lambda s: acceptance_standard(*make_pair(scale=scale, sigma=0.5, seed=s)))
    un = avg(lambda s: match_unconditioned(*make_pair(scale=scale, sigma=0.5, seed=s)))
    h = avg(lambda s: entropy(make_pair(scale=scale, sigma=0.5, seed=s)[0]))
    print(f"scale={scale} H={h:.3f} ZE={ze:.4f} trần={al:.4f} không-đk={un:.4f} "
          f"tỉ lệ ZE/không-đk={ze / un:.1f}x")

print("\n== 3. Số bit cố định: draft chỉ biết bin của u (sigma=0,5) ==")
for bits in range(0, 11):
    m = avg(lambda s: bits_match(*make_pair(sigma=0.5, seed=s), bits))
    print(f"bits={bits:>2} trùng={m:.4f}")
print(f"bit chính xác (cdf_overlap)={avg(lambda s: cdf_overlap(*make_pair(sigma=0.5, seed=s))):.4f}")

print("\n== 4. Phòng hộ (hedging) đề xuất theo tau ==")
for sigma in (0.0, 0.6, 1.2):
    row = []
    for tau in (0.0, 0.02, 0.05, 0.1):
        row.append(avg(lambda s: hedged_match(*make_pair(sigma=sigma, seed=s), tau),
                       seeds=range(6)))
    print(f"sigma={sigma} tau 0/0,02/0,05/0,1: " + " ".join(f"{x:.4f}" for x in row))

print("\n== 5. MZE một bước: chấp nhận mua bằng lệch phân phối ==")
for sigma in (0.0, 0.3, 0.7, 1.2):
    acc = avg(lambda s: mze_step(*make_pair(sigma=sigma, seed=s)).accept_prob)
    mat = avg(lambda s: mze_step(*make_pair(sigma=sigma, seed=s)).match_prob)
    tv = avg(lambda s: mze_step(*make_pair(sigma=sigma, seed=s)).tv)
    hm = avg(lambda s: mze_step(*make_pair(sigma=sigma, seed=s)).entropy)
    hp = avg(lambda s: entropy(make_pair(sigma=sigma, seed=s)[0]))
    lg = avg(lambda s: mze_step(*make_pair(sigma=sigma, seed=s)).mean_logp)
    print(f"sigma={sigma} ZE trùng={mat:.4f} MZE nhận={acc:.4f} TV={tv:.4f} "
          f"H {hp:.3f}->{hm:.3f} Elogp={lg:.3f} (p: {-hp:.3f})")

print("\n== 6. Sinh chuỗi Markov 4.000 token, gamma=4 ==")
for sigma in (0.0, 0.3, 0.6, 1.0):
    scene = make_scene(sigma=sigma, seed=7)
    rng = random.Random(1)
    us = [rng.random() for _ in range(4000)]
    oracle = sequential_ze(scene, 0, us)
    parts = []
    for mode in ("ze", "mze", "uncond", "greedy"):
        r = generate(scene, 0, us, gamma=4, mode=mode, seed=2)
        parts.append(f"{mode} {r.tokens_per_round:.3f} tok/vòng"
                     + (f" lệch {r.deviations}" if mode == "mze" else "")
                     + (" ĐÚNG-oracle" if r.tokens == oracle else ""))
    std = generate_standard(scene, 0, 4000, gamma=4, seed=3)
    parts.append(f"standard {std.tokens_per_round:.3f} tok/vòng")
    print(f"sigma={sigma}: " + " | ".join(parts))

print("\n== 7. Gamma và công thức token/vòng (sigma=0,4) ==")
scene = make_scene(sigma=0.4, seed=7)
beta = sum(cdf_overlap(scene.p(i), scene.q(i)) for i in range(scene.vocab)) / scene.vocab
rng = random.Random(1)
us = [rng.random() for _ in range(8000)]
for gamma in (1, 2, 4, 8, 16):
    r = generate(scene, 0, us, gamma=gamma, mode="ze")
    print(f"gamma={gamma:>2} đo={r.tokens_per_round:.3f} "
          f"công thức(beta={beta:.3f})={expected_tokens_per_round(beta, gamma):.3f} "
          f"vòng={r.rounds}")
