"""Benchmark phân rã likelihood format/confidence/bias/knowledge.

Mô phỏng arXiv:2612.25787. Chạy: python benchmarks/bench_likelihood_decomp.py
Mọi số liệt kê chính xác trừ phần hiệu chuẩn hữu hạn mẫu (seed cố định).
"""

import math
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from algo_playground.likelihood_decomp import (
    calibrate,
    cross_entropy,
    decompose,
    domain_wins,
    entropy,
    expected_decomposition,
    fit_bias,
    fit_shared,
    fit_tau,
    kl,
    knowledge_nll,
    make_model,
    normalize,
    ranking_reversals,
    raw_nll,
    sample_counts,
    temper,
    true_calibration,
)

H = [0.55, 0.25, 0.12, 0.08]
GA = normalize([x * math.exp(e) for x, e in zip(H, [0.05, -0.05, 0.03, -0.03])])
GB = normalize([x * math.exp(e) for x, e in zip(H, [-0.5, 0.4, 0.2, -0.1])])


def part1_identity_and_format_share():
    print("== 1. Đẳng thức chính xác + tỉ trọng format ==")
    rng = random.Random(0)
    m = make_model(H, format_mass=0.37, alpha=1.7,
                   bias_true=[0.4, -0.1, -0.2, -0.1], g=GA)
    p, opt = m.full_p()
    worst = 0.0
    for _ in range(200):
        tau = math.exp(rng.uniform(-2, 2))
        b = [rng.gauss(0, 1) for _ in range(4)]
        for y in range(4):
            d = decompose(p, opt, y, tau=tau, b=b)
            worst = max(worst, abs(d.parts_sum - d.total))
    print(f"  sai số đẳng thức tối đa (200 tau,b ngẫu nhiên x 4 đáp án): {worst:.2e}")
    for fm in (0.9, 0.7, 0.5, 0.3, 0.2, 0.1):
        mm = make_model(H, format_mass=fm)
        pp, oo = mm.full_p()
        d = expected_decomposition(H, pp, oo)
        print(f"  p(C)={fm:.1f} format={d.format:.4f} total={d.total:.4f} "
              f"tỉ trọng format={d.format / d.total:.1%}")


def part2_tau_sweep():
    print("== 2. Quét tau: knowledge phình cả hai phía, tổng không đổi ==")
    m = make_model(H, format_mass=0.5, alpha=1.0)  # q1 = h, đã hiệu chuẩn
    p, opt = m.full_p()
    print(f"  H(h)={entropy(H):.4f}")
    for tau in (0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 20.0, 100.0):
        d = expected_decomposition(H, p, opt, tau=tau)
        print(f"  tau={tau:>6} confidence={d.confidence:+.4f} "
              f"knowledge={d.knowledge:.4f} "
              f"knowledge/total={d.knowledge / d.total:.1%} total={d.total:.4f}")
    m2 = make_model(H, format_mass=0.5, alpha=2.0, bias_true=[0.6, -0.2, -0.2, -0.2], g=GA)
    p2, o2 = m2.full_p()
    tau, b = true_calibration(m2)
    d = expected_decomposition(H, p2, o2, tau=tau, b=b)
    print(f"  model quá tự tin alpha=2 + bias: format={d.format:.4f} "
          f"confidence={d.confidence:+.4f} bias={d.bias:+.4f} "
          f"knowledge={d.knowledge:.4f} (=H+KL={entropy(H) + kl(H, GA):.4f}) "
          f"total={d.total:.4f}")


def part3_ranking():
    print("== 3. Đảo thứ hạng raw vs knowledge ==")
    a = make_model(H, format_mass=0.25, alpha=2.0,
                   bias_true=[0.6, -0.2, -0.2, -0.2], g=GA)
    b = make_model(H, format_mass=0.95, alpha=1.0, g=GB)
    print(f"  A (biết giỏi, format tệ): raw={raw_nll(a):.4f} knowledge={knowledge_nll(a):.4f}")
    print(f"  B (biết kém, format sạch): raw={raw_nll(b):.4f} knowledge={knowledge_nll(b):.4f}")
    print(f"  cặp đảo thứ hạng: {ranking_reversals([a, b])}")
    rng = random.Random(1)
    domains = []
    for _ in range(33):
        hd = normalize([math.exp(rng.gauss(0, 1)) for _ in range(4)])
        ga = normalize([x * math.exp(rng.gauss(0, 0.08)) for x in hd])
        gb = normalize([x * math.exp(rng.gauss(0, 0.45)) for x in hd])
        domains.append([
            make_model(hd, format_mass=rng.uniform(0.15, 0.45),
                       alpha=rng.uniform(1.4, 2.2),
                       bias_true=[0.5, -0.17, -0.17, -0.16], g=ga),
            make_model(hd, format_mass=rng.uniform(0.85, 0.98),
                       alpha=rng.uniform(0.9, 1.1), g=gb),
        ])
    raw_wins, know_wins = domain_wins(domains)
    print(f"  33 domain: A thắng raw {raw_wins[0]}/33, thắng knowledge {know_wins[0]}/33")


def shared_models(n_prompts=40, seed=7, alpha=2.0, bias=(0.6, -0.2, -0.2, -0.2)):
    rng = random.Random(seed)
    models = []
    for _ in range(n_prompts):
        hd = normalize([math.exp(rng.gauss(0, 1)) for _ in range(4)])
        gd = normalize([x * math.exp(rng.gauss(0, 0.1)) for x in hd])
        models.append(make_model(hd, format_mass=0.4, alpha=alpha,
                                 bias_true=list(bias), g=gd))
    return models


def part4_calibration():
    print("== 4. Hiệu chuẩn chung vs từng prompt (mẫu hữu hạn) ==")
    models = shared_models()
    ek = lambda tau, b, ms: sum(cross_entropy(m.h, calibrate(m.q1, tau, b))
                                for m in ms) / len(ms)
    print(f"  oracle knowledge={ek(2.0, [-0.3, 0.1, 0.1, 0.1], models):.4f} "
          f"không hiệu chuẩn={ek(1.0, [0] * 4, models):.4f} "
          f"H trung bình={sum(entropy(m.h) for m in models) / 40:.4f}")
    for n_per in (5, 20, 100):
        prompts = [(sample_counts(m.h, n_per, seed=100 + d), m.q1)
                   for d, m in enumerate(models)]
        tau, b = fit_shared(prompts)
        vals = []
        for (counts, q1), m in zip(prompts, models):
            t = fit_tau(counts, q1)
            bb = fit_bias(counts, temper(q1, t), prior=4.0)
            vals.append(cross_entropy(m.h, calibrate(q1, t, bb)))
        print(f"  n/prompt={n_per:>3}: chung tau={tau:.3f} "
              f"b={[round(x, 3) for x in b]} knowledge={ek(tau, b, models):.4f} | "
              f"từng prompt knowledge={sum(vals) / len(vals):.4f}")
    # b tự do từng prompt ở population: nuốt trọn knowledge
    for name, g in (("g gần h", GA), ("g lệch", GB), ("g đều", [0.25] * 4)):
        m = make_model(H, alpha=2.0, bias_true=[0.6, -0.2, -0.2, -0.2], g=g)
        counts = [round(x * 100000) for x in H]
        bb = fit_bias(counts, temper(m.q1, 1.0))
        print(f"  b tự do/prompt ({name}): knowledge="
              f"{cross_entropy(H, calibrate(m.q1, 1.0, bb)):.4f} "
              f"(H={entropy(H):.4f}, knowledge thật={knowledge_nll(m):.4f})")
    # overfit b từng prompt theo n
    m = make_model(H, alpha=2.0, bias_true=[0.6, -0.2, -0.2, -0.2], g=GA)
    for n in (20, 50, 200, 1000):
        et, etb = [], []
        for seed in range(30):
            counts = sample_counts(H, n, seed=seed)
            tau = fit_tau(counts, m.q1)
            et.append(cross_entropy(H, temper(m.q1, tau)))
            bb = fit_bias(counts, temper(m.q1, tau), prior=4.0)
            etb.append(cross_entropy(H, calibrate(m.q1, tau, bb)))
        print(f"  một prompt n={n:>4}: chỉ tau={sum(et) / 30:.4f} "
              f"tau+bias={sum(etb) / 30:.4f} (oracle={knowledge_nll(m):.4f})")


def part5_confounding():
    print("== 5. tau và b không tách được nếu b tự do ==")
    q1 = make_model(H, alpha=1.7, bias_true=[0.4, -0.1, -0.2, -0.1], g=GA).q1
    for tau in (0.5, 2.0):
        b = [(1.0 / tau - 1.0) * math.log(x) for x in q1]
        from algo_playground.likelihood_decomp import apply_bias
        diff = max(abs(x - y) for x, y in zip(apply_bias(q1, b), temper(q1, tau)))
        print(f"  tau={tau}: b=(1/tau-1)log q1 tái tạo đúng phép temper, "
              f"lệch tối đa {diff:.2e}")


def part6_shift():
    print("== 6. Hiệu chuẩn dưới dịch chuyển phân phối ==")
    models = shared_models()
    prompts = [(sample_counts(m.h, 100, seed=100 + d), m.q1)
               for d, m in enumerate(models)]
    tau, b = fit_shared(prompts)
    ek = lambda tau_, b_, ms: sum(cross_entropy(m.h, calibrate(m.q1, tau_, b_))
                                  for m in ms) / len(ms)
    flipped = shared_models(bias=(-0.6, 0.2, 0.2, 0.2))
    print(f"  bias vị trí lật dấu khi đánh giá: hiệu chuẩn cũ={ek(tau, b, flipped):.4f} "
          f"không hiệu chuẩn={ek(1.0, [0] * 4, flipped):.4f} "
          f"oracle={sum(knowledge_nll(m) for m in flipped) / 40:.4f}")
    sharper = shared_models(alpha=3.5)
    print(f"  alpha 2.0->3.5 khi đánh giá: hiệu chuẩn cũ={ek(tau, b, sharper):.4f} "
          f"không hiệu chuẩn={ek(1.0, [0] * 4, sharper):.4f} "
          f"oracle={sum(knowledge_nll(m) for m in sharper) / 40:.4f}")


def part7_floor():
    print("== 7. Sàn knowledge và giới hạn ==")
    for name, g in (("g=h", H), ("g gần h", GA), ("g lệch", GB), ("g đều", [0.25] * 4)):
        m = make_model(H, format_mass=0.2, alpha=3.0,
                       bias_true=[1.0, 0.0, -0.5, -0.5], g=g)
        print(f"  {name}: knowledge={knowledge_nll(m):.4f} "
              f"H+KL={entropy(H) + kl(H, g):.4f} raw={raw_nll(m):.4f}")
    m = make_model(H, format_mass=0.5, alpha=1.0)
    p, opt = m.full_p()
    d = expected_decomposition(H, p, opt, tau=1e7)
    print(f"  tau->inf: knowledge={d.knowledge:.4f} = log K={math.log(4):.4f}, "
          f"confidence={d.confidence:+.4f}")


if __name__ == "__main__":
    part1_identity_and_format_share()
    part2_tau_sweep()
    part3_ranking()
    part4_calibration()
    part5_confounding()
    part6_shift()
    part7_floor()
