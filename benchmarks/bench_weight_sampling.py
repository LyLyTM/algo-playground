"""Benchmark lấy mẫu không gian trọng số (mô phỏng arXiv:2612.27227).

Chạy: python benchmarks/bench_weight_sampling.py
"""

import math
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from algo_playground.weight_sampling import (
    TENSORS,
    argmax,
    best_temperature,
    cycle_length,
    entropy,
    flip_probability,
    gaussian_top1_exact,
    greedy_sequence,
    joint_distribution_token,
    joint_jsd,
    logits,
    make_model,
    mutual_information,
    pass_at_k,
    position_marginals,
    sequence_probability_token,
    token_sequences,
    top1_distribution_mc,
    weight_sequences,
)


def fmt(x, digits=3):
    return f"{x:.{digits}f}".replace(".", ",")


def main():
    model = make_model(seed=7)
    z = logits(model, 3)
    print("LM đồ chơi: vocab 16, dim 12, hidden 24, "
          f"{model.param_count()} tham số; logits dẫn đầu "
          f"{fmt(max(z), 2)}, á quân {fmt(sorted(z, reverse=True)[1], 2)}")

    print("\n1) Thang nhiễu sigma -> nhiệt độ tương đương (biên top-1, n=3000)")
    print("   sigma   P(top-1)   entropy   T*      JSD khớp nhất")
    for sigma in (0.02, 0.05, 0.1, 0.2, 0.35, 0.5, 0.8):
        p = top1_distribution_mc(model, 3, sigma, 3000, random.Random(1))
        t, j = best_temperature(p, z)
        print(f"   {fmt(sigma, 2)}    {fmt(max(p))}     {fmt(entropy(p))}    "
              f"{fmt(t)}   {fmt(j, 4)}")

    print("\n2) Đuôi lật khoảng cách: Gaussian (siêu hàm mũ) vs softmax (hàm mũ)")
    print("   gap    P lật, nhiễu logit s=0,5   tỉ lệ softmax T=1")
    for gap in (0.5, 1.0, 2.0, 3.0, 4.0):
        print(f"   {fmt(gap, 1)}    {flip_probability(gap, 0.5):.2e}              "
              f"{math.exp(-gap):.2e}")
    exact = gaussian_top1_exact(z, 0.7)
    t, j = best_temperature(exact, z)
    print(f"   Nhiễu logit Gaussian s=0,7 dạng đóng: T*={fmt(t)}, "
          f"JSD={fmt(j, 4)} (biên khớp, đuôi thì không)")

    print("\n3) Nhiễu từng tensor riêng (sigma=0,2, n=3000): gain chuẩn hóa gánh phần lớn")
    print("   tensor        tham số   entropy   T*")
    for tensors in [("gain",), ("b",), ("c",), ("E",), ("A",), ("B",), TENSORS]:
        p = top1_distribution_mc(model, 3, 0.2, 3000, random.Random(2),
                                 tensors=tensors)
        t, _ = best_temperature(p, z)
        name = "+".join(tensors) if len(tensors) < len(TENSORS) else "tất cả"
        print(f"   {name:<12}  {model.param_count(tensors):>5}     "
              f"{fmt(entropy(p))}    {fmt(t)}")

    print("\n4) Chuỗi dài 24: model cố định vs rút lại từng token vs token T=0,66 (k=400)")
    print("   cách lấy mẫu        chuỗi khác nhau   H vị trí 12   I(X0;X12)   chu kỳ <=4")
    for name, seqs in [
        ("trọng số cố định", weight_sequences(model, 3, 24, 0.35, 400,
                                              random.Random(3))),
        ("trọng số rút lại", weight_sequences(model, 3, 24, 0.35, 400,
                                              random.Random(3), resample=True)),
        ("token T=0,66", token_sequences(model, 3, 24, 0.66, 400,
                                         random.Random(3))),
    ]:
        marg = position_marginals(seqs, model.vocab)
        cyc = sum(1 for s in seqs if 0 < cycle_length(s) <= 4) / len(seqs)
        print(f"   {name:<20} {len(set(seqs)):>5}             "
              f"{fmt(entropy(marg[12]))}        "
              f"{fmt(mutual_information(seqs, 0, 12, model.vocab))}      "
              f"{fmt(cyc)}")

    print("\n5) Biên khớp, phân phối chung không khớp (vocab 6, chuỗi dài 4, n=20000)")
    small = make_model(seed=11, vocab=6, dim=8, hidden=16)
    seqs = weight_sequences(small, 1, 4, 0.35, 20000, random.Random(4))
    counts = {}
    for seq in seqs:
        counts[seq] = counts.get(seq, 0) + 1
    p_weight = {k: v / len(seqs) for k, v in counts.items()}
    t, marginal_jsd = best_temperature(position_marginals(seqs, 6)[0],
                                       logits(small, 1))
    p_token = joint_distribution_token(small, 1, 4, t)
    best_joint = min((joint_jsd(p_weight, joint_distribution_token(small, 1, 4, tt)), tt)
                     for tt in (0.2, 0.3, 0.4, 0.5, 0.66, 0.8, 1.0, 1.3))
    print(f"   T* theo biên = {fmt(t)}, JSD biên = {fmt(marginal_jsd, 4)}")
    print(f"   JSD chung tại T* = {fmt(joint_jsd(p_weight, p_token), 4)} "
          f"(trần ln2 = {fmt(math.log(2), 4)}); tốt nhất mọi T quét: "
          f"{fmt(best_joint[0], 4)} tại T={fmt(best_joint[1], 2)}")
    print(f"   Số chuỗi có xác suất dương: trọng số {len(p_weight)} / "
          f"token {len(p_token)}")

    print("\n6) Giữ chuỗi mode vs chạm chuỗi lạ (chuỗi dài 8)")
    target = greedy_sequence(model, 3, 8)
    order = sorted(range(model.vocab), key=lambda i: -z[i])
    rare = (order[1],) + greedy_sequence(model, order[1], 7)
    incoherent = (0, 1, 2, 3, 4, 5, 6, 7)
    seqs = weight_sequences(model, 3, 8, 0.35, 4000, random.Random(6))
    for name, seq in [("chuỗi greedy (mode)", target),
                      ("mode á quân", rare),
                      ("chuỗi không mạch lạc", incoherent)]:
        frac = sum(1 for s in seqs if s == seq) / len(seqs)
        token_p = sequence_probability_token(model, 3, seq, 0.66)
        print(f"   {name:<22} trọng số sigma=0,35: {fmt(frac, 4)}   "
              f"token T=0,66: {token_p:.2e}   "
              f"pass@16 trọng số {fmt(pass_at_k(frac, 16))} / "
              f"token {fmt(pass_at_k(token_p, 16))}")

    print("\n7) Thang tương đối vs tuyệt đối (sigma=0,1, n=2000)")
    for mode in ("relative", "absolute"):
        p = top1_distribution_mc(model, 3, 0.1, 2000, random.Random(5), mode=mode)
        t, _ = best_temperature(p, z)
        label = "tương đối theo RMS" if mode == "relative" else "tuyệt đối chung   "
        print(f"   {label}: P(top-1)={fmt(max(p))}  entropy={fmt(entropy(p))}  "
              f"T*={fmt(t)}")


if __name__ == "__main__":
    main()
