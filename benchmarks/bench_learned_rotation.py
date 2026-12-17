"""Benchmark cơ sở trực giao học được cho nén activation (mô phỏng arXiv:2612.25732).

Chạy: python benchmarks/bench_learned_rotation.py
"""

import math
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from algo_playground.learned_rotation import (
    allocate_bits,
    analytic_distortion,
    analytic_fixed,
    compression_ratio,
    coordinate_stats,
    empirical_sigma,
    energy_concentration,
    evaluate_fixed,
    hadamard_basis,
    identity,
    learn_multistart,
    learn_rotation,
    make_profile,
    make_scene,
    pipeline_quantize,
    random_basis,
    sample_activations,
    shifted_scene,
)

D = 16
TOTAL = 22  # ~11,6x so với fp16, cùng thang 11,46x của bài báo gốc
PROFILE = make_profile(D, TOTAL)


def bases(sc, learned=None):
    out = {
        "identity": identity(D),
        "random": random_basis(D, random.Random(2)),
        "hadamard": hadamard_basis(D),
        "pca": sc.q_act,
        "head": sc.q_head,
    }
    if learned is not None:
        out["learned"] = learned
    return out


def section1():
    print("== 1. Hồ sơ bit cố định 22 bit/vector (nén 11,6x), cơ sở đầu độc lập ==")
    sc = make_scene()
    print(f"profile={PROFILE} energy top4: pca={energy_concentration(sc.q_act, sc, 4):.3f} "
          f"identity={energy_concentration(identity(D), sc, 4):.3f}")
    learned, inits = learn_multistart(sc, TOTAL, iters=300)
    print("  learned theo khởi tạo:", {k: round(v, 4) for k, v in inits.items()})
    learned_mse, _ = learn_multistart(sc, TOTAL, objective="mse", iters=300)
    samples = sample_activations(sc, 600, seed=9)
    all_bases = bases(sc, learned)
    all_bases["learned_mse"] = learned_mse
    for name, q in all_bases.items():
        e = evaluate_fixed(q, sc, PROFILE, samples)
        print(f"  {name:12s} ana_logit={e['analytic_logit']:.4f} logit_mse={e['logit_mse']:.4f} "
              f"kl={e['kl']:.4f} top1={e['top1_agree']:.3f} mse={e['mse']:.3f}")
    return sc, learned


def section2(sc, learned):
    print("\n== 2. Hồ sơ cố định vs phân bổ bit linh hoạt từng cơ sở ==")
    for name, q in bases(sc, learned).items():
        _, _, imp = coordinate_stats(q, sc)
        flex = analytic_distortion(q, sc, allocate_bits(imp, TOTAL))
        print(f"  {name:12s} fixed={analytic_fixed(q, sc, PROFILE):.4f} flexible={flex:.4f}")


def section3():
    print("\n== 3. Căn chỉnh cơ sở activation/đầu: PCA là yên ngựa khi trùng nhau ==")
    for align in ("same", "partial", "indep"):
        sc = make_scene(align=align)
        learned, inits = learn_multistart(sc, TOTAL, iters=300)
        print(f"  {align:8s} identity={analytic_fixed(identity(D), sc, PROFILE):.4f} "
              f"pca={analytic_fixed(sc.q_act, sc, PROFILE):.4f} "
              f"head={analytic_fixed(sc.q_head, sc, PROFILE):.4f} "
              f"learned={analytic_fixed(learned, sc, PROFILE):.4f} "
              f"(từ pca={inits['pca']:.4f}, từ identity={inits['identity']:.4f})")
    sc = make_scene(align="same", sens_reverse=True)
    learned, _ = learn_multistart(sc, TOTAL, iters=300)
    print(f"  same+rev identity={analytic_fixed(identity(D), sc, PROFILE):.4f} "
          f"pca={analytic_fixed(sc.q_act, sc, PROFILE):.4f} "
          f"learned={analytic_fixed(learned, sc, PROFILE):.4f}")


def section4():
    print("\n== 4. Quét ngân sách bit (hồ sơ cố định, indep) ==")
    sc = make_scene()
    for total in (16, 22, 32, 48, 64):
        prof = make_profile(D, total)
        learned, _ = learn_multistart(sc, total, iters=250)
        print(f"  bits={total:3d} nén={compression_ratio(D, total):5.2f}x profile={prof} "
              f"identity={analytic_fixed(identity(D), sc, prof):.4f} "
              f"pca={analytic_fixed(sc.q_act, sc, prof):.4f} "
              f"head={analytic_fixed(sc.q_head, sc, prof):.4f} "
              f"learned={analytic_fixed(learned, sc, prof):.4f}")


def section5():
    print("\n== 5. Độ dị hướng activation x độ dị hướng đầu (học từ head) ==")
    for decay in (0.85, 0.6, 0.4):
        row = []
        for sens_decay in (0.85, 0.5, 0.3):
            sc = make_scene(decay=decay, sens_decay=sens_decay)
            q, _ = learn_rotation(sc.sigma, sc.s_mat, PROFILE, sc.q_head, iters=250)
            row.append(
                f"sens{sens_decay}: id={analytic_fixed(identity(D), sc, PROFILE):.3f} "
                f"pca={analytic_fixed(sc.q_act, sc, PROFILE):.3f} "
                f"learned={analytic_fixed(q, sc, PROFILE):.3f}"
            )
        print(f"  decay={decay}: " + " | ".join(row))


def section6(sc, learned):
    print("\n== 6. Hiệu chuẩn hữu hạn và lệch phân phối ==")
    for n in (50, 200, 1000, 5000):
        calib = sample_activations(sc, n, seed=11)
        sigma_hat = empirical_sigma(calib)
        q, _ = learn_rotation(sigma_hat, sc.s_mat, PROFILE, sc.q_head, iters=250)
        print(f"  n_calib={n:5d} ana_logit(thật)={analytic_fixed(q, sc, PROFILE):.4f} "
              f"(học trên Sigma thật: {analytic_fixed(learned, sc, PROFILE):.4f})")
    for angle in (0.0, 0.15, 0.3, 0.6):
        shifted = shifted_scene(sc, angle)
        print(f"  shift={angle:.2f} learned={analytic_fixed(learned, shifted, PROFILE):.4f} "
              f"identity={analytic_fixed(identity(D), shifted, PROFILE):.4f} "
              f"pca_mới={analytic_fixed(shifted.q_act, shifted, PROFILE):.4f}")


def section7(sc, learned):
    print("\n== 7. Pipeline nhiều stage và cú sốc outlier ==")
    samples = sample_activations(sc, 300, seed=9)
    var, _, _ = coordinate_stats(learned, sc)
    sigmas = [math.sqrt(v) for v in var]
    # Hoán vị cột learned theo độ quan trọng để khớp profile.
    from algo_playground.learned_rotation import permute_by_importance
    qp = permute_by_importance(learned, sc)
    var, _, _ = coordinate_stats(qp, sc)
    sigmas = [math.sqrt(v) for v in var]
    for stages in (1, 2, 4, 8):
        err_same = err_rot = 0.0
        for x in samples:
            same = pipeline_quantize(x, [qp] * stages, [PROFILE] * stages, [sigmas] * stages)
            rot_bases = [qp if i % 2 == 0 else identity(D) for i in range(stages)]
            var_id, _, _ = coordinate_stats(identity(D), sc)
            rot_sig = [sigmas if i % 2 == 0 else [math.sqrt(v) for v in var_id]
                       for i in range(stages)]
            rot = pipeline_quantize(x, rot_bases, [PROFILE] * stages, rot_sig)
            err_same += sum((a - b) ** 2 for a, b in zip(x, same))
            err_rot += sum((a - b) ** 2 for a, b in zip(x, rot))
        print(f"  stages={stages} mse cùng cơ sở={err_same / len(samples):.4f} "
              f"luân phiên identity={err_rot / len(samples):.4f}")
    for spike in (0.0, 0.02, 0.05):
        spiked = sample_activations(sc, 600, seed=9, spike_prob=spike, spike_scale=8.0)
        e_id = evaluate_fixed(identity(D), sc, PROFILE, spiked)
        e_l = evaluate_fixed(learned, sc, PROFILE, spiked)
        e_pca = evaluate_fixed(sc.q_act, sc, PROFILE, spiked)
        print(f"  spike={spike:.2f} kl identity={e_id['kl']:.4f} pca={e_pca['kl']:.4f} "
              f"learned={e_l['kl']:.4f} top1 learned={e_l['top1_agree']:.3f}")


if __name__ == "__main__":
    scene, learned_basis = section1()
    section2(scene, learned_basis)
    section3()
    section4()
    section5()
    section6(scene, learned_basis)
    section7(scene, learned_basis)
