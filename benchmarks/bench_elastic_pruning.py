"""Benchmark cắt thành phần đàn hồi (mô phỏng cơ chế BanDiT, arXiv:2612.25139).

Chạy: python benchmarks/bench_elastic_pruning.py
"""

import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from algo_playground.elastic_pruning import (
    endpoint_mse,
    exhaustive_best_subset,
    fit_adapter,
    make_contexts,
    make_denoiser,
    prefix_set,
    rank_by_backward_elimination,
    rank_by_jacobian,
    rank_by_magnitude,
    rank_by_position,
    rank_by_sensitivity,
    rank_random,
    schedule_mse,
)


def section_rankings() -> None:
    print("== 1. Xếp hạng lồng nhau theo số unit giữ (MSE endpoint, thấp là tốt) ==")
    print("   model 48 unit, dim 16, hiệu chuẩn 48 ngữ cảnh, kiểm tra 96, 3 seed")
    keeps = [12, 19, 28, 38]
    methods = ["sens", "jac", "mag", "rand", "late", "early"]
    totals = {m: {k: [] for k in keeps} for m in methods}
    overlaps = []
    for seed in range(3):
        model = make_denoiser(seed=seed, n_units=48, dim=16)
        cal = make_contexts(100 + seed, 48)
        test = make_contexts(200 + seed, 96)
        orders = {
            "sens": rank_by_sensitivity(model, cal),
            "jac": rank_by_jacobian(model, cal),
            "mag": rank_by_magnitude(model),
            "rand": rank_random(model, seed=seed),
            "late": rank_by_position(model, late_first=True),
            "early": rank_by_position(model, late_first=False),
        }
        overlaps.append(
            len(set(orders["jac"][:19]) & set(orders["sens"][:19]))
        )
        for name, order in orders.items():
            for keep in keeps:
                totals[name][keep].append(
                    endpoint_mse(model, test, prefix_set(order, keep))
                )
    print(f"   {'giữ':>4} {'cắt':>5} " + " ".join(f"{m:>9}" for m in methods))
    for keep in keeps:
        row = " ".join(
            f"{statistics.mean(totals[m][keep]):9.5f}" for m in methods
        )
        print(f"   {keep:>4} {1 - keep / 48:5.0%} {row}")
    print(f"   trùng top-19 Jacobian vs leave-one-out: {overlaps}/19 mỗi seed")
    print("   chi phí xếp hạng (lượt quỹ đạo/ngữ cảnh hiệu chuẩn): "
          "mag/rand/position 0, jac 1, sens 48")


def section_adapter() -> None:
    print("\n== 2. Adapter theo mức sparsity (xếp hạng độ nhạy, seed 0) ==")
    model = make_denoiser(seed=0, n_units=48, dim=16)
    cal = make_contexts(1, 64)
    test = make_contexts(2, 128)
    order = rank_by_sensitivity(model, cal)
    print(f"   {'giữ':>4} {'thô':>9} {'bias':>9} {'affine':>9} {'alpha TB':>9}")
    for keep in [12, 19, 28, 38]:
        active = prefix_set(order, keep)
        raw = endpoint_mse(model, test, active)
        bias = endpoint_mse(
            model, test, active, fit_adapter(model, cal, active, kind="bias")
        )
        affine_adapter = fit_adapter(model, cal, active, kind="affine")
        affine = endpoint_mse(model, test, active, affine_adapter)
        alpha_mean = statistics.mean(affine_adapter.alpha)
        print(f"   {keep:>4} {raw:9.5f} {bias:9.5f} {affine:9.5f} {alpha_mean:9.3f}")
    print("   adapter affine = 32 số/mức (2*dim), bias = 16 số/mức")


def section_schedule() -> None:
    print("\n== 3. Đổi ngân sách giữa chừng (ngân sách TB 24/48, seed 0) ==")
    model = make_denoiser(seed=0, n_units=48, dim=16)
    cal = make_contexts(1, 64)
    test = make_contexts(2, 128)
    order = rank_by_sensitivity(model, cal)
    schedules = {
        "hằng số 24": [24] * 48,
        "đặc đầu 36->12": [36] * 24 + [12] * 24,
        "đặc cuối 12->36": [12] * 24 + [36] * 24,
        "luân phiên 36/12": [36, 12] * 24,
        "tăng dần 12->36": [12 + (24 * i) // 47 for i in range(48)],
        "giảm dần 36->12": [36 - (24 * i) // 47 for i in range(48)],
    }
    for name, keeps in schedules.items():
        mse, active = schedule_mse(model, test, order, keeps)
        print(f"   {name:>18}: MSE {mse:.5f}, unit hoạt động thật {active:.0f}")


def section_backward_and_oracle() -> None:
    print("\n== 4. Loại bỏ tham lam vs leave-one-out vs oracle vét cạn ==")
    print("   model nhỏ 16 unit, dim 8, hiệu chuẩn 32, kiểm tra 32, 3 seed")
    keeps = [4, 8, 12]
    totals = {m: {k: [] for k in keeps} for m in ("loo", "backward", "oracle*")}
    for seed in range(3):
        model = make_denoiser(seed=seed, n_units=16, dim=8)
        cal = make_contexts(300 + seed, 32)
        test = make_contexts(400 + seed, 32)
        orders = {
            "loo": rank_by_sensitivity(model, cal),
            "backward": rank_by_backward_elimination(model, cal),
        }
        for name, order in orders.items():
            for keep in keeps:
                totals[name][keep].append(
                    endpoint_mse(model, test, prefix_set(order, keep))
                )
        for keep in keeps:
            # Oracle nhìn thẳng tập kiểm tra: trần không lồng nhau, không công bằng.
            _, oracle_mse = exhaustive_best_subset(model, test, keep)
            totals["oracle*"][keep].append(oracle_mse)
    print(f"   {'giữ':>4} " + " ".join(f"{m:>10}" for m in totals))
    for keep in keeps:
        row = " ".join(
            f"{statistics.mean(totals[m][keep]):10.5f}" for m in totals
        )
        print(f"   {keep:>4} {row}")
    print("   chi phí: loo 16 lượt/ngữ cảnh, backward ~136 lượt/ngữ cảnh, "
          "oracle* vét cạn trên tập kiểm tra")


def section_shift() -> None:
    print("\n== 5. Trôi phân phối ngữ cảnh (hiệu chuẩn shift 0, kiểm tra shift 1) ==")
    model = make_denoiser(seed=0, n_units=48, dim=16)
    cal = make_contexts(1, 64)
    shifted = make_contexts(5, 128, shift=1.0)
    orders = {
        "sens (hiệu chuẩn cũ)": rank_by_sensitivity(model, cal),
        "jac (hiệu chuẩn cũ)": rank_by_jacobian(model, cal),
        "sens (hiệu chuẩn lại*)": rank_by_sensitivity(model, shifted),
        "mag": rank_by_magnitude(model),
        "late": rank_by_position(model),
    }
    for keep in [19, 28]:
        print(f"   giữ {keep}:")
        for name, order in orders.items():
            mse = endpoint_mse(model, shifted, prefix_set(order, keep))
            print(f"     {name:>26}: {mse:.5f}")
    active = prefix_set(orders["sens (hiệu chuẩn cũ)"], 19)
    raw = endpoint_mse(model, shifted, active)
    adapted = endpoint_mse(
        model, shifted, active, fit_adapter(model, cal, active, kind="affine")
    )
    print(f"   adapter affine khớp ở phân phối cũ, giữ 19: thô {raw:.5f} "
          f"-> adapter {adapted:.5f}")


def section_saturation() -> None:
    print("\n== 6. Độ bão hòa (scale độ lớn) và khoảng cách mag vs sens, giữ 19 ==")
    for scale in [0.15, 0.3, 0.45, 0.7, 1.0]:
        model = make_denoiser(seed=0, n_units=48, dim=16, scale=scale)
        cal = make_contexts(1, 48)
        test = make_contexts(2, 96)
        sens = endpoint_mse(
            model, test, prefix_set(rank_by_sensitivity(model, cal), 19)
        )
        jac = endpoint_mse(
            model, test, prefix_set(rank_by_jacobian(model, cal), 19)
        )
        mag = endpoint_mse(model, test, prefix_set(rank_by_magnitude(model), 19))
        print(f"   scale {scale:4.2f}: sens {sens:.5f}  jac {jac:.5f}  "
              f"mag {mag:.5f}  (mag/sens = {mag / sens:.1f}x)")


if __name__ == "__main__":
    section_rankings()
    section_adapter()
    section_schedule()
    section_backward_and_oracle()
    section_shift()
    section_saturation()
