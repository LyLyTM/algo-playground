"""Benchmark hợp nhất expert RL (mô phỏng Merging RL Experts).

Chạy: python benchmarks/bench_expert_merge.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from algo_playground.expert_merge import (
    dare_expected_drift,
    evaluate,
    expected_superadditivity,
    make_scene,
    merge_average,
    merge_dare,
    merge_revert,
    merge_sum,
    merge_ties,
    merge_uniform,
    run_average,
    scale_to_l2,
    superadditivity,
)


def show(avg: dict, title: str) -> None:
    print(title)
    print(f"  {'method':18s} {'drift':>8s} {'retention':>10s} "
          f"{'ret_min':>8s} {'l2':>7s} {'sens_share':>11s}")
    for name, v in avg.items():
        print(f"  {name:18s} {v['drift']:8.4f} {v['retention']:10.4f} "
              f"{v['retention_min']:8.4f} {v['l2']:7.3f} "
              f"{v['sensitive_share']:11.3f}")


def main() -> None:
    scenes = [make_scene(seed=s) for s in range(20)]

    print("== 1. Cách hợp nhất chính (K=4, dim=384, 24 tọa độ nhạy, rho=0.5) ==")
    ratio = sum(superadditivity(s) for s in scenes) / len(scenes)
    share = sum(evaluate(s, e)["sensitive_share"]
                for s in scenes for e in s.experts) / (len(scenes) * 4)
    print(f"  tỉ số siêu cộng tính đo {ratio:.3f}, dạng đóng "
          f"1+share*(K-1)*rho = {expected_superadditivity(4, 0.5, share):.3f} "
          f"(share nhạy của một expert {share:.3f})")
    show(run_average(scenes, {
        "sum": merge_sum,
        "average": merge_average,
        "uniform0.5": lambda s: merge_uniform(s, 0.5),
        "ties0.2": lambda s: merge_ties(s, 0.2),
        "dare0.5": lambda s: merge_dare(s, 0.5, seed=1),
        "dare0.9": lambda s: merge_dare(s, 0.9, seed=1),
        "revert_sens24": lambda s: merge_revert(s, 24, "sensitivity"),
        "revert_greedy24": lambda s: merge_revert(s, 24, "fisher"),
        "revert_mag24": lambda s: merge_revert(s, 24, "magnitude"),
        "revert_rand24": lambda s: merge_revert(s, 24, "random", seed=1),
        "revert_oracle24": lambda s: merge_revert(s, 24, "oracle"),
    }), "  (revert 24 = đúng số tọa độ nhạy)")

    print("\n== 2. Cùng độ dịch chuyển L2 với revert_sens24 (so kiểu paper) ==")

    def matched(fn):
        def g(s):
            target = evaluate(s, merge_revert(s, 24, "sensitivity"))["l2"]
            return scale_to_l2(fn(s), target)
        return g

    show(run_average(scenes, {
        "revert_sens24": lambda s: merge_revert(s, 24, "sensitivity"),
        "uniform@L2": matched(merge_sum),
        "ties0.2@L2": matched(lambda s: merge_ties(s, 0.2)),
        "revert_greedy@L2": matched(lambda s: merge_revert(s, 24, "fisher")),
    }), "  (mọi bản hợp nhất phóng đại về cùng ||delta||_2)")

    print("\n== 3. Số expert K và tương quan cú đẩy rho ==")
    for k in (1, 2, 3, 4, 6, 8):
        sc = [make_scene(seed=s, n_experts=k, dim=504) for s in range(15)]
        r = sum(superadditivity(s) for s in sc) / len(sc)
        rows = run_average(sc, {
            "sum": merge_sum,
            "rev": lambda s: merge_revert(s, 24, "sensitivity"),
        })
        print(f"  K={k}: tỉ số {r:.3f}  sum drift {rows['sum']['drift']:.3f} "
              f"ret {rows['sum']['retention']:.3f}  |  revert drift "
              f"{rows['rev']['drift']:.3f} ret {rows['rev']['retention']:.3f}")
    for rho in (0.0, 0.25, 0.5, 0.75, 1.0):
        sc = [make_scene(seed=s, rho=rho) for s in range(15)]
        r = sum(superadditivity(s) for s in sc) / len(sc)
        print(f"  rho={rho:.2f}: tỉ số siêu cộng {r:.3f}")

    print("\n== 4. Quét số tọa độ revert m (điểm độ nhạy vs điểm tham) ==")
    for score in ("sensitivity", "fisher"):
        for m in (0, 6, 12, 24, 48, 96):
            r = run_average(scenes, {
                "x": lambda s, m=m, score=score: merge_revert(s, m, score)})["x"]
            print(f"  {score:12s} m={m:3d}: drift {r['drift']:.4f} "
                  f"retention {r['retention']:.4f}")

    print("\n== 5. Fisher ước lượng nhiễu + thuế phương sai DARE ==")
    for noise in (0.0, 0.5, 1.0, 2.0):
        r = run_average(scenes, {
            "x": lambda s, noise=noise: merge_revert(
                s, 24, "sensitivity", fisher_noise=noise, seed=3)})["x"]
        print(f"  fisher_noise={noise:.1f}: drift {r['drift']:.4f} "
              f"retention {r['retention']:.4f}")
    scene = scenes[0]
    for drop in (0.3, 0.5, 0.7, 0.9):
        mc = sum(evaluate(scene, merge_dare(scene, drop, seed=t))["drift"]
                 for t in range(80)) / 80
        print(f"  dare drop={drop:.1f}: E[drift] dạng đóng "
              f"{dare_expected_drift(scene, drop):.4f}, Monte Carlo {mc:.4f} "
              f"(average drift {evaluate(scene, merge_average(scene))['drift']:.4f})")

    print("\n== 6. Kỹ năng thật nằm trên tọa độ nhạy (overlap_w=1) ==")
    for g in (0.0, 0.03, 0.06, 0.10):
        sc = [make_scene(seed=s, skill_on_sensitive=g, overlap_w=1.0)
              for s in range(15)]
        rows = run_average(sc, {
            "sum": merge_sum,
            "rev": lambda s: merge_revert(s, 24, "sensitivity"),
        })
        print(f"  skill_on_sensitive={g:.2f}: sum drift {rows['sum']['drift']:.3f} "
              f"ret {rows['sum']['retention']:.3f}  |  revert drift "
              f"{rows['rev']['drift']:.3f} ret {rows['rev']['retention']:.3f}")


if __name__ == "__main__":
    main()
