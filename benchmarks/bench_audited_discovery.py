"""Benchmark khám phá có kiểm toán độc lập (mô phỏng Audited Discovery).

Chạy: python benchmarks/bench_audited_discovery.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from algo_playground.audited_discovery import (
    expected_false_claims,
    make_scene,
    power_at,
    run_average,
    winners_curse,
)

STRATEGIES = ["self", "bh_disc", "audit", "audit_bonf", "audit_all", "bh_full"]


def table(avg: dict, title: str) -> None:
    print(title)
    print(f"  {'strategy':11s} {'FDR':>6s} {'true':>6s} {'false':>6s} {'claims':>7s}")
    for name in STRATEGIES:
        v = avg[name]
        print(
            f"  {name:11s} {v['fdr']:6.3f} {v['true']:6.1f} "
            f"{v['false']:6.2f} {v['claims']:7.0f}"
        )
    print()


def main() -> None:
    print("=== 1. Cơ sở: m=500, pi1=0.10, delta=3, chia 50/50, q=0.05 ===")
    table(run_average(range(400)), "(400 seed; bh_full = trần gộp toàn dữ liệu)")

    print("=== 2. Peeking: agent thử K phân tích, giữ p nhỏ nhất ===")
    print(f"  {'tries':>5s} {'self FDR':>9s} {'bh_disc FDR':>12s} "
          f"{'audit FDR':>10s} {'audit true':>11s} {'claims':>7s} "
          f"{'E[false] đóng':>14s}")
    for tries in (1, 2, 5, 10, 20):
        avg = run_average(range(250), tries=tries)
        print(
            f"  {tries:5d} {avg['self']['fdr']:9.3f} "
            f"{avg['bh_disc']['fdr']:12.3f} {avg['audit']['fdr']:10.3f} "
            f"{avg['audit']['true']:11.1f} {avg['audit']['claims']:7.0f} "
            f"{expected_false_claims(450, 0.05, tries):14.1f}"
        )
    print()

    print("=== 3. Tỉ lệ hiệu ứng thật pi1 ===")
    print(f"  {'pi1':>5s} {'self FDR':>9s} {'bh_disc true':>13s} "
          f"{'audit FDR':>10s} {'audit true':>11s} {'bh_full true':>13s}")
    for pi1 in (0.01, 0.02, 0.05, 0.10, 0.30):
        avg = run_average(range(250), pi1=pi1)
        print(
            f"  {pi1:5.2f} {avg['self']['fdr']:9.3f} "
            f"{avg['bh_disc']['true']:13.1f} {avg['audit']['fdr']:10.3f} "
            f"{avg['audit']['true']:11.1f} {avg['bh_full']['true']:13.1f}"
        )
    print()

    print("=== 4. Tỉ lệ chia dữ liệu khám phá f (audit dùng 1-f) ===")
    print(f"  {'f':>5s} {'power disc':>11s} {'audit FDR':>10s} "
          f"{'audit true':>11s} {'audit_all true':>15s} {'bh_disc true':>13s}")
    for frac in (0.1, 0.2, 0.3, 0.5, 0.7, 0.9):
        avg = run_average(range(250), frac=frac)
        print(
            f"  {frac:5.1f} {power_at(3.0, frac, 0.05):11.3f} "
            f"{avg['audit']['fdr']:10.3f} {avg['audit']['true']:11.1f} "
            f"{avg['audit_all']['true']:15.1f} {avg['bh_disc']['true']:13.1f}"
        )
    print()

    print("=== 5. Ngưỡng đăng ký claim_alpha ===")
    print(f"  {'claim_alpha':>12s} {'claims':>7s} {'audit FDR':>10s} "
          f"{'audit true':>11s} {'audit false':>12s}")
    for claim_alpha in (0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5):
        avg = run_average(range(250), claim_alpha=claim_alpha)["audit"]
        print(
            f"  {claim_alpha:12.3f} {avg['claims']:7.0f} {avg['fdr']:10.3f} "
            f"{avg['true']:11.1f} {avg['false']:12.2f}"
        )
    print()

    print("=== 6. Toàn null + winner's curse ===")
    avg = run_average(range(1000), pi1=0.0)
    print("  pi1=0 (1000 seed): FDR = P(báo ít nhất một claim sai)")
    for name in STRATEGIES:
        print(f"    {name:11s} FDR={avg[name]['fdr']:.3f} "
              f"false={avg[name]['false']:.2f}")
    acc: dict[str, float] = {}
    n = 200
    for seed in range(n):
        w = winners_curse(make_scene(tries=5, seed=seed))
        for k, v in w.items():
            acc[k] = acc.get(k, 0.0) + v / n
    print(f"  winner's curse (tries=5): claim null z_disc={acc['null_z_disc']:.2f} "
          f"-> z_audit={acc['null_z_audit']:.2f} "
          f"({acc['null_claims']:.0f} claim); claim thật "
          f"z_disc={acc['true_z_disc']:.2f} -> z_audit={acc['true_z_audit']:.2f} "
          f"({acc['true_claims']:.0f} claim)")


if __name__ == "__main__":
    main()
