"""Benchmark conformal leakage (mô phỏng arXiv:2612.27189).

Chạy: python benchmarks/bench_conformal_leakage.py
Classifier tổng hợp K=4, mu=1.2, sigma=1.0; ghi nhớ boost=0.65/epoch
(2 epoch = 1.3) cộng vào logit lớp đúng của ví dụ hiệu chuẩn bị lộ.
Alpha=0.1 (coverage danh nghĩa 90%) trừ phần quét alpha.
"""

import math
import random
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from algo_playground.conformal_leakage import (
    Example,
    add_fresh,
    conformal_quantile,
    corrected_quantile,
    coverage_floor,
    evaluate,
    make_calibration,
    membership_filter,
    mondrian_evaluate,
    oracle_filter,
    power_model_coverage,
)

BOOST_2EPOCH = 1.3


def section(title):
    print(f"\n== {title} ==")


def main():
    section("1. Tỉ lệ lộ f (boost 2 epoch, n_cal=1000)")
    print(f"{'f':>5} {'q':>6} {'coverage':>9} {'size':>6} {'empty':>6} {'floor':>6}")
    for f in (0.0, 0.25, 0.5, 0.75, 0.9, 1.0):
        cal, _ = make_calibration(random.Random(7), 1000, f, boost=BOOST_2EPOCH)
        r = evaluate(cal, random.Random(8))
        print(f"{f:5.2f} {r.quantile:6.3f} {r.coverage:9.3f} "
              f"{r.mean_set_size:6.2f} {r.empty_rate:6.3f} "
              f"{coverage_floor(f, 0.1):6.3f}")

    section("2. Số epoch ghi nhớ (boost=0.65/epoch): bão hòa về sàn")
    print(f"{'epoch':>5} {'f=1 cov':>8} {'f=1 size':>9} {'f=1 empty':>10} "
          f"{'f=0.5 cov':>10} {'sàn f=0.5':>10}")
    for epochs in (0, 1, 2, 3, 5, 10):
        boost = 0.65 * epochs
        cal, _ = make_calibration(random.Random(7), 1000, 1.0, boost=boost)
        full = evaluate(cal, random.Random(8))
        cal, _ = make_calibration(random.Random(7), 1000, 0.5, boost=boost)
        half = evaluate(cal, random.Random(8))
        print(f"{epochs:5d} {full.coverage:8.3f} {full.mean_set_size:9.2f} "
              f"{full.empty_rate:10.3f} {half.coverage:10.3f} "
              f"{coverage_floor(0.5, 0.1):10.3f}")

    section("3. Mô hình thang giải tích vs mô phỏng (gamma=1.5)")
    print(f"{'f':>5} {'m':>5} {'dạng đóng':>10} {'mô phỏng':>9}")
    for f, m in ((0.5, 0.3), (0.5, 0.6), (0.5, 0.9), (1.0, 0.6), (0.25, 0.9)):
        rng = random.Random(11)
        cal = []
        for _ in range(20000):
            s = rng.random() ** (1 / 1.5)
            if rng.random() < f:
                s *= 1 - m
            cal.append(Example((1 - s, s / 3, s / 3, s / 3)))
        q = conformal_quantile([ex.score for ex in cal], 0.1)
        rng = random.Random(12)
        cov = sum(rng.random() ** (1 / 1.5) <= q for _ in range(20000)) / 20000
        print(f"{f:5.2f} {m:5.2f} {power_model_coverage(f, m, 1.5, 0.1):10.3f} "
              f"{cov:9.3f}")

    section("4. n_cal lớn không sửa được thiên lệch (f=1, 12 seed)")
    print(f"{'n_cal':>7} {'cov TB':>7} {'sd':>6}")
    for n in (100, 500, 2000, 10000):
        covs = []
        for seed in range(12):
            cal, _ = make_calibration(random.Random(seed), n, 1.0, boost=BOOST_2EPOCH)
            covs.append(evaluate(cal, random.Random(100 + seed), n_test=2000).coverage)
        print(f"{n:7d} {statistics.mean(covs):7.3f} {statistics.pstdev(covs):6.3f}")

    section("5. Thuốc chữa (f=0.5 trừ bổ sung tươi f=1)")
    cal, leaked = make_calibration(random.Random(7), 1000, 0.5, boost=BOOST_2EPOCH)
    rows = [("không chữa", evaluate(cal, random.Random(8))),
            ("lọc oracle", evaluate(oracle_filter(cal, leaked), random.Random(8)))]
    for drop in (0.25, 0.5, 0.75):
        rows.append((f"lọc membership bỏ {drop:.0%}",
                     evaluate(membership_filter(cal, drop), random.Random(8))))
    for name, r in rows:
        print(f"{name:28s} cov={r.coverage:.3f} size={r.mean_set_size:.2f} "
              f"empty={r.empty_rate:.3f}")
    # Hệ số sửa ngưỡng trên mô hình thang: biết đúng vs ước lượng sai m.
    gamma, f, m = 1.5, 1.0, 0.6
    rng = random.Random(31)
    cal_p = []
    for _ in range(20000):
        s = rng.random() ** (1 / gamma)
        if rng.random() < f:
            s *= 1 - m
        cal_p.append(Example((1 - s, s / 3, s / 3, s / 3)))
    for m_hat in (0.2, 0.6, 0.9):
        q = corrected_quantile(cal_p, 0.1, f, m_hat, gamma)
        rng = random.Random(32)
        cov = sum(rng.random() ** (1 / gamma) <= q for _ in range(20000)) / 20000
        print(f"{'sửa ngưỡng f=1 m_hat=' + str(m_hat):28s} cov={cov:.3f} (m thật {m})")
    for n_fresh in (0, 500, 1000, 2000, 4000, 9000):
        cal_f, _ = make_calibration(random.Random(7), 1000, 1.0, boost=BOOST_2EPOCH)
        cal_f = add_fresh(cal_f, random.Random(9), n_fresh)
        r = evaluate(cal_f, random.Random(8))
        print(f"{'bổ sung tươi +' + str(n_fresh):28s} cov={r.coverage:.3f} "
              f"size={r.mean_set_size:.2f}")

    section("6. Giỏi lên thật vs ghi nhớ; Mondrian lộ một lớp")
    cal, _ = make_calibration(random.Random(7), 1000, 1.0, boost=BOOST_2EPOCH)
    leak_only = evaluate(cal, random.Random(8))
    both = evaluate(cal, random.Random(8), test_boost=BOOST_2EPOCH)
    print(f"boost chỉ hiệu chuẩn (lộ):  cov={leak_only.coverage:.3f} "
          f"size={leak_only.mean_set_size:.2f}")
    print(f"boost cả hai phía (giỏi thật): cov={both.coverage:.3f} "
          f"size={both.mean_set_size:.2f}")
    mon = mondrian_evaluate(random.Random(3))
    print(f"Mondrian lộ lớp 0: biên={mon.marginal_coverage:.3f} "
          f"theo lớp={[round(c, 3) for c in mon.per_class_coverage]} "
          f"size={mon.mean_set_size:.2f}")

    section("7. Quét alpha và độ khó mu (f=1)")
    print(f"{'alpha':>6} {'danh nghĩa':>11} {'cov lộ':>7} {'size':>6} {'empty':>6}")
    for alpha in (0.5, 0.2, 0.1, 0.05, 0.01):
        cal, _ = make_calibration(random.Random(7), 2000, 1.0, boost=BOOST_2EPOCH)
        r = evaluate(cal, random.Random(8), alpha=alpha)
        print(f"{alpha:6.2f} {1 - alpha:11.2f} {r.coverage:7.3f} "
              f"{r.mean_set_size:6.2f} {r.empty_rate:6.3f}")
    print(f"{'mu':>6} {'cov sạch':>9} {'size sạch':>10} {'cov lộ':>7} {'size lộ':>8}")
    for mu in (0.4, 0.8, 1.2, 1.6, 2.4):
        cal, _ = make_calibration(random.Random(7), 1000, 0.0, mu=mu)
        clean = evaluate(cal, random.Random(8), mu=mu)
        cal, _ = make_calibration(random.Random(7), 1000, 1.0,
                                  boost=BOOST_2EPOCH, mu=mu)
        leaked_r = evaluate(cal, random.Random(8), mu=mu)
        print(f"{mu:6.1f} {clean.coverage:9.3f} {clean.mean_set_size:10.2f} "
              f"{leaked_r.coverage:7.3f} {leaked_r.mean_set_size:8.2f}")


if __name__ == "__main__":
    main()
