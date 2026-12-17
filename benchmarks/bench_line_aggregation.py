"""Benchmark online line aggregation (mô phỏng arXiv:2612.21614).

Chạy: python benchmarks/bench_line_aggregation.py
Mọi tỉ số so với oracle offline DP chính xác trên cùng instance.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from algo_playground.line_aggregation import (  # noqa: E402
    bursts,
    expected_cost_random_alpha,
    grid_instances,
    ladder,
    near_far,
    offline_optimum,
    random_instances,
    ratio,
    simulate,
    staggered_ladder,
    summarize_ratios,
    trickle,
)

CANDIDATES = [
    ("immediate", dict(policy="immediate")),
    ("all a=0.5", dict(policy="threshold_all", alpha=0.5)),
    ("pref a=0.5", dict(alpha=0.5)),
    ("pref a=0.35", dict(alpha=0.35)),
    ("factor4 a=0.5", dict(alpha=0.5, extend="factor", extend_param=4.0)),
    ("factor4 a=0.35", dict(alpha=0.35, extend="factor", extend_param=4.0)),
    ("theta.25 a=0.5", dict(alpha=0.5, extend="theta", extend_param=0.25)),
    ("theta.25 a=0.35", dict(alpha=0.35, extend="theta", extend_param=0.25)),
    ("deadA b=0.25", dict(policy="deadline_all", beta=0.25)),
    ("deadP b=0.25", dict(policy="deadline_prefix", beta=0.25)),
]


def fmt(values):
    return "  ".join(f"{v:.3f}" for v in values)


print("== 1. Thang vị trí đồng thời 1,2,4,...: prefix trả mỗi bậc một chuyến ==")
print("K      OPT     pref a=.25/.5/1        factor4 a=.5  theta.25 a=.5  all a=.5  imm")
for k in (2, 3, 4, 6, 8, 10):
    inst = ladder(k)
    print(f"{k:<6} {offline_optimum(inst)[0]:<7.0f} "
          f"{fmt([ratio(inst, alpha=a) for a in (0.25, 0.5, 1.0)])}   "
          f"{ratio(inst, alpha=0.5, extend='factor'):.3f}         "
          f"{ratio(inst, alpha=0.5, extend='theta', extend_param=0.25):.3f}"
          f"          {ratio(inst, policy='threshold_all', alpha=0.5):.3f}"
          f"     {ratio(inst, policy='immediate'):.3f}")
print("Giới hạn prefix alpha=1 tiến tới 4 = cận dưới của paper; "
      "alpha=0.5 tiến tới 3.")

print("\n== 2. Đợt gần khẩn cấp + xa kiên nhẫn: phục vụ một phần cứu ==")
print("far_w   OPT     all a=.5  pref a=.5  factor4 a=.35  theta.25 a=.35  deadA b=.25  imm")
for far_w in (1.0, 0.1, 0.01):
    inst = bursts(far_w=far_w, near_w=5.0)
    print(f"{far_w:<7} {offline_optimum(inst)[0]:<7.2f} "
          f"{ratio(inst, policy='threshold_all', alpha=0.5):.3f}     "
          f"{ratio(inst, alpha=0.5):.3f}      "
          f"{ratio(inst, alpha=0.35, extend='factor'):.3f}          "
          f"{ratio(inst, alpha=0.35, extend='theta', extend_param=0.25):.3f}"
          f"           {ratio(inst, policy='deadline_all', beta=0.25):.3f}"
          f"        {ratio(inst, policy='immediate'):.3f}")

print("\n== 3. Trickle cùng vị trí x=4, 12 yêu cầu: gom chuyến cần chờ ==")
print("dt      OPT     imm     pref a=.25/.5/1        deadA b=.5")
for dt in (0.05, 0.2, 1.0):
    inst = trickle(dt=dt)
    print(f"{dt:<7} {offline_optimum(inst)[0]:<7.2f} "
          f"{ratio(inst, policy='immediate'):.3f}   "
          f"{fmt([ratio(inst, alpha=a) for a in (0.25, 0.5, 1.0)])}   "
          f"{ratio(inst, policy='deadline_all', beta=0.5):.3f}")

print("\n== 4. Đánh đổi alpha trên các họ instance (tỉ số) ==")
families = {
    "ladder8": ladder(8),
    "patient_bursts": bursts(far_w=0.01, near_w=5.0),
    "bursts": bursts(),
    "trickle": trickle(dt=0.2),
    "near_far": near_far(),
    "stag_ladder": staggered_ladder(6),
    "single": [(0.0, 10.0, 1.0)],
}
for name, kwargs in CANDIDATES:
    vals = {fname: ratio(inst, **kwargs) for fname, inst in families.items()}
    print(f"{name:<16} worst={max(vals.values()):.3f}  "
          + "  ".join(f"{fname}={v:.3f}" for fname, v in vals.items()))

print("\n== 5. Liệt kê đối kháng trên lưới: 2.056 instance <=4 yêu cầu, w=1 ==")
grid = grid_instances()
for name, kwargs in CANDIDATES:
    s = summarize_ratios(grid, **kwargs)
    print(f"{name:<16} worst={s['max']:.3f}  mean={s['mean']:.3f}  "
          f"worst_inst={[(a, x) for a, x, _w in s['worst_instance']]}")

print("\n== 6. Instance ngẫu nhiên 300 ca: mean/p95/max ==")
for label, het in (("unit rates", False), ("heterogeneous", True)):
    insts = random_instances(seed=7, count=300, heterogeneous=het)
    for name, kwargs in CANDIDATES:
        s = summarize_ratios(insts, **kwargs)
        print(f"{label:<14} {name:<16} mean={s['mean']:.3f}  "
              f"p95={s['p95']:.3f}  max={s['max']:.3f}")

print("\n== 7. Alpha ngẫu nhiên Uniform[0,1] vs alpha cố định (chi phí) ==")
for fname, inst in families.items():
    opt = offline_optimum(inst)[0]
    exp = expected_cost_random_alpha(inst, points=401)
    det = {a: simulate(inst, alpha=a)["cost"] for a in (0.25, 0.35, 0.5, 1.0)}
    print(f"{fname:<16} OPT={opt:.2f}  E[random]={exp:.2f} "
          f"(ratio {exp / opt:.3f})  "
          + "  ".join(f"a={a}:{c / opt:.3f}" for a, c in det.items()))
