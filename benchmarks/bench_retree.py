"""Benchmark khôi phục nhánh anh em ReTree (mô phỏng arXiv:2612.26034).

Chạy: python benchmarks/bench_retree.py
Mỗi ô là trung bình 600 vòng ngữ cảnh độc lập, cùng dãy ngữ cảnh cho mọi
policy (common random numbers). tok = token cam kết/vòng, exTok = token
đầu khớp greedy thật/vòng, ex = tỉ lệ vòng khớp greedy hoàn toàn,
rec = lần ghép/vòng.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from algo_playground.retree import (  # noqa: E402
    ReTreeWorld,
    context_invariance_rate,
    simulate,
)


def show(label, s):
    print(f"{label:30s} tok={s.tokens_per_round:.3f} "
          f"exTok={s.exact_tokens_per_round:.3f} "
          f"ex={s.exact_round_rate:.3f} rec={s.recoveries_per_round:.3f} "
          f"opp={s.opportunities_per_round:.3f} "
          f"waste={s.wasted_per_round:.2f} eos={s.eos_rate:.3f}")


def main():
    w = ReTreeWorld(seed=1)  # sensitivity=0.7, budget=16, branching=4

    print("== 1. Policy chính (budget=16, branching=4, sensitivity=0.7) ==")
    for pol in ("chain", "tree", "retree", "retree_prob", "retree_ctx",
                "retree_freq"):
        show(pol, simulate(w, 600, policy=pol))

    print("\n== 2. Ngưỡng cổng xác suất vs cổng tần suất ==")
    for thr in (0.2, 0.3, 0.4, 0.5, 0.7):
        show(f"prob>={thr}",
             simulate(w, 600, policy="retree_prob", prob_threshold=thr))
    for thr in (0.3, 0.5, 0.7):
        show(f"freq>={thr}",
             simulate(w, 600, policy="retree_freq", freq_threshold=thr))

    print("\n== 3. Độ nhạy ngữ cảnh của target ==")
    for s in (0.0, 0.3, 0.7, 1.0, 1.5):
        ww = ReTreeWorld(seed=1, sensitivity=s)
        inv = (sum(context_invariance_rate(ww, t)
                   for t in range(1, ww.vocab)) / (ww.vocab - 1))
        print(f"-- sensitivity={s} invariance={inv:.3f}")
        show("  tree", simulate(ww, 600, policy="tree"))
        show("  retree", simulate(ww, 600, policy="retree"))
        show("  retree_prob 0.3", simulate(ww, 600, policy="retree_prob"))
        show("  retree_freq", simulate(ww, 600, policy="retree_freq"))

    print("\n== 4. Ngân sách cây (1 lần ghép/vòng vs không giới hạn) ==")
    for budget in (4, 8, 16, 32, 64):
        show(f"B={budget} tree", simulate(w, 600, policy="tree",
                                          budget=budget))
        show(f"B={budget} retree x1", simulate(w, 600, policy="retree",
                                               budget=budget))
        show(f"B={budget} retree inf",
             simulate(w, 600, policy="retree", budget=budget,
                      max_recoveries=99))

    print("\n== 5. Hệ số rẽ nhánh và cách mở rộng cây ==")
    for br in (1, 2, 3, 4, 6, 8):
        show(f"branching={br} tree",
             simulate(w, 600, policy="tree", branching=br))
        show(f"branching={br} retree",
             simulate(w, 600, policy="retree", branching=br))
    for exp in ("best", "breadth", "depth"):
        show(f"expansion={exp} tree",
             simulate(w, 600, policy="tree", expansion=exp))
        show(f"expansion={exp} retree",
             simulate(w, 600, policy="retree", expansion=exp))

    print("\n== 6. Chất lượng draft (nhiễu logit) ==")
    for noise in (0.0, 0.5, 1.0, 1.5, 2.5):
        ww = ReTreeWorld(seed=1, draft_noise=noise)
        show(f"noise={noise} tree", simulate(ww, 600, policy="tree"))
        show(f"noise={noise} retree", simulate(ww, 600, policy="retree"))

    print("\n== 7. Stop-token guard (eos_bias càng cao EOS càng thường) ==")
    for eb in (-8.0, -1.0, 0.0, 1.0):
        ww = ReTreeWorld(seed=1, eos_bias=eb)
        show(f"eos_bias={eb} tree", simulate(ww, 600, policy="tree"))
        show(f"eos_bias={eb} retree", simulate(ww, 600, policy="retree"))


if __name__ == "__main__":
    main()
