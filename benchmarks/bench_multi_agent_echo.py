"""Benchmark echo đa agent: thêm agent giúp hay hại, tùy cách tổng hợp.

Mô phỏng cơ chế của "More Agents, More Echo" (arXiv:2612.24280): một fact
chung mạnh gây hiểu lầm + fact riêng yếu của từng agent. Naive cộng mọi lần
nhắc nên càng đông agent càng sai; dedup theo fingerprint 8 byte thì ngược lại.
Chạy: python benchmarks/bench_multi_agent_echo.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from algo_playground.multi_agent_echo import collision_rate, simulate_hidden_profile

METHODS = ("naive", "sqrt", "cap", "dedup")


def main() -> None:
    print("== Hidden-profile: fact chung sai (trọng số 0.9), mỗi agent 3 fact riêng")
    print("   (trọng số 0.5, đúng hướng 70%). 4.000 lượt/agent-count, seed cố định.")
    print(f"{'agents':>6} | " + " | ".join(f"{m:>14}" for m in METHODS))
    for n in (1, 3, 5, 9, 13, 17, 25):
        res = simulate_hidden_profile(n, trials=4000, seed=1)
        cells = " | ".join(
            f"{res[m]['accuracy'] * 100:12.2f}% " for m in METHODS
        )
        print(f"{n:>6} | {cells}")

    print()
    print("== Fact chung đúng 80% (echo có ích nhưng gây quá tự tin): Brier, thấp=tốt")
    print(f"{'agents':>6} | " + " | ".join(f"{m:>14}" for m in METHODS))
    for n in (1, 5, 17):
        res = simulate_hidden_profile(
            n, trials=4000, seed=2, shared_correct_prob=0.8
        )
        cells = " | ".join(
            f"acc {res[m]['accuracy'] * 100:5.1f}%/{res[m]['brier']:.3f}" for m in METHODS
        )
        print(f"{n:>6} | {cells}")

    print()
    print("== Giá của fingerprint ngắn: tỉ lệ fact phân biệt bị gộp mất do va chạm")
    for bits in (8, 12, 16, 32, 64):
        for n_facts in (100, 1000):
            rate = collision_rate(n_facts, bits=bits, trials=50)
            print(f"  {bits:>2} bit, {n_facts:>5} fact: mất {rate * 100:.3f}%")


if __name__ == "__main__":
    main()
