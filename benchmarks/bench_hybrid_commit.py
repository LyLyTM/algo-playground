"""Benchmark Compute-Commit-Retrieve: đáp án sống ở recurrent hay KV?

Chạy: python benchmarks/bench_hybrid_commit.py
"""

import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from algo_playground.hybrid_commit import (  # noqa: E402
    accuracy,
    answer_scores,
    corrupt_chain,
    make_chain,
    make_keys,
    margin,
    predict,
    prefill,
    repair,
    swap_components,
)

DIM, N_VALUES = 32, 8


def make_episode(n, seed, **kwargs):
    rng = random.Random(seed)
    keys = make_keys(n, DIM, rng)
    bindings = [(i, rng.randrange(N_VALUES)) for i in range(n)]
    return bindings, keys, prefill(bindings, keys, N_VALUES, rng=rng, **kwargs)


def capacity() -> None:
    print("== 1. Dung lượng: recurrent cố định vs KV commit tăng trưởng ==")
    print(f"{'binding':>8} {'recurrent':>10} {'hybrid':>8} {'KV float':>10} {'rec float':>10}")
    for n in (4, 16, 64, 128, 256):
        acc_r = acc_h = 0.0
        trials = 10
        for seed in range(trials):
            bindings, _, state = make_episode(n, 1000 + seed)
            acc_r += accuracy(state, bindings, "recurrent")
            acc_h += accuracy(state, bindings, "hybrid")
        print(
            f"{n:>8} {acc_r / trials:>10.3f} {acc_h / trials:>8.3f} "
            f"{state.kv_floats:>10} {state.recurrent_floats:>10}"
        )
    bindings, _, state = make_episode(64, 7, commit="none")
    print(
        f"không commit (KV thô, 64 binding): hybrid "
        f"{accuracy(state, bindings, 'hybrid'):.3f} — tính mà không commit "
        f"thì query không tìm thấy"
    )


def interventions() -> None:
    print("\n== 2. Can thiệp hoán đổi: đáp án đi theo thành phần nào? ==")
    n = 64
    bindings, keys, state_a = make_episode(n, 7)
    rng = random.Random(99)
    counterfactual = [(i, (v + 1 + rng.randrange(7)) % N_VALUES) for i, v in bindings]
    state_b = prefill(counterfactual, keys, N_VALUES, rng=rng)

    swapped_rec = swap_components(state_a, state_b, recurrent=True)
    swapped_kv = swap_components(state_a, state_b, kv=True)
    print(
        f"hoán đổi recurrent, giữ KV gốc : accuracy theo gốc "
        f"{accuracy(swapped_rec, bindings, 'hybrid'):.3f}, theo phản thực "
        f"{accuracy(swapped_rec, counterfactual, 'hybrid'):.3f}"
    )
    print(
        f"hoán đổi KV, giữ recurrent gốc : accuracy theo gốc "
        f"{accuracy(swapped_kv, bindings, 'hybrid'):.3f}, theo phản thực "
        f"{accuracy(swapped_kv, counterfactual, 'hybrid'):.3f}"
    )
    print(
        f"đọc recurrent thuần sau hoán đổi: theo phản thực "
        f"{accuracy(swapped_rec, counterfactual, 'recurrent'):.3f}"
    )
    print("rò rỉ theo recurrent_weight (tỉ lệ đáp án lật khi hoán đổi recurrent):")
    for weight in (0.0, 0.1, 0.25, 0.5, 1.0, 2.0):
        flips = 1.0 - accuracy(
            swapped_rec, bindings, "hybrid", recurrent_weight=weight
        )
        print(f"  weight={weight:<5} lật {flips:.3f}")


def repair_echoes() -> None:
    print("\n== 3. Sửa fact: ghi đè commit vs echo sao chép giá trị cũ ==")
    print(f"{'echo':>5} {'sửa commit':>11} {'sửa mọi bản':>12} {'token (mọi)':>12} {'toàn tiền tố':>13}")
    for echoes in range(0, 7):
        restored_commit = restored_all = 0
        trials = 20
        for seed in range(trials):
            bindings, keys, _ = make_episode(32, 2000 + seed)
            wrong = [(i, (v + 1) % N_VALUES if i == 5 else v) for i, v in bindings]
            state = prefill(
                wrong, keys, N_VALUES, echoes=echoes, rng=random.Random(seed)
            )
            fixed, _ = repair(state, 5, bindings[5][1], "commit")
            fixed_all, tokens_all = repair(state, 5, bindings[5][1], "all_copies")
            restored_commit += predict(answer_scores(fixed, 5)) == bindings[5][1]
            restored_all += predict(answer_scores(fixed_all, 5)) == bindings[5][1]
        print(
            f"{echoes:>5} {restored_commit / trials:>11.3f} "
            f"{restored_all / trials:>12.3f} {tokens_all:>12} {state.n_tokens:>13}"
        )


def chain_repair() -> None:
    print("\n== 4. Binding dây chuyền: sửa cục bộ không cứu hạ nguồn ==")
    n_links = 32
    for at in (0, 4, 16, 28):
        rng = random.Random(11)
        values, deltas = make_chain(n_links, N_VALUES, rng)
        keys = make_keys(n_links, DIM, rng)
        corrupted = corrupt_chain(values, deltas, at=at, shift=1, n_values=N_VALUES)
        state = prefill(list(enumerate(corrupted)), keys, N_VALUES, rng=rng)
        fixed, tokens = repair(state, at, values[at], "commit")
        downstream = [(i, values[i]) for i in range(at + 1, n_links)]
        suffix_tokens = 2 * (n_links - at)
        print(
            f"lệch tại mắt xích {at:>2}: sửa commit ({tokens} token) hạ nguồn "
            f"đúng {accuracy(fixed, downstream, 'hybrid'):.3f}; "
            f"tính lại hậu tố tốn {suffix_tokens} token mới đúng hết"
        )


def selectivity() -> None:
    print("\n== 5. Commit chọn lọc vs commit mọi token; độ mạnh commit ==")
    bindings, keys, selective = make_episode(64, 7)
    mean_margin = lambda st: sum(  # noqa: E731
        margin(answer_scores(st, name), value) for name, value in bindings
    ) / len(bindings)
    print(
        f"chọn lọc: {len(selective.kv)} entry KV, margin {mean_margin(selective):.3f}, "
        f"accuracy {accuracy(selective, bindings):.3f}"
    )
    for mentions in (0, 50, 200, 800):
        everything = prefill(
            bindings,
            keys,
            N_VALUES,
            commit="all",
            distractors=200,
            mentions=mentions,
            rng=random.Random(5),
        )
        print(
            f"mọi token, mention={mentions:>4}: {len(everything.kv)} entry KV, "
            f"margin {mean_margin(everything):.3f}, "
            f"accuracy {accuracy(everything, bindings):.3f}"
        )
    for strength in (1.0, 0.5, 0.25, 0.1):
        weak = prefill(
            bindings,
            keys,
            N_VALUES,
            commit="all",
            distractors=200,
            mentions=200,
            commit_strength=strength,
            rng=random.Random(5),
        )
        print(
            f"commit_strength={strength:<5} (mọi token, mention=200): "
            f"margin {mean_margin(weak):.3f}, accuracy {accuracy(weak, bindings):.3f}"
        )


if __name__ == "__main__":
    capacity()
    interventions()
    repair_echoes()
    chain_repair()
    selectivity()
