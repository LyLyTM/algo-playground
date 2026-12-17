"""Benchmark cache expert MoE + prefetch ngoài bộ nhớ nhanh.

Chạy: python benchmarks/bench_expert_cache.py
64 expert, k=2 expert/bước, 20.000 bước; nạp expert 10 ms (SSD), tính
2 ms/bước nên lookahead cần thiết = 5 bước. Seed cố định; đọc tỉ lệ,
không đọc tuyệt đối.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from algo_playground.expert_cache import (
    batch_trace,
    make_locality_trace,
    make_loop_trace,
    make_popularity_trace,
    simulate_cache,
    simulate_prefetch,
)

POLICIES = ("lru", "fifo", "lfu", "lfu_aging", "static_profile", "static_oracle", "belady")


def main():
    zipf = make_popularity_trace(zipf=1.0)
    zipf_flat = make_popularity_trace(zipf=0.5)
    shift = make_popularity_trace(zipf=1.0, shift_at=0.5, shift_rotate=32)
    locality = make_locality_trace()
    loop = make_loop_trace(working_set=24)

    print("== 1. Hit-rate theo hình dạng trace (capacity 16/64 expert) ==")
    print(f"{'trace':<28}" + "".join(f"{p:>15}" for p in POLICIES))
    for name, trace in (
        ("Zipf 1,0 (độc lập)", zipf),
        ("Zipf 0,5 (phẳng hơn)", zipf_flat),
        ("Zipf + xoay hạng giữa chừng", shift),
        ("Chủ đề bền (locality)", locality),
        ("Loop working set 24", loop),
    ):
        row = "".join(
            f"{simulate_cache(trace, 16, p).hit_rate:>15.3f}" for p in POLICIES
        )
        print(f"{name:<28}{row}")

    print("\n== 2. Quét capacity trên Zipf 1,0 (hit-rate) ==")
    for capacity in (4, 8, 16, 32, 48):
        cells = "  ".join(
            f"{p}={simulate_cache(zipf, capacity, p).hit_rate:.3f}"
            for p in ("lru", "lfu", "static_oracle", "belady")
        )
        print(f"capacity {capacity:>2}/64: {cells}")

    print("\n== 3. Prefetch: stall ms/bước (nạp 10 ms, tính 2 ms/bước) ==")
    for name, trace, capacity in (
        ("locality cap=8", locality, 8),
        ("loop24 cap=8", loop, 8),
        ("Zipf cap=16", zipf, 16),
    ):
        base = simulate_cache(trace, capacity, "lru")
        print(f"{name}: không prefetch stall={base.stall_ms/len(trace):.2f} "
              f"loads={base.loads}")
        for predictor in ("oracle", "markov", "popularity"):
            for lookahead, buffer_size in ((1, 8), (5, 16)):
                s = simulate_prefetch(
                    trace, capacity, predictor=predictor, budget=2,
                    lookahead=lookahead, buffer_size=buffer_size,
                )
                print(f"  {predictor:<10} lookahead={lookahead} "
                      f"stall={s.stall_ms/len(trace):6.2f} loads={s.loads} "
                      f"hữu ích={s.useful_prefetches} lãng phí={s.wasted_prefetches}")

    print("\n== 4. Buffer phải chứa cả cửa sổ lookahead (loop, oracle, lookahead=5) ==")
    for buffer_size in (4, 8, 10, 16, 32):
        s = simulate_prefetch(
            loop, 8, predictor="oracle", budget=2,
            lookahead=5, buffer_size=buffer_size,
        )
        print(f"buffer={buffer_size:>2}: stall/bước={s.stall_ms/len(loop):6.2f} "
              f"lãng phí={s.wasted_prefetches}")

    print("\n== 5. Prefetch vào thẳng cache chính = ô nhiễm (locality cap=4, popularity) ==")
    base = simulate_cache(locality, 4, "lru")
    print(f"không prefetch: stall/bước={base.stall_ms/len(locality):.2f} loads={base.loads}")
    for into_cache in (False, True):
        for budget in (2, 4, 8):
            s = simulate_prefetch(
                locality, 4, predictor="popularity", budget=budget,
                lookahead=5, buffer_size=16, into_cache=into_cache,
            )
            label = "vào cache" if into_cache else "buffer riêng"
            print(f"{label:<12} budget={budget}: stall/bước={s.stall_ms/len(locality):6.2f} "
                  f"loads={s.loads} lãng phí={s.wasted_prefetches}")

    print("\n== 6. Batch: hợp expert mỗi bước vs nạp/token ==")
    for name, trace, capacity in (("Zipf cap=16", zipf, 16), ("locality cap=8", locality, 8)):
        print(name)
        for batch in (1, 2, 4, 8, 16, 32, 64):
            batched = batch_trace(trace, batch)
            s = simulate_cache(batched, capacity, "lru")
            print(f"  B={batch:>2}: expert phân biệt/bước={s.accesses/len(batched):5.1f} "
                  f"hit={s.hit_rate:.3f} nạp/token={s.loads/len(trace):.3f} "
                  f"stall/token={s.stall_ms/len(trace):.2f} ms")


if __name__ == "__main__":
    main()
