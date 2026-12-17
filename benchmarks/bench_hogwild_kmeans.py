"""Benchmark Hogwild Hartigan k-means (mô phỏng arXiv:2612.24756).

Chạy: python benchmarks/bench_hogwild_kmeans.py
Mọi số liệu xác định theo seed. "Rounds" là số vòng quyết định tuần tự
trong mô hình song song (mỗi batch một vòng, quyết định trong batch song
song hóa được), không phải thời gian tường của bản Python này.
"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from algo_playground.hogwild_kmeans import (
    hartigan,
    hogwild,
    lloyd,
    make_blobs,
    nmi,
    random_labels,
    sse,
)


def mean(xs):
    return sum(xs) / len(xs)


def main():
    t0 = time.time()
    print("== 1. Ca tay: Lloyd kẹt, Hartigan thoát ==")
    points = [(float(x),) for x in (0, 1, 2, 3, 5)]
    init = [0, 0, 0, 0, 1]
    l_res, h_res = lloyd(points, 2, init), hartigan(points, 2, init)
    print(f"  điểm 0,1,2,3,5 nhãn khởi tạo {init}: Lloyd moves={l_res.moves} "
          f"SSE={l_res.sse:.1f}; Hartigan moves={h_res.moves} "
          f"SSE={h_res.sse:.1f} nhãn={h_res.labels}")

    print("\n== 2. Chiều cao, khởi tạo nhãn ngẫu nhiên (n=600, k=8, 4 seed) ==")
    print("  d   sep | Lloyd SSE/NMI | Hartigan SSE/NMI | polish sau Lloyd")
    for d, sep in [(16, 0.8), (32, 0.7), (64, 0.7), (128, 0.6)]:
        rows = []
        for s in range(4):
            pts, true, _ = make_blobs(600, 8, d, separation=sep, seed=s)
            init = random_labels(600, 8, seed=100 + s)
            l_res = lloyd(pts, 8, init)
            h_res = hartigan(pts, 8, init)
            p_res = hartigan(pts, 8, l_res.labels)
            rows.append((l_res, h_res, p_res, true))
        print(f"  {d:<4}{sep:<5}| {mean([r[0].sse for r in rows]):8.0f}/"
              f"{mean([nmi(r[3], r[0].labels) for r in rows]):.3f} | "
              f"{mean([r[1].sse for r in rows]):8.0f}/"
              f"{mean([nmi(r[3], r[1].labels) for r in rows]):.3f} | "
              f"giảm SSE {mean([(r[0].sse - r[2].sse) / r[0].sse * 100 for r in rows]):.2f}%"
              f" ({mean([r[2].moves for r in rows]):.0f} moves)")

    print("\n== 3. Độ tách cụm (d=64, k=8, n=600, 3 seed): lợi thế Hartigan ở đâu ==")
    for sep in (0.4, 0.55, 0.7, 0.9, 1.2):
        l_nmi, h_nmi, l_sse, h_sse = [], [], [], []
        for s in range(3):
            pts, true, _ = make_blobs(600, 8, 64, separation=sep, seed=s)
            init = random_labels(600, 8, seed=100 + s)
            l_res, h_res = lloyd(pts, 8, init), hartigan(pts, 8, init)
            l_nmi.append(nmi(true, l_res.labels))
            h_nmi.append(nmi(true, h_res.labels))
            l_sse.append(l_res.sse)
            h_sse.append(h_res.sse)
        print(f"  sep={sep:<5} Lloyd NMI {mean(l_nmi):.3f} SSE {mean(l_sse):.0f} | "
              f"Hartigan NMI {mean(h_nmi):.3f} SSE {mean(h_sse):.0f}")

    print("\n== 4. Hogwild theo batch (d=64, sep=0.7, k=8, n=600, 3 seed) ==")
    print("  batch guarded | SSE    NMI   moves rounds rejected conv cycle SSE-tăng")
    for batch in (1, 4, 16, 64, 200, 600):
        for guarded in (False, True):
            res_all, nmis = [], []
            for s in range(3):
                pts, true, _ = make_blobs(600, 8, 64, separation=0.7, seed=s)
                init = random_labels(600, 8, seed=100 + s)
                res = hogwild(pts, 8, init, batch, seed=s, guarded=guarded)
                res_all.append(res)
                nmis.append(nmi(true, res.labels))
            increases = sum(
                1 for r in res_all
                for a, b in zip(r.history, r.history[1:]) if b > a + 1e-9)
            print(f"  {batch:<6}{str(guarded):<8}| "
                  f"{mean([r.sse for r in res_all]):6.0f} {mean(nmis):.3f} "
                  f"{mean([r.moves for r in res_all]):5.0f} "
                  f"{mean([r.parallel_rounds for r in res_all]):6.0f} "
                  f"{mean([r.rejected_batches for r in res_all]):8.1f} "
                  f"{sum(r.converged for r in res_all)}/3  "
                  f"{sum(r.cycle_detected for r in res_all)}/3   {increases}")

    print("\n== 5. Guarded có cứu chất lượng không, hay chỉ cứu đơn điệu? ==")
    for batch in (64, 600):
        for guarded in (False, True):
            gaps = []
            for s in range(3):
                pts, true, _ = make_blobs(600, 8, 64, separation=0.7, seed=s)
                init = random_labels(600, 8, seed=100 + s)
                seq = hogwild(pts, 8, init, 1, seed=s)
                res = hogwild(pts, 8, init, batch, seed=s, guarded=guarded)
                gaps.append((res.sse - seq.sse) / seq.sse * 100)
            print(f"  batch={batch} guarded={guarded}: SSE so batch=1 "
                  f"{mean(gaps):+.2f}%")

    print(f"\n(tổng thời gian benchmark: {time.time() - t0:.1f}s)")


if __name__ == "__main__":
    main()
