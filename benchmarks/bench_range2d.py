"""Benchmark truy vấn tổng hình chữ nhật 2D: sáu cấu trúc, sáu giả định.

Chạy: python benchmarks/bench_range2d.py
"""

import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from algo_playground.range2d import (
    BruteForce2D, CompressedBIT2D, Fenwick2D, PrefixSum2D, QuadTree2D,
    SqrtDecomp2D, cdq_rectangle_queries, make_clustered_points,
    make_random_ops, make_uniform_points, online_rectangle_queries,
)

print("== 1. Prefix sum: query O(1) mua bằng update O(W·H) ==")
W = H = 512
pts = make_uniform_points(1, 20_000, W)
pref = PrefixSum2D(W, H)
pref.build(pts)
print(f"build chạm {pref.cells_touched:,} ô (= W·H)")
pref.cells_touched = 0
for _ in range(1000):
    pref.rect_sum(10, 10, 400, 400)
print(f"prefix: 1.000 query chạm {pref.cells_touched:,} ô (4/query)")
fw = Fenwick2D(W, H)
for x, y, v in pts:
    fw.add(x, y, v)
fw.cells_touched = 0
for _ in range(1000):
    fw.rect_sum(10, 10, 400, 400)
print(f"fenwick: 1.000 query chạm {fw.cells_touched:,} ô")
pref.cells_touched = 0
pref.add(0, 0, 1)
worst = pref.cells_touched
pref.cells_touched = 0
pref.add(511, 511, 1)
print(f"prefix update tại (0,0) chạm {worst:,} ô, tại (511,511) chạm "
      f"{pref.cells_touched} ô — chi phí phụ thuộc vị trí, trung bình "
      f"~W·H/4")
fw.cells_touched = 0
fw.add(0, 0, 1)
print(f"fenwick update chạm {fw.cells_touched} ô bất kể vị trí (log^2)")
saving = 36 - 4
print(f"một update prefix ở vị trí ngẫu nhiên (~{W*H//4:,} ô) xóa sạch "
      f"lợi thế query của ~{W*H//4//saving:,} query so với fenwick")

print("\n== 2. Sqrt decomposition: block tối ưu theo kích thước hình ==")
for max_rect in (16, 64, 256):
    ops = make_random_ops(2, 2000, 256, 256, query_ratio=0.5,
                          max_rect=max_rect)
    row = []
    for block in (2, 4, 8, 16, 32, 64):
        sq = SqrtDecomp2D(256, 256, block=block)
        t0 = time.perf_counter()
        for op in ops:
            if op[0] == "add":
                sq.add(op[1], op[2], op[3])
            else:
                sq.rect_sum(*op[1:])
        row.append(f"b={block}: {sq.cells_touched:,}/"
                   f"{time.perf_counter()-t0:.2f}s")
    print(f"rect tối đa {max_rect:3d}: " + "  ".join(row))

print("\n== 3. Quadtree: cược vào cụm, thua khi rải đều ==")
for name, points, span in (
        ("cụm 4 tâm r=8", make_clustered_points(3, 5000, 1024, radius=8),
         1024),
        ("đều ngẫu nhiên", make_uniform_points(3, 5000, 1024), 1024),
        ("bàn cờ bước 2", [(x, y, 1) for x in range(0, 256, 2)
                            for y in range(0, 256, 2)], 256)):
    qt = QuadTree2D(0, 0, span - 1, span - 1)
    for x, y, v in points:
        qt.add(x, y, v)
    qt.nodes_visited = 0
    qt.rect_sum(span // 4, span // 4, 3 * span // 4, 3 * span // 4)
    mid = qt.nodes_visited
    qt.nodes_visited = 0
    qt.rect_sum(0, 0, span - 1, span - 1)
    print(f"{name:16s} {len(points):6,} điểm -> {qt.node_count:6,} node, "
          f"query giữa thăm {mid:,} node, query toàn miền thăm "
          f"{qt.nodes_visited} node")

print("\n== 4. Hình dạng hình chữ nhật: cùng diện tích, khác chu vi ==")
qt = QuadTree2D(0, 0, 1023, 1023)
for x, y, v in make_uniform_points(6, 20_000, 1024):
    qt.add(x, y, v)
for name, rect in (("vuông 256x256", (384, 384, 639, 639)),
                   ("dải 1024x64", (0, 480, 1023, 543)),
                   ("dải 64x1024", (480, 0, 543, 1023)),
                   ("toàn miền", (0, 0, 1023, 1023)),
                   ("một điểm", (500, 500, 500, 500))):
    qt.nodes_visited = 0
    s = qt.rect_sum(*rect)
    print(f"{name:14s} tổng {s:7,} thăm {qt.nodes_visited:,} node")

print("\n== 5. Nén tọa độ: bộ nhớ theo số điểm, không theo diện tích ==")
pts = make_uniform_points(4, 10_000, 10**9)
comp = CompressedBIT2D([(x, y) for x, y, _ in pts])
print(f"10.000 điểm trên miền 10^9 x 10^9: lưu {comp.stored:,} mục "
      f"({comp.stored/10_000:.2f}/điểm, O(P log P)); bảng đặc cần "
      f"10^18 ô")
for x, y, v in pts:
    comp.add(x, y, v)
comp.cells_touched = 0
for _ in range(1000):
    comp.rect_sum(0, 0, 10**8, 10**8)
print(f"1.000 query chạm {comp.cells_touched:,} ô "
      f"({comp.cells_touched//1000}/query)")
try:
    comp.add(123, 456, 1)
except ValueError as e:
    print(f"điểm chưa khai báo bị từ chối: {e}")

print("\n== 6. CDQ offline vs Fenwick online vs brute thưa ==")
for n in (2000, 8000, 32_000):
    ops = make_random_ops(5, n, 512, 512)
    t0 = time.perf_counter()
    a = cdq_rectangle_queries(ops)
    t_cdq = time.perf_counter() - t0
    t0 = time.perf_counter()
    b = online_rectangle_queries(ops)
    t_on = time.perf_counter() - t0
    print(f"lưới 512, {n:6,} op: CDQ {t_cdq:.3f}s, fenwick online "
          f"{t_on:.3f}s, khớp={a == b}")
rng = random.Random(11)
ops = []
for _ in range(6000):
    if rng.random() < 0.5:
        x, y = rng.randrange(10**9), rng.randrange(10**9)
        ops.append(("query", x, y, x + rng.randrange(10**8),
                    y + rng.randrange(10**8)))
    else:
        ops.append(("add", rng.randrange(10**9), rng.randrange(10**9),
                    rng.randint(1, 9)))
t0 = time.perf_counter()
a = cdq_rectangle_queries(ops)
t_cdq = time.perf_counter() - t0
brute = BruteForce2D()
t0 = time.perf_counter()
want = []
for op in ops:
    if op[0] == "add":
        brute.add(op[1], op[2], op[3])
    else:
        want.append(brute.rect_sum(*op[1:]))
print(f"tọa độ 10^9, 6.000 op: CDQ {t_cdq:.3f}s, brute "
      f"{time.perf_counter()-t0:.3f}s (quét {brute.cells_touched:,} "
      f"điểm), khớp={a == want}; fenwick đặc không dựng nổi")

print("\n== 7. Trộn đọc/ghi trên lưới 256: ai thắng ở tỉ lệ nào ==")
for qr in (0.99, 0.9, 0.5, 0.1):
    ops = make_random_ops(12, 2000, 256, 256, query_ratio=qr)
    cells = {}
    for name, st in (("prefix", PrefixSum2D(256, 256)),
                     ("fenwick", Fenwick2D(256, 256)),
                     ("sqrt16", SqrtDecomp2D(256, 256, block=16)),
                     ("quadtree", QuadTree2D(0, 0, 255, 255))):
        for op in ops:
            if op[0] == "add":
                st.add(op[1], op[2], op[3])
            else:
                st.rect_sum(*op[1:])
        cells[name] = getattr(st, "cells_touched",
                              getattr(st, "nodes_visited", 0))
    print(f"query {qr:4.0%}: " + "  ".join(
        f"{k}={v:,}" for k, v in cells.items()))
