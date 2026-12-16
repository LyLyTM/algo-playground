"""Cây khung nhỏ nhất (MST) viết từ đầu: Kruskal, Prim, Borůvka + Union-Find.

Ba triết lý cho cùng một bài toán trên đồ thị vô hướng có trọng số
(cạnh dạng ``(u, v, w)``, đỉnh là số nguyên ``0..n-1``):

- **Kruskal**: sắp xếp mọi cạnh, lấy cạnh rẻ nhất không tạo chu trình
  (Union-Find với nén đường + hợp theo hạng). Trả giá sắp xếp O(E log E)
  nhưng dừng sớm khi đủ n-1 cạnh — đồ thị thưa/nhiều cạnh nặng thì
  không cần xét hết.
- **Prim**: mọc một cây duy nhất từ một đỉnh, mỗi bước lấy cạnh rẻ nhất
  nối cây với phần còn lại (binary heap, lazy deletion). Không cần
  sắp xếp toàn bộ; hợp đồ thị dày khi dùng heap.
- **Borůvka**: mỗi thành phần đồng thời chọn cạnh rẻ nhất ra ngoài,
  số thành phần giảm ít nhất một nửa mỗi pha → O(log V) pha, quét lại
  toàn bộ cạnh mỗi pha. Song song hóa được tự nhiên.

Cả ba đều cho **rừng khung nhỏ nhất** khi đồ thị không liên thông
(không ném lỗi), bỏ qua self-loop, nhận trọng số âm (MST không cấm
trọng số âm, khác đường ngắn nhất). Khi trọng số hòa, kết quả có thể
khác nhau giữa các thuật toán nhưng tổng trọng số luôn bằng nhau —
test đối chiếu tổng với oracle brute-force.
"""

from __future__ import annotations

import heapq
from dataclasses import dataclass


@dataclass
class MSTStats:
    """Đếm phần việc thật để benchmark không chỉ nhìn thời gian."""

    edges_examined: int = 0   # cạnh đã xét (Kruskal: tới khi dừng; Borůvka: mọi pha)
    heap_pushes: int = 0      # Prim: số lần đẩy vào heap
    heap_pops: int = 0        # Prim: số lần lấy ra (kể cả mục cũ bị bỏ)
    phases: int = 0           # Borůvka: số pha
    unions: int = 0           # số lần hợp hai thành phần thành công


@dataclass(frozen=True)
class MSTResult:
    edges: tuple  # tuple[(u, v, w), ...] với u < v
    total_weight: float
    components: int  # số thành phần liên thông của rừng kết quả


class UnionFind:
    """Disjoint-set union: nén đường (path halving) + hợp theo hạng."""

    def __init__(self, n: int):
        if n < 0:
            raise ValueError("n must be >= 0")
        self.parent = list(range(n))
        self.rank = [0] * n
        self.count = n  # số thành phần hiện tại

    def find(self, x: int) -> int:
        parent = self.parent
        while parent[x] != x:
            parent[x] = parent[parent[x]]  # path halving
            x = parent[x]
        return x

    def union(self, a: int, b: int) -> bool:
        """Hợp hai thành phần; trả False nếu đã cùng thành phần."""
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return False
        if self.rank[ra] < self.rank[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        if self.rank[ra] == self.rank[rb]:
            self.rank[ra] += 1
        self.count -= 1
        return True

    def connected(self, a: int, b: int) -> bool:
        return self.find(a) == self.find(b)


def _validate(n, edges):
    if n < 0:
        raise ValueError("n must be >= 0")
    clean = []
    for u, v, w in edges:
        if not (0 <= u < n and 0 <= v < n):
            raise ValueError(f"edge endpoint out of range: {(u, v, w)} for n={n}")
        if u == v:
            continue  # self-loop không bao giờ thuộc MST
        if u > v:
            u, v = v, u
        clean.append((u, v, w))
    return clean


def kruskal(n, edges, stats: MSTStats | None = None) -> MSTResult:
    """Kruskal: sắp xếp cạnh tăng dần, Union-Find chống chu trình."""
    clean = _validate(n, edges)
    clean.sort(key=lambda e: e[2])
    uf = UnionFind(n)
    chosen = []
    total = 0
    for u, v, w in clean:
        if stats is not None:
            stats.edges_examined += 1
        if uf.union(u, v):
            chosen.append((u, v, w))
            total += w
            if stats is not None:
                stats.unions += 1
            if len(chosen) == n - 1:
                break  # cây đủ cạnh: phần còn lại không cần xét
    return MSTResult(tuple(chosen), total, uf.count)


def prim(n, edges, stats: MSTStats | None = None) -> MSTResult:
    """Prim với binary heap + lazy deletion; tự khởi động lại ở mỗi
    thành phần liên thông nên đồ thị rời vẫn ra rừng khung."""
    clean = _validate(n, edges)
    adj: list[list[tuple]] = [[] for _ in range(n)]
    for u, v, w in clean:
        adj[u].append((w, v, u))
        adj[v].append((w, u, v))
    in_tree = [False] * n
    chosen = []
    total = 0
    components = 0
    for start in range(n):
        if in_tree[start]:
            continue
        components += 1
        in_tree[start] = True
        heap = list(adj[start])
        heapq.heapify(heap)
        if stats is not None:
            stats.heap_pushes += len(heap)
        while heap:
            w, v, u = heapq.heappop(heap)
            if stats is not None:
                stats.heap_pops += 1
                stats.edges_examined += 1
            if in_tree[v]:
                continue  # mục cũ (lazy deletion)
            in_tree[v] = True
            chosen.append((min(u, v), max(u, v), w))
            total += w
            if stats is not None:
                stats.unions += 1
            for entry in adj[v]:
                if not in_tree[entry[1]]:
                    heapq.heappush(heap, entry)
                    if stats is not None:
                        stats.heap_pushes += 1
    chosen.sort(key=lambda e: (e[2], e[0], e[1]))
    return MSTResult(tuple(chosen), total, components)


def boruvka(n, edges, stats: MSTStats | None = None) -> MSTResult:
    """Borůvka: mỗi pha, mỗi thành phần chọn cạnh rẻ nhất ra ngoài
    (phá hòa theo chỉ số cạnh để tránh chu trình khi trọng số bằng
    nhau), hợp đồng loạt; số thành phần giảm ≥ một nửa mỗi pha."""
    clean = _validate(n, edges)
    uf = UnionFind(n)
    chosen = []
    total = 0
    # Chỉ số cạnh làm khóa phá hòa toàn cục: hai thành phần chọn lẫn
    # nhau cùng một cạnh thì chỉ hợp một lần; chu trình >2 thành phần
    # không xảy ra vì cạnh rẻ nhất của mỗi thành phần theo thứ tự
    # toàn cục (w, index) không thể tạo vòng.
    indexed = [(w, i, u, v) for i, (u, v, w) in enumerate(clean)]
    while uf.count > 1:
        best: dict[int, tuple] = {}
        for w, i, u, v in indexed:
            if stats is not None:
                stats.edges_examined += 1
            ru, rv = uf.find(u), uf.find(v)
            if ru == rv:
                continue
            for root in (ru, rv):
                cur = best.get(root)
                if cur is None or (w, i) < (cur[0], cur[1]):
                    best[root] = (w, i, u, v)
        if not best:
            break  # không còn cạnh nối các thành phần: rừng
        if stats is not None:
            stats.phases += 1
        added = 0
        for w, i, u, v in best.values():
            if uf.union(u, v):
                chosen.append((u, v, w))
                total += w
                added += 1
                if stats is not None:
                    stats.unions += 1
        if added == 0:
            break
    chosen.sort(key=lambda e: (e[2], e[0], e[1]))
    return MSTResult(tuple(chosen), total, uf.count)
