"""Kết nối động offline: DSU rollback + segment tree trên trục thời gian.

DSU thường chỉ *thêm* cạnh được; xóa cạnh là không thể (không biết cạnh đó
có phải cầu nối duy nhất hay không). Nhưng nếu biết trước toàn bộ dòng sự
kiện (offline), mỗi cạnh sống trong một khoảng thời gian [thêm, xóa) — đặt
cạnh lên segment tree theo khoảng đó, duyệt DFS: vào nút thì union mọi cạnh
của nút, ra nút thì rollback. Tại lá t, DSU chứa đúng các cạnh đang sống ở
thời điểm t. Tổng số union là O((E + Q) log T) thay vì dựng lại từ đầu cho
mỗi truy vấn.

Điều kiện tiên quyết: **rollback được**. Path compression phá điều đó (một
lần find sửa O(depth) con trỏ, ghi lại hết thì đắt hơn lợi). Nên ở đây chỉ
union-by-size: cây cao tối đa log2(n), find O(log n) không nén — cái giá
phải trả, benchmark đo rõ nó đắt đến đâu so với DSU nén đường.

DSU còn mang **parity** (xor tới gốc): union(u, v, w) ép parity[u] xor
parity[v] = w. Với w=1 cho mọi cạnh, đồ thị hai phía (bipartite) khi và chỉ
khi không có union nào mâu thuẫn — nên cùng một máy móc trả lời được cả
"u,v có nối nhau không", "bao nhiêu thành phần", và "đồ thị có hai phía
không" tại mọi thời điểm, kể cả khi cạnh bị xóa. Tự vòng (self-loop) là
mâu thuẫn parity hiển nhiên.
"""

from __future__ import annotations


class RollbackDSU:
    """Union-find rollback được, kèm parity xor và đếm mâu thuẫn.

    - ``union(u, v, w=0)`` ép ``parity[u] ^ parity[v] == w``; trả True nếu
      hai cây thật sự gộp, False nếu đã cùng cây (khi đó kiểm tra mâu thuẫn:
      sai parity thì tăng ``conflicts`` — và lần tăng đó cũng rollback được).
    - ``snapshot()`` / ``rollback(snap)``: khôi phục *chính xác* trạng thái
      (parent, size, parity, conflicts, components) về lúc chụp.
    - Không path compression: find chỉ leo cây, không sửa gì.
    """

    __slots__ = ("parent", "size", "parity", "components", "conflicts", "_history")

    def __init__(self, n: int) -> None:
        if n < 0:
            raise ValueError("n phải >= 0")
        self.parent = list(range(n))
        self.size = [1] * n
        self.parity = [0] * n  # xor từ nút tới parent
        self.components = n
        self.conflicts = 0
        # Mỗi mục: (child, parent_root, parent_size_trước, conflict_delta)
        # child == -1 nghĩa là union không gộp cây (chỉ có thể tăng conflicts).
        self._history: list[tuple[int, int, int, int]] = []

    def __len__(self) -> int:
        return len(self.parent)

    def find(self, x: int) -> tuple[int, int]:
        """Trả (gốc, parity[x] xor parity[gốc]). Không sửa cây."""
        p = 0
        parent = self.parent
        parity = self.parity
        while parent[x] != x:
            p ^= parity[x]
            x = parent[x]
        return x, p

    def connected(self, u: int, v: int) -> bool:
        return self.find(u)[0] == self.find(v)[0]

    def union(self, u: int, v: int, w: int = 0) -> bool:
        """Ép parity[u] ^ parity[v] == w. True nếu gộp hai cây."""
        ru, pu = self.find(u)
        rv, pv = self.find(v)
        if ru == rv:
            bad = 1 if (pu ^ pv) != w else 0
            self.conflicts += bad
            self._history.append((-1, -1, 0, bad))
            return False
        # Union by size: cây nhỏ treo dưới cây lớn -> cao <= log2(n).
        if self.size[ru] > self.size[rv]:
            ru, rv = rv, ru
            pu, pv = pv, pu
        # Cần parity[ru] (xor ru->rv) sao cho pu ^ parity[ru] ^ pv == w.
        self._history.append((ru, rv, self.size[rv], 0))
        self.parent[ru] = rv
        self.parity[ru] = pu ^ pv ^ w
        self.size[rv] += self.size[ru]
        self.components -= 1
        return True

    def snapshot(self) -> int:
        return len(self._history)

    def rollback(self, snap: int) -> None:
        history = self._history
        if snap < 0 or snap > len(history):
            raise ValueError("snapshot không hợp lệ")
        while len(history) > snap:
            child, root, root_size, bad = history.pop()
            self.conflicts -= bad
            if child != -1:
                self.parent[child] = child
                self.parity[child] = 0
                self.size[root] = root_size
                self.components += 1

    @property
    def is_bipartite(self) -> bool:
        """Đúng khi mọi union đã ép w=1 (cạnh đồ thị) và chưa mâu thuẫn nào."""
        return self.conflicts == 0


def _edge_key(u: int, v: int) -> tuple[int, int]:
    return (u, v) if u <= v else (v, u)


def solve_offline(n: int, events: list[tuple]) -> list:
    """Trả lời dòng sự kiện thêm/xóa cạnh + truy vấn, biết trước toàn bộ.

    Sự kiện:
      ("add", u, v)        thêm một bản sao cạnh u-v (đa cạnh được phép:
                           thêm k lần thì phải xóa k lần mới hết)
      ("remove", u, v)     xóa một bản sao; xóa cạnh không tồn tại -> ValueError
      ("query", u, v)      u và v có nối nhau không -> bool
      ("components",)      số thành phần liên thông -> int
      ("bipartite",)       đồ thị hiện tại có hai phía không -> bool

    Trả danh sách đáp án theo thứ tự các sự kiện truy vấn. Thêm/xóa có hiệu
    lực ngay: truy vấn ngay sau "add" thấy cạnh, ngay sau "remove" thì không.
    """
    total = len(events)
    # Segment tree trên [0, total): nút i giữ các cạnh phủ trọn đoạn của nó.
    tree: list[list[tuple[int, int]]] = [[] for _ in range(4 * max(total, 1))]
    open_since: dict[tuple[int, int], list[int]] = {}

    def insert(node: int, lo: int, hi: int, l: int, r: int, edge) -> None:
        if l >= r:
            return
        if l <= lo and hi <= r:
            tree[node].append(edge)
            return
        mid = (lo + hi) // 2
        if l < mid:
            insert(node * 2, lo, mid, l, r, edge)
        if r > mid:
            insert(node * 2 + 1, mid, hi, l, r, edge)

    for t, ev in enumerate(events):
        kind = ev[0]
        if kind == "add":
            _, u, v = ev
            _check(n, u, v)
            open_since.setdefault(_edge_key(u, v), []).append(t)
        elif kind == "remove":
            _, u, v = ev
            _check(n, u, v)
            stack = open_since.get(_edge_key(u, v))
            if not stack:
                raise ValueError(f"xóa cạnh không tồn tại: {u}-{v} tại {t}")
            start = stack.pop()
            # Sống cho các truy vấn ở thời điểm (start, t): đoạn [start+1, t)
            insert(1, 0, total, start + 1, t, (u, v))
        elif kind in ("query", "components", "bipartite"):
            if kind == "query":
                _check(n, ev[1], ev[2])
        else:
            raise ValueError(f"sự kiện lạ: {ev!r}")
    for (u, v), stack in open_since.items():
        for start in stack:
            insert(1, 0, total, start + 1, total, (u, v))

    answers: list = []
    dsu = RollbackDSU(n)

    def dfs(node: int, lo: int, hi: int) -> None:
        snap = dsu.snapshot()
        for u, v in tree[node]:
            dsu.union(u, v, 1)  # w=1: vừa nối, vừa ép hai phía
        if hi - lo == 1:
            ev = events[lo]
            if ev[0] == "query":
                answers.append(dsu.connected(ev[1], ev[2]))
            elif ev[0] == "components":
                answers.append(dsu.components)
            elif ev[0] == "bipartite":
                answers.append(dsu.is_bipartite)
        else:
            mid = (lo + hi) // 2
            dfs(node * 2, lo, mid)
            dfs(node * 2 + 1, mid, hi)
        dsu.rollback(snap)

    if total:
        dfs(1, 0, total)
    return answers


def _check(n: int, u: int, v: int) -> None:
    if not (0 <= u < n and 0 <= v < n):
        raise ValueError(f"đỉnh ngoài [0, {n}): {u}, {v}")
