"""Link-Cut Tree: rừng động *online* — link/cut/truy vấn đường đi O(log n) khấu hao.

v0.13.0 giải kết nối động *offline* (biết trước toàn bộ dòng sự kiện) bằng
DSU rollback + segment tree trên trục thời gian. Nhưng nếu cạnh bị xóa mà
không báo trước — online — thì cần cấu trúc khác hẳn. Với **rừng** (mỗi
thành phần là một cây), đáp án kinh điển là Link-Cut Tree của Sleator &
Tarjan (1983): duy trì rừng dưới các phép link/cut và truy vấn tổng hợp
trên đường đi giữa hai đỉnh, tất cả O(log n) khấu hao.

Ý tưởng cốt lõi — *preferred path decomposition*:

- Cây thật (represented tree) được chia thành các đường ưu tiên (preferred
  path): mỗi đỉnh có tối đa một "con ưu tiên" — con vừa được truy cập gần
  nhất trên đường xuống.
- Mỗi đường ưu tiên được lưu trong một **splay tree** (auxiliary tree),
  khóa theo độ sâu trong cây thật. Con trỏ ``parent`` dùng chung cho hai
  vai: cha trong splay, hoặc — khi đỉnh là gốc của splay — *path-parent*
  trỏ tới đỉnh ngay trên đầu đường ưu tiên trong cây thật.
- ``access(x)`` biến đường gốc→x thành một đường ưu tiên duy nhất: leo
  theo path-parent, mỗi lần thay con phải của splay bằng đoạn đường vừa
  nối. Đây là phép duy nhất thật sự "làm việc"; mọi phép khác dựng trên nó.
- ``make_root(x)`` (evert): access(x) rồi bật cờ lật lười (rev) — đảo
  chiều đường gốc→x, x thành gốc mới. Nhờ evert, ``link(u, v)`` chỉ là
  make_root(u) + gắn u làm con của v, ``cut(u, v)`` là make_root(u) +
  access(v) rồi tách con trái, và truy vấn đường u–v là make_root(u) +
  access(v) rồi đọc aggregate của splay chứa v.

Aggregate trên đường đi ở đây gồm tổng/min/max/độ dài, duy trì trong splay
như segment tree. Giá trị đỉnh sửa được bằng ``set_value``.

Giới hạn ghi rõ:

- Chỉ cho **rừng**: link hai đỉnh đã cùng cây bị từ chối (trả False) —
  đồ thị tổng quát online cần thuật toán Holm–de Lichtenberg–Thorup,
  phức tạp hơn nhiều; bản này không giả vờ giải nó.
- ``path_aggregate(u, v)`` và ``cut(u, v)`` có tác dụng phụ *reroot*:
  sau khi gọi, gốc cây thật là u. ``lca(u, v)`` trả LCA theo gốc hiện
  tại; muốn LCA ổn định theo một gốc cố định thì link con dưới cha
  (``link(child, parent)``) và tránh make_root/path_aggregate/cut
  tùy tiện giữa các lần hỏi — hoặc chấp nhận gốc đã đổi.
- Aggregate *cây con* (subtree) không được hỗ trợ: cần duy trì tổng
  "virtual children" riêng, và min/max cây con cần multiset cho con ảo —
  để dành, ghi rõ thay vì làm nửa vời.
- Một ``set`` cạnh được giữ song song chỉ để kiểm tra ``cut`` có đúng
  cạnh tồn tại hay không trong O(1) mà không reroot khi cắt hụt; cấu
  trúc LCT tự nó không cần nó.
"""

from __future__ import annotations

from typing import NamedTuple


class PathAggregate(NamedTuple):
    """Tổng hợp trên đường đi: tổng, min, max, số đỉnh trên đường."""

    total: float
    minimum: float
    maximum: float
    length: int


class LinkCutTree:
    """Rừng động online: link/cut/connected/path aggregate/LCA.

    Đỉnh đánh số ``0..n-1``, mỗi đỉnh mang một giá trị số (mặc định 0).
    Mọi phép toán O(log n) khấu hao. ``link`` trả False nếu hai đỉnh đã
    cùng cây (kể cả tự vòng); ``cut`` trả False nếu cạnh không tồn tại;
    ``path_aggregate``/``lca`` ném ``ValueError`` nếu hai đỉnh rời nhau.
    """

    __slots__ = (
        "n", "_ch", "_p", "_rev", "_val", "_sum", "_min", "_max", "_size",
        "_edges", "rotations", "access_calls", "path_switches",
    )

    def __init__(self, n: int, values=None) -> None:
        if n < 0:
            raise ValueError("n phải >= 0")
        vals = [0] * n if values is None else list(values)
        if len(vals) != n:
            raise ValueError("values phải có đúng n phần tử")
        self.n = n
        self._ch = [[-1, -1] for _ in range(n)]   # con trái/phải trong splay
        self._p = [-1] * n                        # cha splay hoặc path-parent
        self._rev = [False] * n                   # cờ lật lười (evert)
        self._val = vals
        self._sum = list(vals)
        self._min = list(vals)
        self._max = list(vals)
        self._size = [1] * n                      # kích thước splay subtree
        self._edges: set[tuple[int, int]] = set()
        # Bộ đếm cho benchmark: thấy khấu hao bằng số, không chỉ bằng thời gian.
        self.rotations = 0
        self.access_calls = 0
        self.path_switches = 0  # số lần access đổi preferred path

    def __len__(self) -> int:
        return self.n

    # -- kiểm tra chỉ số -------------------------------------------------
    def _check(self, x: int) -> None:
        if not 0 <= x < self.n:
            raise IndexError(f"đỉnh {x} ngoài [0, {self.n})")

    # -- splay ------------------------------------------------------------
    def _is_root(self, x: int) -> bool:
        """x là gốc của splay của nó (parent là path-parent hoặc không có)."""
        p = self._p[x]
        return p == -1 or (self._ch[p][0] != x and self._ch[p][1] != x)

    def _push(self, x: int) -> None:
        if self._rev[x]:
            self._rev[x] = False
            l, r = self._ch[x]
            self._ch[x][0], self._ch[x][1] = r, l
            if l != -1:
                self._rev[l] = not self._rev[l]
            if r != -1:
                self._rev[r] = not self._rev[r]

    def _update(self, x: int) -> None:
        l, r = self._ch[x]
        size = 1
        total = self._val[x]
        mn = mx = self._val[x]
        if l != -1:
            size += self._size[l]
            total += self._sum[l]
            mn = min(mn, self._min[l])
            mx = max(mx, self._max[l])
        if r != -1:
            size += self._size[r]
            total += self._sum[r]
            mn = min(mn, self._min[r])
            mx = max(mx, self._max[r])
        self._size[x] = size
        self._sum[x] = total
        self._min[x] = mn
        self._max[x] = mx

    def _rotate(self, x: int) -> None:
        self.rotations += 1
        p = self._p[x]
        g = self._p[p]
        d = 1 if self._ch[p][1] == x else 0  # x là con phải (1) hay trái (0)
        y = self._ch[x][d ^ 1]
        if not self._is_root(p):
            self._ch[g][1 if self._ch[g][1] == p else 0] = x
        self._p[x] = g
        self._ch[p][d] = y
        if y != -1:
            self._p[y] = p
        self._ch[x][d ^ 1] = p
        self._p[p] = x
        self._update(p)
        self._update(x)

    def _splay(self, x: int) -> None:
        # Đẩy cờ lật từ gốc splay xuống x trước khi xoay (iterative, không đệ quy).
        stack = [x]
        y = x
        while not self._is_root(y):
            y = self._p[y]
            stack.append(y)
        while stack:
            self._push(stack.pop())
        while not self._is_root(x):
            p = self._p[x]
            g = self._p[p]
            if not self._is_root(p):
                # zig-zig: xoay cha trước; zig-zag: xoay x hai lần.
                same = (self._ch[p][0] == x) == (self._ch[g][0] == p)
                self._rotate(p if same else x)
            self._rotate(x)

    # -- phép cốt lõi ------------------------------------------------------
    def access(self, x: int) -> int:
        """Biến đường gốc→x thành một preferred path; splay(x) ở cuối.

        Trả đỉnh cuối cùng bị chạm trên đường leo (dùng cho LCA: sau
        ``access(u)``, ``access(v)`` trả LCA của u và v theo gốc hiện tại).
        """
        self._check(x)
        self.access_calls += 1
        last = -1
        y = x
        while y != -1:
            self._splay(y)
            self.path_switches += 1
            self._ch[y][1] = last
            if last != -1:
                self._p[last] = y
            self._update(y)
            last = y
            y = self._p[y]
        self._splay(x)
        return last

    def make_root(self, x: int) -> None:
        """Evert: x thành gốc của cây thật chứa nó."""
        self.access(x)
        self._rev[x] = not self._rev[x]

    def find_root(self, x: int) -> int:
        """Gốc của cây thật chứa x."""
        self.access(x)
        y = x
        while True:
            self._push(y)
            if self._ch[y][0] == -1:
                break
            y = self._ch[y][0]
        self._splay(y)
        return y

    def connected(self, u: int, v: int) -> bool:
        self._check(u)
        self._check(v)
        if u == v:
            return True
        # Mẹo kinh điển: access(u) đưa u lên gốc splay của nó (_p[u] == -1
        # nếu đứng một mình); access(v) chạm vào cây của u khi và chỉ khi
        # cùng cây, khi đó u bị gắn dưới một đỉnh nào đó (_p[u] != -1) —
        # kể cả khi u không nằm trên đường gốc→v (thành con ảo).
        self.access(u)
        self.access(v)
        return self._p[u] != -1

    def link(self, u: int, v: int) -> bool:
        """Nối u–v. False nếu đã cùng cây (kể cả u == v).

        Tác dụng phụ: cây chứa u bị reroot tại u kể cả khi link thất bại.
        """
        self._check(u)
        self._check(v)
        if u == v:
            return False
        self.make_root(u)
        self.access(v)
        if self._p[u] != -1:
            return False  # v cùng cây với u (access(v) đã chạm vào u)
        self._p[u] = v
        self._edges.add((u, v) if u < v else (v, u))
        return True

    def cut(self, u: int, v: int) -> bool:
        """Cắt cạnh u–v. False nếu cạnh không tồn tại (không reroot hụt)."""
        self._check(u)
        self._check(v)
        key = (u, v) if u < v else (v, u)
        if key not in self._edges:
            return False
        self.make_root(u)
        self.access(v)
        # Đường u–v giờ là preferred path chứa đúng {u, v}: u là con trái của v.
        assert self._ch[v][0] == u and self._ch[u][1] == -1
        self._ch[v][0] = -1
        self._p[u] = -1
        self._update(v)
        self._edges.discard(key)
        return True

    def path_aggregate(self, u: int, v: int) -> PathAggregate:
        """Tổng/min/max/độ dài trên đường u–v. Tác dụng phụ: reroot tại u
        (kể cả khi hai đỉnh rời nhau và hàm ném ValueError)."""
        self._check(u)
        self._check(v)
        self.make_root(u)
        self.access(v)
        # Cùng cây ⇔ u nằm trong splay của v ⇔ _p[u] != -1 (trừ u == v).
        if u != v and self._p[u] == -1:
            raise ValueError(f"{u} và {v} không cùng cây")
        return PathAggregate(self._sum[v], self._min[v], self._max[v],
                             self._size[v])

    def lca(self, u: int, v: int) -> int:
        """LCA theo gốc cây thật *hiện tại* (xem giới hạn ở đầu module)."""
        self._check(u)
        self._check(v)
        if not self.connected(u, v):
            raise ValueError(f"{u} và {v} không cùng cây")
        self.access(u)
        return self.access(v)

    def set_value(self, x: int, value) -> None:
        self.access(x)
        self._val[x] = value
        self._update(x)

    def value(self, x: int):
        self._check(x)
        return self._val[x]

    @property
    def edge_count(self) -> int:
        return len(self._edges)
