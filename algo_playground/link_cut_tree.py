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


# ---------------------------------------------------------------------------
# v0.20.0 — Aggregate cây con bằng "virtual children" (rừng có gốc cố định)
# ---------------------------------------------------------------------------
#
# LinkCutTree ở trên trả lời aggregate trên *đường* và có evert. Aggregate
# trên *cây con* là bài toán khác: preferred path chỉ chứa một con của mỗi
# đỉnh, các con còn lại ("virtual children" — con trong cây thật nhưng
# không nằm trên preferred path của cha) phải được cộng riêng. Kỹ thuật
# kinh điển: mỗi đỉnh giữ aggregate của mọi cây con ảo của nó (``vir``),
# và mỗi node splay giữ hai aggregate song song:
#
# - ``all[x]``: val[x] + vir[x] + all[con trái] + all[con phải] — với x
#   là gốc splay, đây đúng bằng aggregate cây con của đỉnh trên cùng của
#   preferred path chứa x (các cây con ảo rẽ ra từ path + chính path).
# - ``path[x]``: chỉ val trên đoạn path (không vir) — cho truy vấn
#   gốc→x.
#
# ``access(x)`` là nơi duy trì vir: khi con phải của y bị thay, đoạn path
# cũ rời preferred path nên aggregate của nó được *cộng* vào vir[y]; đoạn
# path vừa nối vào từng là con ảo của y nên bị *trừ* khỏi vir[y]. Sau
# access(x), con ưu tiên của x đã bị đẩy vào vir[x] và con trái splay là
# các tổ tiên, nên aggregate cây con của x = val[x] + vir[x], đọc O(1).
#
# Vì sao lớp riêng, không có evert: evert đảo chiều cha/con dọc một path.
# Đỉnh y trên path sau đảo chiều nhận cha cũ làm con mới, và aggregate
# "phần cây phía cha cũ trừ đi phía y" không nằm sẵn ở đâu cả — vir[y]
# theo định nghĩa cũ sai ngay. Subtree aggregate + evert cần cấu trúc
# khác (Euler Tour Tree v0.17.0 cho aggregate cả thành phần). Ở đây gốc
# cố định: ``link(child, parent)`` chỉ nhận child đang là gốc của cây
# của nó, ``cut(x)`` cắt x khỏi cha. Đổi lại có thêm subtree aggregate,
# path gốc→x và LCA ổn định theo gốc — đúng nhu cầu cây phân cấp thật
# (thư mục, tổ chức, scene graph) nơi gốc không đổi.
#
# min/max của vir cần multiset (xóa một con ảo phải biết min còn lại):
# hai heap lười (min-heap + max-heap phủ định) kèm dict đếm lần xóa chờ,
# mỗi lần cộng/trừ con ảo O(log bậc). Tổng/kích thước chỉ là số cộng dồn.

import heapq as _heapq


class SubtreeAggregate(NamedTuple):
    """Tổng hợp trên cây con: tổng, min, max, số đỉnh trong cây con."""

    total: float
    minimum: float
    maximum: float
    size: int


class RootedLinkCutTree:
    """Rừng động có gốc cố định: link/cut/subtree aggregate/LCA.

    Đỉnh ``0..n-1`` mang giá trị số. ``link(child, parent)`` trả False
    nếu child không phải gốc của cây của nó hoặc parent cùng cây với
    child (kể cả child == parent). ``cut(x)`` cắt cạnh x–cha, False nếu
    x là gốc. ``subtree_aggregate(x)`` gồm x và mọi hậu duệ theo gốc
    hiện tại; ``path_to_root_aggregate(x)`` gồm các tổ tiên và x;
    ``lca`` ném ``ValueError`` nếu hai đỉnh rời nhau. Mọi phép toán
    O(log n) khấu hao (cộng/trừ con ảo thêm O(log bậc) cho heap min/max).
    """

    __slots__ = (
        "n", "_ch", "_p", "_val",
        "_all_sum", "_all_min", "_all_max", "_all_size",
        "_path_sum", "_path_min", "_path_max", "_path_size",
        "_vir_sum", "_vir_size", "_vir_min_heap", "_vir_max_heap",
        "_vir_min_val", "_vir_max_val",
        "_vir_del_min", "_vir_del_max",
        "rotations", "access_calls", "virtual_updates",
    )

    def __init__(self, n: int, values=None) -> None:
        if n < 0:
            raise ValueError("n phải >= 0")
        vals = [0] * n if values is None else list(values)
        if len(vals) != n:
            raise ValueError("values phải có đúng n phần tử")
        self.n = n
        self._ch = [[-1, -1] for _ in range(n)]
        self._p = [-1] * n
        self._val = vals
        self._all_sum = list(vals)
        self._all_min = list(vals)
        self._all_max = list(vals)
        self._all_size = [1] * n
        self._path_sum = list(vals)
        self._path_min = list(vals)
        self._path_max = list(vals)
        self._path_size = [1] * n
        self._vir_sum = [0] * n
        self._vir_size = [0] * n
        self._vir_min_heap: list[list] = [[] for _ in range(n)]
        self._vir_max_heap: list[list] = [[] for _ in range(n)]
        self._vir_del_min: list[dict] = [{} for _ in range(n)]
        self._vir_del_max: list[dict] = [{} for _ in range(n)]
        # Cache cực trị hiện tại của vir: _update chạy ở mọi rotation nên
        # không được peek heap/dict mỗi lần; chỉ tính lại khi con ảo bị
        # trừ đúng bằng cực trị đang giữ.
        self._vir_min_val: list = [None] * n
        self._vir_max_val: list = [None] * n
        self.rotations = 0
        self.access_calls = 0
        self.virtual_updates = 0  # số lần cộng/trừ một con ảo

    def __len__(self) -> int:
        return self.n

    def _check(self, x: int) -> None:
        if not 0 <= x < self.n:
            raise IndexError(f"đỉnh {x} ngoài [0, {self.n})")

    # -- multiset min/max của con ảo (heap lười) ---------------------------
    def _vir_add(self, x: int, total, mn, mx, size: int) -> None:
        self.virtual_updates += 1
        self._vir_sum[x] += total
        self._vir_size[x] += size
        _heapq.heappush(self._vir_min_heap[x], mn)
        _heapq.heappush(self._vir_max_heap[x], -mx)
        cur = self._vir_min_val[x]
        if cur is None or mn < cur:
            self._vir_min_val[x] = mn
        cur = self._vir_max_val[x]
        if cur is None or mx > cur:
            self._vir_max_val[x] = mx

    def _vir_remove(self, x: int, total, mn, mx, size: int) -> None:
        self.virtual_updates += 1
        self._vir_sum[x] -= total
        self._vir_size[x] -= size
        d = self._vir_del_min[x]
        d[mn] = d.get(mn, 0) + 1
        d = self._vir_del_max[x]
        d[mx] = d.get(mx, 0) + 1
        if mn == self._vir_min_val[x]:
            self._vir_min_val[x] = self._vir_min(x)
        if mx == self._vir_max_val[x]:
            self._vir_max_val[x] = self._vir_max(x)

    def _vir_min(self, x: int):
        heap, deleted = self._vir_min_heap[x], self._vir_del_min[x]
        while heap:
            top = heap[0]
            cnt = deleted.get(top, 0)
            if cnt == 0:
                return top
            _heapq.heappop(heap)
            if cnt == 1:
                del deleted[top]
            else:
                deleted[top] = cnt - 1
        return None

    def _vir_max(self, x: int):
        heap, deleted = self._vir_max_heap[x], self._vir_del_max[x]
        while heap:
            top = -heap[0]
            cnt = deleted.get(top, 0)
            if cnt == 0:
                return top
            _heapq.heappop(heap)
            if cnt == 1:
                del deleted[top]
            else:
                deleted[top] = cnt - 1
        return None

    # -- splay (không cờ lật: gốc cố định, không evert) --------------------
    def _is_root(self, x: int) -> bool:
        p = self._p[x]
        return p == -1 or (self._ch[p][0] != x and self._ch[p][1] != x)

    def _update(self, x: int) -> None:
        l, r = self._ch[x]
        v = self._val[x]
        # path aggregate: chỉ các đỉnh trên đoạn preferred path.
        psum, pmin, pmax, psize = v, v, v, 1
        # all aggregate: path + mọi cây con ảo rẽ ra từ path.
        asum = v + self._vir_sum[x]
        amin = amax = v
        vmin = self._vir_min_val[x]
        if vmin is not None:
            if vmin < amin:
                amin = vmin
            vmax = self._vir_max_val[x]
            if vmax > amax:
                amax = vmax
        asize = 1 + self._vir_size[x]
        for c in (l, r):
            if c != -1:
                psum += self._path_sum[c]
                if self._path_min[c] < pmin:
                    pmin = self._path_min[c]
                if self._path_max[c] > pmax:
                    pmax = self._path_max[c]
                psize += self._path_size[c]
                asum += self._all_sum[c]
                if self._all_min[c] < amin:
                    amin = self._all_min[c]
                if self._all_max[c] > amax:
                    amax = self._all_max[c]
                asize += self._all_size[c]
        self._path_sum[x] = psum
        self._path_min[x] = pmin
        self._path_max[x] = pmax
        self._path_size[x] = psize
        self._all_sum[x] = asum
        self._all_min[x] = amin
        self._all_max[x] = amax
        self._all_size[x] = asize

    def _rotate(self, x: int) -> None:
        self.rotations += 1
        p = self._p[x]
        g = self._p[p]
        d = 1 if self._ch[p][1] == x else 0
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
        while not self._is_root(x):
            p = self._p[x]
            g = self._p[p]
            if not self._is_root(p):
                same = (self._ch[p][0] == x) == (self._ch[g][0] == p)
                self._rotate(p if same else x)
            self._rotate(x)

    # -- phép cốt lõi -------------------------------------------------------
    def access(self, x: int) -> int:
        """Biến đường gốc→x thành một preferred path; trả đỉnh cuối bị
        chạm (dùng cho LCA như LinkCutTree). Đây là nơi vir được duy trì:
        đoạn path cũ rời đi thành con ảo, đoạn vừa nối thôi là con ảo."""
        self._check(x)
        self.access_calls += 1
        last = -1
        y = x
        while y != -1:
            self._splay(y)
            old = self._ch[y][1]
            if old != -1:
                # Đoạn dưới y rời preferred path -> thành con ảo của y.
                self._vir_add(y, self._all_sum[old], self._all_min[old],
                              self._all_max[old], self._all_size[old])
                self._p[old] = y  # path-parent
            if last != -1:
                # Đoạn vừa nối từng là con ảo của y -> trừ khỏi vir[y].
                self._vir_remove(y, self._all_sum[last],
                                 self._all_min[last], self._all_max[last],
                                 self._all_size[last])
                self._p[last] = y
            self._ch[y][1] = last
            self._update(y)
            last = y
            y = self._p[y]
        self._splay(x)
        return last

    def find_root(self, x: int) -> int:
        self.access(x)
        y = x
        while self._ch[y][0] != -1:
            y = self._ch[y][0]
        self._splay(y)
        return y

    def connected(self, u: int, v: int) -> bool:
        self._check(u)
        self._check(v)
        if u == v:
            return True
        return self.find_root(u) == self.find_root(v)

    def parent(self, x: int) -> int:
        """Cha của x trong cây thật, -1 nếu x là gốc."""
        self.access(x)
        y = self._ch[x][0]
        if y == -1:
            return -1
        while self._ch[y][1] != -1:
            y = self._ch[y][1]
        return y

    def link(self, child: int, parent: int) -> bool:
        """Gắn cây gốc tại ``child`` làm con của ``parent``.

        False nếu child không phải gốc của cây của nó, hoặc parent nằm
        trong cây của child (sẽ tạo chu trình), kể cả child == parent.
        """
        self._check(child)
        self._check(parent)
        if child == parent:
            return False
        self.access(child)
        if self._ch[child][0] != -1:
            return False  # child còn tổ tiên: không phải gốc
        self.access(parent)
        if self._p[child] != -1:
            return False  # parent cùng cây: access(parent) đã chạm child
        self._p[child] = parent
        self._vir_add(parent, self._all_sum[child], self._all_min[child],
                      self._all_max[child], self._all_size[child])
        self._update(parent)
        return True

    def cut(self, x: int) -> bool:
        """Cắt cạnh x–cha; x thành gốc cây của nó. False nếu x đã là gốc."""
        self._check(x)
        self.access(x)
        left = self._ch[x][0]
        if left == -1:
            return False
        self._ch[x][0] = -1
        self._p[left] = -1
        self._update(x)
        # all[left] không đổi: nó chưa từng chứa phía x (x là cha splay
        # của left, không nằm trong splay-subtree của left), và cha thật
        # của x không giữ x trong vir (x là con ưu tiên sau access).
        return True

    def subtree_aggregate(self, x: int) -> SubtreeAggregate:
        """Tổng/min/max/kích thước cây con của x (x + mọi hậu duệ)."""
        self.access(x)
        # Sau access: con ưu tiên cũ đã vào vir[x], con trái splay là tổ
        # tiên — cây con của x đúng bằng val[x] + vir[x].
        mn = mx = self._val[x]
        vmin = self._vir_min_val[x]
        if vmin is not None:
            if vmin < mn:
                mn = vmin
            vmax = self._vir_max_val[x]
            if vmax > mx:
                mx = vmax
        return SubtreeAggregate(self._val[x] + self._vir_sum[x], mn, mx,
                                1 + self._vir_size[x])

    def path_to_root_aggregate(self, x: int) -> PathAggregate:
        """Tổng/min/max/độ dài đường gốc→x."""
        self.access(x)
        return PathAggregate(self._path_sum[x], self._path_min[x],
                             self._path_max[x], self._path_size[x])

    def lca(self, u: int, v: int) -> int:
        """Tổ tiên chung sâu nhất theo gốc cố định."""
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
