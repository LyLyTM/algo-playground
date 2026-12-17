"""Gán danh tính nhất quán đa góc nhìn = Minimum Cost Multicut.

Bối cảnh: "Learning Affinities, Optimizing Identities" (arXiv:2612.23742v2,
nộp 2026-12-15, sửa 2026-12-16) biến việc gán danh tính cho mask vật thể
đa góc nhìn thành bài toán tổ hợp: nút là mask, cạnh là affinity từng cặp
(log-odds hai mask cùng một vật thể), lời giải là phân hoạch tối ưu toàn
cục của bài toán Minimum Cost Multicut; một transformer học affinity
"không thiên lệch" từ ngoại hình + hình học, chỉ huấn luyện trên dữ liệu
trong nhà tổng hợp. Abstract không đưa số cụ thể; tác giả khẳng định
clustering tốt hơn heuristic, SOTA zero-shot ở tác vụ hạ nguồn (số liệu
tác giả công bố, chưa tự tái lập).

Mô hình đồ chơi giữ đúng cơ chế quyết định, mọi thứ kiểm chứng được bằng
oracle vét cạn mọi phân hoạch (số Bell) ở n nhỏ:

- Cảnh: ``n`` mask thuộc ``K`` vật thể thật (nhãn ẩn), có thể kèm mask lạc
  (mỗi mask một vật thể riêng) và cặp vật thể "song sinh" giống hệt nhau
  về ngoại hình. Affinity quan sát được hai kênh: ngoại hình và hình học,
  mỗi kênh là log-odds ``+signal`` nếu cùng vật thể, ``-signal`` nếu khác,
  cộng nhiễu Gaussian và một *thiên lệch hệ thống* ``bias`` cộng vào mọi
  cặp. Kênh ngoại hình của cặp song sinh bị lừa: hai vật thể khác nhau
  vẫn nhận ``+signal`` như cùng một vật. Cặp không quan sát được (mask ở
  góc nhìn không chồng lấp) có affinity 0 ở cả hai kênh.
- Mục tiêu multicut: cực đại ``F(P) = sum_{i<j, cùng cụm} w_ij`` trên mọi
  phân hoạch ``P`` (tương đương cực tiểu tổng affinity của cạnh bị cắt,
  sai khác hằng số). Điểm mấu chốt: cộng hằng số ``bias`` vào mọi ``w``
  *đổi* phân hoạch tối ưu, vì số cặp trong cụm thay đổi theo phân hoạch —
  affinity thiên lệch không chỉ là nhiễu, nó là một núm vặn số cụm.
- Bộ giải đối chứng: ``threshold_cc`` (thành phần liên thông của cạnh
  ``w > tau`` — heuristic ngưỡng quen thuộc), ``agglomerative`` (gộp tham
  lam theo liên kết single/average/complete, dừng khi liên kết tốt nhất
  <= 0), ``local_search`` (di chuyển từng nút giữa các cụm + gộp hai cụm,
  chỉ chấp nhận nước cải thiện mục tiêu, khởi tạo từ CC hoặc đơn lẻ),
  ``exact_multicut`` (vét cạn phân hoạch bằng chuỗi tăng trưởng bị chặn,
  oracle cho n <= 12), và phân hoạch thật làm trần chất lượng.
- Chất lượng đo bằng pairwise precision/recall/F1 so với nhãn thật và số
  cụm; khoảng cách mục tiêu so với oracle exact đo riêng, vì tối ưu mục
  tiêu của affinity nhiễu/thiên lệch không đồng nghĩa đúng danh tính.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass


@dataclass(frozen=True)
class MulticutScene:
    labels: tuple[int, ...]          # nhãn vật thể thật của từng mask
    appearance: tuple[tuple[float, ...], ...]  # affinity kênh ngoại hình
    geometry: tuple[tuple[float, ...], ...]    # affinity kênh hình học
    observed: tuple[tuple[bool, ...], ...]     # cặp có quan sát được không

    @property
    def n(self) -> int:
        return len(self.labels)

    def weights(self, geo_weight: float = 1.0, app_weight: float = 1.0,
                bias: float = 0.0) -> list[list[float]]:
        """Affinity tổng hợp; cặp không quan sát được luôn bằng 0.

        ``bias`` cộng vào mọi cặp *quan sát được* (thiên lệch hệ thống của
        bộ dự đoán affinity)."""
        n = self.n
        w = [[0.0] * n for _ in range(n)]
        for i in range(n):
            for j in range(n):
                if i != j and self.observed[i][j]:
                    w[i][j] = (app_weight * self.appearance[i][j]
                               + geo_weight * self.geometry[i][j] + bias)
        return w


def make_multicut_scene(n_objects: int = 8, masks_per_object: int = 5,
                        signal: float = 1.6, noise: float = 1.0,
                        app_signal: float | None = None,
                        geo_signal: float | None = None,
                        lookalike_pairs: int = 0, outliers: int = 0,
                        observe_prob: float = 1.0,
                        seed: int = 0) -> MulticutScene:
    """Sinh cảnh mask đa góc nhìn với affinity hai kênh.

    ``lookalike_pairs`` cặp vật thể đầu tiên (0,1), (2,3), ... giống hệt
    nhau về ngoại hình: kênh ngoại hình cho cặp khác vật thể trong cặp
    song sinh vẫn là ``+app_signal``. ``outliers`` mask lạc, mỗi mask một
    nhãn riêng không trùng vật thể nào."""
    rng = random.Random(seed)
    app_s = signal if app_signal is None else app_signal
    geo_s = signal if geo_signal is None else geo_signal
    labels: list[int] = []
    for obj in range(n_objects):
        labels.extend([obj] * masks_per_object)
    for t in range(outliers):
        labels.append(n_objects + t)
    n = len(labels)
    twin: dict[int, int] = {}
    for p in range(lookalike_pairs):
        a, b = 2 * p, 2 * p + 1
        if b < n_objects:
            twin[a] = b
            twin[b] = a
    app = [[0.0] * n for _ in range(n)]
    geo = [[0.0] * n for _ in range(n)]
    obs = [[False] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            if rng.random() >= observe_prob:
                continue
            obs[i][j] = obs[j][i] = True
            same = labels[i] == labels[j]
            app_same = same or twin.get(labels[i]) == labels[j]
            a = (app_s if app_same else -app_s) + rng.gauss(0.0, noise)
            g = (geo_s if same else -geo_s) + rng.gauss(0.0, noise)
            app[i][j] = app[j][i] = a
            geo[i][j] = geo[j][i] = g
    return MulticutScene(
        labels=tuple(labels),
        appearance=tuple(tuple(r) for r in app),
        geometry=tuple(tuple(r) for r in geo),
        observed=tuple(tuple(r) for r in obs),
    )


def multicut_objective(w: list[list[float]], assign: list[int]) -> float:
    """F(P) = tổng affinity của các cặp nằm cùng cụm."""
    n = len(assign)
    total = 0.0
    for i in range(n):
        wi = w[i]
        ai = assign[i]
        for j in range(i + 1, n):
            if assign[j] == ai:
                total += wi[j]
    return total


def _canonical(assign: list[int]) -> list[int]:
    """Đổi tên cụm theo thứ tự xuất hiện đầu tiên (0, 1, 2, ...)."""
    remap: dict[int, int] = {}
    out = []
    for a in assign:
        if a not in remap:
            remap[a] = len(remap)
        out.append(remap[a])
    return out


def threshold_cc(w: list[list[float]], tau: float = 0.0) -> list[int]:
    """Thành phần liên thông của đồ thị cạnh w > tau (heuristic ngưỡng)."""
    n = len(w)
    assign = [-1] * n
    comp = 0
    for s in range(n):
        if assign[s] >= 0:
            continue
        stack = [s]
        assign[s] = comp
        while stack:
            u = stack.pop()
            for v in range(n):
                if assign[v] < 0 and w[u][v] > tau:
                    assign[v] = comp
                    stack.append(v)
        comp += 1
    return assign


def agglomerative(w: list[list[float]], linkage: str = "average") -> list[int]:
    """Gộp tham lam hai cụm có liên kết cao nhất, dừng khi <= 0.

    Liên kết single = max w giữa hai cụm (dễ bị bắc cầu), complete = min,
    average = trung bình mọi cặp xuyên cụm."""
    n = len(w)
    clusters: list[list[int]] = [[i] for i in range(n)]

    def link(a: list[int], b: list[int]) -> float:
        vals = [w[i][j] for i in a for j in b]
        if linkage == "single":
            return max(vals)
        if linkage == "complete":
            return min(vals)
        if linkage == "average":
            return sum(vals) / len(vals)
        raise ValueError(f"linkage không rõ: {linkage}")

    while len(clusters) > 1:
        best = None
        best_val = 0.0
        for a in range(len(clusters)):
            for b in range(a + 1, len(clusters)):
                v = link(clusters[a], clusters[b])
                if v > best_val:
                    best_val = v
                    best = (a, b)
        if best is None:
            break
        a, b = best
        clusters[a].extend(clusters[b])
        del clusters[b]
    assign = [0] * n
    for cid, members in enumerate(clusters):
        for i in members:
            assign[i] = cid
    return _canonical(assign)


def local_search(w: list[list[float]],
                 init: list[int] | None = None) -> list[int]:
    """Tìm kiếm cục bộ trên mục tiêu multicut: di chuyển nút + gộp cụm.

    Chỉ chấp nhận nước đi cải thiện mục tiêu nghiêm ngặt nên kết quả không
    bao giờ tệ hơn điểm khởi tạo; dừng ở tối ưu cục bộ theo hai loại nước
    đi đó. Mặc định khởi tạo từ threshold_cc(tau=0)."""
    n = len(w)
    assign = list(threshold_cc(w)) if init is None else _canonical(list(init))
    # gain[i][c] = tổng w[i][j] với j thuộc cụm c, j != i
    def gains() -> tuple[list[dict[int, float]], dict[int, int]]:
        g: list[dict[int, float]] = [dict() for _ in range(n)]
        size: dict[int, int] = {}
        for a in assign:
            size[a] = size.get(a, 0) + 1
        for i in range(n):
            for j in range(n):
                if i != j:
                    c = assign[j]
                    g[i][c] = g[i].get(c, 0.0) + w[i][j]
        return g, size

    improved = True
    while improved:
        improved = False
        g, size = gains()
        # Di chuyển từng nút sang cụm khác (kể cả cụm đơn lẻ mới).
        for i in range(n):
            cur = assign[i]
            cur_gain = g[i].get(cur, 0.0)
            best_c, best_gain = cur, cur_gain
            for c, val in g[i].items():
                if c != cur and val > best_gain + 1e-12:
                    best_c, best_gain = c, val
            if 0.0 > best_gain + 1e-12 and size[cur] > 1:
                best_c, best_gain = -1, 0.0  # tách thành cụm đơn lẻ
            if best_c != cur:
                assign[i] = (max(assign) + 1) if best_c == -1 else best_c
                assign = _canonical(assign)
                improved = True
                break
        if improved:
            continue
        # Gộp hai cụm nếu tổng affinity xuyên cụm dương.
        clusters = sorted(set(assign))
        members = {c: [i for i in range(n) if assign[i] == c]
                   for c in clusters}
        merged = False
        for x in range(len(clusters)):
            for y in range(x + 1, len(clusters)):
                cx, cy = clusters[x], clusters[y]
                cross = sum(w[i][j] for i in members[cx] for j in members[cy])
                if cross > 1e-12:
                    for i in members[cy]:
                        assign[i] = cx
                    assign = _canonical(assign)
                    merged = True
                    break
            if merged:
                break
        improved = merged
    return _canonical(assign)


def exact_multicut(w: list[list[float]]) -> tuple[list[int], float]:
    """Oracle vét cạn mọi phân hoạch (chuỗi tăng trưởng bị chặn).

    Trả về (phân hoạch tối ưu, giá trị mục tiêu). Chỉ khả thi n <= ~12
    (Bell(12) = 4.213.597); mục tiêu cộng dồn tăng dần khi gán từng nút
    nên mỗi lá tốn O(1) amortized thay vì O(n^2)."""
    n = len(w)
    assign = [0] * n
    best_assign = list(range(n))
    best_obj = 0.0  # phân hoạch đơn lẻ luôn cho F = 0

    def rec(i: int, n_clusters: int, obj: float) -> None:
        nonlocal best_assign, best_obj
        if i == n:
            if obj > best_obj:
                best_obj = obj
                best_assign = list(assign)
            return
        for c in range(n_clusters + 1):
            delta = 0.0
            for j in range(i):
                if assign[j] == c:
                    delta += w[j][i]
            assign[i] = c
            rec(i + 1, max(n_clusters, c + 1), obj + delta)

    if n:
        rec(1, 1, 0.0)
    return _canonical(best_assign), best_obj


def pairwise_prf(labels: tuple[int, ...] | list[int],
                 assign: list[int]) -> tuple[float, float, float]:
    """Pairwise precision/recall/F1 của phân hoạch so với nhãn thật."""
    n = len(labels)
    tp = fp = fn = 0
    for i in range(n):
        for j in range(i + 1, n):
            same_true = labels[i] == labels[j]
            same_pred = assign[i] == assign[j]
            if same_pred and same_true:
                tp += 1
            elif same_pred:
                fp += 1
            elif same_true:
                fn += 1
    prec = tp / (tp + fp) if tp + fp else 1.0
    rec = tp / (tp + fn) if tp + fn else 1.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return prec, rec, f1


def n_clusters(assign: list[int]) -> int:
    return len(set(assign))


def bell_number(n: int) -> int:
    """Số phân hoạch của n phần tử (số Bell) — chi phí của oracle vét cạn."""
    bell = [1]
    for _ in range(n):
        row = [bell[-1]]
        for x in bell:
            row.append(row[-1] + x)
        bell = row
    return bell[0]
