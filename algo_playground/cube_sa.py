"""Sparse attention dùng chung danh sách key cho query lân cận (CubeSA).

Mô phỏng cơ chế của "CubeSA" (arXiv:2612.25814v1, 2026-12-16): trong DiT
đa phương thức, các query lân cận không–thời gian được gom thành một
"cube" và dùng chung một danh sách key chọn động (bởi một low-rank
indexer), thay vì chọn theo block thô hay chọn riêng từng query. Tác giả
báo DiT nhanh 1,40–1,63× và PSNR hơn dynamic block sparsity 2,7–5,7 dB
(số tác giả công bố, chưa tự tái lập). Mô phỏng này không tái lập DiT;
nó tách cơ chế ra để đo cái giá và cái lợi của việc *dùng chung*:

- Query nằm trên lưới 3D (t, h, w). Query lân cận giống nhau nhờ một
  trường chủ đề trơn theo không gian cộng nhiễu riêng từng query
  (``heterogeneity``). Key thuộc các cụm chủ đề; một số key "needle"
  chỉ khớp với một vùng nhỏ.
- Bốn cách chọn key, mọi cách đều renormalize softmax trên tập đã chọn
  và đối chiếu với full attention oracle:
  ``per_query`` (top-k riêng từng query, trần chất lượng ở cùng k),
  ``block`` (chấm điểm block key bằng key trung bình, lấy nguyên block),
  ``cube`` (một danh sách top-k dùng chung cho cả cube query, gộp điểm
  bằng mean / max / logsumexp trên các query trong cube),
  ``adaptive`` (tự thêm: chia đôi cube đệ quy khi phương sai query
  trong cube vượt ngưỡng, rồi chọn như cube).
- Indexer low-rank: điểm chọn key tính trên chiếu ngẫu nhiên r chiều
  thay vì dim đầy đủ, như low-rank indexer của CubeSA.

Ba trục chi phí được đếm tách bạch, vì kết luận đổi theo trục:
``loads_per_query`` (số key phân biệt phải nạp, chia cho số query —
danh sách dùng chung chỉ nạp một lần cho cả cube), ``pairs_per_query``
(cặp query–key thật sự tính attention, luôn bằng k), và
``indexer_per_query`` (số điểm indexer phải chấm). Ở cùng k, cube
không bao giờ thắng per-query về chất lượng; câu hỏi thật là ở cùng
*loads*, cube được k lớn hơn gấp cỡ cube lần thì có thắng không, và
khi nào query trong cube khác nhau đủ để việc dùng chung sụp.
"""

import math
import random
from dataclasses import dataclass


@dataclass
class Scene:
    grid: tuple          # (t, h, w)
    queries: list        # Q vector, thứ tự t-major rồi h, w
    positions: list      # (t, h, w) cho từng query
    keys: list           # N vector
    values: list         # N vector
    needle_keys: tuple   # chỉ số key needle (khớp một vùng nhỏ)
    scale: float         # hệ số nhân điểm q·k trước softmax
    _score_matrix: list = None  # cache điểm q·k (chưa nhân scale)
    _basis_cache: dict = None   # cache cơ sở PCA theo rank


@dataclass
class Selection:
    """Kết quả chọn key: một danh sách cho mỗi query + sổ chi phí."""

    per_query: list          # list[list[int]] chỉ số key cho từng query
    groups: list             # list[list[int]] nhóm query dùng chung danh sách
    indexer_scores: int      # tổng số điểm indexer đã chấm


@dataclass
class Report:
    rel_error: float         # ||out - full|| / ||full|| trung bình
    retained_mass: float     # khối lượng softmax full nằm trong tập chọn
    needle_recall: float     # tỉ lệ (query, needle trong top-k thật) được chọn
    loads_per_query: float   # key phân biệt nạp / query
    pairs_per_query: float   # cặp attention tính / query (= k trung bình)
    indexer_per_query: float


def _norm(v):
    n = math.sqrt(sum(x * x for x in v)) or 1.0
    return [x / n for x in v]


def _dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def make_scene(grid=(4, 8, 8), n_keys=512, dim=32, n_topics=16,
               heterogeneity=0.35, needle_count=8, scale=12.0, seed=0):
    """Lưới query 3D + key theo cụm chủ đề + key needle vùng nhỏ.

    Trường chủ đề của query là tổ hợp trơn của các sóng sin tần số thấp
    trên lưới (query lân cận giống nhau), trộn với nhiễu riêng
    ``heterogeneity``. Key là tâm chủ đề cộng nhiễu; needle là key khớp
    gần như chính xác một query cụ thể (chi tiết chỉ một vùng thấy).
    """
    rng = random.Random(seed)
    topics = [_norm([rng.gauss(0, 1) for _ in range(dim)])
              for _ in range(n_topics)]
    # Sóng trơn: mỗi chiều một vài thành phần sin theo (t, h, w).
    waves = []
    for _ in range(dim):
        waves.append([(rng.uniform(0.5, 1.5) * 2 * math.pi / max(grid[i], 1),
                       rng.uniform(0, 2 * math.pi)) for i in range(3)])
    positions, queries = [], []
    for t in range(grid[0]):
        for h in range(grid[1]):
            for w in range(grid[2]):
                pos = (t, h, w)
                field = []
                for d in range(dim):
                    s = sum(math.sin(waves[d][i][0] * pos[i] + waves[d][i][1])
                            for i in range(3))
                    field.append(s / math.sqrt(3))
                q = [field[d] + heterogeneity * rng.gauss(0, 1)
                     for d in range(dim)]
                positions.append(pos)
                queries.append(_norm(q))
    keys, values = [], []
    # Key xếp theo chủ đề: token lân cận trong chuỗi thật thường liên
    # quan nhau, nên block key là một đơn vị mạch lạc chứ không xáo trộn.
    for i in range(n_keys):
        c = topics[i * n_topics // n_keys]
        keys.append(_norm([c[d] + 0.45 * rng.gauss(0, 1) for d in range(dim)]))
        values.append([1.5 * c[d] + 0.4 * rng.gauss(0, 1) for d in range(dim)])
    needle_keys = []
    for _ in range(needle_count):
        qi = rng.randrange(len(queries))
        keys.append(_norm([queries[qi][d] + 0.05 * rng.gauss(0, 1)
                           for d in range(dim)]))
        values.append([2.0 * rng.gauss(0, 1) for _ in range(dim)])
        needle_keys.append(len(keys) - 1)
    return Scene(grid=grid, queries=queries, positions=positions,
                 keys=keys, values=values,
                 needle_keys=tuple(needle_keys), scale=scale)


def scores(scene, query):
    return [scene.scale * _dot(query, k) for k in scene.keys]


def score_matrix(scene):
    """Ma trận điểm q·k mọi cặp, tính một lần và cache trong scene."""
    if scene._score_matrix is None:
        scene._score_matrix = [[_dot(q, k) for k in scene.keys]
                               for q in scene.queries]
    return scene._score_matrix


def attention(scene, query, indices):
    """Softmax renormalize trên ``indices``; indices rỗng -> vector 0."""
    dim = len(scene.values[0])
    if not indices:
        return [0.0] * dim
    ss = [scene.scale * _dot(query, scene.keys[i]) for i in indices]
    m = max(ss)
    ws = [math.exp(s - m) for s in ss]
    tot = sum(ws)
    out = [0.0] * dim
    for w, i in zip(ws, indices):
        v = scene.values[i]
        for d in range(dim):
            out[d] += (w / tot) * v[d]
    return out


def full_attention(scene):
    all_idx = list(range(len(scene.keys)))
    return [attention(scene, q, all_idx) for q in scene.queries]


def _topk(score_list, k):
    k = max(0, min(k, len(score_list)))
    return sorted(range(len(score_list)),
                  key=lambda i: (-score_list[i], i))[:k]


def project(vec, basis):
    """Tọa độ của vec trên các vector cơ sở trực chuẩn ``basis``."""
    return [_dot(vec, b) for b in basis]


def pca_basis(vectors, rank, iters=200):
    """``rank`` hướng chính của tập vector (power iteration + deflation).

    Đây là mô hình indexer low-rank *đã học*: cơ sở khớp phân phối key
    thật, khác chiếu ngẫu nhiên mù. Xác định hoàn toàn (khởi tạo cố
    định), không dùng seed.
    """
    dim = len(vectors[0])
    cov = [[0.0] * dim for _ in range(dim)]
    for v in vectors:
        for i in range(dim):
            vi = v[i]
            row = cov[i]
            for j in range(dim):
                row[j] += vi * v[j]
    basis = []
    for r in range(min(rank, dim)):
        vec = [1.0 + 0.01 * ((i * 7 + r * 13) % 5) for i in range(dim)]
        for _ in range(iters):
            nxt = [sum(cov[i][j] * vec[j] for j in range(dim))
                   for i in range(dim)]
            for b in basis:  # deflation: bỏ thành phần đã lấy
                d = _dot(nxt, b)
                nxt = [nxt[i] - d * b[i] for i in range(dim)]
            n = math.sqrt(sum(x * x for x in nxt))
            if n == 0:
                break
            vec = [x / n for x in nxt]
        basis.append(vec)
    return basis


def _indexer_vectors(scene, rank, seed):
    """Vector query/key mà indexer nhìn thấy (rank=None: đầy đủ).

    rank cho trước: chiếu lên ``rank`` hướng chính của key (indexer
    low-rank đã học). ``seed`` giữ cho tương thích chữ ký, không dùng.
    """
    if rank is None:
        return scene.queries, scene.keys
    if scene._basis_cache is None:
        scene._basis_cache = {}
    if rank not in scene._basis_cache:
        scene._basis_cache[rank] = pca_basis(scene.keys, rank)
    basis = scene._basis_cache[rank]
    return ([project(q, basis) for q in scene.queries],
            [project(k, basis) for k in scene.keys])


def select_per_query(scene, k, rank=None, seed=0):
    if rank is None:
        per = [_topk(row, k) for row in score_matrix(scene)]
        groups = [[i] for i in range(len(scene.queries))]
        return Selection(per, groups, len(per) * len(scene.keys))
    qs, ks = _indexer_vectors(scene, rank, seed)
    per = [_topk([_dot(q, key) for key in ks], k) for q in qs]
    groups = [[i] for i in range(len(qs))]
    return Selection(per, groups, len(qs) * len(ks))


def select_block(scene, k, block_size=16, rank=None, seed=0):
    """Chấm block key bằng key trung bình, lấy nguyên block tới khi đủ k."""
    qs, ks = _indexer_vectors(scene, rank, seed)
    blocks = [list(range(i, min(i + block_size, len(ks))))
              for i in range(0, len(ks), block_size)]
    means = []
    for b in blocks:
        dim = len(ks[0])
        means.append([sum(ks[i][d] for i in b) / len(b) for d in range(dim)])
    per = []
    for q in qs:
        order = sorted(range(len(blocks)),
                       key=lambda bi: (-_dot(q, means[bi]), bi))
        chosen = []
        for bi in order:
            if len(chosen) >= k:
                break
            chosen.extend(blocks[bi])
        per.append(sorted(chosen))
    groups = [[i] for i in range(len(qs))]
    return Selection(per, groups, len(qs) * len(blocks))


def cube_groups(grid, cube):
    """Chia lưới thành cube (ct, ch, cw); biên lẻ tạo cube nhỏ hơn."""
    groups = {}
    for t in range(grid[0]):
        for h in range(grid[1]):
            for w in range(grid[2]):
                key = (t // cube[0], h // cube[1], w // cube[2])
                idx = (t * grid[1] + h) * grid[2] + w
                groups.setdefault(key, []).append(idx)
    return [groups[k] for k in sorted(groups)]


def _aggregate(group_scores, agg):
    """Gộp điểm của các query trong nhóm thành một điểm cho mỗi key."""
    n = len(group_scores[0])
    if agg == "mean":
        return [sum(s[i] for s in group_scores) / len(group_scores)
                for i in range(n)]
    if agg == "max":
        return [max(s[i] for s in group_scores) for i in range(n)]
    if agg == "logsumexp":
        out = []
        for i in range(n):
            col = [s[i] for s in group_scores]
            m = max(col)
            out.append(m + math.log(sum(math.exp(c - m) for c in col)))
        return out
    raise ValueError(f"agg không biết: {agg!r}")


def _select_groups(scene, groups, k, agg, rank, seed):
    if rank is None:
        mat = score_matrix(scene)
        per = [None] * len(scene.queries)
        for group in groups:
            chosen = _topk(_aggregate([mat[qi] for qi in group], agg), k)
            for qi in group:
                per[qi] = list(chosen)
        return Selection(per, groups, len(groups) * len(scene.keys))
    qs, ks = _indexer_vectors(scene, rank, seed)
    per = [None] * len(qs)
    indexer = 0
    for group in groups:
        group_scores = [[_dot(qs[qi], key) for key in ks] for qi in group]
        indexer += len(ks)  # một lượt chấm cho cả nhóm
        chosen = _topk(_aggregate(group_scores, agg), k)
        for qi in group:
            per[qi] = list(chosen)
    return Selection(per, groups, indexer)


def select_cube(scene, k, cube=(2, 2, 2), agg="mean", rank=None, seed=0):
    return _select_groups(scene, cube_groups(scene.grid, cube), k, agg,
                          rank, seed)


def _variance(scene, group):
    dim = len(scene.queries[0])
    mean = [sum(scene.queries[qi][d] for qi in group) / len(group)
            for d in range(dim)]
    return sum(sum((scene.queries[qi][d] - mean[d]) ** 2 for d in range(dim))
               for qi in group) / len(group)


def adaptive_groups(scene, cube, var_threshold):
    """Chia đôi đệ quy cube nào có phương sai query vượt ngưỡng.

    Chia dọc trục dài nhất của hộp bao; dừng khi nhóm một query hoặc
    phương sai dưới ngưỡng. Ngưỡng vô cực = cube cố định, ngưỡng âm =
    tách tới từng query (per-query).
    """
    pos = scene.positions

    def split(group):
        if len(group) <= 1 or _variance(scene, group) <= var_threshold:
            return [group]
        spans = []
        for axis in range(3):
            vals = [pos[qi][axis] for qi in group]
            spans.append(max(vals) - min(vals))
        axis = max(range(3), key=lambda a: spans[a])
        if spans[axis] == 0:
            return [group]
        vals = sorted({pos[qi][axis] for qi in group})
        mid = vals[len(vals) // 2]
        left = [qi for qi in group if pos[qi][axis] < mid]
        right = [qi for qi in group if pos[qi][axis] >= mid]
        if not left or not right:
            return [group]
        return split(left) + split(right)

    groups = []
    for g in cube_groups(scene.grid, cube):
        groups.extend(split(g))
    return groups


def select_adaptive(scene, k, cube=(2, 4, 4), var_threshold=0.2,
                    agg="mean", rank=None, seed=0):
    groups = adaptive_groups(scene, cube, var_threshold)
    return _select_groups(scene, groups, k, agg, rank, seed)


def evaluate(scene, selection, full=None, needle_topk=16):
    """Đo sai số/khối lượng giữ/needle recall + ba trục chi phí."""
    if full is None:
        full = full_attention(scene)
    q_count = len(scene.queries)
    rel_err = mass = 0.0
    needle_hit = needle_tot = 0
    mat = score_matrix(scene)
    dim = len(scene.values[0])
    for qi, q in enumerate(scene.queries):
        chosen = selection.per_query[qi]
        if chosen:
            ss_chosen = [scene.scale * mat[qi][i] for i in chosen]
            m_chosen = max(ss_chosen)
            ws_chosen = [math.exp(x - m_chosen) for x in ss_chosen]
            tot_chosen = sum(ws_chosen)
            out = [0.0] * dim
            for w, i in zip(ws_chosen, chosen):
                v = scene.values[i]
                for d in range(dim):
                    out[d] += (w / tot_chosen) * v[d]
        else:
            out = [0.0] * dim
        num = math.sqrt(sum((a - b) ** 2 for a, b in zip(out, full[qi])))
        den = math.sqrt(sum(a * a for a in full[qi])) or 1.0
        rel_err += num / den
        ss = [scene.scale * x for x in mat[qi]]
        m = max(ss)
        ws = [math.exp(s - m) for s in ss]
        tot = sum(ws)
        mass += sum(ws[i] for i in chosen) / tot
        true_top = set(_topk(ss, needle_topk))
        for nk in scene.needle_keys:
            if nk in true_top:
                needle_tot += 1
                if nk in chosen:
                    needle_hit += 1
    loads = 0
    for group in selection.groups:
        distinct = set()
        for qi in group:
            distinct.update(selection.per_query[qi])
        loads += len(distinct)
    pairs = sum(len(c) for c in selection.per_query)
    return Report(
        rel_error=rel_err / q_count,
        retained_mass=mass / q_count,
        needle_recall=(needle_hit / needle_tot) if needle_tot else 1.0,
        loads_per_query=loads / q_count,
        pairs_per_query=pairs / q_count,
        indexer_per_query=selection.indexer_scores / q_count,
    )
