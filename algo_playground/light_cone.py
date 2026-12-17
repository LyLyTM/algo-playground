"""Light-Cone Monte Carlo: chỉnh sửa cục bộ song song trên cache truyền
thông điệp, ngưỡng giao thoa 2L và readout phi tuyến tuần tự
(mô phỏng arXiv:2612.26150).

Bối cảnh: "Light-Cone Monte Carlo" (arXiv:2612.26150v1, nộp
2026-12-16). Metropolis sampling với mạng truyền thông điệp (message
passing) trên đồ thị cố định: nhiều chỉnh sửa cục bộ được đánh giá
song song, đặc trưng trung gian (cache) được giữ qua các bước chấp
nhận/từ chối. Mạng L lớp, mỗi lớp truyền một hop, nên một chỉnh sửa
chỉ chạm tới hình nón ánh sáng (light cone) bán kính L; các chỉnh sửa
cách nhau hơn 2L hop có nón rời nhau, dùng chung một snapshot cache
không giao thoa, và commit bất kỳ tập con nào được chấp nhận cũng khôi
phục đúng cache của forward mới. Chỉ kiểm tra chấp nhận với readout
phi tuyến trên pooled summary phải làm tuần tự. Tác giả báo chênh lệch
năng lượng double-precision <= 3e-9 eV trên bảy thế tương tác nguyên tử
và hợp kim 128.000 nguyên tử thời gian/trial giảm 3,2-8,8x so tính lại
cục bộ đã tối ưu (số liệu tác giả công bố, chưa tự tái lập).

Mô hình đồ chơi giữ đúng ba cơ chế và cái giá ẩn của chúng:

- Đồ thị đường/chu trình/lưới, đặc trưng vô hướng ``x[i]``, mạng truyền
  thông điệp L lớp ``h_{l+1}[i] = act(a*h_l[i] + b*mean_{j~i} h_l[j]
  + bias)`` với ``act = tanh`` (phi tuyến) hoặc identity (tuyến tính,
  đối chứng chồng chập). Cache = mọi lớp 0..L. Chỉnh sửa một nút chỉ
  đổi lớp l trong bóng bán kính l quanh nút, nên đánh giá một chỉnh
  sửa tốn ``sum_l |B_l|`` node-layer thay vì ``(L+1)*n`` của forward
  đầy đủ; trên chu trình đủ lớn đó là ``(L+1)^2``.
- Đánh giá song song từ cùng snapshot + merge patch ghi đè (overwrite):
  chính xác tuyệt đối với mọi tập con được chấp nhận khi khoảng cách
  từng cặp > 2L (nón lớp cuối rời nhau), và sai ngay khi khoảng cách
  <= 2L vì nút giữa bị hai chỉnh sửa cùng chạm mà mỗi patch tính như
  chỉnh sửa kia không tồn tại. Merge cộng delta (delta-merge) cứu
  được mọi khoảng cách khi mạng tuyến tính (chồng chập) nhưng không
  cứu được mạng phi tuyến. Nới ngưỡng khoảng cách để tăng song song
  là đổi tính chính xác lấy độ song song, và cache sai còn tích lũy
  qua các vòng commit không refresh.
- Readout năng lượng ``E(S) = -S + kappa*S^2/2`` trên pooled summary
  ``S = sum_i h_L[i]``: delta năng lượng của các chỉnh sửa rời nhau
  KHÔNG cộng tính khi kappa != 0 (số hạng chéo đúng ``kappa*d1*d2``),
  nên chấp nhận độc lập từng chỉnh sửa theo delta tính từ trạng thái
  đầu làm lệch phân phối dừng khỏi Boltzmann, trong khi chấp nhận
  tuần tự cập nhật S từng bước (O(1) mỗi chỉnh sửa, vì delta summary
  của nón rời nhau không đổi) giữ đúng detailed balance từng bước con.
  Song song nằm ở đánh giá nón; quyết định chấp nhận vẫn là một chuỗi
  vô hướng tuần tự -- nút thắt Amdahl của phương pháp.
- Kế toán chi phí tách bạch work/depth: batch không giảm tổng work so
  với tính lại cục bộ tuần tự (mỗi đề xuất vẫn tốn một nón, kể cả đề
  xuất bị từ chối), chỉ giảm depth tối đa ``B_max ~ n/(2L+1)`` lần do
  ràng buộc khoảng cách; quét hết mọi nút một lượt cần ``2L+1`` batch
  lệch offset.

Giới hạn ghi rõ: đặc trưng vô hướng và trọng số dùng chung mọi lớp thay
vì mạng nguyên tử thật; năng lượng là readout toàn cục một summary vô
hướng (hệ thật có readout phi tuyến trên pooled summary tương tự);
merge ghi đè là mô hình hóa cách commit patch, không phải cài đặt của
tác giả. Khẳng định của mô phỏng là cơ chế: ngưỡng 2L sắc ở đâu, cái
giá của việc nới ngưỡng, vì sao chấp nhận phải tuần tự dù đánh giá
song song, và batching mua depth chứ không mua work.
"""

from __future__ import annotations

import math
import random
from collections import deque
from dataclasses import dataclass, field


# ----------------------------------------------------------------------
# Đồ thị
# ----------------------------------------------------------------------

Adjacency = tuple[tuple[int, ...], ...]


def path_graph(n: int) -> Adjacency:
    if n < 1:
        raise ValueError("n >= 1")
    return tuple(
        tuple(j for j in (i - 1, i + 1) if 0 <= j < n) for i in range(n)
    )


def cycle_graph(n: int) -> Adjacency:
    if n < 3:
        raise ValueError("n >= 3")
    return tuple(tuple(sorted({(i - 1) % n, (i + 1) % n})) for i in range(n))


def grid_graph(rows: int, cols: int) -> Adjacency:
    if rows < 1 or cols < 1:
        raise ValueError("rows, cols >= 1")
    adj = []
    for r in range(rows):
        for c in range(cols):
            nbrs = []
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                rr, cc = r + dr, c + dc
                if 0 <= rr < rows and 0 <= cc < cols:
                    nbrs.append(rr * cols + cc)
            adj.append(tuple(nbrs))
    return tuple(adj)


def distances(adj: Adjacency, source: int) -> list[int]:
    """Khoảng cách BFS từ source tới mọi nút (-1 nếu không tới được)."""
    dist = [-1] * len(adj)
    dist[source] = 0
    queue = deque([source])
    while queue:
        u = queue.popleft()
        for v in adj[u]:
            if dist[v] < 0:
                dist[v] = dist[u] + 1
                queue.append(v)
    return dist


def ball(adj: Adjacency, center: int, radius: int) -> tuple[int, ...]:
    dist = distances(adj, center)
    return tuple(i for i, d in enumerate(dist) if 0 <= d <= radius)


def min_pairwise_distance(adj: Adjacency, nodes: list[int]) -> int:
    """Khoảng cách nhỏ nhất giữa hai nút phân biệt trong danh sách."""
    if len(nodes) < 2:
        return math.inf  # type: ignore[return-value]
    best = math.inf
    for i, u in enumerate(nodes):
        dist = distances(adj, u)
        for v in nodes[i + 1:]:
            if dist[v] >= 0:
                best = min(best, dist[v])
    return int(best)


def spaced_sites(n: int, spacing: int, offset: int = 0) -> list[int]:
    """Các nút trên chu trình n cách nhau đúng ``spacing`` từ offset.

    Dùng để dựng batch đề xuất: spacing >= 2L+1 là điều kiện nón rời
    nhau (kể cả vòng qua biên chu trình khi n chia hết cho spacing).
    """
    if spacing < 1:
        raise ValueError("spacing >= 1")
    return list(range(offset % spacing, n, spacing))


def max_batch_cycle(n: int, layers: int) -> int:
    """Số chỉnh sửa tối đa trên chu trình n với khoảng cách > 2L từng cặp."""
    return n // (2 * layers + 1)


# ----------------------------------------------------------------------
# Mạng truyền thông điệp + cache
# ----------------------------------------------------------------------


@dataclass(frozen=True)
class MPParams:
    layers: int = 2
    self_w: float = 0.6
    neigh_w: float = 0.8
    bias: float = 0.05
    nonlinear: bool = True
    kappa: float = 0.02  # độ cong readout E(S) = -S + kappa*S^2/2

    def act(self, z: float) -> float:
        return math.tanh(z) if self.nonlinear else z


Cache = list[list[float]]


def forward(adj: Adjacency, x: list[float], params: MPParams) -> Cache:
    """Forward đầy đủ, trả cache mọi lớp 0..L (oracle)."""
    if len(x) != len(adj):
        raise ValueError("x phải dài bằng số nút")
    cache: Cache = [[params.act(v) for v in x]]
    for _ in range(params.layers):
        prev = cache[-1]
        layer = []
        for i, nbrs in enumerate(adj):
            mean = sum(prev[j] for j in nbrs) / len(nbrs) if nbrs else 0.0
            layer.append(params.act(
                params.self_w * prev[i] + params.neigh_w * mean + params.bias
            ))
        cache.append(layer)
    return cache


def summary(cache: Cache) -> float:
    return sum(cache[-1])


def readout_energy(s: float, kappa: float) -> float:
    return -s + 0.5 * kappa * s * s


def energy(cache: Cache, params: MPParams) -> float:
    return readout_energy(summary(cache), params.kappa)


def cache_error(a: Cache, b: Cache) -> float:
    """Sai số tuyệt đối lớn nhất giữa hai cache cùng hình dạng."""
    return max(
        (abs(u - v) for la, lb in zip(a, b) for u, v in zip(la, lb)),
        default=0.0,
    )


def full_cost(n: int, layers: int) -> int:
    """Node-layer của forward đầy đủ (kể cả lớp nhúng 0)."""
    return (layers + 1) * n


def cone_cost(adj: Adjacency, node: int, layers: int) -> int:
    """Node-layer phải tính lại cho một chỉnh sửa tại ``node``."""
    dist = distances(adj, node)
    return sum(
        1 for d in dist for layer in range(layers + 1) if 0 <= d <= layer
    )


# ----------------------------------------------------------------------
# Đánh giá chỉnh sửa cục bộ từ snapshot + merge patch
# ----------------------------------------------------------------------


@dataclass
class EditEval:
    node: int
    new_value: float
    patch: dict[tuple[int, int], float]  # (lớp, nút) -> giá trị mới
    delta_summary: float
    cost: int  # node-layer đã tính (kể cả khi bị từ chối)


def evaluate_edit(
    adj: Adjacency,
    cache: Cache,
    node: int,
    new_value: float,
    params: MPParams,
) -> EditEval:
    """Đánh giá một chỉnh sửa chỉ trong nón của nó, từ snapshot cache.

    Lớp l chỉ tính lại các nút trong bóng bán kính l; giá trị lớp l-1
    ngoài bóng lấy nguyên từ snapshot (chỉnh sửa chưa lan tới đó).
    """
    dist = distances(adj, node)
    patch: dict[tuple[int, int], float] = {(0, node): params.act(new_value)}
    for layer in range(1, params.layers + 1):
        for i, d in enumerate(dist):
            if not (0 <= d <= layer):
                continue
            prev_self = patch.get((layer - 1, i), cache[layer - 1][i])
            nbrs = adj[i]
            if nbrs:
                mean = sum(
                    patch.get((layer - 1, j), cache[layer - 1][j])
                    for j in nbrs
                ) / len(nbrs)
            else:
                mean = 0.0
            patch[(layer, i)] = params.act(
                params.self_w * prev_self + params.neigh_w * mean + params.bias
            )
    delta_summary = sum(
        value - cache[params.layers][i]
        for (layer, i), value in patch.items()
        if layer == params.layers
    )
    return EditEval(
        node=node,
        new_value=new_value,
        patch=patch,
        delta_summary=delta_summary,
        cost=len(patch),
    )


def merge_patches(
    cache: Cache,
    evals: list[EditEval],
    mode: str = "overwrite",
) -> Cache:
    """Commit các patch đã chấp nhận lên bản sao cache.

    ``overwrite``: ghi đè theo thứ tự (patch sau thắng chỗ chồng lấn).
    ``delta``: cộng hiệu patch-snapshot (chồng chập, đúng khi tuyến tính).
    """
    if mode not in ("overwrite", "delta"):
        raise ValueError("mode phải là 'overwrite' hoặc 'delta'")
    merged = [list(layer) for layer in cache]
    for ev in evals:
        for (layer, i), value in ev.patch.items():
            if mode == "overwrite":
                merged[layer][i] = value
            else:
                merged[layer][i] += value - cache[layer][i]
    return merged


@dataclass
class BatchResult:
    new_x: list[float]
    new_cache: Cache
    evals: list[EditEval]
    accepted: list[int]  # chỉ số vào danh sách edits
    eval_cost: int  # node-layer đánh giá mọi đề xuất (kể cả bị từ chối)
    write_cost: int  # ô cache ghi khi commit các đề xuất được chấp nhận


def commit_batch(
    adj: Adjacency,
    x: list[float],
    cache: Cache,
    edits: list[tuple[int, float]],
    accepted: list[int],
    params: MPParams,
    merge_mode: str = "overwrite",
) -> BatchResult:
    """Đánh giá song song mọi đề xuất từ snapshot, commit tập con chấp nhận."""
    evals = [evaluate_edit(adj, cache, node, value, params)
             for node, value in edits]
    chosen = [evals[i] for i in accepted]
    new_x = list(x)
    for ev in chosen:
        new_x[ev.node] = ev.new_value
    return BatchResult(
        new_x=new_x,
        new_cache=merge_patches(cache, chosen, merge_mode),
        evals=evals,
        accepted=list(accepted),
        eval_cost=sum(ev.cost for ev in evals),
        write_cost=sum(len(ev.patch) for ev in chosen),
    )


# ----------------------------------------------------------------------
# Chấp nhận Metropolis: tuần tự trên summary vs độc lập từng đề xuất
# ----------------------------------------------------------------------


def accept_prob(delta_energy: float, beta: float) -> float:
    if delta_energy <= 0.0:
        return 1.0
    return math.exp(-beta * delta_energy)


@dataclass
class AcceptResult:
    accepted: list[int]
    final_summary: float
    final_energy: float


def decide_acceptance(
    delta_summaries: list[float],
    start_summary: float,
    kappa: float,
    beta: float,
    uniforms: list[float],
    mode: str = "sequential",
) -> AcceptResult:
    """Quyết định chấp nhận một batch đề xuất đã đánh giá song song.

    ``sequential``: xét từng đề xuất, delta năng lượng tính trên summary
    hiện tại (đã gồm các đề xuất chấp nhận trước) -- mỗi bước con là
    Metropolis đúng, với điều kiện delta_summary của đề xuất không đổi
    bởi các đề xuất trước (nón rời nhau, khoảng cách > 2L).
    ``independent``: mọi delta năng lượng tính từ summary ban đầu rồi
    chấp nhận độc lập -- tiện song song nhưng sai phân phối dừng khi
    readout phi tuyến (kappa != 0).
    ``joint``: một quyết định cho cả batch theo delta năng lượng chung.
    """
    needed = 1 if mode == "joint" else len(delta_summaries)
    if len(uniforms) < needed:
        raise ValueError("thiếu uniform cho quyết định chấp nhận")
    s = start_summary
    accepted: list[int] = []
    if mode == "joint":
        total = sum(delta_summaries)
        d_e = readout_energy(s + total, kappa) - readout_energy(s, kappa)
        if uniforms and uniforms[0] < accept_prob(d_e, beta):
            accepted = list(range(len(delta_summaries)))
            s += total
    elif mode in ("sequential", "independent"):
        for i, d in enumerate(delta_summaries):
            base = s if mode == "sequential" else start_summary
            d_e = readout_energy(base + d, kappa) - readout_energy(base, kappa)
            if uniforms[i] < accept_prob(d_e, beta):
                accepted.append(i)
                s += d
    else:
        raise ValueError("mode phải là 'sequential', 'independent' hoặc 'joint'")
    return AcceptResult(
        accepted=accepted,
        final_summary=s,
        final_energy=readout_energy(s, kappa),
    )


def cross_term(delta1: float, delta2: float, kappa: float) -> float:
    """Phần không cộng tính của delta năng lượng hai chỉnh sửa rời nhau.

    E(S+d1+d2)-E(S) - [(E(S+d1)-E(S)) + (E(S+d2)-E(S))] = kappa*d1*d2.
    """
    return kappa * delta1 * delta2


# ----------------------------------------------------------------------
# Phân phối dừng chính xác trên chu trình spin nhỏ (liệt kê trạng thái)
# ----------------------------------------------------------------------


@dataclass
class StationaryReport:
    mode: str
    tv_distance: float  # khoảng cách biến thiên toàn phần tới Boltzmann
    mean_energy: float
    boltzmann_mean_energy: float
    max_prob_ratio: float  # max pi_dừng / pi_Boltzmann


def stationary_report(
    n: int,
    spacing: int,
    params: MPParams,
    beta: float,
    mode: str = "sequential",
    iterations: int = 400,
) -> StationaryReport:
    """Phân phối dừng của batch lật spin cách nhau ``spacing`` trên chu trình n.

    Mỗi vòng chọn đều một offset trong ``spacing`` offset (xoay batch
    để mọi nút đều được đề xuất -- batch cố định đóng băng các spin
    ngoài batch và chuỗi không ergodic), đánh giá song song từ
    snapshot, quyết định theo ``mode``. Liệt kê 2^n trạng thái, lặp
    lũy thừa ma trận chuyển thưa và so với Boltzmann exp(-beta*E).
    Cần ``spacing > 2L`` (nón rời nhau, delta summary từng đề xuất
    đúng dưới mọi tập con chấp nhận) và ``n`` chia hết cho spacing để
    khoảng cách vòng qua biên cũng đúng spacing.
    """
    if n > 14:
        raise ValueError("liệt kê trạng thái chỉ cho n <= 14")
    if spacing <= 2 * params.layers:
        raise ValueError("spacing phải > 2L")
    if n % spacing:
        raise ValueError("n phải chia hết cho spacing")
    adj = cycle_graph(n)
    batches = [spaced_sites(n, spacing, offset) for offset in range(spacing)]
    states = [
        [1.0 if (mask >> i) & 1 else -1.0 for i in range(n)]
        for mask in range(1 << n)
    ]
    summaries = []
    deltas = []  # deltas[mask][site]: delta summary khi lật site
    for x in states:
        cache = forward(adj, x, params)
        summaries.append(summary(cache))
        deltas.append({
            site: evaluate_edit(adj, cache, site, -x[site], params).delta_summary
            for batch in batches for site in batch
        })
    energies = [readout_energy(s, params.kappa) for s in summaries]
    weights = [math.exp(-beta * e) for e in energies]
    z = sum(weights)
    boltzmann = [w / z for w in weights]

    # Xác suất chấp nhận từng tập con của một batch, theo mode.
    def subset_probs(mask: int, sites: list[int]) -> list[tuple[int, float]]:
        s0 = summaries[mask]
        ds = [deltas[mask][site] for site in sites]
        out = []
        for sub in range(1 << len(sites)):
            chosen = [k for k in range(len(sites)) if (sub >> k) & 1]
            if mode == "joint":
                total = sum(ds)
                p_all = accept_prob(
                    readout_energy(s0 + total, params.kappa)
                    - readout_energy(s0, params.kappa), beta)
                prob = p_all if sub == (1 << len(sites)) - 1 else 1.0 - p_all
                if sub not in (0, (1 << len(sites)) - 1):
                    prob = 0.0
            elif mode == "independent":
                prob = 1.0
                for k in range(len(sites)):
                    p_k = accept_prob(
                        readout_energy(s0 + ds[k], params.kappa)
                        - readout_energy(s0, params.kappa), beta)
                    prob *= p_k if k in chosen else 1.0 - p_k
            elif mode == "sequential":
                # Tích xác suất từng bước con, summary cập nhật dần;
                # thứ tự sites cố định như decide_acceptance.
                prob = 1.0
                s = s0
                for k in range(len(sites)):
                    p_k = accept_prob(
                        readout_energy(s + ds[k], params.kappa)
                        - readout_energy(s, params.kappa), beta)
                    if k in chosen:
                        prob *= p_k
                        s += ds[k]
                    else:
                        prob *= 1.0 - p_k
            else:
                raise ValueError("mode không hợp lệ")
            if prob > 0.0:
                target = mask
                for k in chosen:
                    target ^= 1 << sites[k]
                out.append((target, prob))
        return out

    transitions = []
    for mask in range(1 << n):
        aggregated: dict[int, float] = {}
        for sites in batches:
            for target, prob in subset_probs(mask, sites):
                aggregated[target] = aggregated.get(target, 0.0) + prob / spacing
        transitions.append(sorted(aggregated.items()))
    dist = [1.0 / (1 << n)] * (1 << n)
    for _ in range(iterations):
        nxt = [0.0] * (1 << n)
        for mask, row in enumerate(transitions):
            if dist[mask] == 0.0:
                continue
            for target, prob in row:
                nxt[target] += dist[mask] * prob
        dist = nxt
    tv = 0.5 * sum(abs(a - b) for a, b in zip(dist, boltzmann))
    return StationaryReport(
        mode=mode,
        tv_distance=tv,
        mean_energy=sum(p * e for p, e in zip(dist, energies)),
        boltzmann_mean_energy=sum(p * e for p, e in zip(boltzmann, energies)),
        max_prob_ratio=max(a / b for a, b in zip(dist, boltzmann) if b > 0),
    )


# ----------------------------------------------------------------------
# Chuỗi Metropolis trên chu trình: batch nón vs từng nút vs forward đầy đủ
# ----------------------------------------------------------------------


@dataclass
class ChainReport:
    mode: str
    proposals: int
    accepted: int
    eval_work: int  # tổng node-layer đánh giá
    depth: int  # node-layer trên đường tới hạn (song song trong batch)
    readout_steps: int  # bước vô hướng tuần tự của quyết định chấp nhận
    mean_energy: float  # năng lượng theo cache duy trì (chuỗi "tin" vào)
    mean_true_energy: float  # năng lượng forward đầy đủ thật (chẩn đoán)
    final_cache_error: float  # cache duy trì vs forward đầy đủ cuối chuỗi
    max_cache_error: float  # lỗi cache lớn nhất sau một batch, trước refresh


def run_chain(
    n: int,
    params: MPParams,
    beta: float,
    sweeps: int,
    mode: str = "light_cone",
    seed: int = 0,
    spacing: int | None = None,
    refresh_every: int | None = None,
) -> ChainReport:
    """Chuỗi lật spin trên chu trình n, ``sweeps`` lượt quét mọi nút.

    ``light_cone``: mỗi lượt quét gồm ``spacing`` batch lệch offset,
    mỗi batch đánh giá song song các nón rời nhau rồi chấp nhận tuần
    tự trên summary; cache duy trì bằng merge patch, không forward lại
    (trừ refresh định kỳ nếu đặt). ``sequential_local``: từng đề xuất
    một, vẫn chỉ tính nón -- cùng work, depth gấp B lần. ``full``:
    forward đầy đủ cho mỗi đề xuất. ``spacing`` mặc định 2L+1 (nón rời
    nhau, chính xác); spacing nhỏ hơn là nới ngưỡng: song song hơn
    nhưng cache merge sai và lỗi tích lũy tới lần refresh. Cần ``n``
    chia hết cho ``spacing``: nếu không, hai site đầu/cuối batch vòng
    qua biên chu trình lại gần nhau hơn spacing và giao thoa lặng lẽ.
    Lỗi cache/năng lượng thật đo bằng forward đầy đủ chẩn đoán sau mỗi
    batch, không tính vào work/depth của thuật toán.
    """
    if mode not in ("light_cone", "sequential_local", "full"):
        raise ValueError("mode không hợp lệ")
    adj = cycle_graph(n)
    spacing = spacing or (2 * params.layers + 1)
    if n % spacing:
        raise ValueError("n phải chia hết cho spacing")
    rng = random.Random(seed)
    x = [1.0 if rng.random() < 0.5 else -1.0 for _ in range(n)]
    cache = forward(adj, x, params)
    proposals = accepted = eval_work = depth = readout_steps = 0
    energy_sum = true_energy_sum = 0.0
    energy_count = 0
    max_cache_error = 0.0
    batch_no = 0
    for _ in range(sweeps):
        for offset in range(spacing):
            sites = spaced_sites(n, spacing, offset)
            if not sites:
                continue
            batch_no += 1
            if mode == "full":
                for site in sites:
                    trial = list(x)
                    trial[site] = -trial[site]
                    trial_cache = forward(adj, trial, params)
                    d_e = energy(trial_cache, params) - energy(cache, params)
                    proposals += 1
                    eval_work += full_cost(n, params.layers)
                    depth += params.layers + 1  # bước lớp, nút trong lớp song song
                    readout_steps += 1
                    if rng.random() < accept_prob(d_e, beta):
                        x, cache = trial, trial_cache
                        accepted += 1
            elif mode == "sequential_local":
                for site in sites:
                    ev = evaluate_edit(adj, cache, site, -x[site], params)
                    s0 = summary(cache)
                    d_e = (readout_energy(s0 + ev.delta_summary, params.kappa)
                           - readout_energy(s0, params.kappa))
                    proposals += 1
                    eval_work += ev.cost
                    depth += params.layers + 1
                    readout_steps += 1
                    if rng.random() < accept_prob(d_e, beta):
                        cache = merge_patches(cache, [ev])
                        x[site] = -x[site]
                        accepted += 1
            else:  # light_cone
                edits = [(site, -x[site]) for site in sites]
                evals = [evaluate_edit(adj, cache, node, value, params)
                         for node, value in edits]
                decision = decide_acceptance(
                    [ev.delta_summary for ev in evals],
                    summary(cache), params.kappa, beta,
                    [rng.random() for _ in evals], mode="sequential",
                )
                proposals += len(evals)
                eval_work += sum(ev.cost for ev in evals)
                depth += params.layers + 1  # mọi nón song song, lớp tuần tự
                readout_steps += len(evals)
                chosen = [evals[i] for i in decision.accepted]
                if chosen:
                    cache = merge_patches(cache, chosen)
                    for ev in chosen:
                        x[ev.node] = ev.new_value
                    accepted += len(chosen)
            true_cache = forward(adj, x, params)  # chẩn đoán, không tính phí
            max_cache_error = max(max_cache_error,
                                  cache_error(cache, true_cache))
            energy_sum += energy(cache, params)
            true_energy_sum += energy(true_cache, params)
            energy_count += 1
            if refresh_every and batch_no % refresh_every == 0:
                cache = true_cache
                eval_work += full_cost(n, params.layers)
                depth += params.layers + 1
    return ChainReport(
        mode=mode,
        proposals=proposals,
        accepted=accepted,
        eval_work=eval_work,
        depth=depth,
        readout_steps=readout_steps,
        mean_energy=energy_sum / max(energy_count, 1),
        mean_true_energy=true_energy_sum / max(energy_count, 1),
        final_cache_error=cache_error(cache, forward(adj, x, params)),
        max_cache_error=max_cache_error,
    )


def sweep_costs(n: int, layers: int) -> dict[str, int]:
    """Kế toán một lượt quét mọi nút trên chu trình đủ lớn (nón không chạm biên).

    Work bằng nhau cho light_cone và sequential_local (batching không
    giảm work); depth (bước lớp trên đường tới hạn, nút trong một lớp
    song song không giới hạn) chênh đúng cỡ batch tối đa. Forward đầy
    đủ mỗi đề xuất đắt hơn theo work; depth của nó bằng sequential_local
    vì mỗi forward cũng chỉ L+1 bước lớp -- cái đắt của forward đầy đủ
    là work, không phải depth.
    """
    cone = (layers + 1) ** 2
    batch = max_batch_cycle(n, layers)
    return {
        "cone_cost": cone,
        "full_cost": full_cost(n, layers),
        "batch_size": batch,
        "batches_per_sweep": 2 * layers + 1,
        "work_local": n * cone,
        "work_full": n * full_cost(n, layers),
        "depth_light_cone": (2 * layers + 1) * (layers + 1),
        "depth_sequential_local": n * (layers + 1),
        "readout_steps": n,
    }


def sweep_time(n: int, layers: int, processors: int, mode: str) -> int:
    """Thời gian một lượt quét với P bộ xử lý, đơn vị node-layer.

    Mỗi lớp là một rào đồng bộ: thời gian một lớp = ceil(bề rộng / P).
    Một nón đơn lẻ bề rộng tối đa 2L+1 nên sequential_local không dùng
    hết P lớn; batch B nón bề rộng B*(2l+1) ở lớp l nên light_cone
    dùng được P tới cỡ B*(2L+1). P=1 hai mode bằng nhau đúng bằng work.
    Giả định n chia hết cho 2L+1 để mọi batch cùng cỡ B = n/(2L+1).
    """
    if processors < 1:
        raise ValueError("processors >= 1")
    spacing = 2 * layers + 1
    if n % spacing:
        raise ValueError("n phải chia hết cho 2L+1")
    batch = n // spacing
    ball_sizes = [min(n, 2 * layer + 1) for layer in range(layers + 1)]
    if mode == "light_cone":
        return spacing * sum(
            math.ceil(batch * size / processors) for size in ball_sizes
        )
    if mode == "sequential_local":
        return n * sum(math.ceil(size / processors) for size in ball_sizes)
    if mode == "full":
        return n * (layers + 1) * math.ceil(n / processors)
    raise ValueError("mode không hợp lệ")
