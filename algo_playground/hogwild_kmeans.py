"""Hogwild Hartigan k-means: chuyển từng mẫu, nhưng song song theo mini-batch.

Mô phỏng cơ chế của "Hogwild Hartigan k-means" (arXiv:2612.24756v1,
2026-12-15): Lloyd (gán mỗi điểm vào tâm gần nhất, rồi tính lại tâm) có thể
kẹt ngay ở phân hoạch khởi tạo khi chiều cao và nhiễu lớn — mọi điểm đều
đã ở cụm có tâm gần nhất, nhưng chuyển một điểm vẫn giảm SSE vì tâm của cả
hai cụm đều dịch theo. Hartigan (1975) xét đúng điều đó: chuyển từng mẫu
một, chỉ khi SSE giảm thật (delta tính dạng đóng từ kích thước cụm và
khoảng cách tới hai tâm). Cái giá là Hartigan tuần tự theo bản chất: quyết
định cho mẫu sau phụ thuộc cập nhật của mẫu trước.

Hogwild nới lỏng đúng chỗ đó: chia mẫu thành mini-batch, mọi mẫu trong
batch quyết định dựa trên cùng một ảnh chụp (snapshot) tâm/kích thước cụm
ở đầu batch, rồi áp dụng mọi nước chuyển cùng lúc. Batch=1 thoái hóa thành
Hartigan chính xác; batch lớn quyết định trên thông tin cũ (stale) nên hai
mẫu có thể cùng "sửa" một vấn đề mà một mẫu đã sửa xong — SSE không còn
đơn điệu, thậm chí dao động chu trình. Đổi lại, các quyết định trong một
batch song song hóa được: số vòng tuần tự mỗi lượt quét là ceil(n/batch)
thay vì n.

Mở rộng tự thêm ở đây (không có trong paper): "guarded Hogwild" — kiểm tra
delta SSE chính xác của cả batch trước khi áp dụng (rẻ: chỉ cần tổng vector
và tổng bình phương từng cụm), batch nào làm SSE tăng thì chia đôi đệ quy
tới khi từng nửa giảm thật hoặc còn một mẫu (mẫu đơn lẻ quyết định trên
trạng thái hiện tại nên không bao giờ làm SSE tăng). Guarded khôi phục tính
đơn điệu mà vẫn giữ phần lớn batch lớn nguyên vẹn khi chúng vô hại; cái giá
là các batch bị từ chối phải quyết định lại.

Mọi thứ Python thuần, xác định theo seed. SSE luôn tính từ nhãn (tâm là
trung bình cụm; cụm rỗng đóng góp 0). NMI tự cài để đo khôi phục cụm thật.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field

Point = tuple[float, ...]


@dataclass
class KMeansResult:
    labels: list[int]
    centers: list[Point]
    sse: float
    history: list[float] = field(default_factory=list)  # SSE sau mỗi lượt/batch
    moves: int = 0
    distance_evals: int = 0
    passes: int = 0
    converged: bool = False
    cycle_detected: bool = False
    rejected_batches: int = 0
    accepted_batches: int = 0
    parallel_rounds: int = 0  # vòng quyết định tuần tự (mô hình song song)


def make_blobs(n: int, k: int, d: int, separation: float = 1.0,
               noise: float = 1.0, seed: int = 0):
    """n điểm, k cụm Gaussian đẳng hướng ở chiều d.

    Tâm thật nằm ngẫu nhiên trên mặt cầu bán kính separation*sqrt(d) nên
    khoảng cách điển hình giữa hai tâm ~ separation*sqrt(2d), trong khi bán
    kính điển hình của một cụm là noise*sqrt(d): tỉ lệ separation/noise
    quyết định độ chồng lấn, không phụ thuộc d. Trả (points, labels, centers).
    """
    if n <= 0 or k <= 0 or d <= 0:
        raise ValueError("n, k, d phải dương")
    rng = random.Random(seed)
    centers = []
    for _ in range(k):
        v = [rng.gauss(0.0, 1.0) for _ in range(d)]
        norm = math.sqrt(sum(x * x for x in v)) or 1.0
        scale = separation * math.sqrt(d) / norm
        centers.append(tuple(x * scale for x in v))
    points, labels = [], []
    for i in range(n):
        c = i % k if i < k else rng.randrange(k)  # mỗi cụm ít nhất một điểm
        labels.append(c)
        points.append(tuple(centers[c][j] + rng.gauss(0.0, noise)
                            for j in range(d)))
    return points, labels, centers


def _check(points, k, labels=None):
    if not points:
        raise ValueError("points rỗng")
    if k <= 0:
        raise ValueError("k phải dương")
    d = len(points[0])
    if any(len(p) != d for p in points):
        raise ValueError("mọi điểm phải cùng chiều")
    if labels is not None:
        if len(labels) != len(points):
            raise ValueError("labels phải cùng độ dài points")
        if any(not 0 <= c < k for c in labels):
            raise ValueError("nhãn ngoài [0, k)")


def cluster_sums(points, labels, k):
    """(sums, counts, sumsqs): tổng vector, số điểm, tổng ||x||^2 từng cụm."""
    d = len(points[0])
    sums = [[0.0] * d for _ in range(k)]
    counts = [0] * k
    sumsqs = [0.0] * k
    for x, c in zip(points, labels):
        counts[c] += 1
        sumsqs[c] += sum(v * v for v in x)
        row = sums[c]
        for j, v in enumerate(x):
            row[j] += v
    return sums, counts, sumsqs


def sse_from_sums(sums, counts, sumsqs) -> float:
    """SSE = sum_c (sumsq_c - ||sum_c||^2 / n_c); cụm rỗng đóng góp 0."""
    total = 0.0
    for s, n, sq in zip(sums, counts, sumsqs):
        if n:
            total += sq - sum(v * v for v in s) / n
    return total


def sse(points, labels, k) -> float:
    _check(points, k, labels)
    return sse_from_sums(*cluster_sums(points, labels, k))


def centers_of(points, labels, k, fallback=None) -> list[Point]:
    sums, counts, _ = cluster_sums(points, labels, k)
    d = len(points[0])
    out = []
    for c in range(k):
        if counts[c]:
            out.append(tuple(v / counts[c] for v in sums[c]))
        elif fallback is not None:
            out.append(tuple(fallback[c]))
        else:
            out.append(tuple(0.0 for _ in range(d)))
    return out


def hartigan_delta(x: Point, src: int, dst: int, sums, counts) -> float:
    """Delta SSE chính xác khi chuyển x từ cụm src sang dst (src != dst).

    Dạng đóng Hartigan: bỏ x khỏi cụm a (n_a >= 2) giảm SSE
    n_a/(n_a-1) * ||x - c_a||^2; thêm vào cụm b tăng
    n_b/(n_b+1) * ||x - c_b||^2. Hệ số n/(n-1) > 1 là phần Lloyd bỏ qua:
    điểm kéo tâm cụm của chính nó về phía mình nên khoảng cách tới tâm
    "của mình" bị đánh giá thấp. Cụm nguồn đơn độc (n_a = 1): bỏ đi để lại
    cụm rỗng, đóng góp hiện tại của x là 0 nên delta bỏ = 0. Cụm đích rỗng:
    x thành tâm của chính nó, delta thêm = 0.
    """
    if src == dst:
        return 0.0
    delta = 0.0
    na, nb = counts[src], counts[dst]
    if na > 1:
        ca = [v / na for v in sums[src]]
        delta -= na / (na - 1) * sum((x[j] - ca[j]) ** 2 for j in range(len(x)))
    if nb > 0:
        cb = [v / nb for v in sums[dst]]
        delta += nb / (nb + 1) * sum((x[j] - cb[j]) ** 2 for j in range(len(x)))
    return delta


def _apply_move(x, src, dst, sums, counts, sumsqs):
    sq = sum(v * v for v in x)
    counts[src] -= 1
    counts[dst] += 1
    sumsqs[src] -= sq
    sumsqs[dst] += sq
    for j, v in enumerate(x):
        sums[src][j] -= v
        sums[dst][j] += v


def _best_move(x, src, sums, counts, k):
    """Cụm đích tốt nhất theo delta Hartigan trên trạng thái sums/counts cho
    trước; trả (dst, delta). dst == src nghĩa là ở yên tốt nhất.

    Hạng tử bỏ-khỏi-cụm-nguồn dùng chung cho mọi đích nên tính một lần;
    kết quả bằng đúng hartigan_delta từng đích (test đối chiếu qua delta).
    """
    na = counts[src]
    removal = 0.0
    if na > 1:
        ca = sums[src]
        removal = na / (na - 1) * sum(
            (x[j] - ca[j] / na) ** 2 for j in range(len(x)))
    best_dst, best_delta = src, 0.0
    for dst in range(k):
        if dst == src:
            continue
        nb = counts[dst]
        if nb == 0:
            delta = -removal
        else:
            cb = sums[dst]
            delta = -removal + nb / (nb + 1) * sum(
                (x[j] - cb[j] / nb) ** 2 for j in range(len(x)))
        if delta < best_delta - 1e-12:
            best_dst, best_delta = dst, delta
    return best_dst, best_delta


def lloyd(points, k, init_labels, max_iter: int = 100) -> KMeansResult:
    """Lloyd từ nhãn khởi tạo: lặp gán-vào-tâm-gần-nhất / tính-lại-tâm.

    Cụm rỗng giữ tâm cũ (fallback) để có thể nhận lại điểm. SSE đơn điệu
    không tăng sau mỗi vòng đầy đủ.
    """
    _check(points, k, init_labels)
    labels = list(init_labels)
    centers = centers_of(points, labels, k)
    history = [sse(points, labels, k)]
    evals = moves = 0
    converged = False
    for _ in range(max_iter):
        changed = 0
        for i, x in enumerate(points):
            best_c, best_d = labels[i], None
            for c in range(k):
                evals += 1
                dist = sum((x[j] - centers[c][j]) ** 2 for j in range(len(x)))
                if best_d is None or dist < best_d - 1e-12:
                    best_c, best_d = c, dist
            if best_c != labels[i]:
                labels[i] = best_c
                changed += 1
        moves += changed
        centers = centers_of(points, labels, k, fallback=centers)
        history.append(sse(points, labels, k))
        if changed == 0:
            converged = True
            break
    return KMeansResult(labels, centers, history[-1], history, moves, evals,
                        passes=len(history) - 1, converged=converged,
                        parallel_rounds=len(history) - 1)


def hartigan(points, k, init_labels, max_passes: int = 100) -> KMeansResult:
    """Hartigan tuần tự: quét từng điểm, chuyển ngay nếu delta SSE < 0.

    Dừng khi một lượt quét trọn không chuyển điểm nào — khi đó phân hoạch
    là tối ưu cục bộ theo từng mẫu đơn lẻ (chứng chỉ kiểm được: mọi delta
    đơn lẻ đều >= 0). SSE giảm nghiêm ngặt ở mỗi nước chuyển.
    """
    _check(points, k, init_labels)
    labels = list(init_labels)
    sums, counts, sumsqs = cluster_sums(points, labels, k)
    history = [sse_from_sums(sums, counts, sumsqs)]
    evals = moves = 0
    converged = False
    passes = 0
    for _ in range(max_passes):
        passes += 1
        moved = 0
        for i, x in enumerate(points):
            evals += k - 1
            dst, _ = _best_move(x, labels[i], sums, counts, k)
            if dst != labels[i]:
                _apply_move(x, labels[i], dst, sums, counts, sumsqs)
                labels[i] = dst
                moved += 1
        moves += moved
        history.append(sse_from_sums(sums, counts, sumsqs))
        if moved == 0:
            converged = True
            break
    return KMeansResult(labels, centers_of(points, labels, k), history[-1],
                        history, moves, evals, passes=passes,
                        converged=converged, parallel_rounds=moves + passes)


def hogwild(points, k, init_labels, batch_size: int, max_passes: int = 100,
            seed: int = 0, guarded: bool = False) -> KMeansResult:
    """Hogwild Hartigan: quyết định theo mini-batch trên snapshot đầu batch.

    Mỗi lượt quét xáo thứ tự (theo seed), chia thành batch; trong một batch
    mọi điểm chọn cụm đích theo delta Hartigan tính trên sums/counts đóng
    băng ở đầu batch, rồi mọi nước chuyển áp dụng cùng lúc. batch_size=1
    bằng đúng Hartigan tuần tự (cùng thứ tự quét nếu seed cho thứ tự gốc —
    ở đây thứ tự luôn xáo, nên tương đương theo phân hoạch cuối tối ưu cục
    bộ chứ không nhất thiết từng nước chuyển; xem test dùng shuffle=False).

    guarded=True: trước khi áp dụng, tính delta SSE chính xác của cả batch;
    nếu SSE tăng, chia đôi batch đệ quy (quyết định lại trên trạng thái
    hiện tại) tới khi giảm thật hoặc còn một điểm. SSE khi đó đơn điệu.
    """
    return _hogwild(points, k, init_labels, batch_size, max_passes, seed,
                    guarded, shuffle=True)


def _hogwild(points, k, init_labels, batch_size, max_passes, seed, guarded,
             shuffle):
    _check(points, k, init_labels)
    if batch_size <= 0:
        raise ValueError("batch_size phải dương")
    rng = random.Random(seed)
    labels = list(init_labels)
    sums, counts, sumsqs = cluster_sums(points, labels, k)
    history = [sse_from_sums(sums, counts, sumsqs)]
    evals = moves = rejected = accepted = rounds = 0
    converged = cycle = False
    seen = {tuple(labels)}
    passes = 0

    def decide(batch):
        """Nước chuyển (i, dst) theo snapshot hiện tại của sums/counts."""
        nonlocal evals
        snap_sums = [row[:] for row in sums]
        snap_counts = counts[:]
        plan = []
        for i in batch:
            evals += k - 1
            dst, _ = _best_move(points[i], labels[i], snap_sums, snap_counts, k)
            if dst != labels[i]:
                plan.append((i, dst))
        return plan

    def apply_plan(plan):
        nonlocal moves
        for i, dst in plan:
            _apply_move(points[i], labels[i], dst, sums, counts, sumsqs)
            labels[i] = dst
            moves += 1

    def run_batch(batch):
        """Áp dụng một batch; guarded thì chia đôi khi SSE sẽ tăng."""
        nonlocal rejected, accepted, rounds
        rounds += 1
        plan = decide(batch)
        if not plan:
            accepted += 1
            return 0
        if guarded and len(batch) > 1:
            # Delta chính xác của cả batch từ bản sao sums/counts/sumsqs.
            trial_sums = [row[:] for row in sums]
            trial_counts = counts[:]
            trial_sumsqs = sumsqs[:]
            for i, dst in plan:
                _apply_move(points[i], labels[i], dst,
                            trial_sums, trial_counts, trial_sumsqs)
            if sse_from_sums(trial_sums, trial_counts, trial_sumsqs) \
                    > sse_from_sums(sums, counts, sumsqs) + 1e-9:
                rejected += 1
                mid = len(batch) // 2
                return run_batch(batch[:mid]) + run_batch(batch[mid:])
        accepted += 1
        apply_plan(plan)
        return len(plan)

    for _ in range(max_passes):
        passes += 1
        order = list(range(len(points)))
        if shuffle:
            rng.shuffle(order)
        moved = 0
        for start in range(0, len(order), batch_size):
            moved += run_batch(order[start:start + batch_size])
            history.append(sse_from_sums(sums, counts, sumsqs))
        if moved == 0:
            converged = True
            break
        state = tuple(labels)
        if state in seen:
            cycle = True
            break
        seen.add(state)
    return KMeansResult(labels, centers_of(points, labels, k), history[-1],
                        history, moves, evals, passes=passes,
                        converged=converged, cycle_detected=cycle,
                        rejected_batches=rejected, accepted_batches=accepted,
                        parallel_rounds=rounds)


def hogwild_in_order(points, k, init_labels, batch_size: int,
                     max_passes: int = 100, guarded: bool = False):
    """Hogwild không xáo thứ tự — batch_size=1 bằng đúng hartigan()."""
    return _hogwild(points, k, init_labels, batch_size, max_passes, 0,
                    guarded, shuffle=False)


def nmi(true_labels, pred_labels) -> float:
    """Normalized mutual information (trung bình hình học entropy), tự cài.

    1.0 khi hai phân hoạch trùng nhau tới hoán vị nhãn; ~0 khi độc lập.
    Cả hai cùng một cụm duy nhất -> 1.0 theo quy ước.
    """
    if len(true_labels) != len(pred_labels) or not true_labels:
        raise ValueError("hai dãy nhãn phải cùng độ dài, khác rỗng")
    n = len(true_labels)
    joint: dict[tuple, int] = {}
    ct: dict = {}
    cp: dict = {}
    for a, b in zip(true_labels, pred_labels):
        joint[(a, b)] = joint.get((a, b), 0) + 1
        ct[a] = ct.get(a, 0) + 1
        cp[b] = cp.get(b, 0) + 1

    def entropy(counts):
        return -sum((c / n) * math.log(c / n) for c in counts.values())

    ht, hp = entropy(ct), entropy(cp)
    if ht == 0.0 and hp == 0.0:
        return 1.0
    if ht == 0.0 or hp == 0.0:
        return 0.0
    mi = sum((c / n) * math.log(c * n / (ct[a] * cp[b]))
             for (a, b), c in joint.items())
    return mi / math.sqrt(ht * hp)


def random_labels(n: int, k: int, seed: int = 0) -> list[int]:
    rng = random.Random(seed)
    return [rng.randrange(k) for _ in range(n)]
