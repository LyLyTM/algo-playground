"""Chứng nhận sparse attention bằng shadow key rẻ (mô phỏng Penumbra).

Bối cảnh: Penumbra (arXiv:2612.23910v1, nộp 2026-12-15) chứng nhận khối
lượng softmax giữ lại khi bỏ qua key trong sparse attention. Bound theo
tóm tắt nhiều key (tâm + bán kính chunk) quá lỏng nên buộc tính exact
phần lớn key. Penumbra giữ một "shadow key" 4-bit cho từng key kèm norm
sai số lượng tử hóa của chính nó: mỗi key bị bỏ qua có khoảng điểm rộng
đúng bằng sai số của nó, branch-and-bound trên cây chunk ngữ nghĩa tách
node / làm chặt bound bằng điểm độ chính xác thấp / chọn tile tính exact,
chứng nhận xác định theo từng hàng query. Tác giả báo Llama-3.1-8B-
Instruct ở tau=0,90 chỉ tính exact 31,8% attention so 72,6% tree-bound
thuần, prefill nhanh 2,02x (số liệu tác giả công bố, chưa tự tái lập).

Mô hình đồ chơi giữ đúng cơ chế quyết định:

- Key nằm trong các cụm ngữ nghĩa (tâm cụm + nhiễu), query gần một tâm
  cụm. Điểm thật ``s_i = q . k_i / sqrt(dim)``.
- Shadow key: lượng tử hóa đều từng kênh ``bits`` bit (scale theo từng
  key, hoặc một scale chung toàn tensor để thấy outlier phá), kèm norm
  sai số ``e_i = ||k_i - k_hat_i||``. Khoảng điểm chứng nhận được:
  ``q . k_hat_i / sqrt(dim) +- ||q|| e_i / sqrt(dim)`` (Cauchy-Schwarz)
  luôn chứa điểm thật. Lưu ý độ lỏng giấu: ``|q . (k - k_hat)|`` điển
  hình nhỏ hơn ``||q|| e`` khoảng ``sqrt(dim)`` lần vì sai số lượng tử
  gần như trực giao với q — bound đúng nhưng bảo thủ theo chiều.
- Chọn tập exact ``S`` tham lam theo cận trên điểm giảm dần tới khi
  chứng nhận đạt: ``sum_S exp(s_i) / (sum_S exp(s_i) +
  sum_{ngoài S} exp(upper_i)) >= tau``. Khi đó khối lượng giữ thật
  chắc chắn >= tau, không cần biết điểm thật của key bị bỏ.
- Đối chứng:
  - ``tile``: bound tóm tắt chunk (tâm + bán kính), chọn nguyên tile
    theo khối lượng cận trên tới khi chứng nhận đạt — bound dùng chung
    cho cả chunk nên một key xa tâm làm lỏng bound của mọi key.
  - ``shadow_topk``: chọn theo điểm shadow (không khoảng, không chứng
    nhận) tới khi khối lượng *ước lượng* đạt tau — đo tỉ lệ vi phạm
    tau thật.
  - ``oracle``: ít key exact nhất có thể (xếp theo điểm thật) đạt tau —
    sàn của mọi phương pháp chứng nhận.
  - ``dense``: tính exact mọi key.
- Chi phí đếm tách bạch: shadow vẫn phải chấm điểm mọi key (ops rẻ
  ``n * dim`` ở độ chính xác thấp + lưu ``dim * bits + 16`` bit/key cho
  norm sai số), phần tiết kiệm là tính exact + nạp V của key bị bỏ.
  Chứng nhận không miễn việc chạm mọi key, nó miễn việc chạm chúng ở
  độ chính xác đầy đủ.
- Bẫy norm sai số: nếu ``e_i`` lưu bị làm tròn *xuống* (hoặc ước lượng
  thiếu), khoảng không còn chứa điểm thật và chứng nhận thành nói dối
  lặng lẽ; làm tròn lên thì an toàn. ``norm_scale < 1`` mô phỏng việc
  lưu norm thiếu.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass


@dataclass
class Scene:
    keys: list[list[float]]
    values: list[list[float]]
    queries: list[list[float]]
    dim: int
    chunk: int  # kích thước tile ngữ nghĩa (key cùng cụm liên tiếp)


@dataclass
class Selection:
    method: str
    exact: list[int]          # chỉ số key tính exact
    certified: bool           # chứng nhận đạt tau theo bound của phương pháp
    retained: float           # khối lượng softmax thật giữ lại
    output_error: float       # ||out_sparse - out_dense|| (chuẩn hóa lại trên S)
    frac_exact: float


def make_scene(
    n: int = 512,
    dim: int = 32,
    clusters: int = 16,
    queries: int = 16,
    spread: float = 0.35,
    center_scale: float = 1.0,
    query_noise: float = 0.15,
    needle: bool = False,
    seed: int = 0,
) -> Scene:
    """Key cụm ngữ nghĩa; query gần một tâm cụm. ``needle``: một key
    thẳng hàng với query đầu tiên nhưng nằm trong cụm xa (key quan trọng
    mà bound chunk không nhìn thấy riêng)."""
    rng = random.Random(seed)
    centers = [[rng.gauss(0, center_scale) for _ in range(dim)]
               for _ in range(clusters)]
    keys = []
    for i in range(n):
        c = centers[(i * clusters) // n]
        keys.append([c[j] + rng.gauss(0, spread) for j in range(dim)])
    values = [[rng.gauss(0, 1) for _ in range(dim)] for _ in range(n)]
    qs = []
    for t in range(queries):
        c = centers[t % clusters]
        qs.append([c[j] + rng.gauss(0, query_noise) for j in range(dim)])
    if needle and qs:
        # key cuối: cùng hướng query 0, độ lớn lớn — điểm cao nhất nhưng
        # thuộc cụm cuối, xa tâm cụm của nó.
        q = qs[0]
        nq = math.sqrt(sum(x * x for x in q)) or 1.0
        keys[-1] = [7.0 * x / nq for x in q]
    return Scene(keys=keys, values=values, queries=qs, dim=dim,
                 chunk=max(1, n // clusters))


def true_scores(scene: Scene, q: list[float]) -> list[float]:
    inv = 1.0 / math.sqrt(scene.dim)
    return [sum(a * b for a, b in zip(q, k)) * inv for k in scene.keys]


def quantize_keys(
    keys: list[list[float]], bits: int, per_key: bool = True
) -> tuple[list[list[float]], list[float]]:
    """Lượng tử hóa đều đối xứng. Trả (shadow keys, norm sai số từng key).

    ``per_key=False``: một scale chung toàn tensor — một kênh outlier
    kéo scale lên và mọi key khác mất độ phân giải.
    """
    levels = (1 << (bits - 1)) - 1
    if levels < 1:
        raise ValueError("bits >= 2")
    if per_key:
        scales = [(max(abs(x) for x in k) or 1.0) / levels for k in keys]
    else:
        g = max(abs(x) for k in keys for x in k) or 1.0
        scales = [g / levels] * len(keys)
    shadow, errs = [], []
    for k, sc in zip(keys, scales):
        kh = [max(-levels, min(levels, round(x / sc))) * sc for x in k]
        shadow.append(kh)
        errs.append(math.sqrt(sum((a - b) ** 2 for a, b in zip(k, kh))))
    return shadow, errs


def shadow_intervals(
    scene: Scene,
    q: list[float],
    shadow: list[list[float]],
    errs: list[float],
    norm_scale: float = 1.0,
) -> tuple[list[float], list[float]]:
    """(cận dưới, cận trên) điểm từng key từ shadow key + norm sai số.

    ``norm_scale < 1`` mô phỏng lưu norm sai số bị thiếu (làm tròn
    xuống): khoảng có thể không còn chứa điểm thật.
    """
    inv = 1.0 / math.sqrt(scene.dim)
    nq = math.sqrt(sum(x * x for x in q)) * inv
    lo, hi = [], []
    for kh, e in zip(shadow, errs):
        mid = sum(a * b for a, b in zip(q, kh)) * inv
        half = nq * e * norm_scale
        lo.append(mid - half)
        hi.append(mid + half)
    return lo, hi


def tile_uppers(scene: Scene, q: list[float]) -> list[float]:
    """Cận trên điểm theo tóm tắt chunk: q.tâm + ||q||.bán_kính, dùng
    chung cho mọi key trong tile."""
    inv = 1.0 / math.sqrt(scene.dim)
    nq = math.sqrt(sum(x * x for x in q)) * inv
    n = len(scene.keys)
    uppers = [0.0] * n
    for start in range(0, n, scene.chunk):
        tile = scene.keys[start:start + scene.chunk]
        center = [sum(k[j] for k in tile) / len(tile)
                  for j in range(scene.dim)]
        radius = max(math.sqrt(sum((k[j] - center[j]) ** 2
                                   for j in range(scene.dim)))
                     for k in tile)
        u = sum(a * b for a, b in zip(q, center)) * inv + nq * radius
        for i in range(start, start + len(tile)):
            uppers[i] = u
    return uppers


def _finish(scene: Scene, q: list[float], method: str,
            exact: list[int], certified: bool) -> Selection:
    scores = true_scores(scene, q)
    mx = max(scores)
    w = [math.exp(s - mx) for s in scores]
    total = sum(w)
    kept = sum(w[i] for i in exact)
    retained = kept / total
    # đầu ra dense vs sparse (chuẩn hóa lại trên tập exact)
    dim = scene.dim
    dense = [sum(w[i] * scene.values[i][j] for i in range(len(w))) / total
             for j in range(dim)]
    if exact and kept > 0:
        sparse = [sum(w[i] * scene.values[i][j] for i in exact) / kept
                  for j in range(dim)]
    else:
        sparse = [0.0] * dim
    err = math.sqrt(sum((a - b) ** 2 for a, b in zip(dense, sparse)))
    return Selection(method=method, exact=sorted(exact),
                     certified=certified, retained=retained,
                     output_error=err,
                     frac_exact=len(exact) / len(scene.keys))


def _certified_greedy(scene: Scene, q: list[float], uppers: list[float],
                      tau: float) -> tuple[list[int], bool]:
    """Thêm key theo cận trên giảm dần tới khi chứng nhận đạt tau."""
    scores = true_scores(scene, q)
    mx = max(max(scores), max(uppers))
    upper_w = [math.exp(u - mx) for u in uppers]
    order = sorted(range(len(uppers)), key=lambda i: -uppers[i])
    remaining_upper = sum(upper_w)
    exact_w = 0.0
    exact: list[int] = []
    for i in order:
        if exact_w / (exact_w + remaining_upper) >= tau:
            break
        exact.append(i)
        exact_w += math.exp(scores[i] - mx)
        remaining_upper -= upper_w[i]
    certified = exact_w / (exact_w + remaining_upper) >= tau \
        if (exact_w + remaining_upper) > 0 else True
    return exact, certified


def select_penumbra(scene: Scene, q: list[float], bits: int = 4,
                    tau: float = 0.90, per_key: bool = True,
                    norm_scale: float = 1.0) -> Selection:
    shadow, errs = quantize_keys(scene.keys, bits, per_key=per_key)
    _, hi = shadow_intervals(scene, q, shadow, errs, norm_scale)
    exact, cert = _certified_greedy(scene, q, hi, tau)
    return _finish(scene, q, "penumbra", exact, cert)


def select_tile(scene: Scene, q: list[float], tau: float = 0.90) -> Selection:
    """Chọn nguyên tile theo khối lượng cận trên tới khi chứng nhận đạt."""
    scores = true_scores(scene, q)
    uppers = tile_uppers(scene, q)
    n = len(scene.keys)
    mx = max(max(scores), max(uppers))
    tiles = [list(range(s, min(s + scene.chunk, n)))
             for s in range(0, n, scene.chunk)]
    tile_upper_w = [sum(math.exp(uppers[i] - mx) for i in t) for t in tiles]
    order = sorted(range(len(tiles)), key=lambda t: -tile_upper_w[t])
    remaining_upper = sum(tile_upper_w)
    exact_w = 0.0
    exact: list[int] = []
    for t in order:
        if exact_w / (exact_w + remaining_upper) >= tau:
            break
        for i in tiles[t]:
            exact.append(i)
            exact_w += math.exp(scores[i] - mx)
        remaining_upper -= tile_upper_w[t]
    cert = exact_w / (exact_w + remaining_upper) >= tau \
        if (exact_w + remaining_upper) > 0 else True
    return _finish(scene, q, "tile", exact, cert)


def select_shadow_topk(scene: Scene, q: list[float], bits: int = 4,
                       tau: float = 0.90) -> Selection:
    """Chọn theo điểm shadow, dừng khi khối lượng ước lượng đạt tau.
    Không khoảng, không chứng nhận — có thể vi phạm tau thật."""
    shadow, _ = quantize_keys(scene.keys, bits)
    inv = 1.0 / math.sqrt(scene.dim)
    est = [sum(a * b for a, b in zip(q, kh)) * inv for kh in shadow]
    mx = max(est)
    w = [math.exp(s - mx) for s in est]
    total = sum(w)
    order = sorted(range(len(est)), key=lambda i: -est[i])
    exact, kept = [], 0.0
    for i in order:
        if kept / total >= tau:
            break
        exact.append(i)
        kept += w[i]
    return _finish(scene, q, "shadow_topk", exact, False)


def select_oracle(scene: Scene, q: list[float], tau: float = 0.90) -> Selection:
    """Ít key exact nhất đạt tau (biết điểm thật) — sàn chứng nhận."""
    scores = true_scores(scene, q)
    mx = max(scores)
    w = [math.exp(s - mx) for s in scores]
    total = sum(w)
    order = sorted(range(len(scores)), key=lambda i: -scores[i])
    exact, kept = [], 0.0
    for i in order:
        if kept / total >= tau:
            break
        exact.append(i)
        kept += w[i]
    return _finish(scene, q, "oracle", exact, True)


def select_dense(scene: Scene, q: list[float]) -> Selection:
    return _finish(scene, q, "dense", list(range(len(scene.keys))), True)


def interval_stats(scene: Scene, q: list[float], bits: int = 4,
                   per_key: bool = True) -> dict:
    """Bề rộng khoảng trung bình và độ lỏng Cauchy-Schwarz:
    ||q||.e / |q.(k-k_hat)| điển hình (trung vị trên key có sai số > 0)."""
    shadow, errs = quantize_keys(scene.keys, bits, per_key=per_key)
    lo, hi = shadow_intervals(scene, q, shadow, errs)
    scores = true_scores(scene, q)
    inv = 1.0 / math.sqrt(scene.dim)
    nq = math.sqrt(sum(x * x for x in q)) * inv
    widths = [b - a for a, b in zip(lo, hi)]
    slack = []
    for k, kh, e in zip(scene.keys, shadow, errs):
        actual = abs(sum(a * (b - c) for a, b, c in zip(q, k, kh))) * inv
        if e > 0 and actual > 1e-12:
            slack.append(nq * e / actual)
    slack.sort()
    return {
        "mean_width": sum(widths) / len(widths),
        "median_slack": slack[len(slack) // 2] if slack else float("inf"),
        "contains_all": all(a - 1e-9 <= s <= b + 1e-9
                            for a, s, b in zip(lo, scores, hi)),
    }


def storage_bits_per_key(dim: int, bits: int) -> dict:
    """Bit lưu mỗi key: shadow (dim*bits + norm sai số fp16 + scale fp16)
    vs exact fp16."""
    return {"shadow": dim * bits + 32, "exact": dim * 16}


def run_average(scene: Scene, selectors: dict) -> dict:
    """Chạy mỗi selector trên mọi query, trung bình frac_exact/retained/
    output_error + tỉ lệ chứng nhận và vi phạm tau (retained < tau của
    selector nếu có thuộc tính tau — ở đây caller truyền qua closure,
    vi phạm đo bằng retained < 0.90 mặc định không dùng; xem bench)."""
    out = {}
    for name, fn in selectors.items():
        sels = [fn(scene, q) for q in scene.queries]
        m = len(sels)
        out[name] = {
            "frac_exact": sum(s.frac_exact for s in sels) / m,
            "retained": sum(s.retained for s in sels) / m,
            "output_error": sum(s.output_error for s in sels) / m,
            "certified_rate": sum(1 for s in sels if s.certified) / m,
            "min_retained": min(s.retained for s in sels),
        }
    return out
