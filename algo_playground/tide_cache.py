"""TideCache: KV cache khi chèn/xóa token giữa chuỗi (mô phỏng arXiv:2612.26137).

Cache KV chuẩn giả thiết append-only: key đã cache mang pha rotary (RoPE) của
vị trí tuyệt đối lúc ghi. Chèn/xóa token giữa chuỗi (diffusion LM, infilling,
iterative editing) dịch vị trí mọi token phía sau, pha cache thành sai.
TideCache sửa vị trí chính xác bằng cách quay lại pha từng key cache tới chỉ
số mới, cộng sửa nội dung: làm mới biểu diễn của token mà ngữ cảnh hai chiều
đã trôi. Tác giả báo cắt FLOPs sinh tối đa 8,5x trong vòng 1,2 điểm so tính
lại toàn bộ ở code infilling (số liệu tác giả công bố, chưa tự tái lập).

Đồ chơi ở đây: attention một đầu RoPE nhiều cặp tần số, biểu diễn token
h_i = x_i + gamma * mean(x_{i-R..i+R}) (ngữ cảnh hai chiều cục bộ), sửa chuỗi
bằng chèn/xóa m token tại vị trí p. So bốn chính sách trên cùng oracle tính
lại toàn bộ: stale (cache nguyên trạng), rephase (chỉ quay lại pha),
rephase+refresh một phần token (theo độ trôi thật / gần điểm sửa / ngẫu
nhiên), full (oracle). Oracle dạng đóng: hợp thành quay R_{p+d} R_p^T, lỗi
pha từng cặp 2|sin(d*theta/2)|, bất biến vị trí tương đối, aliasing 2*pi.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field


def rope_thetas(dim: int, base: float = 10000.0) -> list[float]:
    """Tần số RoPE chuẩn: theta_j = base^(-2j/dim), j = 0..dim/2-1."""
    if dim % 2:
        raise ValueError("dim phải chẵn")
    return [base ** (-2.0 * j / dim) for j in range(dim // 2)]


def rotate(vec: list[float], pos: float, thetas: list[float]) -> list[float]:
    """Áp RoPE tại vị trí pos: mỗi cặp (2j, 2j+1) quay góc pos*theta_j."""
    out = list(vec)
    for j, th in enumerate(thetas):
        a = pos * th
        c, s = math.cos(a), math.sin(a)
        x, y = vec[2 * j], vec[2 * j + 1]
        out[2 * j] = c * x - s * y
        out[2 * j + 1] = s * x + c * y
    return out


def phase_error_sq(k: list[float], delta: float, thetas: list[float]) -> float:
    """||R_delta k - k||^2 dạng đóng: sum_j 4 sin^2(delta*theta_j/2) |k_j|^2."""
    total = 0.0
    for j, th in enumerate(thetas):
        pair = k[2 * j] ** 2 + k[2 * j + 1] ** 2
        total += 4.0 * math.sin(delta * th / 2.0) ** 2 * pair
    return total


@dataclass
class Scene:
    n: int = 64
    dim: int = 32
    base: float = 10000.0
    gamma: float = 0.5        # độ mạnh trôi nội dung theo ngữ cảnh
    radius: int = 4           # bán kính ngữ cảnh hai chiều
    seed: int = 7
    x: list[list[float]] = field(default_factory=list)
    wq: list[list[float]] = field(default_factory=list)
    wk: list[list[float]] = field(default_factory=list)
    wv: list[list[float]] = field(default_factory=list)

    def __post_init__(self) -> None:
        rng = random.Random(self.seed)
        d = self.dim
        if not self.x:
            self.x = [[rng.gauss(0, 1) for _ in range(d)] for _ in range(self.n)]
        scale = 1.0 / math.sqrt(d)
        for name in ("wq", "wk", "wv"):
            if not getattr(self, name):
                setattr(self, name,
                        [[rng.gauss(0, scale) for _ in range(d)] for _ in range(d)])
        self.thetas = rope_thetas(d, self.base)

    def representations(self, seq: list[list[float]]) -> list[list[float]]:
        """h_i = x_i + gamma * mean ngữ cảnh hai chiều bán kính radius."""
        n, d, r = len(seq), self.dim, self.radius
        out = []
        for i in range(n):
            lo, hi = max(0, i - r), min(n, i + r + 1)
            cnt = hi - lo
            h = []
            for t in range(d):
                ctx = sum(seq[k][t] for k in range(lo, hi)) / cnt
                h.append(seq[i][t] + self.gamma * ctx)
            out.append(h)
        return out

    def project(self, w: list[list[float]], h: list[float]) -> list[float]:
        return [sum(w[i][t] * h[t] for t in range(self.dim)) for i in range(self.dim)]

    def kv(self, seq: list[list[float]]):
        """(K đã RoPE theo vị trí, V, h) tính lại toàn bộ — oracle."""
        hs = self.representations(seq)
        keys = [rotate(self.project(self.wk, h), i, self.thetas)
                for i, h in enumerate(hs)]
        vals = [self.project(self.wv, h) for h in hs]
        return keys, vals, hs

    def queries(self, seq: list[list[float]]) -> list[list[float]]:
        hs = self.representations(seq)
        return [rotate(self.project(self.wq, h), i, self.thetas)
                for i, h in enumerate(hs)]


def attention_out(queries, keys, vals, dim):
    """Attention hai chiều đầy đủ, trả output từng vị trí query."""
    scale = 1.0 / math.sqrt(dim)
    out = []
    for q in queries:
        logits = [sum(q[t] * k[t] for t in range(dim)) * scale for k in keys]
        mx = max(logits)
        exps = [math.exp(z - mx) for z in logits]
        tot = sum(exps)
        out.append([sum(exps[i] / tot * vals[i][t] for i in range(len(vals)))
                    for t in range(dim)])
    return out


def rms_diff(a, b) -> float:
    s, cnt = 0.0, 0
    for ra, rb in zip(a, b):
        for u, v in zip(ra, rb):
            s += (u - v) ** 2
            cnt += 1
    return math.sqrt(s / cnt)


@dataclass
class Edit:
    """Chèn m token mới tại p (m>0) hoặc xóa |m| token tại p (m<0)."""
    pos: int
    delta: int
    new_tokens: list[list[float]] = field(default_factory=list)


def apply_edit(scene: Scene, edit: Edit, policy: str = "rephase",
               refresh_frac: float = 0.0, refresh_mode: str = "drift",
               delta_hat: float | None = None, seed: int = 0):
    """Chạy một sửa chuỗi dưới một chính sách cache; trả dict lỗi + chi phí.

    policy: 'stale' | 'rephase' | 'full'. refresh_frac > 0 làm mới phần token
    cache đó (chỉ với rephase): 'drift' xếp theo độ trôi h thật (oracle
    ranking), 'near' theo khoảng cách tới điểm sửa, 'random' ngẫu nhiên.
    delta_hat: độ dịch vị trí ước lượng dùng để rephase (mặc định đúng).
    """
    rng = random.Random(seed)
    old_seq = scene.x
    p, delta = edit.pos, edit.delta
    if delta > 0:
        new_seq = old_seq[:p] + edit.new_tokens + old_seq[p:]
        # vị trí mới của token cũ i: i nếu i<p, i+delta nếu i>=p
        old_index_of_new = list(range(p)) + [None] * delta + list(range(p, len(old_seq)))
    else:
        m = -delta
        new_seq = old_seq[:p] + old_seq[p + m:]
        old_index_of_new = list(range(p)) + list(range(p + m, len(old_seq)))

    old_keys, old_vals, old_h = scene.kv(old_seq)
    true_keys, true_vals, true_h = scene.kv(new_seq)
    queries = scene.queries(new_seq)
    oracle_out = attention_out(queries, true_keys, true_vals, scene.dim)

    if policy == "full":
        keys, vals = true_keys, true_vals
        refreshed = len(new_seq)
    else:
        keys, vals = [], []
        cached_positions = []
        for new_i, old_i in enumerate(old_index_of_new):
            if old_i is None:
                keys.append(true_keys[new_i])
                vals.append(true_vals[new_i])
            else:
                shift = new_i - old_i
                if policy == "rephase" and shift:
                    d_hat = shift if delta_hat is None else delta_hat
                    keys.append(rotate(old_keys[old_i], d_hat, scene.thetas))
                else:
                    keys.append(list(old_keys[old_i]))
                vals.append(list(old_vals[old_i]))
                cached_positions.append(new_i)
        refreshed = 0
        if refresh_frac > 0 and cached_positions:
            k = max(1, round(refresh_frac * len(cached_positions)))
            if refresh_mode == "drift":
                drift = {i: math.sqrt(sum(
                    (true_h[i][t] - old_h[old_index_of_new[i]][t]) ** 2
                    for t in range(scene.dim))) for i in cached_positions}
                ranked = sorted(cached_positions, key=lambda i: -drift[i])
            elif refresh_mode == "near":
                ranked = sorted(cached_positions, key=lambda i: abs(i - p))
            elif refresh_mode == "random":
                ranked = cached_positions[:]
                rng.shuffle(ranked)
            else:
                raise ValueError(refresh_mode)
            for i in ranked[:k]:
                keys[i] = true_keys[i]
                vals[i] = true_vals[i]
            refreshed = k

    out = attention_out(queries, keys, vals, scene.dim)
    # chi phí: chiếu QKV = 3 d^2 /token tính lại; rephase = 2d phép quay/token
    d = scene.dim
    n_new_tokens = max(delta, 0)
    recomputed = refreshed + n_new_tokens
    if policy == "full":
        recomputed = len(new_seq)
    flops = recomputed * 3 * d * d
    if policy == "rephase":
        shifted = sum(1 for i, oi in enumerate(old_index_of_new)
                      if oi is not None and i != oi)
        flops += shifted * 2 * d
    return {
        "out_rms": rms_diff(out, oracle_out),
        "key_rms": rms_diff(keys, true_keys),
        "val_rms": rms_diff(vals, true_vals),
        "flops": flops,
        "full_flops": len(new_seq) * 3 * d * d,
        "refreshed": refreshed,
        "n_new": len(new_seq),
    }


def make_insert(scene: Scene, pos: int, m: int, seed: int = 99) -> Edit:
    rng = random.Random(seed)
    toks = [[rng.gauss(0, 1) for _ in range(scene.dim)] for _ in range(m)]
    return Edit(pos=pos, delta=m, new_tokens=toks)


def repeated_rephase_error(dim: int = 32, steps: int = 200, delta: int = 1,
                           quantize_bits: int | None = None,
                           requantize: bool = True, seed: int = 3) -> float:
    """Rephase tại chỗ steps lần liên tiếp: lỗi so quay trực tiếp một lần.

    quantize_bits: cache lưu key lượng tử hóa đều trên [-4, 4]; requantize
    ghi lại bản lượng tử sau mỗi lần quay (lỗi tích lũy) hay giữ bản gốc
    float làm master (chỉ lỗi lượng tử một lần).
    """
    rng = random.Random(seed)
    thetas = rope_thetas(dim)
    k = [rng.gauss(0, 1) for _ in range(dim)]

    def quant(v):
        if quantize_bits is None:
            return list(v)
        levels = 2 ** quantize_bits - 1
        step = 8.0 / levels
        return [max(-4.0, min(4.0, round(u / step) * step)) for u in v]

    cur = quant(k)
    master = list(cur)
    for s in range(1, steps + 1):
        if requantize:
            cur = quant(rotate(cur, delta, thetas))
        else:
            cur = quant(rotate(master, s * delta, thetas))
    direct = rotate(k, steps * delta, thetas)
    return math.sqrt(sum((a - b) ** 2 for a, b in zip(cur, direct)) / dim)
