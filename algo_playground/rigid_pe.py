"""Mã hóa vị trí vật rắn SE(3) cho token ảnh (mô phỏng RigidPE).

Bối cảnh: RigidPE (arXiv:2612.23668v1, nộp 2026-12-15) coi mỗi token ảnh
là một vật rắn có tư thế SE(3) suy từ hình học camera và tia patch, rồi
mã hóa kênh bằng một biểu diễn ma trận tổng quát thay cho tọa độ mặt
phẳng ảnh hay ma trận thuần nhất thông thường. Tác giả khẳng định hình
học tương đối chính xác trong attention, bất biến với hệ quy chiếu toàn
cục và chi phí mã hóa tuyến tính (abstract không đưa số benchmark cụ thể;
chưa tự tái lập ở đây).

Mô hình đồ chơi ở đây rút cơ chế xuống mức kiểm chứng được bằng oracle.
Ý tưởng toán học cốt lõi: nếu ``rho`` là một *biểu diễn* của SE(3)
(``rho(A o B) = rho(A) rho(B)``) thì điểm attention chỉ phụ thuộc tư thế
tương đối phân tích được thành tích của hai mã hóa từng token:

    q^T rho(T_i^{-1} T_j) k = (rho(T_i)^{-T} q)^T (rho(T_j) k)

nên mã hóa tốn O(N d) thay vì dựng bias tương đối theo cặp O(N^2), và áp
một biến đổi toàn cục ``G`` lên mọi tư thế không đổi điểm số (``G`` triệt
tiêu ở giữa). Biểu diễn dùng ở đây là ma trận thuần nhất 4x4 theo từng
khối 4 kênh, có thêm hệ số tỉ lệ độ dài ``s``: ``rho_s(T) = [[R, t/s],
[0, 1]]`` vẫn là biểu diễn với mọi ``s > 0``.

Đối chứng:

- **rigid**: mã hóa trên (query qua ``rho(T_i)^{-T}``, key qua
  ``rho(T_j)``).
- **pairwise**: bias tương đối theo cặp ``q^T rho(T_i^{-1} T_j) k`` —
  đáp án oracle cho rigid, nhưng phải tính/lưu theo cặp.
- **rotation_only**: khối trực giao ``diag(R, 1)`` — bất biến quay toàn
  cục nhưng mù tịnh tiến tương đối.
- **absolute_3d**: cộng sinusoid của tọa độ tâm token vào q/k kiểu PE
  tuyệt đối — phụ thuộc hệ quy chiếu.
- **rope_2d**: quay cặp kênh theo tọa độ ảnh ``(u, v)`` kiểu RoPE 2D —
  chỉ thấy vị trí trên mặt phẳng ảnh, hai camera khác nhau cùng ``(u, v)``
  cho mã hóa giống hệt dù tư thế 3D khác hẳn.

Điều mô phỏng này phơi ra ngoài khẳng định của paper: biểu diễn thuần
nhất *không trực giao* — chuẩn của vector đã mã hóa phình tuyến tính theo
khoảng cách từ gốc tọa độ dù điểm số bất biến chính xác, nên bất biến
sống nhờ triệt tiêu số lớn: sai số float32 lớn dần khi dời cảnh ra xa
gốc, và QK-norm (chuẩn hóa q/k sau mã hóa, thói quen phổ biến) phá vỡ
bất biến. Hệ số tỉ lệ ``s`` là núm vặn đổi chuẩn phình lấy độ nhạy tịnh
tiến trong điểm số.
"""

from __future__ import annotations

import math
import random
import struct
from dataclasses import dataclass

Vec3 = tuple[float, float, float]
Mat3 = tuple[Vec3, Vec3, Vec3]


# ---------------------------------------------------------------- SE(3)


@dataclass(frozen=True)
class Pose:
    """Tư thế vật rắn: điểm cục bộ ``x`` -> ``R x + t`` ở hệ cha."""

    R: Mat3
    t: Vec3


IDENTITY = Pose(((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)), (0.0, 0.0, 0.0))


def mat_vec(R: Mat3, x: Vec3) -> Vec3:
    return tuple(sum(R[i][j] * x[j] for j in range(3)) for i in range(3))  # type: ignore[return-value]


def mat_mul(A: Mat3, B: Mat3) -> Mat3:
    return tuple(  # type: ignore[return-value]
        tuple(sum(A[i][k] * B[k][j] for k in range(3)) for j in range(3))
        for i in range(3)
    )


def transpose(R: Mat3) -> Mat3:
    return tuple(tuple(R[j][i] for j in range(3)) for i in range(3))  # type: ignore[return-value]


def compose(a: Pose, b: Pose) -> Pose:
    """Hợp thành ``a o b``: áp ``b`` trước, rồi ``a``."""
    bt = mat_vec(a.R, b.t)
    return Pose(mat_mul(a.R, b.R), tuple(bt[i] + a.t[i] for i in range(3)))  # type: ignore[arg-type]


def inverse(p: Pose) -> Pose:
    Rt = transpose(p.R)
    t = mat_vec(Rt, p.t)
    return Pose(Rt, tuple(-x for x in t))  # type: ignore[arg-type]


def apply(p: Pose, x: Vec3) -> Vec3:
    y = mat_vec(p.R, x)
    return tuple(y[i] + p.t[i] for i in range(3))  # type: ignore[return-value]


def relative(a: Pose, b: Pose) -> Pose:
    """Tư thế của ``b`` trong hệ của ``a``: ``a^{-1} o b``."""
    return compose(inverse(a), b)


def rotation_axis_angle(axis: Vec3, angle: float) -> Mat3:
    n = math.sqrt(sum(x * x for x in axis))
    x, y, z = (c / n for c in axis)
    c, s, C = math.cos(angle), math.sin(angle), 1.0 - math.cos(angle)
    return (
        (c + x * x * C, x * y * C - z * s, x * z * C + y * s),
        (y * x * C + z * s, c + y * y * C, y * z * C - x * s),
        (z * x * C - y * s, z * y * C + x * s, c + z * z * C),
    )


def random_rotation(rng: random.Random) -> Mat3:
    axis = (rng.gauss(0, 1), rng.gauss(0, 1), rng.gauss(0, 1))
    return rotation_axis_angle(axis, rng.uniform(-math.pi, math.pi))


def random_pose(rng: random.Random, trans_scale: float = 1.0) -> Pose:
    return Pose(
        random_rotation(rng),
        tuple(rng.gauss(0, trans_scale) for _ in range(3)),  # type: ignore[arg-type]
    )


def rotation_angle(R: Mat3) -> float:
    trace = R[0][0] + R[1][1] + R[2][2]
    return math.acos(max(-1.0, min(1.0, (trace - 1.0) / 2.0)))


# ------------------------------------------------------- token từ camera


@dataclass(frozen=True)
class Token:
    pose: Pose  # tư thế patch trong hệ thế giới (gốc tại tâm patch)
    uv: tuple[float, float]  # tọa độ ảnh chuẩn hóa của patch
    depth: float


def camera_tokens(
    cam: Pose,
    grid: int = 8,
    fov: float = 1.0,
    depth_fn=None,
) -> list[Token]:
    """Token của một camera: mỗi patch một tia, tâm patch ở độ sâu cho trước.

    Hướng patch: trục z cục bộ dọc tia nhìn. ``depth_fn(u, v)`` cho độ sâu
    dọc tia; mặc định mặt phẳng nghiêng nhẹ.
    """
    if depth_fn is None:
        depth_fn = lambda u, v: 2.0 + 0.5 * u + 0.3 * v  # noqa: E731
    tokens = []
    for iy in range(grid):
        for ix in range(grid):
            u = (ix + 0.5) / grid * 2 - 1
            v = (iy + 0.5) / grid * 2 - 1
            # khung patch trong hệ camera: z dọc tia, x/y trực giao hóa thô
            z = _norm((u * math.tan(fov / 2), v * math.tan(fov / 2), 1.0))
            x = _norm(_cross((0.0, 1.0, 0.0), z))
            y = _cross(z, x)
            R_patch_cam: Mat3 = (
                (x[0], y[0], z[0]),
                (x[1], y[1], z[1]),
                (x[2], y[2], z[2]),
            )
            depth = depth_fn(u, v)
            center_cam = tuple(depth * c for c in z)
            pose = compose(cam, Pose(R_patch_cam, center_cam))  # type: ignore[arg-type]
            tokens.append(Token(pose, (u, v), depth))
    return tokens


def _cross(a: Vec3, b: Vec3) -> Vec3:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def _norm(a: Vec3) -> Vec3:
    n = math.sqrt(sum(c * c for c in a))
    return tuple(c / n for c in a)  # type: ignore[return-value]


# ------------------------------------------------------------- mã hóa


def _blocks(vec: list[float]) -> list[list[float]]:
    if len(vec) % 4:
        raise ValueError("dim phải chia hết cho 4 (khối thuần nhất)")
    return [vec[i : i + 4] for i in range(0, len(vec), 4)]


def encode_key_rigid(pose: Pose, k: list[float], scale: float = 1.0) -> list[float]:
    """``rho_s(T) k`` theo khối 4: (R k_xyz + (t/s) k_w, k_w)."""
    out: list[float] = []
    for b in _blocks(k):
        rk = mat_vec(pose.R, (b[0], b[1], b[2]))
        out += [rk[i] + pose.t[i] / scale * b[3] for i in range(3)] + [b[3]]
    return out


def encode_query_rigid(pose: Pose, q: list[float], scale: float = 1.0) -> list[float]:
    """``rho_s(T)^{-T} q`` theo khối 4: (R q_xyz, q_w - (t/s).(R q_xyz))."""
    out: list[float] = []
    for b in _blocks(q):
        rq = mat_vec(pose.R, (b[0], b[1], b[2]))
        out += list(rq) + [b[3] - sum(pose.t[i] / scale * rq[i] for i in range(3))]
    return out


def encode_rotation_only(pose: Pose, vec: list[float]) -> list[float]:
    """Khối trực giao diag(R, 1): giữ chuẩn, mù tịnh tiến."""
    out: list[float] = []
    for b in _blocks(vec):
        out += list(mat_vec(pose.R, (b[0], b[1], b[2]))) + [b[3]]
    return out


def _sinusoid(pos: Vec3, dim: int) -> list[float]:
    out = []
    for i in range(dim):
        axis = pos[i % 3]
        freq = 10000.0 ** (-(i // 3) / max(1, dim // 3))
        out.append(math.sin(axis * freq) if (i // 3) % 2 == 0 else math.cos(axis * freq))
    return out


def encode_absolute_3d(pose: Pose, vec: list[float]) -> list[float]:
    pe = _sinusoid(pose.t, len(vec))
    return [v + p for v, p in zip(vec, pe)]


def encode_rope_2d(uv: tuple[float, float], vec: list[float]) -> list[float]:
    """RoPE 2D: nửa đầu kênh quay theo u, nửa sau theo v (cặp kênh)."""
    out = list(vec)
    half = len(vec) // 2
    for start, coord in ((0, uv[0]), (half, uv[1])):
        for i in range(start, start + half - 1, 2):
            freq = 10000.0 ** (-(i - start) / half)
            ang = coord * freq
            c, s = math.cos(ang), math.sin(ang)
            a, b = vec[i], vec[i + 1]
            out[i] = a * c - b * s
            out[i + 1] = a * s + b * c
    return out


def dot(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def norm(a: list[float]) -> float:
    return math.sqrt(dot(a, a))


METHODS = ("rigid", "rotation_only", "absolute_3d", "rope_2d")


def encode_pair(
    method: str,
    tok_i: Token,
    tok_j: Token,
    q: list[float],
    k: list[float],
    scale: float = 1.0,
) -> tuple[list[float], list[float]]:
    if method == "rigid":
        return encode_query_rigid(tok_i.pose, q, scale), encode_key_rigid(
            tok_j.pose, k, scale
        )
    if method == "rotation_only":
        return encode_rotation_only(tok_i.pose, q), encode_rotation_only(tok_j.pose, k)
    if method == "absolute_3d":
        return encode_absolute_3d(tok_i.pose, q), encode_absolute_3d(tok_j.pose, k)
    if method == "rope_2d":
        return encode_rope_2d(tok_i.uv, q), encode_rope_2d(tok_j.uv, k)
    raise ValueError(method)


def score(
    method: str,
    tok_i: Token,
    tok_j: Token,
    q: list[float],
    k: list[float],
    scale: float = 1.0,
    qk_norm: bool = False,
) -> float:
    eq, ek = encode_pair(method, tok_i, tok_j, q, k, scale)
    if qk_norm:
        eq = [x / norm(eq) for x in eq]
        ek = [x / norm(ek) for x in ek]
    return dot(eq, ek)


def score_pairwise_oracle(
    tok_i: Token, tok_j: Token, q: list[float], k: list[float], scale: float = 1.0
) -> float:
    """``q^T rho_s(T_i^{-1} T_j) k`` tính thẳng theo cặp (oracle của rigid)."""
    rel = relative(tok_i.pose, tok_j.pose)
    return dot(q, encode_key_rigid(rel, k, scale))


def transform_token(g: Pose, tok: Token) -> Token:
    """Áp biến đổi toàn cục lên tư thế (uv/depth giữ nguyên: cùng ảnh)."""
    return Token(compose(g, tok.pose), tok.uv, tok.depth)


def f32(x: float) -> float:
    return struct.unpack("f", struct.pack("f", x))[0]


def score_f32(
    tok_i: Token, tok_j: Token, q: list[float], k: list[float], scale: float = 1.0
) -> float:
    """Điểm rigid khi vector đã mã hóa bị làm tròn float32 (lưu KV cache)."""
    eq = [f32(x) for x in encode_query_rigid(tok_i.pose, q, scale)]
    ek = [f32(x) for x in encode_key_rigid(tok_j.pose, k, scale)]
    return dot(eq, ek)


def random_content(rng: random.Random, dim: int = 32) -> list[float]:
    return [rng.gauss(0, 1) for _ in range(dim)]


def invariance_error(
    method: str,
    tokens: list[Token],
    g: Pose,
    rng: random.Random,
    dim: int = 32,
    scale: float = 1.0,
    qk_norm: bool = False,
) -> float:
    """Max |điểm sau - điểm trước| khi áp ``g`` lên mọi tư thế."""
    moved = [transform_token(g, t) for t in tokens]
    worst = 0.0
    for i, ti in enumerate(tokens):
        q = random_content(rng, dim)
        for j, tj in enumerate(tokens):
            k = random_content(rng, dim)
            before = score(method, ti, tj, q, k, scale, qk_norm)
            after = score(method, moved[i], moved[j], q, k, scale, qk_norm)
            worst = max(worst, abs(after - before))
    return worst
