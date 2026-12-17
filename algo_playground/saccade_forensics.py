"""Micro-saccadic response forensics (mô phỏng arXiv:2612.26024).

Paper "Micro-Saccadic Response Forensics" (Pandey & Chang, nộp 2026-12-16)
dịch ảnh nghi vấn đúng 1 pixel nhiều hướng, encode mỗi bản bằng encoder
kiểu tế bào dựng từ connectome mắt ruồi FlyVis 65 loại, căn chỉnh ngược
đặc trưng và ghi lại mức bất đồng: vùng bị chỉnh sửa (blur, noise,
resampling, recompression) bất đồng khác vùng nguyên vì các phép sửa đổi
độ cong cục bộ của đặc trưng. Với encoder tuyến tính có stride, paper
chứng minh đáp ứng đã căn chỉnh là đạo hàm bậc hai có thang của đặc
trưng. Trên phép chỉnh sửa chưa thấy khi huấn luyện, probing nâng pixel
F1 từ 0,199 (đối chứng tĩnh cùng số tham số) lên 0,617; encoder giữ
nguyên bậc (degree-preserving) và encoder không đồ thị đạt 0,624/0,627
ngang connectome đo thật (0,617) — ruồi đóng góp chiến lược probing chứ
không phải wiring chính xác; trên 8 tập generator chưa thấy F1 0,607,
hơn TruFor huấn luyện lại +0,071.

Bản mô phỏng này không tái lập benchmark; nó dựng đồ chơi có oracle sạch
để kiểm cơ chế:

- ``aligned_disagreement``: dịch ±1 pixel, encode stride 2, căn chỉnh
  ngược bằng nội suy song tuyến trên lưới đặc trưng. Với encoder tuyến
  tính đáp ứng đúng bằng ``-(1/2)`` hiệu bậc hai của trường đặc trưng
  (kiểm chứng tới sai số máy), hệ số sinusoid ``1-cos k`` mỗi trục.
  Hệ quả sắc: shift là bội của stride thì căn chỉnh nguyên ô, bất đồng
  đúng bằng 0 — probing chỉ sống ở shift dưới stride; encoder stride 1
  mù hoàn toàn.
- Thống kê cửa sổ trên lưới: ``R`` = RMS(bất đồng)/RMS(đặc trưng trừ
  trung bình), ``AL`` = hệ số hồi quy bất đồng lên đặc trưng (độ cong
  hiệu dụng), ``Rg`` = RMS(bất đồng)/RMS(gradient từ khung dịch),
  ``RES`` = phần bất đồng không giải thích được bởi độ cong. Đối chứng
  tĩnh chỉ từ một khung: ``E`` = năng lượng đặc trưng, ``R2`` = tỉ số
  Laplacian lag-stride trên chính lưới tĩnh. Điểm là độ lệch chuẩn hóa
  theo phân phối tự nhiên (trung vị + MAD từ ảnh sạch hiệu chuẩn).
- ``apply_edit``: blur/noise/resample/pixelate/blocky/quantize cùng hai
  phép sửa giữ nguyên độ cong (contrast, dịch pha) và swap cùng phổ —
  điểm mù theo cấu trúc của probing.
- ``collect_scores``/``auc``/``best_f1``: gộp điểm trong/ngoài vùng sửa
  (loại vành biên), đo AUC, F1 oracle và F1 chuyển giao ngưỡng hiệu
  chuẩn trên một loại sửa sang loại chưa thấy.

Giới hạn: texture sinusoid tổng hợp thay ảnh tự nhiên, encoder một kênh
một lớp (paper dùng encoder connectome nhiều lớp học được), tham chiếu
tự nhiên là trung vị/MAD chứ không phải localizer huấn luyện, mặt nạ
đánh giá trên lưới stride đã xói biên nên không tính lỗi định vị vành.
"""

from __future__ import annotations

import math
import random

Image = list[list[float]]

IDENTITY_KERNEL: Image = [[0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.0]]
BOX_KERNEL: Image = [[1.0 / 9.0] * 3 for _ in range(3)]
GAUSS_KERNEL: Image = [[1.0 / 16.0, 2.0 / 16.0, 1.0 / 16.0],
                       [2.0 / 16.0, 4.0 / 16.0, 2.0 / 16.0],
                       [1.0 / 16.0, 2.0 / 16.0, 1.0 / 16.0]]
SOBEL_X_KERNEL: Image = [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]

DEFAULT_TEX = dict(ncomp=64, amp_pow=0.0, kmin=0.35, kmax=1.1)
EDIT_KINDS = ("blur", "noise", "resample", "pixelate", "blocky", "quantize",
              "contrast", "phase", "swap")


# --------------------------------------------------------------------------
# Texture và phép chỉnh sửa
# --------------------------------------------------------------------------

def make_texture(h: int = 64, w: int = 64, seed: int = 0, ncomp: int = 64,
                 kmin: float = 0.35, kmax: float = 1.1, amp_pow: float = 0.0,
                 aniso_sd: float | None = None) -> Image:
    """Ảnh tổng hợp: tổng sinusoid phổ log-đều [kmin, kmax], RMS chuẩn hóa 1.

    ``aniso_sd``: độ lệch chuẩn hướng sóng quanh trục kx (rad); None là
    đẳng hướng. Texture nhiều thành phần để phổ cục bộ ổn định theo cửa sổ.
    """
    rng = random.Random(seed)
    comps = []
    for _ in range(ncomp):
        k = math.exp(rng.uniform(math.log(kmin), math.log(kmax)))
        if aniso_sd is None:
            th = rng.uniform(0.0, 2.0 * math.pi)
        else:
            th = rng.gauss(0.0, aniso_sd)
        comps.append((k * math.cos(th), k * math.sin(th),
                      rng.uniform(0.0, 2.0 * math.pi), k ** -amp_pow))
    # sin(kx*x + ky*y + p) = sin(kx*x)cos(ky*y+p) + cos(kx*x)sin(ky*y+p):
    # tách biến để tránh một phép sin cho mỗi (pixel, thành phần).
    img = [[0.0] * w for _ in range(h)]
    for kx, ky, p, a in comps:
        sx = [a * math.sin(kx * x) for x in range(w)]
        cx = [a * math.cos(kx * x) for x in range(w)]
        for y in range(h):
            cy = math.cos(ky * y + p)
            sy = math.sin(ky * y + p)
            row = img[y]
            for x in range(w):
                row[x] += sx[x] * cy + cx[x] * sy
    rms = math.sqrt(sum(v * v for row in img for v in row) / (h * w))
    return [[v / rms for v in row] for row in img]


def sinusoid(h: int, w: int, kx: float, ky: float, amp: float = 1.0,
             phase: float = 0.0) -> Image:
    return [[amp * math.sin(kx * x + ky * y + phase) for x in range(w)]
            for y in range(h)]


def conv2d_wrap(img: Image, kernel: Image) -> Image:
    """Chập cùng kích thước, đệm vòng (wrap) để dịch ảnh là đẳng cấu chính xác."""
    h, w = len(img), len(img[0])
    kh, kw = len(kernel), len(kernel[0])
    oy, ox = kh // 2, kw // 2
    out = [[0.0] * w for _ in range(h)]
    for y in range(h):
        for x in range(w):
            s = 0.0
            for j in range(kh):
                row = img[(y + j - oy) % h]
                krow = kernel[j]
                for i in range(kw):
                    s += krow[i] * row[(x + i - ox) % w]
            out[y][x] = s
    return out


def shift_image(img: Image, dy: int, dx: int) -> Image:
    """Dịch nội dung đi (dy, dx): out[y][x] = img[y-dy][x-dx], vòng biên."""
    h, w = len(img), len(img[0])
    return [[img[(y - dy) % h][(x - dx) % w] for x in range(w)]
            for y in range(h)]


def gauss_blur(img: Image, sigma: float) -> Image:
    r = max(1, int(3.0 * sigma + 0.5))
    k = [math.exp(-i * i / (2.0 * sigma * sigma)) for i in range(-r, r + 1)]
    s = sum(k)
    k = [v / s for v in k]
    return conv2d_wrap(conv2d_wrap(img, [k]), [[v] for v in k])


def _bilinear(field: Image, yy: float, xx: float) -> float:
    h, w = len(field), len(field[0])
    y0, x0 = math.floor(yy), math.floor(xx)
    ty, tx = yy - y0, xx - x0
    return ((1 - ty) * (1 - tx) * field[y0 % h][x0 % w]
            + (1 - ty) * tx * field[y0 % h][(x0 + 1) % w]
            + ty * (1 - tx) * field[(y0 + 1) % h][x0 % w]
            + ty * tx * field[(y0 + 1) % h][(x0 + 1) % w])


def apply_edit(img: Image, kind: str, rect: tuple[int, int, int, int],
               seed: int = 0, **kw) -> Image:
    """Chỉnh sửa vùng chữ nhật rect=(y0,x0,y1,x1); ngoài vùng giữ nguyên.

    blur(sigma=1.5), noise(sigma=0.35), resample(factor=2: lấy mẫu rồi
    nội suy song tuyến), pixelate(factor=2), blocky(factor=4, alpha=0.6:
    trộn về trung bình khối, giả recompression), quantize(step=0.8),
    contrast(factor=1.6), phase (dịch nội dung 1 pixel trong vùng),
    swap (thay bằng texture cùng phổ khác seed; cần tex_kw).
    """
    h, w = len(img), len(img[0])
    y0, x0, y1, x1 = rect
    rng = random.Random(seed)
    if kind == "blur":
        src = gauss_blur(img, kw.get("sigma", 1.5))
    elif kind == "noise":
        sd = kw.get("sigma", 0.35)
        src = [[img[y][x] + rng.gauss(0.0, sd) for x in range(w)]
               for y in range(h)]
    elif kind == "resample":
        f = kw.get("factor", 2)
        small = [[img[y][x] for x in range(0, w, f)] for y in range(0, h, f)]
        src = [[_bilinear(small, y / f, x / f) for x in range(w)]
               for y in range(h)]
    elif kind == "pixelate":
        f = kw.get("factor", 2)
        src = [[img[(y // f) * f][(x // f) * f] for x in range(w)]
               for y in range(h)]
    elif kind == "blocky":
        f = kw.get("factor", 4)
        a = kw.get("alpha", 0.6)
        src = [[0.0] * w for _ in range(h)]
        for y in range(h):
            for x in range(w):
                by, bx = (y // f) * f, (x // f) * f
                m = sum(img[(by + j) % h][(bx + i) % w]
                        for j in range(f) for i in range(f)) / (f * f)
                src[y][x] = (1 - a) * img[y][x] + a * m
    elif kind == "quantize":
        q = kw.get("step", 0.8)
        src = [[round(v / q) * q for v in row] for row in img]
    elif kind == "contrast":
        a = kw.get("factor", 1.6)
        src = [[v * a for v in row] for row in img]
    elif kind == "phase":
        src = shift_image(img, kw.get("dy", 1), kw.get("dx", 0))
    elif kind == "swap":
        src = make_texture(h, w, seed=seed + 777777, **kw.get("tex_kw", DEFAULT_TEX))
    elif kind == "none":
        src = img
    else:
        raise ValueError(f"loại chỉnh sửa không biết: {kind}")
    out = [row[:] for row in img]
    for y in range(y0, y1):
        for x in range(x0, x1):
            out[y][x] = src[y][x]
    return out


# --------------------------------------------------------------------------
# Encoder và đáp ứng probing
# --------------------------------------------------------------------------

def encode(img: Image, kernel: Image = IDENTITY_KERNEL, stride: int = 2,
           dy: int = 0, dx: int = 0, activation=None) -> Image:
    """Dịch ảnh (dy,dx), chập kernel, kích hoạt điểm, lấy mẫu lưới stride."""
    g = conv2d_wrap(shift_image(img, dy, dx), kernel)
    if activation is not None:
        g = [[activation(v) for v in row] for row in g]
    return [[g[y][x] for x in range(0, len(img[0]), stride)]
            for y in range(0, len(img), stride)]


def feature_field(img: Image, kernel: Image = IDENTITY_KERNEL,
                  activation=None) -> Image:
    """Trường đặc trưng đầy đủ độ phân giải g = act(conv(img))."""
    g = conv2d_wrap(img, kernel)
    if activation is not None:
        g = [[activation(v) for v in row] for row in g]
    return g


def _sample_field(g: Image, stride: int, dy: int, dx: int) -> Image:
    """Encode bản dịch (dy,dx) từ trường g: mẫu g tại (stride*n - shift)."""
    h, w = len(g), len(g[0])
    return [[g[(stride * y - dy) % h][(stride * x - dx) % w]
             for x in range(w // stride)] for y in range(h // stride)]


def _realign(f: Image, fy: float, fx: float) -> Image:
    """Căn chỉnh ngược lưới đặc trưng đi (fy, fx) ô bằng nội suy song tuyến."""
    h, w = len(f), len(f[0])
    return [[_bilinear(f, y + fy, x + fx) for x in range(w)] for y in range(h)]


def disagreement_from_field(g: Image, stride: int = 2, shift: int = 1,
                            directions=((0, 1), (1, 0))) -> tuple[Image, list[Image]]:
    """Bất đồng căn chỉnh theo từng hướng, tính từ trường đặc trưng g.

    Với mỗi hướng u: encode hai bản dịch ±shift*u, căn chỉnh ngược
    shift/stride ô, D = f0 - trung bình hai bản đã căn chỉnh. Encoder
    tuyến tính, shift=1, stride=2: D = -(1/2) hiệu bậc hai của g trên
    lưới. Shift là bội của stride: căn chỉnh nguyên ô, D = 0 chính xác.
    """
    f0 = _sample_field(g, stride, 0, 0)
    h, w = len(f0), len(f0[0])
    Ds = []
    for dy, dx in directions:
        acc = [[0.0] * w for _ in range(h)]
        for sgn in (1, -1):
            fs = _sample_field(g, stride, sgn * shift * dy, sgn * shift * dx)
            back = _realign(fs, sgn * shift * dy / stride,
                            sgn * shift * dx / stride)
            for y in range(h):
                for x in range(w):
                    acc[y][x] += back[y][x]
        Ds.append([[f0[y][x] - acc[y][x] / 2.0 for x in range(w)]
                   for y in range(h)])
    return f0, Ds


def aligned_disagreement(img: Image, kernel: Image = IDENTITY_KERNEL,
                         stride: int = 2, shift: int = 1,
                         directions=((0, 1), (1, 0)), activation=None
                         ) -> tuple[Image, list[Image]]:
    """Đường tham chiếu: dịch ảnh thật rồi encode từng bản (chậm, để đối chiếu)."""
    f0 = encode(img, kernel, stride, 0, 0, activation)
    h, w = len(f0), len(f0[0])
    Ds = []
    for dy, dx in directions:
        acc = [[0.0] * w for _ in range(h)]
        for sgn in (1, -1):
            fs = encode(img, kernel, stride, sgn * shift * dy,
                        sgn * shift * dx, activation)
            back = _realign(fs, sgn * shift * dy / stride,
                            sgn * shift * dx / stride)
            for y in range(h):
                for x in range(w):
                    acc[y][x] += back[y][x]
        Ds.append([[f0[y][x] - acc[y][x] / 2.0 for x in range(w)]
                   for y in range(h)])
    return f0, Ds


def second_difference(g: Image, direction=(0, 1), stride: int = 2) -> Image:
    """-(1/2) hiệu bậc hai của g theo hướng, trên lưới stride: oracle giải tích.

    Chỉ hướng trục mới trùng đáp ứng probing: hướng chéo qua nội suy
    song tuyến cho trung bình 4 góc chéo (hệ số sinusoid 1-cos kx*cos ky),
    không phải hiệu bậc hai chéo.
    """
    dy, dx = direction
    h, w = len(g), len(g[0])
    return [[g[stride * y][stride * x]
             - (g[(stride * y - dy) % h][(stride * x - dx) % w]
                + g[(stride * y + dy) % h][(stride * x + dx) % w]) / 2.0
             for x in range(w // stride)] for y in range(h // stride)]


def sinusoid_response_factor(k: float) -> float:
    """Hệ số đáp ứng trục cho sóng sin tần số k: D = (1-cos k) * g."""
    return 1.0 - math.cos(k)


# --------------------------------------------------------------------------
# Thống kê cửa sổ
# --------------------------------------------------------------------------

def _window_sums(field: Image, radius: int) -> Image:
    """Tổng cửa sổ (2r+1)^2 vòng biên qua integral image trên trường đệm vòng."""
    h, w = len(field), len(field[0])
    r = radius
    ext = [[field[(y - r) % h][(x - r) % w] for x in range(w + 2 * r)]
           for y in range(h + 2 * r)]
    integ = [[0.0] * (w + 2 * r + 1) for _ in range(h + 2 * r + 1)]
    for y in range(h + 2 * r):
        rowsum = 0.0
        for x in range(w + 2 * r):
            rowsum += ext[y][x]
            integ[y + 1][x + 1] = integ[y][x + 1] + rowsum
    size = 2 * r + 1
    return [[integ[y + size][x + size] - integ[y][x + size]
             - integ[y + size][x] + integ[y][x]
             for x in range(w)] for y in range(h)]


def window_stats(img: Image, kernel: Image = IDENTITY_KERNEL, stride: int = 2,
                 shift: int = 1, directions=((0, 1), (1, 0)), radius: int = 3,
                 activation=None) -> dict[str, Image]:
    """Trường thống kê trên lưới stride: R, AL, Rg, RES (probing) và E, R2 (tĩnh).

    R   = RMS(bất đồng mọi hướng) / RMS(f0 - trung bình cửa sổ)
    AL  = hệ số hồi quy bất đồng lên (f0 - trung bình): độ cong hiệu dụng
    Rg  = RMS(bất đồng) / RMS(gradient từ khung dịch ±1)
    RES = RMS(phần dư bất đồng sau hồi quy AL) / RMS(f0 - trung bình)
    E   = RMS(f0 - trung bình)               (chỉ khung tĩnh)
    R2  = RMS(Laplacian lag-1 ô lưới của f0) / E  (chỉ khung tĩnh)
    """
    g = feature_field(img, kernel, activation)
    f0, Ds = disagreement_from_field(g, stride, shift, directions)
    h, w = len(f0), len(f0[0])
    # gradient từ khung dịch ±1 pixel (mẫu g lệch 1 quanh điểm lưới)
    gh, gw = len(g), len(g[0])
    gx = [[(g[stride * y][(stride * x + 1) % gw]
            - g[stride * y][(stride * x - 1) % gw]) / 2.0
           for x in range(w)] for y in range(h)]
    gy = [[(g[(stride * y + 1) % gh][stride * x]
            - g[(stride * y - 1) % gh][stride * x]) / 2.0
           for x in range(w)] for y in range(h)]
    d2x = [[f0[y][x] - (f0[y][(x - 1) % w] + f0[y][(x + 1) % w]) / 2.0
            for x in range(w)] for y in range(h)]
    d2y = [[f0[y][x] - (f0[(y - 1) % h][x] + f0[(y + 1) % h][x]) / 2.0
            for x in range(w)] for y in range(h)]

    def sq(f: Image) -> Image:
        return [[v * v for v in row] for row in f]

    sum_d = [[sum(D[y][x] for D in Ds) for x in range(w)] for y in range(h)]
    sum_d2 = [[sum(D[y][x] ** 2 for D in Ds) for x in range(w)]
              for y in range(h)]
    sum_g2 = [[gx[y][x] ** 2 + gy[y][x] ** 2 for x in range(w)]
              for y in range(h)]
    sum_l2 = [[d2x[y][x] ** 2 + d2y[y][x] ** 2 for x in range(w)]
              for y in range(h)]
    sum_df = [[sum_d[y][x] * f0[y][x] for x in range(w)] for y in range(h)]

    s_f = _window_sums(f0, radius)
    s_f2 = _window_sums(sq(f0), radius)
    s_d = _window_sums(sum_d, radius)
    s_d2 = _window_sums(sum_d2, radius)
    s_g2 = _window_sums(sum_g2, radius)
    s_l2 = _window_sums(sum_l2, radius)
    s_df = _window_sums(sum_df, radius)
    n = float((2 * radius + 1) ** 2)
    ndir = len(Ds)
    eps = 1e-12
    out = {k: [[0.0] * w for _ in range(h)]
           for k in ("R", "AL", "Rg", "RES", "E", "R2")}
    for y in range(h):
        for x in range(w):
            m = s_f[y][x] / n
            var = max(s_f2[y][x] / n - m * m, 0.0)
            e = math.sqrt(var)
            ds = s_d2[y][x]  # tổng bình phương bất đồng trong cửa sổ
            num = s_df[y][x] - m * s_d[y][x]
            den = ndir * var * n
            al = num / (den + eps)
            resid = max(ds - al * al * den, 0.0)
            out["E"][y][x] = e
            out["R"][y][x] = math.sqrt(ds / n) / (e + eps)
            out["AL"][y][x] = al
            out["Rg"][y][x] = math.sqrt(ds / (s_g2[y][x] + eps))
            out["RES"][y][x] = math.sqrt(resid / n) / (e + eps)
            out["R2"][y][x] = math.sqrt(s_l2[y][x] / n) / (e + eps)
    return out


# --------------------------------------------------------------------------
# Tham chiếu tự nhiên, điểm lệch, thu thập và đo
# --------------------------------------------------------------------------

def _median(vals: list[float]) -> float:
    s = sorted(vals)
    n = len(s)
    return s[n // 2] if n % 2 else 0.5 * (s[n // 2 - 1] + s[n // 2])


def natural_reference(nimg: int = 4, seed0: int = 500, tex_kw=None,
                      **stat_kw) -> dict[str, tuple[float, float]]:
    """Trung vị + thang MAD của từng thống kê trên ảnh sạch hiệu chuẩn.

    Thống kê dương (R, Rg, RES, E, R2) lấy trung vị/MAD trong không gian
    log; AL (có thể âm) trong không gian tuyến tính. Trả {tên: (tâm, thang)}.
    """
    vals: dict[str, list[float]] = {}
    for t in range(nimg):
        img = make_texture(seed=seed0 + t, **(tex_kw or DEFAULT_TEX))
        st = window_stats(img, **stat_kw)
        for k, field in st.items():
            vals.setdefault(k, []).extend(v for row in field for v in row)
    ref = {}
    for k, v in vals.items():
        if k == "AL":
            center = _median(v)
            scale = 1.4826 * _median([abs(x - center) for x in v]) + 1e-9
        else:
            lv = [math.log(max(x, 1e-12)) for x in v]
            center = _median(lv)
            scale = 1.4826 * _median([abs(x - center) for x in lv]) + 1e-9
        ref[k] = (center, scale)
    return ref


def deviation_scores(stats: dict[str, Image],
                     ref: dict[str, tuple[float, float]]) -> dict[str, Image]:
    """Điểm lệch chuẩn hóa từng thống kê + điểm gộp PROBE / STATIC.

    PROBE = z_R + z_AL + z_Rg (chỉ dùng khung probing);
    STATIC = z_E + z_R2 (chỉ khung tĩnh, proxy localizer tĩnh học được);
    COMBINED = PROBE + STATIC.
    """
    h, w = len(stats["R"]), len(stats["R"][0])
    out: dict[str, Image] = {}
    for k, field in stats.items():
        center, scale = ref[k]
        if k == "AL":
            out[k] = [[abs(field[y][x] - center) / scale for x in range(w)]
                      for y in range(h)]
        else:
            out[k] = [[abs(math.log(max(field[y][x], 1e-12)) - center) / scale
                       for x in range(w)] for y in range(h)]
    out["PROBE"] = [[out["R"][y][x] + out["AL"][y][x] + out["Rg"][y][x]
                     for x in range(w)] for y in range(h)]
    out["STATIC"] = [[out["E"][y][x] + out["R2"][y][x]
                      for x in range(w)] for y in range(h)]
    out["COMBINED"] = [[out["PROBE"][y][x] + out["STATIC"][y][x]
                        for x in range(w)] for y in range(h)]
    return out


def collect_scores(kind: str, ref: dict[str, tuple[float, float]],
                   nimg: int = 8, seed0: int = 100, patch: int = 28,
                   margin: int = 8, tex_kw=None, edit_kw=None,
                   **stat_kw) -> tuple[dict[str, list[float]], list[int]]:
    """Gộp điểm mọi điểm lưới trong vùng sửa (đã xói margin) vs ngoài vùng.

    Vành biên quanh vùng sửa bị loại khỏi cả hai lớp. Trả (điểm theo tên,
    nhãn 1=trong vùng sửa). Vị trí patch và seed texture cố định theo seed0
    nên các loại sửa so sánh trên cùng bộ ảnh nền.
    """
    stride = stat_kw.get("stride", 2)
    scores: dict[str, list[float]] = {}
    labels: list[int] = []
    for t in range(nimg):
        img = make_texture(seed=seed0 + t, **(tex_kw or DEFAULT_TEX))
        rng = random.Random(9000 + seed0 + t)
        size = len(img)
        y0 = rng.randrange(6, size - 6 - patch)
        x0 = rng.randrange(6, size - 6 - patch)
        rect = (y0, x0, y0 + patch, x0 + patch)
        kw = dict(edit_kw or {})
        if kind == "swap":
            kw.setdefault("tex_kw", tex_kw or DEFAULT_TEX)
        ed = apply_edit(img, kind, rect, seed=seed0 + t, **kw)
        dev = deviation_scores(window_stats(ed, **stat_kw), ref)
        lh, lw = len(dev["R"]), len(dev["R"][0])
        for y in range(lh):
            for x in range(lw):
                cy, cx = stride * y, stride * x
                inside = (rect[0] + margin <= cy < rect[2] - margin
                          and rect[1] + margin <= cx < rect[3] - margin)
                outside = (cy < rect[0] - margin or cy >= rect[2] + margin
                           or cx < rect[1] - margin or cx >= rect[3] + margin)
                if inside or outside:
                    for k, field in dev.items():
                        scores.setdefault(k, []).append(field[y][x])
                    labels.append(1 if inside else 0)
    return scores, labels


def auc(scores: list[float], labels: list[int]) -> float:
    """AUC Mann-Whitney với hạng trung bình cho hòa."""
    pairs = sorted(zip(scores, labels))
    npos = sum(labels)
    nneg = len(labels) - npos
    if npos == 0 or nneg == 0:
        raise ValueError("cần cả hai lớp")
    rank_sum = 0.0
    i = 0
    while i < len(pairs):
        j = i
        while j + 1 < len(pairs) and pairs[j + 1][0] == pairs[i][0]:
            j += 1
        avg_rank = (i + j) / 2.0 + 1.0
        rank_sum += avg_rank * sum(p[1] for p in pairs[i:j + 1])
        i = j + 1
    return (rank_sum - npos * (npos + 1) / 2.0) / (npos * nneg)


def f1_at(scores: list[float], labels: list[int], threshold: float) -> float:
    tp = sum(1 for s, l in zip(scores, labels) if s >= threshold and l)
    fp = sum(1 for s, l in zip(scores, labels) if s >= threshold and not l)
    fn = sum(1 for s, l in zip(scores, labels) if s < threshold and l)
    if tp == 0:
        return 0.0
    return 2.0 * tp / (2.0 * tp + fp + fn)


def best_f1(scores: list[float], labels: list[int]) -> tuple[float, float]:
    """F1 tốt nhất theo ngưỡng oracle và ngưỡng đạt nó (quét giảm dần O(n log n))."""
    pairs = sorted(zip(scores, labels), reverse=True)
    total_pos = sum(labels)
    tp = fp = 0
    best, best_thr = 0.0, float("inf")
    i = 0
    while i < len(pairs):
        j = i
        while j < len(pairs) and pairs[j][0] == pairs[i][0]:
            if pairs[j][1]:
                tp += 1
            else:
                fp += 1
            j += 1
        fn = total_pos - tp
        if tp:
            f = 2.0 * tp / (2.0 * tp + fp + fn)
            if f > best:
                best, best_thr = f, pairs[i][0]
        i = j
    return best, best_thr
