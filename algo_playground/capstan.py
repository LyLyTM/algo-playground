"""Ma sát capstan: dây quấn quanh trống, khuếch đại lực hàm mũ (mô phỏng MuJoCo 4.2).

MuJoCo 4.2.0 (Google DeepMind, 2026-12-16,
https://mujoco.readthedocs.io/en/latest/changelog.html) thêm ma sát capstan
cho spatial tendon: khối ràng buộc ``mjCNSTR_FRICTION_CAPSTAN`` giữ tỉ lệ lực
căng hai đầu dây trong giới hạn Euler--Eytelwein, có trong cả MJX/Warp. Hãng
báo ``primalnoslip`` nhanh 1,2--2,1x trên model ví dụ và CPU tổng quát
~1,09x (số hãng công bố, chưa tự tái lập ở đây).

Vật lý rút gọn được kiểm chứng ở đây: dây mềm quấn quanh trống cố định một
góc tiếp xúc ``beta`` (radian), hệ số ma sát ``mu``. Lực căng dọc dây tuân
``|dT/dtheta| <= mu * T`` khi dính (stick), nên với ``u = integral mu dtheta``
tọa độ biến đổi, ``x = log T`` là hàm 1-Lipschitz theo ``u`` và

    exp(-M) <= T_load / T_hold <= exp(M),        M = sum_i mu_i * beta_i

là toàn bộ điều kiện cân bằng (Euler--Eytelwein). Ba hệ quả thường bị mô
hình ma sát tuyến tính (``F <= mu * N`` với N cho trước) bỏ sót:

- **Khuếch đại hàm mũ**: mỗi vòng quấn nhân tỉ lệ giữ được với
  ``exp(2*pi*mu)``; lực giữ nhỏ khống chế tải lớn, nhưng cũng vì thế
  *vùng chết* (deadband) hai chiều rộng ``exp(2M)`` -- hạ tải có kiểm soát
  cần lực giữ nằm trong một khoảng, quá tay là kéo ngược.
- **Profile lực căng không duy nhất khi dính**: chỉ hai đầu mút và ràng
  buộc Lipschitz là cố định; phần trong nhớ lịch sử nạp tải. Đổi tải một
  phần chỉ làm trượt một vùng từ đầu tải lan vào (partial slip), vùng dính
  giữ nguyên profile cũ -- trễ (hysteresis) đo được, và đảo chiều hoàn toàn
  cần tỉ lệ lực căng quét qua ``exp(2M)``.
- **Bất định của mu bị khuếch đại theo góc quấn**: ``log`` tỉ lệ giữ được
  tỉ lệ với ``mu * beta`` nên sai số tương đối của mu nhân thẳng vào số mũ;
  thiết kế theo mu danh nghĩa và thiết kế theo phân vị tin cậy cho số vòng
  quấn khác nhau rõ rệt. Tương tự, mu tĩnh suy giảm về mu động theo thời
  gian (creep) biến một cấu hình "đang dính" thành trượt sau thời gian
  dạng đóng.

Mọi đại lượng đều có dạng đóng làm oracle: giới hạn Euler--Eytelwein,
profile sắp trượt, độ sâu vùng trượt từng phần, thời gian creep tới trượt,
xác suất giữ được khi mu lognormal (qua ``math.erf``), và gia tốc khi đã
trượt với mu động.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

__all__ = [
    "Segment",
    "Capstan",
    "PartialSlip",
    "wraps_for_ratio",
    "creep_time_to_slip",
    "hold_probability",
    "mu_quantile",
    "slip_acceleration",
]


@dataclass(frozen=True)
class Segment:
    """Một đoạn tiếp xúc: hệ số ma sát ``mu`` trên góc quấn ``beta`` radian."""

    mu: float
    beta: float

    def __post_init__(self) -> None:
        if self.mu < 0:
            raise ValueError("mu phải >= 0")
        if self.beta < 0:
            raise ValueError("beta phải >= 0")

    @property
    def exponent(self) -> float:
        """Đóng góp vào số mũ Euler--Eytelwein của đoạn này."""
        return self.mu * self.beta


class Capstan:
    """Dây qua một chuỗi đoạn tiếp xúc (nhiều trống / nhiều vòng / mu khác nhau).

    Đầu ``hold`` là đầu giữ (lực nhỏ), đầu ``load`` là đầu tải. Thứ tự đoạn
    tính từ đầu hold sang đầu load; tổng số mũ ``M`` không phụ thuộc thứ tự
    nhưng profile lực căng trung gian thì có.
    """

    def __init__(self, segments):
        segs = tuple(segments)
        if not segs:
            raise ValueError("cần ít nhất một đoạn tiếp xúc")
        self.segments = segs

    @classmethod
    def wraps(cls, mu: float, n_wraps: float) -> "Capstan":
        """Một trống, ``n_wraps`` vòng quấn (có thể lẻ)."""
        if n_wraps < 0:
            raise ValueError("n_wraps phải >= 0")
        return cls([Segment(mu, 2.0 * math.pi * n_wraps)])

    @property
    def exponent(self) -> float:
        """M = sum mu_i * beta_i, số mũ Euler--Eytelwein toàn chuỗi."""
        return sum(s.exponent for s in self.segments)

    @property
    def total_beta(self) -> float:
        return sum(s.beta for s in self.segments)

    @property
    def max_ratio(self) -> float:
        """Tỉ lệ T_load/T_hold lớn nhất còn dính: exp(M)."""
        return math.exp(self.exponent)

    @property
    def deadband_ratio(self) -> float:
        """Bề rộng vùng chết hai chiều: exp(2M)."""
        return math.exp(2.0 * self.exponent)

    def max_load(self, hold: float) -> float:
        """Tải lớn nhất lực giữ ``hold`` khống chế được trước khi trượt."""
        _positive(hold, "hold")
        return hold * self.max_ratio

    def min_load(self, hold: float) -> float:
        """Tải nhỏ nhất trước khi lực giữ kéo ngược dây (trượt chiều kia)."""
        _positive(hold, "hold")
        return hold / self.max_ratio

    def hold_range(self, load: float) -> tuple[float, float]:
        """Khoảng lực giữ giữ tải đứng yên: [load*exp(-M), load*exp(M)]."""
        _positive(load, "load")
        return load / self.max_ratio, load * self.max_ratio

    def required_hold(self, load: float, safety: float = 1.0) -> float:
        """Lực giữ tối thiểu để khống chế ``load`` với hệ số an toàn trên tỉ lệ."""
        _positive(load, "load")
        if safety <= 0:
            raise ValueError("safety phải > 0")
        return load * safety / self.max_ratio

    def state(self, load: float, hold: float) -> str:
        """``stick`` / ``slip_load`` (tải thắng) / ``slip_hold`` (giữ kéo ngược)."""
        _positive(load, "load")
        _positive(hold, "hold")
        log_ratio = math.log(load / hold)
        if log_ratio > self.exponent:
            return "slip_load"
        if log_ratio < -self.exponent:
            return "slip_hold"
        return "stick"

    def log_margin(self, load: float, hold: float) -> float:
        """Khoảng cách log tới biên trượt gần nhất; âm nghĩa là đang trượt."""
        _positive(load, "load")
        _positive(hold, "hold")
        return self.exponent - abs(math.log(load / hold))

    def impending_profile(self, hold: float, direction: int = +1) -> list[float]:
        """Lực căng tại các nút đoạn khi sắp trượt.

        ``direction=+1``: tải sắp thắng, lực căng tăng hàm mũ từ hold sang
        load. ``direction=-1``: lực giữ sắp kéo ngược, profile dốc ngược.
        Đây là hai profile biên; mọi profile dính đều nằm giữa chúng theo
        từng điểm (cùng hai đầu mút cố định).
        """
        _positive(hold, "hold")
        if direction not in (+1, -1):
            raise ValueError("direction phải là +1 hoặc -1")
        profile = [hold]
        x = math.log(hold)
        for seg in self.segments:
            x += direction * seg.exponent
            profile.append(math.exp(x))
        return profile

    def peak_pressure_segment(self, hold: float) -> int:
        """Chỉ số đoạn chịu lực căng trung bình cao nhất khi sắp trượt (+1).

        Áp lực pháp tuyến cục bộ tỉ lệ lực căng, nên đoạn cuối phía tải
        luôn nóng nhất; thứ tự mu cao/thấp dời điểm nóng này đi.
        """
        profile = self.impending_profile(hold, +1)
        means = [(profile[i] + profile[i + 1]) / 2.0
                 for i in range(len(self.segments))]
        return max(range(len(means)), key=lambda i: means[i])


def _positive(value: float, name: str) -> None:
    if value <= 0:
        raise ValueError(f"{name} phải > 0")


def wraps_for_ratio(mu: float, ratio: float, safety: float = 1.0) -> float:
    """Số vòng quấn cần để giữ tỉ lệ tải/giữ ``ratio`` (dạng đóng)."""
    if mu <= 0:
        raise ValueError("mu phải > 0")
    if ratio <= 0 or safety <= 0:
        raise ValueError("ratio và safety phải > 0")
    need = math.log(ratio * safety)
    return max(0.0, need) / (2.0 * math.pi * mu)


class PartialSlip:
    """Profile log-lực-căng có trí nhớ: trượt từng phần và hysteresis.

    Tọa độ ``u`` chạy 0..M (u = integral mu dtheta); profile ``x(u)=log T``
    là 1-Lipschitz. Khi đầu tải đổi lực căng, profile mới là profile cũ kẹp
    giữa hai bao Lipschitz từ đầu tải mới:

        x_new(u) = clamp(x_old(u), x_load - (M-u), x_load + (M-u))

    Vùng mà bao chạm vào là vùng trượt (profile bị viết lại với độ dốc
    +-1), vùng còn lại dính và giữ nguyên -- đây là cơ chế partial slip
    cổ điển, cho độ sâu vùng trượt và vòng hysteresis dạng đóng. Đầu hold
    cố định trong suốt quá trình (profile khởi tạo phải khớp nó).

    Profile lưu dạng danh sách điểm gãy (u, x) tuyến tính từng đoạn.
    """

    def __init__(self, capstan: Capstan, hold: float, load: float):
        _positive(hold, "hold")
        _positive(load, "load")
        if capstan.state(load, hold) != "stick":
            raise ValueError("cấu hình khởi tạo phải dính (stick)")
        self.capstan = capstan
        self.hold = hold
        self.load = load
        # Khởi tạo từ trạng thái không ứng suất ma sát: nội suy tuyến tính
        # trong tọa độ u giữa hai đầu (độ dốc |log ratio|/M <= 1 khi dính).
        m = capstan.exponent
        x0, x1 = math.log(hold), math.log(load)
        self._points = [(0.0, x0), (m, x1)] if m > 0 else [(0.0, x0)]

    @classmethod
    def from_impending(cls, capstan: Capstan, hold: float,
                       direction: int = +1) -> "PartialSlip":
        """Khởi tạo ở profile sắp trượt (độ dốc +-1 khắp nơi)."""
        load = hold * math.exp(direction * capstan.exponent)
        obj = cls.__new__(cls)
        obj.capstan = capstan
        obj.hold = hold
        obj.load = load
        m = capstan.exponent
        x0 = math.log(hold)
        obj._points = [(0.0, x0), (m, x0 + direction * m)] if m > 0 else [(0.0, x0)]
        return obj

    @property
    def points(self) -> list[tuple[float, float]]:
        return list(self._points)

    def profile_at(self, u: float) -> float:
        """Lực căng tại tọa độ u (0 = đầu hold, M = đầu load)."""
        pts = self._points
        if u <= pts[0][0]:
            return math.exp(pts[0][1])
        for (u0, x0), (u1, x1) in zip(pts, pts[1:]):
            if u <= u1:
                if u1 == u0:
                    return math.exp(x1)
                return math.exp(x0 + (x1 - x0) * (u - u0) / (u1 - u0))
        return math.exp(pts[-1][1])

    def set_load(self, load: float) -> float:
        """Đổi lực căng đầu tải; trả về độ sâu vùng trượt (theo tọa độ u).

        Độ sâu 0 nghĩa là đổi tải được hấp thụ hoàn toàn trong vùng dính
        đàn hồi của mô hình này (profile trong không đổi, chỉ điểm cuối
        nhảy trong bao Lipschitz) -- thực tế là giới hạn của mô hình cứng;
        độ sâu M nghĩa là trượt toàn bộ, profile bị viết lại khắp nơi.
        """
        _positive(load, "load")
        if self.capstan.state(load, self.hold) != "stick":
            raise ValueError("tải mới ngoài vùng dính: dây trượt toàn bộ")
        m = self.capstan.exponent
        x_load = math.log(load)
        # Điểm gãy ứng viên: điểm cũ + giao của bao với từng đoạn cũ.
        candidates = {0.0, m}
        for u, _ in self._points:
            candidates.add(u)
        for (u0, x0), (u1, x1) in zip(self._points, self._points[1:]):
            if u1 == u0:
                continue
            slope = (x1 - x0) / (u1 - u0)
            for sign in (+1, -1):
                # x0 + slope*(u-u0) = x_load + sign*(m-u)
                denom = slope + sign
                if abs(denom) < 1e-12:
                    continue
                u = (x_load + sign * m - x0 + slope * u0) / denom
                if u0 < u < u1:
                    candidates.add(u)
        def clamped(u: float) -> tuple[float, float]:
            x_old = math.log(self.profile_at(u))
            lo = x_load - (m - u)
            hi = x_load + (m - u)
            return x_old, min(max(x_old, lo), hi)

        ordered = sorted(candidates)
        new_points = [(u, clamped(u)[1]) for u in ordered]
        # Độ sâu vùng trượt: khoảng bị viết lại là hợp các khoảng con mà
        # điểm giữa bị kẹp (chỉ điểm cuối nhảy thì độ sâu vẫn 0).
        slip_depth = 0.0
        for a, b in zip(ordered, ordered[1:]):
            x_old, x_new = clamped((a + b) / 2.0)
            if abs(x_new - x_old) > 1e-12:
                slip_depth = max(slip_depth, m - a)
        # Điểm cuối phải đúng tải mới kể cả khi bao không chạm profile cũ.
        new_points[-1] = (m, x_load)
        self._points = _simplify(new_points)
        self.load = load
        return slip_depth

    def profile_l1(self, other: "PartialSlip") -> float:
        """Khoảng cách L1 giữa hai profile log-lực-căng (diện tích hysteresis)."""
        m = self.capstan.exponent
        cuts = {0.0, m}
        for u, _ in self._points + other._points:
            cuts.add(u)
        total = 0.0
        ordered = sorted(cuts)
        for a, b in zip(ordered, ordered[1:]):
            # Hiệu tuyến tính từng đoạn; tích phân |.| chính xác qua điểm 0.
            da = math.log(self.profile_at(a)) - math.log(other.profile_at(a))
            db = math.log(self.profile_at(b)) - math.log(other.profile_at(b))
            if da == 0.0 and db == 0.0:
                continue
            if da * db >= 0:
                total += (abs(da) + abs(db)) / 2.0 * (b - a)
            else:
                frac = abs(da) / (abs(da) + abs(db))
                total += (abs(da) * frac + abs(db) * (1.0 - frac)) / 2.0 * (b - a)
        return total


def _simplify(points: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Bỏ điểm gãy thẳng hàng để profile không phình theo số lần đổi tải."""
    if len(points) <= 2:
        return points
    out = [points[0]]
    for prev, cur, nxt in zip(points, points[1:], points[2:]):
        (u0, x0), (u1, x1), (u2, x2) = prev, cur, nxt
        if u1 == u0 or u2 == u1:
            continue
        slope_a = (x1 - x0) / (u1 - u0)
        slope_b = (x2 - x1) / (u2 - u1)
        if abs(slope_a - slope_b) > 1e-12:
            out.append(cur)
    out.append(points[-1])
    return out


def creep_time_to_slip(mu_static: float, mu_kinetic: float, beta: float,
                       ratio: float, tau: float) -> float:
    """Thời gian tới khi trượt nếu mu suy giảm hàm mũ mu_s -> mu_k.

    ``mu(t) = mu_k + (mu_s - mu_k) exp(-t/tau)``; trượt khi
    ``mu(t) * beta = log(ratio)``. Trả ``inf`` nếu tỉ lệ vẫn dính ngay cả ở
    mu động, ``0`` nếu đã trượt ngay từ đầu.
    """
    if not (mu_static >= mu_kinetic >= 0):
        raise ValueError("cần mu_static >= mu_kinetic >= 0")
    if beta <= 0 or tau <= 0 or ratio <= 0:
        raise ValueError("beta, tau, ratio phải > 0")
    need_mu = math.log(ratio) / beta
    if need_mu <= mu_kinetic:
        return math.inf
    if need_mu >= mu_static:
        return 0.0
    return tau * math.log((mu_static - mu_kinetic) / (need_mu - mu_kinetic))


def _norm_cdf(z: float) -> float:
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def hold_probability(mu_median: float, mu_sigma: float, beta: float,
                     ratio: float) -> float:
    """P(giữ được) khi mu lognormal (trung vị ``mu_median``, sigma log ``mu_sigma``).

    Giữ được iff ``mu >= log(ratio)/beta``; dạng đóng qua CDF chuẩn.
    """
    if mu_median <= 0 or mu_sigma <= 0 or beta <= 0 or ratio <= 0:
        raise ValueError("mu_median, mu_sigma, beta, ratio phải > 0")
    need_mu = math.log(ratio) / beta
    if need_mu <= 0:
        return 1.0
    z = (math.log(need_mu) - math.log(mu_median)) / mu_sigma
    return 1.0 - _norm_cdf(z)


def mu_quantile(mu_median: float, mu_sigma: float, prob: float) -> float:
    """Phân vị của mu lognormal (nghịch đảo CDF bằng chia đôi, chính xác 1e-12)."""
    if mu_median <= 0 or mu_sigma <= 0 or not 0.0 < prob < 1.0:
        raise ValueError("mu_median, mu_sigma > 0 và 0 < prob < 1")
    lo, hi = -12.0, 12.0
    for _ in range(200):
        mid = (lo + hi) / 2.0
        if _norm_cdf(mid) < prob:
            lo = mid
        else:
            hi = mid
    return mu_median * math.exp(mu_sigma * (lo + hi) / 2.0)


def slip_acceleration(load: float, hold: float, mu_kinetic: float,
                      beta: float, mass: float) -> float:
    """Gia tốc của tải khi đã trượt: ma sát động giữ lại hold*exp(mu_k*beta).

    Âm nghĩa là tải tự hãm lại (lực giữ qua ma sát động thắng tải).
    """
    _positive(load, "load")
    _positive(hold, "hold")
    if mu_kinetic < 0 or beta < 0 or mass <= 0:
        raise ValueError("mu_kinetic, beta >= 0 và mass > 0")
    return (load - hold * math.exp(mu_kinetic * beta)) / mass
