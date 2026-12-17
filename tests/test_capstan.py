"""Test ma sát capstan đối chiếu dạng đóng Euler--Eytelwein."""

import math
import unittest

from algo_playground.capstan import (
    Capstan,
    PartialSlip,
    Segment,
    creep_time_to_slip,
    hold_probability,
    mu_quantile,
    slip_acceleration,
    wraps_for_ratio,
)


class TestEulerEytelwein(unittest.TestCase):
    def test_mu_zero_no_amplification(self):
        c = Capstan.wraps(0.0, 5)
        self.assertEqual(c.max_ratio, 1.0)
        self.assertEqual(c.max_load(10.0), 10.0)
        self.assertEqual(c.state(10.0, 10.0), "stick")
        self.assertEqual(c.state(10.1, 10.0), "slip_load")
        self.assertEqual(c.state(9.9, 10.0), "slip_hold")

    def test_each_wrap_multiplies(self):
        mu = 0.15
        for n in range(6):
            c = Capstan.wraps(mu, n)
            self.assertAlmostEqual(
                c.max_ratio, math.exp(2 * math.pi * mu) ** n, places=9)

    def test_deadband_is_ratio_squared(self):
        c = Capstan.wraps(0.2, 2)
        lo, hi = c.hold_range(1000.0)
        self.assertAlmostEqual(hi / lo, c.deadband_ratio, places=9)
        self.assertAlmostEqual(hi / lo, c.max_ratio ** 2, places=9)
        # Mọi lực giữ trong khoảng đều dính; ngoài khoảng thì trượt đúng chiều.
        self.assertEqual(c.state(1000.0, lo * 1.001), "stick")
        self.assertEqual(c.state(1000.0, hi * 0.999), "stick")
        self.assertEqual(c.state(1000.0, lo * 0.999), "slip_load")
        self.assertEqual(c.state(1000.0, hi * 1.001), "slip_hold")

    def test_required_hold_inverts_max_load(self):
        c = Capstan.wraps(0.25, 1.5)
        hold = c.required_hold(5000.0, safety=2.0)
        self.assertAlmostEqual(c.max_load(hold), 10000.0, places=6)
        self.assertAlmostEqual(c.log_margin(5000.0, hold), math.log(2.0),
                               places=9)

    def test_wraps_for_ratio_closed_form(self):
        for mu, ratio in [(0.1, 10.0), (0.3, 1000.0), (0.05, 2.0)]:
            n = wraps_for_ratio(mu, ratio)
            self.assertAlmostEqual(Capstan.wraps(mu, n).max_ratio, ratio,
                                   places=9)
        self.assertEqual(wraps_for_ratio(0.2, 0.5), 0.0)

    def test_segment_order_same_total_different_profile(self):
        a = Capstan([Segment(0.4, math.pi), Segment(0.05, math.pi)])
        b = Capstan([Segment(0.05, math.pi), Segment(0.4, math.pi)])
        self.assertAlmostEqual(a.max_ratio, b.max_ratio, places=12)
        pa, pb = a.impending_profile(10.0), b.impending_profile(10.0)
        self.assertAlmostEqual(pa[-1], pb[-1], places=9)
        # Mu cao ở phía hold: lực căng nhảy sớm, đoạn giữa nóng hơn hẳn.
        self.assertGreater(pa[1], pb[1] * 2)

    def test_impending_profiles_bound_stick_profiles(self):
        c = Capstan([Segment(0.2, 3.0), Segment(0.1, 4.0)])
        up = c.impending_profile(10.0, +1)
        down = c.impending_profile(10.0, -1)
        self.assertAlmostEqual(up[-1] * down[-1], 100.0, places=9)
        self.assertTrue(all(u >= d for u, d in zip(up, down)))

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            Segment(-0.1, 1.0)
        with self.assertRaises(ValueError):
            Capstan([])
        with self.assertRaises(ValueError):
            Capstan.wraps(0.2, 1).max_load(0.0)
        with self.assertRaises(ValueError):
            wraps_for_ratio(0.0, 10.0)


class TestPartialSlip(unittest.TestCase):
    def setUp(self):
        self.c = Capstan.wraps(0.2, 2)  # M = 2*pi*0.2*2
        self.m = self.c.exponent

    def test_small_unload_slips_only_near_load(self):
        # Từ sắp trượt (độ dốc +1 khắp nơi), giảm tải một ít: vùng trượt
        # ngược lan vào độ sâu đúng log(tỉ lệ giảm)/2.
        ps = PartialSlip.from_impending(self.c, hold=10.0, direction=+1)
        load0 = ps.load
        depth = ps.set_load(load0 / math.exp(0.4))
        self.assertAlmostEqual(depth, 0.2, places=9)
        # Vùng dính phía hold giữ nguyên profile cũ.
        self.assertAlmostEqual(ps.profile_at(0.0), 10.0, places=9)
        u_stick = self.m - 0.4
        self.assertAlmostEqual(ps.profile_at(u_stick),
                               10.0 * math.exp(u_stick), places=6)

    def test_full_reversal_needs_deadband_sweep(self):
        ps = PartialSlip.from_impending(self.c, hold=10.0, direction=+1)
        # Giảm tải tới biên trượt ngược: toàn bộ profile bị viết lại.
        depth = ps.set_load(10.0 / math.exp(self.m))
        self.assertAlmostEqual(depth, self.m, places=9)
        self.assertAlmostEqual(ps.profile_at(self.m / 2),
                               10.0 * math.exp(-self.m / 2), places=6)

    def test_hysteresis_profile_depends_on_history(self):
        # Cùng hai đầu mút, hai lịch sử nạp khác nhau cho profile trong khác
        # nhau: đó là trí nhớ của ma sát tĩnh.
        direct = PartialSlip(self.c, hold=10.0, load=100.0)
        cycled = PartialSlip.from_impending(self.c, hold=10.0, direction=+1)
        cycled.set_load(100.0)
        self.assertGreater(direct.profile_l1(cycled), 0.1)
        self.assertAlmostEqual(direct.profile_at(0.0),
                               cycled.profile_at(0.0), places=9)
        self.assertAlmostEqual(direct.profile_at(self.m),
                               cycled.profile_at(self.m), places=9)

    def test_profile_stays_lipschitz_and_endpoints_fixed(self):
        ps = PartialSlip(self.c, hold=10.0, load=50.0)
        for load in [100.0, 30.0, 90.0, 12.0, 60.0]:
            ps.set_load(load)
            pts = ps.points
            self.assertAlmostEqual(math.exp(pts[0][1]), 10.0, places=9)
            self.assertAlmostEqual(math.exp(pts[-1][1]), load, places=9)
            for (u0, x0), (u1, x1) in zip(pts, pts[1:]):
                if u1 > u0:
                    self.assertLessEqual(abs(x1 - x0), (u1 - u0) + 1e-9)

    def test_load_outside_stick_rejected(self):
        ps = PartialSlip(self.c, hold=10.0, load=50.0)
        with self.assertRaises(ValueError):
            ps.set_load(self.c.max_load(10.0) * 1.01)
        with self.assertRaises(ValueError):
            PartialSlip(self.c, hold=10.0, load=1e9)


class TestCreepReliabilityDynamics(unittest.TestCase):
    def test_creep_time_closed_form(self):
        mu_s, mu_k, beta, tau = 0.3, 0.2, 4 * math.pi, 100.0
        ratio = math.exp(0.25 * beta)  # cần mu = 0,25 ở giữa mu_k..mu_s
        t = creep_time_to_slip(mu_s, mu_k, beta, ratio, tau)
        self.assertAlmostEqual(t, tau * math.log(2.0), places=9)
        # Kiểm chứng ngược: mu(t) đúng bằng mu cần thiết.
        mu_t = mu_k + (mu_s - mu_k) * math.exp(-t / tau)
        self.assertAlmostEqual(mu_t * beta, math.log(ratio), places=9)

    def test_creep_never_or_immediate(self):
        beta = 4 * math.pi
        self.assertEqual(
            creep_time_to_slip(0.3, 0.2, beta, math.exp(0.19 * beta), 10.0),
            math.inf)
        self.assertEqual(
            creep_time_to_slip(0.3, 0.2, beta, math.exp(0.31 * beta), 10.0),
            0.0)

    def test_hold_probability_at_median(self):
        beta = 2 * math.pi
        # Tỉ lệ đúng bằng khả năng ở mu trung vị: xác suất giữ = 50%.
        ratio = math.exp(0.2 * beta)
        self.assertAlmostEqual(hold_probability(0.2, 0.3, beta, ratio), 0.5,
                               places=12)
        # Thêm vòng quấn (beta lớn) tăng xác suất giữ đơn điệu.
        probs = [hold_probability(0.2, 0.3, beta * n, 100.0)
                 for n in (1, 2, 3, 4)]
        self.assertTrue(all(a < b for a, b in zip(probs, probs[1:])))

    def test_mu_quantile_inverts_probability(self):
        beta, ratio = 4 * math.pi, 200.0
        for p in (0.05, 0.5, 0.95):
            mu_q = mu_quantile(0.2, 0.35, p)
            # Nếu mu cần thiết bằng phân vị p thì P(giữ) = 1-p.
            ratio_q = math.exp(mu_q * beta)
            self.assertAlmostEqual(
                hold_probability(0.2, 0.35, beta, ratio_q), 1.0 - p,
                places=9)
        self.assertGreater(ratio, 0)  # giữ biến dùng trong ngữ cảnh

    def test_slip_acceleration_sign(self):
        beta = 4 * math.pi
        hold, mu_k, mass = 10.0, 0.15, 50.0
        brake = hold * math.exp(mu_k * beta)
        self.assertAlmostEqual(
            slip_acceleration(brake, hold, mu_k, beta, mass), 0.0, places=9)
        self.assertGreater(
            slip_acceleration(brake * 2, hold, mu_k, beta, mass), 0)
        self.assertLess(
            slip_acceleration(brake / 2, hold, mu_k, beta, mass), 0)


if __name__ == "__main__":
    unittest.main()
