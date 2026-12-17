import math
import random
import unittest

from algo_playground.dp_prefix import (
    admission_probability,
    attacker_advantage,
    attacker_probe_probability,
    laplace,
    make_stream,
    simulate,
    threshold_for,
)


class TestClosedForm(unittest.TestCase):
    def test_threshold_formula(self):
        self.assertAlmostEqual(threshold_for(1.0, 1e-4), math.log(1e4))
        self.assertAlmostEqual(threshold_for(2.0, 1e-4), math.log(1e4) / 2)
        self.assertEqual(threshold_for(0.0), math.inf)

    def test_admission_probability_values(self):
        # count == threshold -> exactly 1/2 (nhiễu đối xứng)
        self.assertAlmostEqual(admission_probability(9.21, 1.0, 9.21), 0.5)
        # đuôi Laplace: 0.5 * exp(-eps * (T - c))
        self.assertAlmostEqual(
            admission_probability(1, 1.0, 9.21), 0.5 * math.exp(-8.21))
        self.assertAlmostEqual(
            admission_probability(2, 4.0, threshold_for(4.0)),
            0.5 * math.exp(-4.0 * (threshold_for(4.0) - 2)))

    def test_admission_probability_monotonic(self):
        for eps in (0.25, 0.5, 1.0, 2.0, 4.0):
            t = threshold_for(eps)
            probs = [admission_probability(c, eps, t) for c in range(0, 41)]
            self.assertTrue(all(b >= a for a, b in zip(probs, probs[1:])))
        # epsilon lớn hơn (ít riêng tư) -> admit dễ hơn ở cùng count nhỏ
        self.assertGreater(admission_probability(2, 4.0, threshold_for(4.0)),
                           admission_probability(2, 0.5, threshold_for(0.5)))

    def test_adjacent_ratio_bounded_by_exp_epsilon(self):
        # Tính chất DP của cơ chế ngưỡng nhiễu: dataset kề nhau (count
        # lệch 1) cho tỉ lệ xác suất admit bị chặn bởi e^epsilon.
        for eps in (0.25, 0.5, 1.0, 2.0, 4.0):
            t = threshold_for(eps)
            for c in range(0, 40):
                p_c = admission_probability(c, eps, t)
                p_next = admission_probability(c + 1, eps, t)
                self.assertLessEqual(p_next / p_c, math.exp(eps) * (1 + 1e-6))
                # P(không admit) tính ổn định qua đối xứng Laplace,
                # tránh triệt tiêu khi p gần 1: P(noise <= T-c) =
                # P(-c + noise > -T).
                q_c = admission_probability(-c, eps, -t)
                q_next = admission_probability(-(c + 1), eps, -t)
                self.assertLessEqual(q_c / q_next, math.exp(eps) * (1 + 1e-6))

    def test_admission_probability_monte_carlo(self):
        rng = random.Random(0)
        for count, eps in [(1, 1.0), (5, 1.0), (9, 1.0), (1, 2.0), (3, 0.5)]:
            t = threshold_for(eps)
            trials = 20000
            mc = sum(count + laplace(rng, 1.0 / eps) > t
                     for _ in range(trials)) / trials
            self.assertAlmostEqual(mc, admission_probability(count, eps, t),
                                   delta=0.01)


class TestPolicies(unittest.TestCase):
    def test_isolated_no_cross_user_hit_shared_yes(self):
        stream = [(1, ("pop", 0)), (2, ("pop", 0)), (1, ("pop", 0))]
        iso = simulate(stream, policy="isolated", record_hits=True)
        shared = simulate(stream, policy="shared", record_hits=True)
        self.assertEqual(iso.hits, [False, False, True])
        self.assertEqual(shared.hits, [False, True, True])

    def test_k_anon_admits_exactly_at_kth_distinct_user(self):
        stream = [(u, ("pop", 0)) for u in (1, 1, 1, 2, 3, 4, 5)]
        r = simulate(stream, policy="k_anon", k=3, record_hits=True)
        # user 1 lặp lại không tăng đếm distinct; admit tại user thứ 3
        # (chỉ số 4), query admit đó vẫn miss (nạp vào cache), sau mới hit.
        self.assertEqual(r.admission_time[("pop", 0)], 4)
        self.assertEqual(r.hits, [False] * 5 + [True, True])

    def test_k_anon_private_prefix_never_admitted(self):
        stream = [(7, ("priv", 7, 0))] * 100
        r = simulate(stream, policy="k_anon", k=2, record_hits=True)
        self.assertNotIn(("priv", 7, 0), r.admitted)
        self.assertFalse(any(r.hits))

    def test_non_admitted_never_in_cache(self):
        stream = make_stream(seed=3, n_queries=5000)
        for policy, kw in [("k_anon", {"k": 5}), ("noisy", {"epsilon": 1.0})]:
            r = simulate(stream, policy=policy, **kw)
            self.assertTrue(r.cache_contents <= r.admitted)

    def test_noisy_epsilon_extremes(self):
        stream = [(7, ("priv", 7, 0))] * 5
        huge = simulate(stream, policy="noisy", epsilon=1000.0,
                        record_hits=True)
        self.assertIn(("priv", 7, 0), huge.admitted)   # ngưỡng ~0
        self.assertTrue(huge.hits[-1])
        tiny = simulate(make_stream(seed=1, n_queries=5000),
                        policy="noisy", epsilon=0.01)
        self.assertEqual(len(tiny.admitted), 0)        # ngưỡng ~921

    def test_admission_is_sticky_after_eviction(self):
        # capacity=1: admit pop0, admit pop1 đẩy pop0 ra, pop0 quay lại
        # vẫn admitted (không đếm lại) nên nạp lại ngay và hit ở lần sau.
        stream = ([(u, ("pop", 0)) for u in range(3)]
                  + [(u, ("pop", 1)) for u in range(3)]
                  + [(9, ("pop", 0)), (9, ("pop", 0))])
        r = simulate(stream, capacity=1, policy="k_anon", k=3,
                     record_hits=True)
        self.assertEqual(r.hits[-2:], [False, True])
        self.assertIn(("pop", 0), r.admitted)

    def test_query_counting_inflatable_distinct_not(self):
        stream = [(7, ("priv", 7, 0))] * 50 + [(8, ("priv", 7, 0))]
        for policy, kw in [("k_anon", {"k": 5}), ("noisy", {"epsilon": 1.0})]:
            distinct = simulate(stream, policy=policy, count_mode="distinct",
                                record_hits=True, **kw)
            query = simulate(stream, policy=policy, count_mode="query",
                             record_hits=True, **kw)
            self.assertNotIn(("priv", 7, 0), distinct.admitted)
            self.assertFalse(distinct.hits[-1])
            self.assertIn(("priv", 7, 0), query.admitted)
            self.assertTrue(query.hits[-1])

    def test_user_clip_bounds_contribution(self):
        stream = [(u, ("pop", i)) for u in (1, 2, 3) for i in range(100)]
        unclipped = simulate(stream, policy="k_anon", k=3)
        clipped = simulate(stream, policy="k_anon", k=3, user_clip=10)
        self.assertEqual(len(unclipped.admitted), 100)
        self.assertEqual(len(clipped.admitted), 10)

    def test_shared_hit_monotonic_in_capacity(self):
        stream = make_stream(seed=2, n_queries=10000)
        hits = [simulate(stream, capacity=c, policy="shared").hit_rate
                for c in (16, 32, 64, 128, 256, 512)]
        self.assertTrue(all(b >= a for a, b in zip(hits, hits[1:])))

    def test_gate_protects_small_cache_shared_wins_large(self):
        stream = make_stream(seed=1)
        small_shared = simulate(stream, capacity=32, policy="shared")
        small_gated = simulate(stream, capacity=32, policy="k_anon", k=5)
        # cache nhỏ: prefix riêng tư làm ô nhiễm cache dùng chung,
        # cổng admission thắng dù bỏ hit riêng tư.
        self.assertGreater(small_gated.hit_rate, small_shared.hit_rate)
        self.assertGreater(small_gated.hit_popular, small_shared.hit_popular)
        large_shared = simulate(stream, capacity=512, policy="shared")
        large_gated = simulate(stream, capacity=512, policy="k_anon", k=5)
        self.assertGreater(large_shared.hit_rate, large_gated.hit_rate)

    def test_ttft_model_and_determinism(self):
        stream = make_stream(seed=4, n_queries=5000)
        a = simulate(stream, policy="noisy", epsilon=1.0, seed=7)
        b = simulate(stream, policy="noisy", epsilon=1.0, seed=7)
        self.assertEqual(a.hit_rate, b.hit_rate)
        self.assertEqual(a.admitted, b.admitted)
        self.assertAlmostEqual(a.ttft, 10.0 - 9.0 * a.hit_rate)


class TestAttacker(unittest.TestCase):
    def test_shared_leaks_fully_k_anon_and_isolated_zero(self):
        self.assertEqual(
            attacker_advantage("shared", trials=50, background=50), 1.0)
        self.assertEqual(
            attacker_advantage("isolated", trials=50, background=50), 0.0)
        self.assertEqual(
            attacker_advantage("k_anon", k=2, trials=50, background=50), 0.0)

    def test_eviction_erases_leak(self):
        # Nền đủ dài đẩy prefix nạn nhân khỏi cache: kênh thời gian
        # tự tắt vì eviction, không phải vì bảo vệ.
        self.assertEqual(
            attacker_advantage("shared", trials=50, background=1000), 0.0)

    def test_noisy_advantage_small_then_grows_with_epsilon(self):
        adv1 = attacker_advantage("noisy", epsilon=1.0, trials=200,
                                  background=200)
        adv8 = attacker_advantage("noisy", epsilon=8.0, trials=200,
                                  background=200)
        self.assertLess(adv1, 0.02)
        self.assertGreater(adv8, 0.05)
        self.assertLess(adv8, 0.35)

    def test_admission_at_probe_itself_does_not_leak(self):
        # Không có nạn nhân, probe của kẻ tấn công có thể tự kích hoạt
        # admission nhưng query đó vẫn miss (nạp vào cache) nên
        # P(hit | không nạn nhân) = 0 ngay cả epsilon khổng lồ.
        p = attacker_probe_probability(
            "noisy", epsilon=1000.0, trials=50, background=0,
            victim_queried=False)
        self.assertEqual(p, 0.0)

    def test_sybil_breaks_k_anon_sharply(self):
        # k=5: 3 Sybil chưa đủ (probe là user thứ 5 khi có nạn nhân,
        # admission ngay tại probe -> miss); 4 Sybil thì prefix đã
        # admit + nạp sẵn trước probe -> lợi thế nhảy thẳng lên 1.
        self.assertEqual(
            attacker_advantage("k_anon", k=5, sybil=3, trials=50,
                               background=50), 0.0)
        self.assertEqual(
            attacker_advantage("k_anon", k=5, sybil=4, trials=50,
                               background=50), 1.0)


if __name__ == "__main__":
    unittest.main()
