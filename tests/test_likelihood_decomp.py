import math
import random
import unittest

from algo_playground.likelihood_decomp import (
    apply_bias,
    calibrate,
    cross_entropy,
    decompose,
    domain_wins,
    entropy,
    expected_decomposition,
    fit_bias,
    fit_shared,
    fit_tau,
    kl,
    knowledge_nll,
    make_model,
    normalize,
    ranking_reversals,
    raw_nll,
    restrict,
    sample_counts,
    shared_nll,
    temper,
    true_calibration,
)

H = [0.55, 0.25, 0.12, 0.08]
GA = normalize([x * math.exp(e) for x, e in zip(H, [0.05, -0.05, 0.03, -0.03])])
GB = normalize([x * math.exp(e) for x, e in zip(H, [-0.5, 0.4, 0.2, -0.1])])


def shared_models(n_prompts=40, seed=7, alpha=2.0, bias=(0.6, -0.2, -0.2, -0.2)):
    rng = random.Random(seed)
    models = []
    for _ in range(n_prompts):
        hd = normalize([math.exp(rng.gauss(0, 1)) for _ in range(4)])
        gd = normalize([x * math.exp(rng.gauss(0, 0.1)) for x in hd])
        models.append(make_model(hd, format_mass=0.4, alpha=alpha,
                                 bias_true=list(bias), g=gd))
    return models


class TestIdentity(unittest.TestCase):
    def test_identity_random_tau_b(self):
        rng = random.Random(0)
        m = make_model(H, format_mass=0.37, alpha=1.7,
                       bias_true=[0.4, -0.1, -0.2, -0.1], g=GA)
        p, opt = m.full_p()
        for _ in range(50):
            tau = math.exp(rng.uniform(-2, 2))
            b = [rng.gauss(0, 1) for _ in range(4)]
            for y in range(4):
                d = decompose(p, opt, y, tau=tau, b=b)
                self.assertAlmostEqual(d.parts_sum, d.total, places=12)
                self.assertAlmostEqual(d.total, -math.log(p[y]), places=12)

    def test_expected_identity_and_knowledge_oracle(self):
        m = make_model(H, format_mass=0.3, alpha=2.0,
                       bias_true=[0.6, -0.2, -0.2, -0.2], g=GA)
        p, opt = m.full_p()
        tau, b = true_calibration(m)
        d = expected_decomposition(H, p, opt, tau=tau, b=b)
        self.assertAlmostEqual(d.parts_sum, d.total, places=12)
        # knowledge kỳ vọng = H(h) + KL(h||g) khi hiệu chuẩn đúng
        self.assertAlmostEqual(d.knowledge, entropy(H) + kl(H, GA), places=12)
        self.assertAlmostEqual(d.format, -math.log(0.3), places=12)
        self.assertAlmostEqual(d.total, raw_nll(m), places=12)

    def test_format_term_nonnegative_and_share(self):
        shares = []
        for fm in (0.9, 0.5, 0.3, 0.1):
            m = make_model(H, format_mass=fm)
            p, opt = m.full_p()
            d = expected_decomposition(H, p, opt)
            self.assertGreaterEqual(d.format, 0)
            shares.append(d.format / d.total)
        self.assertEqual(shares, sorted(shares))
        self.assertGreater(shares[2], 0.49)  # fm=0.3: format > 49% như paper
        self.assertLess(shares[2], 0.59)

    def test_tau_one_b_zero_degenerates(self):
        m = make_model(H, format_mass=0.5, alpha=1.7, g=GA)
        p, opt = m.full_p()
        d = expected_decomposition(H, p, opt, tau=1.0, b=[0.0] * 4)
        self.assertAlmostEqual(d.confidence, 0.0, places=12)
        self.assertAlmostEqual(d.bias, 0.0, places=12)
        self.assertAlmostEqual(d.knowledge, cross_entropy(H, m.q1), places=12)

    def test_restrict_recovers_q1(self):
        m = make_model(H, format_mass=0.42, alpha=1.3, g=GB)
        p, opt = m.full_p(vocab_extra=20)
        q1, mass = restrict(p, opt)
        self.assertAlmostEqual(mass, 0.42, places=12)
        for a, bb in zip(q1, m.q1):
            self.assertAlmostEqual(a, bb, places=12)


class TestNonUniqueness(unittest.TestCase):
    def test_tau_sweep_moves_knowledge_not_total(self):
        m = make_model(H, format_mass=0.5, alpha=1.0)  # q1 = h
        p, opt = m.full_p()
        knows, totals = [], []
        for tau in (0.2, 0.5, 1.0, 2.0, 5.0, 20.0):
            d = expected_decomposition(H, p, opt, tau=tau)
            knows.append(d.knowledge)
            totals.append(d.total)
        self.assertAlmostEqual(max(totals) - min(totals), 0.0, places=12)
        # knowledge tối thiểu tại tau=1 (=H) và phình cả hai phía
        self.assertAlmostEqual(min(knows), entropy(H), places=9)
        self.assertGreater(knows[0], knows[2] + 1.0)   # tau=0.2
        self.assertGreater(knows[-1], knows[2] + 0.2)  # tau=20

    def test_confidence_expected_negative_when_calibrated(self):
        # q1 = h: temper bất kỳ tau != 1 đều làm CE tăng, confidence kỳ vọng âm
        m = make_model(H, format_mass=0.5, alpha=1.0)
        p, opt = m.full_p()
        for tau in (0.5, 2.0, 5.0):
            d = expected_decomposition(H, p, opt, tau=tau)
            self.assertLess(d.confidence, 0)
            self.assertAlmostEqual(
                d.confidence, -(cross_entropy(H, temper(H, tau)) - entropy(H)),
                places=12)

    def test_confidence_positive_when_overconfident(self):
        m = make_model(H, format_mass=0.5, alpha=2.0, g=GA)
        p, opt = m.full_p()
        d = expected_decomposition(H, p, opt, tau=2.0)
        self.assertGreater(d.confidence, 0)

    def test_bias_constant_invariance(self):
        q = [0.5, 0.3, 0.2]
        a = apply_bias(q, [0.1, -0.2, 0.3])
        bb = apply_bias(q, [5.1, 4.8, 5.3])
        for x, y in zip(a, bb):
            self.assertAlmostEqual(x, y, places=12)

    def test_tau_bias_confounding(self):
        # b_i = (1/tau - 1) log q_i biến bias thành đúng phép temper
        q1 = make_model(H, alpha=1.7, bias_true=[0.4, -0.1, -0.2, -0.1], g=GA).q1
        for tau in (0.5, 2.0, 3.7):
            b = [(1.0 / tau - 1.0) * math.log(x) for x in q1]
            for x, y in zip(apply_bias(q1, b), temper(q1, tau)):
                self.assertAlmostEqual(x, y, places=12)

    def test_free_per_prompt_bias_absorbs_knowledge(self):
        # b tự do từng prompt (K tham số / K lựa chọn) đưa knowledge về H(h)
        # cho BẤT KỲ model nào, kể cả g tệ: bias nuốt trọn knowledge.
        for g in (GA, GB, [0.25] * 4):
            m = make_model(H, alpha=2.0, bias_true=[0.6, -0.2, -0.2, -0.2], g=g)
            counts = [round(x * 100000) for x in H]
            b = fit_bias(counts, temper(m.q1, 1.0))
            know = cross_entropy(H, calibrate(m.q1, 1.0, b))
            self.assertAlmostEqual(know, entropy(H), places=4)


class TestRanking(unittest.TestCase):
    def test_ranking_reversal_pair(self):
        a = make_model(H, format_mass=0.25, alpha=2.0,
                       bias_true=[0.6, -0.2, -0.2, -0.2], g=GA)  # biết giỏi, format tệ
        b = make_model(H, format_mass=0.95, alpha=1.0, g=GB)       # biết kém, format sạch
        self.assertLess(knowledge_nll(a), knowledge_nll(b))
        self.assertGreater(raw_nll(a), raw_nll(b))
        self.assertEqual(ranking_reversals([a, b]), (1, 1))

    def test_domain_wins_flip(self):
        rng = random.Random(1)
        domains = []
        for _ in range(33):
            hd = normalize([math.exp(rng.gauss(0, 1)) for _ in range(4)])
            ga = normalize([x * math.exp(rng.gauss(0, 0.08)) for x in hd])
            gb = normalize([x * math.exp(rng.gauss(0, 0.45)) for x in hd])
            a = make_model(hd, format_mass=rng.uniform(0.15, 0.45),
                           alpha=rng.uniform(1.4, 2.2),
                           bias_true=[0.5, -0.17, -0.17, -0.16], g=ga)
            b = make_model(hd, format_mass=rng.uniform(0.85, 0.98),
                           alpha=rng.uniform(0.9, 1.1), g=gb)
            domains.append([a, b])
        raw_wins, know_wins = domain_wins(domains)
        self.assertEqual(raw_wins, [0, 33])
        self.assertEqual(know_wins, [33, 0])

    def test_knowledge_floor_is_entropy_plus_kl(self):
        for g in (GA, GB):
            m = make_model(H, format_mass=0.2, alpha=3.0,
                           bias_true=[1.0, 0.0, -0.5, -0.5], g=g)
            self.assertAlmostEqual(knowledge_nll(m), entropy(H) + kl(H, g),
                                   places=12)
            self.assertGreaterEqual(knowledge_nll(m), entropy(H))

    def test_format_mass_does_not_touch_knowledge(self):
        knows = [knowledge_nll(make_model(H, format_mass=fm, alpha=2.0, g=GA))
                 for fm in (0.05, 0.5, 0.99)]
        self.assertAlmostEqual(max(knows) - min(knows), 0.0, places=12)
        raws = [raw_nll(make_model(H, format_mass=fm, alpha=2.0, g=GA))
                for fm in (0.05, 0.5, 0.99)]
        self.assertGreater(raws[0] - raws[2], 2.9)  # -log(0.05)+log(0.99)


class TestCalibration(unittest.TestCase):
    def test_fit_tau_recovers_alpha_population(self):
        m = make_model(H, alpha=2.0, g=H)  # không bias: tau tối ưu = alpha
        counts = [round(x * 100000) for x in H]
        self.assertAlmostEqual(fit_tau(counts, m.q1), 2.0, delta=0.02)

    def test_shared_calibration_recovers_params_population(self):
        models = shared_models()
        prompts = [([round(x * 100000) for x in m.h], m.q1) for m in models]
        tau, b = fit_shared(prompts)
        self.assertAlmostEqual(tau, 2.0, delta=0.1)
        for got, want in zip(b, [-0.3, 0.1, 0.1, 0.1]):
            self.assertAlmostEqual(got, want, delta=0.05)
        # fit không tệ hơn tham số thật trên chính dữ liệu hiệu chuẩn
        self.assertLessEqual(shared_nll(prompts, tau, b),
                             shared_nll(prompts, 2.0, [-0.3, 0.1, 0.1, 0.1]) + 1e-9)

    def test_shared_beats_per_prompt_small_n(self):
        models = shared_models()
        prompts = [(sample_counts(m.h, 5, seed=100 + d), m.q1)
                   for d, m in enumerate(models)]
        tau, b = fit_shared(prompts)
        know_shared = sum(cross_entropy(m.h, calibrate(m.q1, tau, b))
                          for m in models) / len(models)
        vals = []
        for (counts, q1), m in zip(prompts, models):
            t = fit_tau(counts, q1)
            bb = fit_bias(counts, temper(q1, t), prior=4.0)
            vals.append(cross_entropy(m.h, calibrate(q1, t, bb)))
        know_per = sum(vals) / len(vals)
        self.assertLess(know_shared, know_per - 0.05)

    def test_per_prompt_bias_overfits_small_n(self):
        m = make_model(H, alpha=2.0, bias_true=[0.6, -0.2, -0.2, -0.2], g=GA)
        for n, expect_worse in ((20, True), (1000, False)):
            et, etb = [], []
            for seed in range(30):
                counts = sample_counts(H, n, seed=seed)
                tau = fit_tau(counts, m.q1)
                et.append(cross_entropy(H, temper(m.q1, tau)))
                bb = fit_bias(counts, temper(m.q1, tau), prior=4.0)
                etb.append(cross_entropy(H, calibrate(m.q1, tau, bb)))
            if expect_worse:
                self.assertGreater(sum(etb) / 30, sum(et) / 30)
            else:
                self.assertLess(sum(etb) / 30, sum(et) / 30)

    def test_bias_no_prior_unseen_option_infinite(self):
        counts = [10, 5, 0, 3]
        b = fit_bias(counts, [0.4, 0.3, 0.2, 0.1], prior=0.0)
        self.assertEqual(b[2], -math.inf)
        q = calibrate([0.4, 0.3, 0.2, 0.1], 1.0, b)
        self.assertEqual(q[2], 0.0)
        self.assertEqual(cross_entropy(H, q), math.inf)

    def test_calibration_shift_bias_flip(self):
        models = shared_models()
        prompts = [(sample_counts(m.h, 100, seed=100 + d), m.q1)
                   for d, m in enumerate(models)]
        tau, b = fit_shared(prompts)
        flipped = shared_models(bias=(-0.6, 0.2, 0.2, 0.2))
        # cùng h/g (seed giống nhau), bias vị trí lật dấu khi đánh giá
        know_cal = sum(cross_entropy(m.h, calibrate(m.q1, tau, b))
                       for m in flipped) / len(flipped)
        know_raw = sum(cross_entropy(m.h, m.q1) for m in flipped) / len(flipped)
        know_oracle = sum(knowledge_nll(m) for m in flipped) / len(flipped)
        self.assertGreater(know_cal, know_oracle + 0.02)  # shift làm mất một phần
        self.assertLess(know_cal, know_raw)               # nhưng chưa tệ hơn không hiệu chuẩn

    def test_shuffle_options_invariance_after_debias(self):
        # Hoán vị thứ tự lựa chọn: bias đi theo vị trí, g đi theo nội dung.
        # Sau khử bias đúng, knowledge không đổi; raw thì đổi.
        perm = [2, 0, 3, 1]
        bias = [0.6, -0.2, -0.2, -0.2]
        m1 = make_model(H, format_mass=0.5, alpha=1.5, bias_true=bias, g=GA)
        h2 = [H[perm[i]] for i in range(4)]
        g2 = [GA[perm[i]] for i in range(4)]
        m2 = make_model(h2, format_mass=0.5, alpha=1.5, bias_true=bias, g=g2)
        self.assertAlmostEqual(knowledge_nll(m1), knowledge_nll(m2), places=12)
        self.assertNotAlmostEqual(raw_nll(m1), raw_nll(m2), places=3)


class TestLimits(unittest.TestCase):
    def test_tau_extremes(self):
        q = [0.55, 0.25, 0.12, 0.08]
        hot = temper(q, 1e6)
        for x in hot:
            self.assertAlmostEqual(x, 0.25, places=5)
        cold = temper(q, 1e-4)
        self.assertAlmostEqual(cold[0], 1.0, places=9)

    def test_knowledge_tau_infinity_is_log_k(self):
        m = make_model(H, format_mass=0.5, alpha=1.0)
        p, opt = m.full_p()
        d = expected_decomposition(H, p, opt, tau=1e7)
        self.assertAlmostEqual(d.knowledge, math.log(4), places=5)

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            temper([0.5, 0.5], 0.0)
        with self.assertRaises(ValueError):
            restrict([0.0, 0.0, 1.0], [0, 1])
        with self.assertRaises(ValueError):
            apply_bias([0.5, 0.5], [0.1])

    def test_sample_counts_deterministic_and_sums(self):
        c1 = sample_counts(H, 500, seed=3)
        c2 = sample_counts(H, 500, seed=3)
        self.assertEqual(c1, c2)
        self.assertEqual(sum(c1), 500)


if __name__ == "__main__":
    unittest.main()
