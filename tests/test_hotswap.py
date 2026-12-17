import unittest

from algo_playground.hotswap import (
    TokenField,
    budget_for_cost,
    cost_floor,
    make_token_field,
    simulate_pruning,
)


def hand_field():
    # 8 token, 8 lớp: token 0-3 quan trọng sớm, token 7 (đáp án) chỉ
    # quan trọng ở 2 lớp cuối; token 4-6 nền.
    rel = []
    for layer in range(8):
        if layer < 6:
            row = [0.20, 0.20, 0.20, 0.20, 0.05, 0.05, 0.05, 0.05]
        else:
            row = [0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.65]
        rel.append(row)
    return TokenField(
        relevance=rel,
        group=[0, 0, 0, 0, 1, 1, 1, 1],
        answer=[False] * 7 + [True],
    )


class TestField(unittest.TestCase):
    def test_mass_normalized_and_answer_present(self):
        f = make_token_field(seed=3)
        for row in f.relevance:
            self.assertAlmostEqual(sum(row), 1.0, places=9)
        self.assertTrue(any(f.answer))
        # token đáp án nén sớm, khuếch đại muộn: khối lượng tăng rõ
        early = sum(f.relevance[0][i] for i in range(f.n) if f.answer[i])
        late = sum(f.relevance[-1][i] for i in range(f.n) if f.answer[i])
        self.assertGreater(late, early)

    def test_deterministic(self):
        a = make_token_field(seed=5)
        b = make_token_field(seed=5)
        self.assertEqual(a.relevance, b.relevance)


class TestPolicies(unittest.TestCase):
    def test_dense_is_ceiling(self):
        f = make_token_field(seed=1)
        r = simulate_pruning(f, "dense", budget=0.05)
        self.assertAlmostEqual(r.quality, 1.0)
        self.assertAlmostEqual(r.answer_recall, 1.0)
        self.assertAlmostEqual(r.cost, 1.0)

    def test_full_budget_all_policies_perfect(self):
        f = make_token_field(seed=1)
        for policy in ("static", "progressive", "hotswap", "oracle"):
            r = simulate_pruning(f, policy, budget=1.0)
            self.assertAlmostEqual(r.quality, 1.0, msg=policy)

    def test_oracle_bounds_quality_at_same_budget(self):
        for seed in range(4):
            f = make_token_field(seed=seed, drift=0.4)
            oracle = simulate_pruning(f, "oracle", budget=0.05)
            for policy in ("static", "progressive"):
                r = simulate_pruning(f, policy, budget=0.05, seed=seed)
                self.assertGreaterEqual(oracle.quality + 1e-9, r.quality)
            for estimate in ("stale", "group", "blend"):
                r = simulate_pruning(
                    f, "hotswap", budget=0.05, estimate=estimate, seed=seed
                )
                self.assertGreaterEqual(oracle.quality + 1e-9, r.quality)

    def test_no_drift_no_noise_static_equals_oracle(self):
        # Độ liên quan không đổi theo lớp, không nhiễu quan sát: cắt tĩnh
        # chọn đúng top-k vĩnh viễn như oracle.
        row = [0.4, 0.3, 0.15, 0.07, 0.04, 0.02, 0.01, 0.01]
        f = TokenField(
            relevance=[list(row) for _ in range(8)],
            group=[0] * 8,
            answer=[False] * 8,
        )
        static = simulate_pruning(f, "static", budget=0.25, obs_noise=0.0)
        oracle = simulate_pruning(f, "oracle", budget=0.25)
        self.assertAlmostEqual(static.quality, oracle.quality)
        self.assertAlmostEqual(static.quality, 0.7)

    def test_perfect_estimate_equals_oracle_quality(self):
        f = make_token_field(seed=2, drift=0.5)
        hot = simulate_pruning(f, "hotswap", budget=0.05, estimate="perfect")
        oracle = simulate_pruning(f, "oracle", budget=0.05)
        self.assertAlmostEqual(hot.quality, oracle.quality)
        self.assertGreater(hot.cost, oracle.cost)  # đường cold không miễn phí

    def test_cold_trap_hand_case(self):
        # Token đáp án tăng vọt ở lớp cuối: cắt tĩnh mất hẳn; hotswap
        # stale cũng không thấy (điểm cũ thấp) — bẫy cold; ước lượng
        # perfect và refresh dense thì cứu được.
        f = hand_field()
        static = simulate_pruning(f, "static", budget=0.5, obs_noise=0.0)
        self.assertEqual(static.answer_recall, 0.0)
        stale = simulate_pruning(
            f, "hotswap", budget=0.5, estimate="stale", obs_noise=0.0
        )
        self.assertEqual(stale.answer_recall, 0.0)
        perfect = simulate_pruning(
            f, "hotswap", budget=0.5, estimate="perfect", obs_noise=0.0
        )
        self.assertEqual(perfect.answer_recall, 1.0)
        refreshed = simulate_pruning(
            f, "hotswap", budget=0.5, estimate="stale",
            obs_noise=0.0, refresh_every=3,
        )
        self.assertGreater(refreshed.answer_recall, 0.0)
        self.assertGreater(refreshed.cost, stale.cost)

    def test_probe_discovers_cold_answer(self):
        # Thăm dò toàn bộ token cold: token đáp án được phát hiện nhưng
        # quyết định trễ một lớp (điểm quan sát ở lớp l dùng cho lớp
        # l+1), nên recall 0,5 thay vì 0 của stale không thăm dò.
        f = hand_field()
        stale = simulate_pruning(
            f, "hotswap", budget=0.5, estimate="stale", obs_noise=0.0
        )
        probed = simulate_pruning(
            f, "hotswap", budget=0.5, estimate="stale",
            obs_noise=0.0, probe_frac=1.0,
        )
        self.assertEqual(stale.answer_recall, 0.0)
        self.assertGreaterEqual(probed.answer_recall, 0.5)
        self.assertGreater(probed.cost, stale.cost)

    def test_hotswap_beats_static_under_drift_equal_budget(self):
        qs = {"static": 0.0, "hotswap": 0.0}
        for seed in range(6):
            f = make_token_field(seed=seed, drift=0.6)
            qs["static"] += simulate_pruning(f, "static", 0.05, seed=seed).quality
            qs["hotswap"] += simulate_pruning(
                f, "hotswap", 0.05, estimate="group", seed=seed
            ).quality
        self.assertGreater(qs["hotswap"], qs["static"] + 0.5)  # chênh rõ, không sát nút

    def test_answer_recall_static_collapses(self):
        ans = {"static": 0.0, "blend": 0.0}
        for seed in range(6):
            f = make_token_field(seed=seed, drift=0.3)
            ans["static"] += simulate_pruning(f, "static", 0.05, seed=seed).answer_recall
            ans["blend"] += simulate_pruning(
                f, "hotswap", 0.05, estimate="blend", gamma=0.8, seed=seed
            ).answer_recall
        self.assertLess(ans["static"] / 6, 0.05)
        self.assertGreater(ans["blend"], ans["static"] + 0.5)

    def test_gamma_monotone_answer_recall(self):
        recalls = []
        for gamma in (0.0, 0.5, 1.0):
            total = 0.0
            for seed in range(6):
                f = make_token_field(seed=seed, drift=0.3)
                total += simulate_pruning(
                    f, "hotswap", 0.05, estimate="blend", gamma=gamma, seed=seed
                ).answer_recall
            recalls.append(total / 6)
        self.assertLess(recalls[0], recalls[1])
        self.assertLess(recalls[1], recalls[2])

    def test_static_never_swaps_after_prune(self):
        f = make_token_field(seed=1)
        r = simulate_pruning(f, "static", budget=0.05)
        # Chỉ một lần đổi trạng thái: lớp cắt bỏ (1-budget)*n token.
        self.assertEqual(r.swaps, f.n - round(0.05 * f.n))
        self.assertEqual(r.reactivations, 0)

    def test_progressive_cost_matches_static_budget(self):
        f = make_token_field(seed=1)
        static = simulate_pruning(f, "static", budget=0.1)
        prog = simulate_pruning(f, "progressive", budget=0.1)
        self.assertAlmostEqual(static.cost, prog.cost, delta=0.01)
        self.assertEqual(prog.reactivations, 0)

    def test_cost_floor_and_budget_for_cost(self):
        # kv=1/6: sàn chi phí hotswap ~0,219 ở 32 lớp, cắt 2 lớp đầu.
        self.assertAlmostEqual(cost_floor(1 / 6), (2 + 30 / 6) / 32)
        self.assertIsNone(budget_for_cost("hotswap", 0.15, kv_frac=1 / 6))
        b = budget_for_cost("hotswap", 0.30, kv_frac=1 / 6)
        self.assertIsNotNone(b)
        f = make_token_field(seed=1)
        r = simulate_pruning(f, "hotswap", budget=b, kv_frac=1 / 6)
        self.assertAlmostEqual(r.cost, 0.30, delta=0.01)
        # Đường cold miễn phí thì hotswap đạt mọi đích như cắt tĩnh.
        self.assertIsNotNone(budget_for_cost("hotswap", 0.10, kv_frac=0.0))
        # Cắt tĩnh cũng có sàn: 2 lớp dense đầu.
        self.assertIsNone(budget_for_cost("static", 0.05))

    def test_kv_frac_zero_hotswap_cost_equals_static(self):
        f = make_token_field(seed=1)
        hot = simulate_pruning(f, "hotswap", budget=0.05, kv_frac=0.0)
        static = simulate_pruning(f, "static", budget=0.05)
        self.assertAlmostEqual(hot.cost, static.cost, delta=0.005)

    def test_obs_noise_hurts_static(self):
        clean = noisy = 0.0
        for seed in range(6):
            f = make_token_field(seed=seed, drift=0.3)
            clean += simulate_pruning(f, "static", 0.05, obs_noise=0.0, seed=seed).quality
            noisy += simulate_pruning(f, "static", 0.05, obs_noise=1.0, seed=seed).quality
        self.assertGreater(clean, noisy)

    def test_invalid_inputs(self):
        f = make_token_field(seed=1)
        with self.assertRaises(ValueError):
            simulate_pruning(f, "nope")
        with self.assertRaises(ValueError):
            simulate_pruning(f, "static", budget=0.0)
        with self.assertRaises(ValueError):
            simulate_pruning(f, "hotswap", estimate="nope")
        with self.assertRaises(ValueError):
            budget_for_cost("dense", 0.5)


if __name__ == "__main__":
    unittest.main()
