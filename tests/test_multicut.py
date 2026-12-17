import unittest

from algo_playground.multicut import (
    agglomerative,
    bell_number,
    exact_multicut,
    local_search,
    make_multicut_scene,
    multicut_objective,
    n_clusters,
    pairwise_prf,
    threshold_cc,
)


def hand_w(pairs, n):
    w = [[0.0] * n for _ in range(n)]
    for (i, j), v in pairs.items():
        w[i][j] = w[j][i] = v
    return w


class TestMulticut(unittest.TestCase):
    def test_objective_hand_calc(self):
        w = hand_w({(0, 1): 2.0, (0, 2): -1.0, (1, 2): 3.0}, 3)
        self.assertEqual(multicut_objective(w, [0, 0, 1]), 2.0)
        self.assertEqual(multicut_objective(w, [0, 0, 0]), 4.0)
        self.assertEqual(multicut_objective(w, [0, 1, 2]), 0.0)

    def test_exact_all_positive_one_cluster(self):
        w = hand_w({(i, j): 1.0 for i in range(5) for j in range(i + 1, 5)}, 5)
        assign, obj = exact_multicut(w)
        self.assertEqual(n_clusters(assign), 1)
        self.assertEqual(obj, 10.0)

    def test_exact_all_negative_singletons(self):
        w = hand_w({(i, j): -1.0 for i in range(5) for j in range(i + 1, 5)}, 5)
        assign, obj = exact_multicut(w)
        self.assertEqual(n_clusters(assign), 5)
        self.assertEqual(obj, 0.0)

    def test_exact_frustrated_triangle(self):
        # Hai cạnh dương mạnh, một cạnh âm mạnh: tối ưu giữ đúng một cặp.
        w = hand_w({(0, 1): 5.0, (1, 2): 5.0, (0, 2): -9.0}, 3)
        assign, obj = exact_multicut(w)
        self.assertEqual(obj, 5.0)
        self.assertEqual(n_clusters(assign), 2)

    def test_exact_is_ceiling_for_heuristics(self):
        for seed in range(15):
            sc = make_multicut_scene(n_objects=3, masks_per_object=3,
                                     noise=1.6, seed=seed)
            w = sc.weights()
            _, opt = exact_multicut(w)
            for solver in (threshold_cc, agglomerative, local_search,
                           lambda x: local_search(x, init=list(range(len(x))))):
                self.assertLessEqual(
                    multicut_objective(w, solver(w)), opt + 1e-9)

    def test_local_search_never_worse_than_init(self):
        for seed in range(10):
            sc = make_multicut_scene(noise=1.4, seed=seed)
            w = sc.weights()
            for init in (threshold_cc(w), agglomerative(w),
                         list(range(sc.n)), [0] * sc.n):
                out = local_search(w, init=init)
                self.assertGreaterEqual(multicut_objective(w, out),
                                        multicut_objective(w, init) - 1e-9)

    def test_local_search_is_local_optimum(self):
        sc = make_multicut_scene(noise=1.4, seed=3)
        w = sc.weights()
        assign = local_search(w)
        base = multicut_objective(w, assign)
        for i in range(sc.n):
            for c in set(assign) | {max(assign) + 1}:
                if c == assign[i]:
                    continue
                moved = list(assign)
                moved[i] = c
                self.assertLessEqual(multicut_objective(w, moved),
                                     base + 1e-9)

    def test_threshold_extremes(self):
        sc = make_multicut_scene(seed=1)
        w = sc.weights()
        self.assertEqual(n_clusters(threshold_cc(w, tau=1e9)), sc.n)
        self.assertEqual(n_clusters(threshold_cc(w, tau=-1e9)), 1)

    def test_single_linkage_chains_through_bridge(self):
        # Hai cặp chặt nối bằng một cạnh cầu dương duy nhất.
        w = hand_w({(0, 1): 5.0, (2, 3): 5.0, (1, 2): 0.5,
                    (0, 2): -5.0, (0, 3): -5.0, (1, 3): -5.0}, 4)
        self.assertEqual(n_clusters(threshold_cc(w)), 1)
        self.assertEqual(n_clusters(agglomerative(w, "single")), 1)
        self.assertEqual(n_clusters(agglomerative(w, "average")), 2)
        self.assertEqual(n_clusters(agglomerative(w, "complete")), 2)
        self.assertEqual(n_clusters(exact_multicut(w)[0]), 2)

    def test_huge_bias_merges_everything_huge_negative_splits(self):
        sc = make_multicut_scene(seed=2)
        self.assertEqual(n_clusters(agglomerative(sc.weights(bias=10.0))), 1)
        self.assertEqual(n_clusters(exact_multicut(
            [r[:10] for r in sc.weights(bias=10.0)[:10]])[0]), 1)
        self.assertEqual(n_clusters(agglomerative(sc.weights(bias=-10.0))),
                         sc.n)

    def test_bias_cliff_at_total_signal(self):
        # Tín hiệu tổng hai kênh = 3,2: bias dưới vách giữ 8 cụm,
        # trên vách gộp hết — affinity thiên lệch là núm vặn số cụm.
        for seed in range(6):
            sc = make_multicut_scene(seed=seed)
            self.assertEqual(n_clusters(agglomerative(sc.weights(bias=2.5))), 8)
            self.assertEqual(n_clusters(agglomerative(sc.weights(bias=3.5))), 1)

    def test_lookalike_needs_geometry_channel(self):
        for seed in range(6):
            sc = make_multicut_scene(lookalike_pairs=4, seed=seed)
            app_only = agglomerative(sc.weights(geo_weight=0.0))
            self.assertEqual(n_clusters(app_only), 4)  # song sinh bị gộp
            both = agglomerative(sc.weights(geo_weight=2.0))
            self.assertEqual(pairwise_prf(sc.labels, both)[2], 1.0)

    def test_unobserved_pairs_are_zero(self):
        sc = make_multicut_scene(observe_prob=0.0, seed=0)
        w = sc.weights(bias=5.0)
        self.assertTrue(all(v == 0.0 for row in w for v in row))
        self.assertEqual(exact_multicut(w[:8])[1], 0.0)

    def test_pairwise_prf_extremes(self):
        labels = (0, 0, 1, 1)
        self.assertEqual(pairwise_prf(labels, [0, 0, 1, 1]), (1.0, 1.0, 1.0))
        p, r, f1 = pairwise_prf(labels, [0, 1, 2, 3])
        self.assertEqual((r, f1), (0.0, 0.0))
        p, r, f1 = pairwise_prf(labels, [0, 0, 0, 0])
        self.assertAlmostEqual(p, 2 / 6)
        self.assertEqual(r, 1.0)

    def test_all_solvers_return_valid_partitions(self):
        sc = make_multicut_scene(outliers=5, lookalike_pairs=2,
                                 observe_prob=0.6, seed=7)
        w = sc.weights()
        for assign in (threshold_cc(w), agglomerative(w),
                       agglomerative(w, "single"),
                       agglomerative(w, "complete"), local_search(w)):
            self.assertEqual(len(assign), sc.n)
            self.assertEqual(sorted(set(assign)),
                             list(range(n_clusters(assign))))

    def test_outliers_stay_singleton_at_low_noise(self):
        sc = make_multicut_scene(outliers=6, noise=0.6, seed=4)
        assign = agglomerative(sc.weights())
        self.assertEqual(n_clusters(assign), 8 + 6)
        self.assertEqual(pairwise_prf(sc.labels, assign)[2], 1.0)

    def test_cc_collapses_while_average_survives(self):
        # Cơ chế trung tâm: nhiều cặp xuyên vật thể, chỉ cần vài cạnh
        # dương tình cờ là CC bắc cầu gộp hết; average linkage không.
        cc_f1 = agg_f1 = 0.0
        for seed in range(10):
            sc = make_multicut_scene(seed=seed)
            w = sc.weights()
            cc_f1 += pairwise_prf(sc.labels, threshold_cc(w))[2]
            agg_f1 += pairwise_prf(sc.labels, agglomerative(w))[2]
        self.assertLess(cc_f1 / 10, 0.5)
        self.assertGreater(agg_f1 / 10, 0.99)

    def test_local_from_cc_stuck_under_bias(self):
        # Khởi tạo quyết định: local search từ CC kẹt ở cụm gộp thừa có
        # mục tiêu thấp hơn hẳn, từ đơn lẻ/agglomerative thì không.
        for seed in range(6):
            sc = make_multicut_scene(seed=seed)
            w = sc.weights(bias=1.5)
            stuck = local_search(w)
            free = local_search(w, init=list(range(sc.n)))
            self.assertLess(multicut_objective(w, stuck),
                            multicut_objective(w, free))
            self.assertEqual(n_clusters(free), 8)

    def test_bell_numbers(self):
        self.assertEqual([bell_number(n) for n in range(8)],
                         [1, 1, 2, 5, 15, 52, 203, 877])
        self.assertEqual(bell_number(12), 4213597)

    def test_deterministic_scene(self):
        a = make_multicut_scene(seed=42)
        b = make_multicut_scene(seed=42)
        self.assertEqual(a, b)


if __name__ == "__main__":
    unittest.main()
