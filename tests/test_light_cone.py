"""Test Light-Cone Monte Carlo (mô phỏng arXiv:2612.26150): nón cache
bán kính L, ngưỡng giao thoa 2L, merge overwrite/delta, readout phi
tuyến bắt chấp nhận tuần tự, phân phối dừng liệt kê, kế toán work/depth."""

import itertools
import math
import random
import unittest

from algo_playground.light_cone import (
    MPParams,
    accept_prob,
    ball,
    cache_error,
    commit_batch,
    cone_cost,
    cross_term,
    cycle_graph,
    decide_acceptance,
    distances,
    energy,
    evaluate_edit,
    forward,
    full_cost,
    grid_graph,
    max_batch_cycle,
    merge_patches,
    min_pairwise_distance,
    path_graph,
    readout_energy,
    run_chain,
    spaced_sites,
    stationary_report,
    summary,
    sweep_costs,
    sweep_time,
)


def random_x(n, seed=0):
    rng = random.Random(seed)
    return [rng.gauss(0.0, 1.0) for _ in range(n)]


class TestConeEvaluation(unittest.TestCase):
    def test_single_edit_patch_equals_full_forward(self):
        for adj in (path_graph(30), cycle_graph(30), grid_graph(6, 7)):
            x = random_x(len(adj), seed=1)
            params = MPParams(layers=3)
            cache = forward(adj, x, params)
            for node in (0, len(adj) // 2, len(adj) - 1):
                ev = evaluate_edit(adj, cache, node, x[node] + 1.7, params)
                merged = merge_patches(cache, [ev])
                trial = list(x)
                trial[node] += 1.7
                self.assertLess(cache_error(merged, forward(adj, trial, params)),
                                1e-12)
                self.assertAlmostEqual(
                    ev.delta_summary,
                    summary(forward(adj, trial, params)) - summary(cache),
                    places=12,
                )

    def test_patch_only_touches_cone(self):
        adj = cycle_graph(60)
        params = MPParams(layers=3)
        cache = forward(adj, random_x(60), params)
        ev = evaluate_edit(adj, cache, 30, 2.0, params)
        dist = distances(adj, 30)
        for layer, node in ev.patch:
            self.assertLessEqual(dist[node], layer)
        # Lớp cuối chạm đúng bóng bán kính L, không hơn không kém.
        final_nodes = {i for (layer, i) in ev.patch if layer == params.layers}
        self.assertEqual(final_nodes, set(ball(adj, 30, params.layers)))

    def test_cone_cost_cycle_formula(self):
        adj = cycle_graph(200)
        for layers in (0, 1, 2, 3, 4, 6):
            self.assertEqual(cone_cost(adj, 100, layers), (layers + 1) ** 2)
            self.assertLess(cone_cost(adj, 100, layers),
                            full_cost(200, layers) if layers else 201)

    def test_cone_cost_grid_grows_cubic(self):
        adj = grid_graph(31, 31)
        center = 15 * 31 + 15
        costs = [cone_cost(adj, center, layers) for layers in (1, 2, 3, 4)]
        self.assertEqual(costs, [6, 19, 44, 85])
        # Bóng lưới 2D: |B_l| = 2l(l+1)+1, tổng ~ (2/3)L^3.
        for layers, cost in zip((1, 2, 3, 4), costs):
            formula = sum(2 * l * (l + 1) + 1 for l in range(layers + 1))
            self.assertEqual(cost, formula)

    def test_rejected_edit_leaves_cache_untouched(self):
        adj = cycle_graph(40)
        x = random_x(40)
        params = MPParams(layers=2)
        cache = forward(adj, x, params)
        result = commit_batch(adj, x, cache, [(10, -x[10]), (20, -x[20])],
                              accepted=[], params=params)
        self.assertEqual(result.new_x, x)
        self.assertEqual(cache_error(result.new_cache, cache), 0.0)
        # Nhưng chi phí đánh giá đề xuất bị từ chối vẫn đã trả.
        self.assertEqual(result.eval_cost, 2 * cone_cost(adj, 10, 2))
        self.assertEqual(result.write_cost, 0)


class TestInterferenceThreshold(unittest.TestCase):
    def test_any_subset_exact_beyond_2L(self):
        for layers in (1, 2, 3):
            adj = cycle_graph(90)
            x = random_x(90, seed=layers)
            params = MPParams(layers=layers)
            cache = forward(adj, x, params)
            sites = [10, 10 + 2 * layers + 1, 10 + 2 * (2 * layers + 1)]
            edits = [(s, -x[s] + 0.7) for s in sites]
            for r in range(4):
                for subset in itertools.combinations(range(3), r):
                    result = commit_batch(adj, x, cache, edits,
                                          list(subset), params)
                    truth = forward(adj, result.new_x, params)
                    self.assertLess(cache_error(result.new_cache, truth), 1e-12)

    def test_threshold_is_sharp_at_2L(self):
        # Khoảng cách đúng 2L: nút giữa bị cả hai nón chạm, merge sai.
        # Khoảng cách 2L+1: chính xác tuyệt đối. Không có vùng xám.
        for layers in (1, 2, 3, 4):
            adj = cycle_graph(90)
            x = random_x(90, seed=7)
            params = MPParams(layers=layers)
            cache = forward(adj, x, params)
            for dist, exact in ((2 * layers, False), (2 * layers + 1, True)):
                edits = [(40, x[40] + 1.3), (40 + dist, x[40 + dist] - 1.1)]
                result = commit_batch(adj, x, cache, edits, [0, 1], params)
                err = cache_error(result.new_cache,
                                  forward(adj, result.new_x, params))
                if exact:
                    self.assertLess(err, 1e-12)
                else:
                    self.assertGreater(err, 1e-3)

    def test_delta_summary_additive_only_beyond_2L(self):
        adj = cycle_graph(90)
        x = random_x(90, seed=3)
        params = MPParams(layers=2)
        cache = forward(adj, x, params)
        for dist in (1, 2, 3, 4):
            edits = [(40, x[40] + 1.3), (40 + dist, x[40 + dist] - 1.1)]
            result = commit_batch(adj, x, cache, edits, [0, 1], params)
            predicted = sum(ev.delta_summary for ev in result.evals)
            true = summary(forward(adj, result.new_x, params)) - summary(cache)
            self.assertGreater(abs(predicted - true), 1e-4)
        edits = [(40, x[40] + 1.3), (45, x[45] - 1.1)]
        result = commit_batch(adj, x, cache, edits, [0, 1], params)
        predicted = sum(ev.delta_summary for ev in result.evals)
        true = summary(forward(adj, result.new_x, params)) - summary(cache)
        self.assertAlmostEqual(predicted, true, places=12)

    def test_delta_merge_exact_only_when_linear(self):
        adj = cycle_graph(40)
        x = random_x(40, seed=5)
        edits = [(20, x[20] + 1.0), (22, x[22] - 1.0), (23, x[23] + 0.5)]
        linear = MPParams(layers=3, nonlinear=False)
        cache = forward(adj, x, linear)
        result = commit_batch(adj, x, cache, edits, [0, 1, 2], linear, "delta")
        self.assertLess(cache_error(result.new_cache,
                                    forward(adj, result.new_x, linear)), 1e-12)
        # Overwrite vẫn sai ngay cả khi tuyến tính (patch sau đè patch trước).
        result = commit_batch(adj, x, cache, edits, [0, 1, 2], linear,
                              "overwrite")
        self.assertGreater(cache_error(result.new_cache,
                                       forward(adj, result.new_x, linear)), 0.1)
        # Phi tuyến: delta-merge giảm lỗi nhưng không xóa được.
        nonlinear = MPParams(layers=3, nonlinear=True)
        cache = forward(adj, x, nonlinear)
        over = commit_batch(adj, x, cache, edits, [0, 1, 2], nonlinear,
                            "overwrite")
        delta = commit_batch(adj, x, cache, edits, [0, 1, 2], nonlinear,
                             "delta")
        truth = forward(adj, delta.new_x, nonlinear)
        self.assertGreater(cache_error(delta.new_cache, truth), 0.01)
        self.assertLess(cache_error(delta.new_cache, truth),
                        cache_error(over.new_cache, truth))

    def test_max_batch_and_spaced_sites(self):
        self.assertEqual(max_batch_cycle(960, 2), 192)
        self.assertEqual(max_batch_cycle(960, 4), 106)
        sites = spaced_sites(100, 5, offset=2)
        self.assertEqual(len(sites), 20)
        adj = cycle_graph(100)
        self.assertEqual(min_pairwise_distance(adj, sites), 5)


class TestReadoutAcceptance(unittest.TestCase):
    def test_cross_term_closed_form(self):
        for kappa in (0.0, 0.02, 0.1, -0.05):
            for s, d1, d2 in ((0.0, 1.0, 2.0), (3.0, -2.4, 3.05),
                              (-5.0, 0.7, -0.7)):
                joint = readout_energy(s + d1 + d2, kappa) - readout_energy(s, kappa)
                singles = ((readout_energy(s + d1, kappa) - readout_energy(s, kappa))
                           + (readout_energy(s + d2, kappa)
                              - readout_energy(s, kappa)))
                self.assertAlmostEqual(joint - singles,
                                       cross_term(d1, d2, kappa), places=12)

    def test_accept_prob(self):
        self.assertEqual(accept_prob(-1.0, 2.0), 1.0)
        self.assertEqual(accept_prob(0.0, 2.0), 1.0)
        self.assertAlmostEqual(accept_prob(0.5, 2.0), math.exp(-1.0))

    def test_sequential_vs_independent_decisions(self):
        # kappa lớn: đề xuất thứ hai rẻ khi xét từ đầu, đắt sau khi
        # đề xuất đầu đã đẩy summary qua điểm tối ưu của readout.
        deltas = [4.0, 4.0]
        uniforms = [0.5, 0.5]
        seq = decide_acceptance(deltas, 0.0, kappa=0.3, beta=1.0,
                                uniforms=uniforms, mode="sequential")
        ind = decide_acceptance(deltas, 0.0, kappa=0.3, beta=1.0,
                                uniforms=uniforms, mode="independent")
        self.assertEqual(seq.accepted, [0])
        self.assertEqual(ind.accepted, [0, 1])
        self.assertAlmostEqual(seq.final_energy, readout_energy(4.0, 0.3))
        # kappa = 0: hai mode trùng nhau (delta năng lượng cộng tính).
        seq0 = decide_acceptance(deltas, 0.0, kappa=0.0, beta=1.0,
                                 uniforms=uniforms, mode="sequential")
        ind0 = decide_acceptance(deltas, 0.0, kappa=0.0, beta=1.0,
                                 uniforms=uniforms, mode="independent")
        self.assertEqual(seq0.accepted, ind0.accepted)

    def test_joint_acceptance_all_or_nothing(self):
        result = decide_acceptance([1.0, -0.5], 0.0, kappa=0.1, beta=1.0,
                                   uniforms=[0.0], mode="joint")
        self.assertEqual(result.accepted, [0, 1])
        result = decide_acceptance([-5.0], 0.0, kappa=0.1, beta=1.0,
                                   uniforms=[0.999], mode="joint")
        self.assertEqual(result.accepted, [])


class TestStationaryDistribution(unittest.TestCase):
    def test_sequential_is_exact_boltzmann(self):
        for kappa in (0.0, 0.02, 0.1, 0.3):
            report = stationary_report(9, 3, MPParams(layers=1, kappa=kappa),
                                       beta=1.0, mode="sequential",
                                       iterations=250)
            self.assertLess(report.tv_distance, 1e-9)
            self.assertAlmostEqual(report.mean_energy,
                                   report.boltzmann_mean_energy, places=9)

    def test_independent_exact_only_at_kappa_zero(self):
        exact = stationary_report(9, 3, MPParams(layers=1, kappa=0.0),
                                  beta=1.0, mode="independent", iterations=250)
        self.assertLess(exact.tv_distance, 1e-9)
        tvs = []
        for kappa in (0.02, 0.05, 0.1, 0.2):
            report = stationary_report(9, 3, MPParams(layers=1, kappa=kappa),
                                       beta=1.0, mode="independent",
                                       iterations=250)
            tvs.append(report.tv_distance)
        self.assertTrue(all(b > a for a, b in zip(tvs, tvs[1:])))
        self.assertGreater(tvs[-1], 0.3)

    def test_joint_batch_not_ergodic(self):
        # Lật cả batch {0,3,6}/{1,4,7}/{2,5,8} giữ nguyên quan hệ chẵn lẻ
        # giữa ba lớp dư mod 3: detailed balance trong từng thành phần
        # liên thông nhưng không tới được mọi trạng thái.
        report = stationary_report(9, 3, MPParams(layers=1, kappa=0.0),
                                   beta=1.0, mode="joint", iterations=250)
        self.assertGreater(report.tv_distance, 0.3)

    def test_stationary_requires_spacing_beyond_2L(self):
        with self.assertRaises(ValueError):
            stationary_report(9, 2, MPParams(layers=1), beta=1.0)
        with self.assertRaises(ValueError):
            stationary_report(10, 3, MPParams(layers=1), beta=1.0)


class TestChainAndCosts(unittest.TestCase):
    def test_all_modes_same_trajectory_at_exact_spacing(self):
        params = MPParams(layers=2, kappa=0.02)
        reports = {
            mode: run_chain(100, params, beta=1.0, sweeps=15, mode=mode, seed=3)
            for mode in ("light_cone", "sequential_local", "full")
        }
        base = reports["light_cone"]
        for report in reports.values():
            self.assertEqual(report.accepted, base.accepted)
            self.assertAlmostEqual(report.mean_energy, base.mean_energy, places=9)
            self.assertEqual(report.max_cache_error, 0.0)
        # Batching không giảm work, chỉ giảm depth đúng cỡ batch (20).
        self.assertEqual(base.eval_work, reports["sequential_local"].eval_work)
        self.assertEqual(reports["sequential_local"].depth, 20 * base.depth)
        self.assertGreater(reports["full"].eval_work, 30 * base.eval_work)

    def test_relaxed_spacing_corrupts_cache_and_energy(self):
        params = MPParams(layers=2, kappa=0.02)
        exact = run_chain(120, params, beta=1.0, sweeps=20, seed=3, spacing=5)
        relaxed = run_chain(120, params, beta=1.0, sweeps=20, seed=3, spacing=2)
        self.assertEqual(exact.max_cache_error, 0.0)
        self.assertGreater(relaxed.max_cache_error, 0.5)
        # Chuỗi tin cache sai nên năng lượng tự báo thấp hơn thật nhiều.
        self.assertLess(relaxed.mean_energy, relaxed.mean_true_energy - 2.0)
        self.assertGreater(relaxed.mean_true_energy, exact.mean_true_energy + 2.0)

    def test_refresh_bounds_but_does_not_erase_error(self):
        params = MPParams(layers=2, kappa=0.02)
        plain = run_chain(120, params, beta=1.0, sweeps=20, seed=3, spacing=3)
        refreshed = run_chain(120, params, beta=1.0, sweeps=20, seed=3,
                              spacing=3, refresh_every=2)
        # Lỗi của một batch merge sai đã xuất hiện trước lần refresh đầu,
        # nên max không về 0; nhưng quỹ đạo được kéo lại gần năng lượng thật.
        self.assertGreater(refreshed.max_cache_error, 0.1)
        self.assertGreater(refreshed.eval_work, plain.eval_work)
        self.assertLess(abs(refreshed.mean_energy - refreshed.mean_true_energy),
                        abs(plain.mean_energy - plain.mean_true_energy))

    def test_chain_requires_divisible_spacing(self):
        with self.assertRaises(ValueError):
            run_chain(96, MPParams(layers=2), beta=1.0, sweeps=1, seed=0)

    def test_sweep_costs_accounting(self):
        costs = sweep_costs(960, 2)
        self.assertEqual(costs["cone_cost"], 9)
        self.assertEqual(costs["batch_size"], 192)
        self.assertEqual(costs["work_local"], 960 * 9)
        self.assertEqual(costs["depth_sequential_local"],
                         costs["batch_size"] * costs["depth_light_cone"])
        self.assertEqual(costs["readout_steps"], 960)

    def test_sweep_time_processor_model(self):
        # P=1: batching không mua gì, thời gian = work.
        self.assertEqual(sweep_time(960, 2, 1, "light_cone"),
                         sweep_time(960, 2, 1, "sequential_local"))
        self.assertEqual(sweep_time(960, 2, 1, "light_cone"), 960 * 9)
        # P lớn: sequential_local kẹt ở bề rộng nón, light_cone tiếp tục co.
        seq = sweep_time(960, 2, 512, "sequential_local")
        light = sweep_time(960, 2, 512, "light_cone")
        self.assertEqual(seq, 960 * 3)
        self.assertLess(light * 50, seq)
        # Thời gian không tăng theo P.
        times = [sweep_time(960, 2, p, "light_cone")
                 for p in (1, 8, 32, 128, 512)]
        self.assertTrue(all(b <= a for a, b in zip(times, times[1:])))

    def test_energy_matches_readout_of_summary(self):
        adj = cycle_graph(20)
        params = MPParams(layers=2, kappa=0.07)
        cache = forward(adj, random_x(20), params)
        self.assertAlmostEqual(energy(cache, params),
                               readout_energy(summary(cache), 0.07))


if __name__ == "__main__":
    unittest.main()
