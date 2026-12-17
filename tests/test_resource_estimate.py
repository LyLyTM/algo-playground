import math
import random
import unittest

from algo_playground.resource_estimate import (
    Call, Choice, Gates, Op, Par, Repeat, Rule, Seq,
    analyze, ancilla_need, brute_force_counts, dominates, estimate,
    estimate_program, make_chain_registry, make_demo_registry,
    make_random_registry, pareto_frontier, peephole, program_scalar_bounds,
    prune_dominated, rus_mean_trips, rus_quantile, rus_tail, rz_t_count,
    scalar_cost, scalar_reachable, synthesis_t_total, track_program,
    validate_registry,
)

W = {"T": 10.0, "CNOT": 1.0, "H": 0.1, "RZ": 5.0}


class TestEstimateOracle(unittest.TestCase):
    def test_dp_matches_brute_force_random_registries(self):
        for seed in range(12):
            reg = make_random_registry(seed, layers=3, width=3)
            for weights in ({"T": 1, "CNOT": 1, "H": 1},
                            {"T": 10, "CNOT": 1, "H": 0.1},
                            {"T": 0.1, "CNOT": 5, "H": 2}):
                est = estimate(reg, "root", weights)
                oracle = min(scalar_cost(c, weights)
                             for c in brute_force_counts(reg, "root"))
                self.assertAlmostEqual(scalar_cost(est.counts, weights), oracle)

    def test_analyze_reproduces_estimate_counts(self):
        reg = make_demo_registry()
        est = estimate(reg, "workload", W)
        ana = analyze(reg, "workload", est.choices)
        self.assertEqual(ana.counts, est.counts)
        self.assertGreater(ana.nodes_expanded, ana.distinct_ops)

    def test_chain_blowup_exact(self):
        reg = make_chain_registry(20)
        est = estimate(reg, "op20", {"T": 1})
        ana = analyze(reg, "op20", est.choices)
        self.assertEqual(est.ops_visited, 21)
        self.assertEqual(ana.nodes_expanded, 2 ** 21 - 1)
        self.assertEqual(ana.counts, {"T": 2 ** 21 - 1})

    def test_forced_path_delta_exact(self):
        reg = make_demo_registry()
        base = estimate(reg, "workload", W)
        forced = estimate(reg, "workload", W, forced={"toffoli": "cnot-light"})
        self.assertEqual(forced.choices["toffoli"], "cnot-light")
        self.assertGreater(scalar_cost(forced.counts, W),
                           scalar_cost(base.counts, W))
        # ép đúng rule đang chọn thì không đổi gì
        same = estimate(reg, "workload", W,
                        forced={"toffoli": base.choices["toffoli"]})
        self.assertEqual(same.counts, base.counts)

    def test_weight_flip_changes_rule(self):
        reg = make_demo_registry()
        cheap_t = estimate(reg, "workload", {"T": 0.1, "CNOT": 1, "H": 0.1, "RZ": 5})
        dear_t = estimate(reg, "workload", W)
        self.assertEqual(cheap_t.choices["toffoli"], "cnot-light")
        self.assertEqual(dear_t.choices["toffoli"], "ancilla")
        self.assertLess(cheap_t.counts["CNOT"], dear_t.counts["CNOT"])
        self.assertGreater(cheap_t.counts["T"], dear_t.counts["T"])

    def test_cycle_and_unknown_child_rejected(self):
        bad = {"a": Op("a", (Rule("r", children=(("b", 1),)),)),
               "b": Op("b", (Rule("r", children=(("a", 1),)),))}
        with self.assertRaises(ValueError):
            validate_registry(bad)
        bad2 = {"a": Op("a", (Rule("r", children=(("zzz", 1),)),))}
        with self.assertRaises(ValueError):
            validate_registry(bad2)


class TestPareto(unittest.TestCase):
    def test_frontier_matches_brute_force(self):
        # oracle liệt kê theo vị trí gọi: mỗi lần gọi chọn rule độc lập
        from algo_playground.resource_estimate import add_counts, scale_counts

        def all_counts(reg, name, memo={}):
            key = (id(reg), name)
            if key in memo:
                return memo[key]
            out = []
            for rule in reg[name].rules:
                combos = [rule.gate_counts()]
                for child, k in rule.children:
                    child_sets = [scale_counts(c, k)
                                  for c in all_counts(reg, child, memo)]
                    combos = [add_counts(a, b) for a in combos for b in child_sets]
                    # khử trùng lặp chính xác, không cắt điểm bị trội
                    seen, uniq = set(), []
                    for c in combos:
                        t = tuple(sorted(c.items()))
                        if t not in seen:
                            seen.add(t)
                            uniq.append(c)
                    combos = uniq
                out.extend(combos)
            memo[key] = out
            return out

        for seed in range(10):
            reg = make_random_registry(seed + 100, layers=2, width=2)
            frontier = pareto_frontier(reg, "root")
            oracle = prune_dominated(all_counts(reg, "root"))
            self.assertEqual(sorted(map(sorted, (f.items() for f in frontier))),
                             sorted(map(sorted, (f.items() for f in oracle))))
            # frontier theo vị trí gọi trội hơn hoặc bằng lựa chọn toàn cục:
            # mọi điểm Pareto toàn cục đều bị một điểm frontier trội/bằng
            for point in prune_dominated(brute_force_counts(reg, "root")):
                self.assertTrue(
                    any(f == point or dominates(f, point) for f in frontier))

    def test_no_frontier_point_dominated(self):
        reg = make_demo_registry()
        frontier = pareto_frontier(reg, "workload")
        for a in frontier:
            for b in frontier:
                if a is not b:
                    self.assertFalse(dominates(a, b))

    def test_nonconvex_middle_unreachable_by_scalarization(self):
        reg = make_demo_registry()
        frontier = pareto_frontier(reg, "pareto-op")
        self.assertEqual(len(frontier), 3)
        reachable = scalar_reachable(frontier, "T", "CNOT")
        self.assertEqual(len(reachable), 2)
        self.assertNotIn({"T": 40, "CNOT": 70}, reachable)
        # nhưng dưới trần CNOT <= 70 và trần T <= 40, điểm giữa là duy nhất khả thi
        feasible = [p for p in frontier
                    if p.get("CNOT", 0) <= 70 and p.get("T", 0) <= 40]
        self.assertEqual(feasible, [{"T": 40, "CNOT": 70}])

    def test_scalar_optimum_lies_on_frontier(self):
        reg = make_demo_registry()
        frontier = pareto_frontier(reg, "workload")
        for w_t in (0.05, 0.5, 2.0, 20.0):
            est = estimate(reg, "workload",
                           {"T": w_t, "CNOT": 1, "H": 0.1, "RZ": 5})
            self.assertIn(est.counts, frontier)


class TestAncilla(unittest.TestCase):
    def test_budget_staircase_monotone(self):
        reg = make_demo_registry()
        costs = []
        for budget in (None, 8, 7, 4, 3, 2, 1, 0):
            est = estimate(reg, "workload", W, ancilla_budget=budget)
            costs.append(scalar_cost(est.counts, W))
        self.assertEqual(costs, sorted(costs))
        self.assertGreater(costs[-1], 2 * costs[0])  # budget 0 đắt hơn gấp đôi

    def test_budget_matches_brute_force_with_ancilla(self):
        # oracle: liệt kê tổ hợp, tính nhu cầu ancilla đỉnh của cây lựa chọn
        reg = make_random_registry(7, layers=3, width=3)

        def need(name, choices):
            rule = next(r for r in reg[name].rules if r.name == choices[name])
            return rule.ancilla + max((need(c, choices) for c, _ in rule.children),
                                      default=0)

        from itertools import product as iproduct
        names = list(reg)
        for budget in (0, 1, 2, 3, 10):
            best = None
            for combo in iproduct(*[reg[n].rules for n in names]):
                choices = {n: r.name for n, r in zip(names, combo)}
                if need("root", choices) > budget:
                    continue
                counts = analyze(reg, "root", choices).counts
                cost = scalar_cost(counts, {"T": 3, "CNOT": 1, "H": 0.5})
                best = cost if best is None else min(best, cost)
            if best is None:
                with self.assertRaises(ValueError):
                    estimate(reg, "root", {"T": 3, "CNOT": 1, "H": 0.5},
                             ancilla_budget=budget)
            else:
                est = estimate(reg, "root", {"T": 3, "CNOT": 1, "H": 0.5},
                               ancilla_budget=budget)
                self.assertAlmostEqual(
                    scalar_cost(est.counts, {"T": 3, "CNOT": 1, "H": 0.5}), best)

    def test_infeasible_budget_raises(self):
        reg = {"a": Op("a", (Rule("r", gates=(("T", 1),), ancilla=3),))}
        with self.assertRaises(ValueError):
            estimate(reg, "a", {"T": 1}, ancilla_budget=2)

    def test_parallel_ancilla_sums_sequential_maxes(self):
        reg = make_demo_registry()
        par = Par([Call("mcx8")] * 4)
        seq = Seq([Call("mcx8")] * 4)
        self.assertEqual(ancilla_need(seq, reg, W), 7)
        self.assertEqual(ancilla_need(par, reg, W), 28)
        self.assertEqual(ancilla_need(par, reg, W, assume_sequential=True), 7)


class TestProgramTrack(unittest.TestCase):
    def setUp(self):
        self.reg = make_demo_registry()

    def test_deterministic_program_estimate_equals_track(self):
        prog = Seq([Call("adder"), Repeat(Call("toffoli"), nominal=5, actual=5)])
        self.assertEqual(estimate_program(prog, self.reg, W),
                         track_program(prog, self.reg, W))

    def test_choice_estimate_is_expectation_of_track(self):
        prog = Choice(0.3, Call("mcx8"), Call("toffoli"))
        est = scalar_cost(estimate_program(prog, self.reg, W), W)
        rng = random.Random(3)
        samples = [scalar_cost(track_program(prog, self.reg, W, rng), W)
                   for _ in range(20000)]
        self.assertAlmostEqual(sum(samples) / len(samples), est, delta=est * 0.02)
        lo, hi = program_scalar_bounds(prog, self.reg, W)
        self.assertLess(lo, est)
        self.assertGreater(hi, est)

    def test_rus_closed_forms(self):
        self.assertEqual(rus_mean_trips(0.1), 10.0)
        self.assertAlmostEqual(rus_tail(0.1, 20), 0.9 ** 20)
        self.assertEqual(rus_quantile(0.1, 0.99), 44)
        # phân vị khớp định nghĩa
        for p, q in ((0.5, 0.9), (0.05, 0.95), (0.3, 0.5)):
            k = rus_quantile(p, q)
            self.assertGreaterEqual(1 - rus_tail(p, k), q)
            self.assertLess(1 - rus_tail(p, k - 1), q)

    def test_rus_track_mean_and_tail(self):
        prog = Repeat(Call("toffoli"), nominal=10, success_p=0.1)
        rng = random.Random(4)
        trips = []
        unit = scalar_cost(estimate(self.reg, "toffoli", W).counts, W)
        for _ in range(20000):
            trips.append(scalar_cost(track_program(prog, self.reg, W, rng), W) / unit)
        self.assertAlmostEqual(sum(trips) / len(trips), 10.0, delta=0.3)
        frac_over_20 = sum(t > 20 for t in trips) / len(trips)
        self.assertAlmostEqual(frac_over_20, rus_tail(0.1, 20), delta=0.01)
        lo, hi = program_scalar_bounds(prog, self.reg, W)
        self.assertEqual(hi, math.inf)

    def test_peephole_rules(self):
        self.assertEqual(peephole([("H", (0,)), ("H", (0,))]), [])
        self.assertEqual(peephole([("H", (0,)), ("H", (1,))]),
                         [("H", (0,), None), ("H", (1,), None)])
        merged = peephole([("RZ", (0,), 0.3), ("RZ", (0,), 0.4)])
        self.assertEqual(len(merged), 1)
        self.assertAlmostEqual(merged[0][2], 0.7)
        self.assertEqual(peephole([("RZ", (0,), math.pi), ("RZ", (0,), math.pi)]), [])
        self.assertEqual(peephole([("S", (0,)), ("S", (0,))]), [("Z", (0,), None)])
        self.assertEqual(peephole([("T", (0,)), ("T", (0,)), ("T", (0,)), ("T", (0,))]),
                         [("Z", (0,), None)])
        self.assertEqual(peephole([("CNOT", (0, 1)), ("CNOT", (0, 1))]), [])
        # cổng khác qubit chen giữa chặn hủy (không giao hoán tổng quát)
        seq = [("H", (0,)), ("X", (0,)), ("H", (0,))]
        self.assertEqual(len(peephole(seq)), 3)

    def test_estimate_overcounts_cancelling_gates(self):
        prog = Gates([("H", (0,)), ("H", (0,))] * 500)
        self.assertEqual(estimate_program(prog, self.reg, W), {"H": 1000})
        self.assertEqual(track_program(prog, self.reg, W), {})

    def test_synthesis_error_budget(self):
        self.assertEqual(rz_t_count(1.0), 0)
        self.assertEqual(synthesis_t_total(1, 1e-6, "naive"),
                         synthesis_t_total(1, 1e-6, "split"))
        for n in (10, 100, 1000):
            naive = synthesis_t_total(n, 1e-6, "naive")
            split = synthesis_t_total(n, 1e-6, "split")
            self.assertGreater(split, naive)
            # thiếu hụt xấp xỉ 3*n*log2(n)
            self.assertAlmostEqual(split - naive, 3 * n * math.log2(n),
                                   delta=2 * n)
        with self.assertRaises(ValueError):
            synthesis_t_total(10, 1e-6, "bogus")


if __name__ == "__main__":
    unittest.main()
