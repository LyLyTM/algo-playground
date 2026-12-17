"""Test spline Kalman vs phương trình chuẩn (mô phỏng arXiv:2612.25804):
cùng hàm mục tiêu MAP, oracle Fraction chính xác, thiết kế dồn cụm làm
phương trình chuẩn mất nghiệm còn Kalman smoother giữ ~1e-11."""

import math
import random
import unittest

from algo_playground.kalman_spline import (
    clustered_design,
    diagonal_dynamic_range,
    exact_solve,
    fraction_within,
    kalman_smoother,
    max_abs_error,
    normal_equations,
    objective,
    process_covariance,
    solve_normal,
    transition_matrix,
    uniform_design,
)


def make_y(x, seed=2):
    rng = random.Random(seed)
    return [round(math.sin(6 * v) + 0.05 * rng.gauss(0, 1), 10) for v in x]


class TestModel(unittest.TestCase):
    def test_transition_semigroup(self):
        for k in (1, 2, 3, 5):
            T1 = transition_matrix(0.3, k)
            T2 = transition_matrix(0.7, k)
            prod = [[sum(T2[a][t] * T1[t][b] for t in range(k))
                     for b in range(k)] for a in range(k)]
            T = transition_matrix(1.0, k)
            for a in range(k):
                for b in range(k):
                    self.assertAlmostEqual(prod[a][b], T[a][b], places=12)

    def test_process_covariance_chapman_kolmogorov(self):
        # Q(h1+h2) = T(h2) Q(h1) T(h2)^T + Q(h2): Wiener tích phân nhất quán
        k, s2 = 3, 0.01
        Q1 = process_covariance(0.3, k, s2)
        Q2 = process_covariance(0.7, k, s2)
        T = transition_matrix(0.7, k)
        TQ = [[sum(T[a][t] * Q1[t][b] for t in range(k)) for b in range(k)]
              for a in range(k)]
        lhs = [[sum(TQ[a][t] * T[b][t] for t in range(k)) + Q2[a][b]
                for b in range(k)] for a in range(k)]
        rhs = process_covariance(1.0, k, s2)
        for a in range(k):
            self.assertGreater(rhs[a][a], 0)
            for b in range(k):
                self.assertAlmostEqual(lhs[a][b], rhs[a][b], places=12)
                self.assertAlmostEqual(rhs[a][b], rhs[b][a], places=15)

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            kalman_smoother([0.0, 0.0], [1.0, 2.0])
        with self.assertRaises(ValueError):
            kalman_smoother([0.0, 1.0], [1.0])
        with self.assertRaises(ValueError):
            solve_normal([0.0, 1.0], [1.0, 2.0], method="qr")


class TestSolversVsExact(unittest.TestCase):
    def test_uniform_mild_all_solvers_agree(self):
        x = uniform_design(16)
        y = make_y(x)
        ref = exact_solve(x, y, k=2, sigma2=1e-2, kappa=1e4)
        self.assertLess(max_abs_error(
            kalman_smoother(x, y, k=2, sigma2=1e-2, kappa=1e4), ref), 1e-9)
        self.assertLess(max_abs_error(
            solve_normal(x, y, k=2, sigma2=1e-2, kappa=1e4), ref), 1e-6)
        self.assertIsNotNone(
            solve_normal(x, y, k=2, sigma2=1e-2, kappa=1e4,
                         method="cholesky"))

    def test_clustered_normal_equations_lose_solution(self):
        x = clustered_design(20, 1e-4, seed=2)
        y = make_y(x)
        ref = exact_solve(x, y, k=3, sigma2=1e-4, kappa=1e6)
        # Kalman: sai số số học thuần túy ~1e-11
        self.assertLess(max_abs_error(
            kalman_smoother(x, y, k=3, sigma2=1e-4, kappa=1e6), ref), 1e-9)
        # Phương trình chuẩn: mất nghiệm trên thang y ~ 1
        self.assertGreater(max_abs_error(
            solve_normal(x, y, k=3, sigma2=1e-4, kappa=1e6), ref), 0.01)
        # Cân bằng đường chéo không cứu được
        self.assertGreater(max_abs_error(
            solve_normal(x, y, k=3, sigma2=1e-4, kappa=1e6,
                         method="equilibrated"), ref), 0.01)
        # Cholesky gãy hẳn: ma trận mất xác định dương trong float64
        self.assertIsNone(
            solve_normal(x, y, k=3, sigma2=1e-4, kappa=1e6,
                         method="cholesky"))
        # Thước đo của paper: tỉ lệ tọa độ đúng trong 0,01
        self.assertEqual(fraction_within(
            kalman_smoother(x, y, k=3, sigma2=1e-4, kappa=1e6), ref), 1.0)
        self.assertLess(fraction_within(
            solve_normal(x, y, k=3, sigma2=1e-4, kappa=1e6), ref), 1.0)

    def test_objective_kalman_not_worse_than_normal(self):
        # thiết kế đều: ở thiết kế dồn cụm hàm mục tiêu cứng tới mức
        # biểu diễn float64 của trạng thái cũng không đạt gần tối ưu
        x = uniform_design(20)
        y = make_y(x, seed=3)
        ks = kalman_smoother(x, y, k=2, sigma2=1e-4, kappa=1e6, full=True)
        ns = solve_normal(x, y, k=2, sigma2=1e-4, kappa=1e6, full=True)
        self.assertLessEqual(objective(x, y, ks, k=2, sigma2=1e-4,
                                       kappa=1e6),
                             objective(x, y, ns, k=2, sigma2=1e-4,
                                       kappa=1e6) + 1e-9)

    def test_missing_observations(self):
        x = clustered_design(16, 1e-4, seed=4)
        y = make_y(x, seed=4)
        y[3] = y[11] = None
        ref = exact_solve(x, y, k=2, sigma2=1e-3, kappa=1e6)
        self.assertLess(max_abs_error(
            kalman_smoother(x, y, k=2, sigma2=1e-3, kappa=1e6), ref), 1e-9)

    def test_weighted_observations(self):
        x = uniform_design(14)
        y = make_y(x, seed=5)
        r = [0.01 if i % 3 else 10.0 for i in range(len(x))]
        ref = exact_solve(x, y, k=2, sigma2=1e-3, kappa=1e5, r=r)
        self.assertLess(max_abs_error(
            kalman_smoother(x, y, k=2, sigma2=1e-3, kappa=1e5, r=r),
            ref), 1e-9)

    def test_k1_random_walk_clustered(self):
        x = clustered_design(18, 1e-6, seed=6)
        y = make_y(x, seed=6)
        ref = exact_solve(x, y, k=1, sigma2=1e-2, kappa=1e6)
        self.assertLess(max_abs_error(
            kalman_smoother(x, y, k=1, sigma2=1e-2, kappa=1e6), ref), 1e-9)

    def test_kappa_diffuse_ceiling(self):
        # kappa=1e12: Kalman vẫn chính xác; kappa cực đoan làm dạng
        # covariance gãy (đây là lý do bản gốc dùng Bryson-Frazier).
        x = clustered_design(16, 1e-4, seed=2)
        y = make_y(x)
        ref = exact_solve(x, y, k=2, sigma2=1e-4, kappa=1e12)
        self.assertLess(max_abs_error(
            kalman_smoother(x, y, k=2, sigma2=1e-4, kappa=1e12), ref),
            1e-7)
        try:
            f = kalman_smoother(x, y, k=2, sigma2=1e-4, kappa=1e18)
            broken = max_abs_error(f, ref) > 1e-3
        except ZeroDivisionError:
            broken = True
        self.assertTrue(broken)


class TestLimitsAndMetrics(unittest.TestCase):
    def test_large_sigma2_interpolates(self):
        x = uniform_design(12)
        y = make_y(x)
        f = kalman_smoother(x, y, k=2, sigma2=1e8, kappa=1e6)
        self.assertLess(max_abs_error(f, y), 1e-3)

    def test_tiny_sigma2_near_polynomial(self):
        # sigma2 -> 0, k=2: f tiến tới đường thẳng (null-space của phạt)
        x = uniform_design(20)
        y = make_y(x)
        f = kalman_smoother(x, y, k=2, sigma2=1e-12, kappa=1e6)
        second = [f[i + 1] - 2 * f[i] + f[i - 1] for i in range(1, 19)]
        self.assertLess(max(abs(v) for v in second), 1e-4)

    def test_full_states_shape_and_continuity(self):
        x = uniform_design(10)
        y = make_y(x)
        states = kalman_smoother(x, y, k=3, sigma2=1e-10, kappa=1e6,
                                 full=True)
        self.assertEqual(len(states), 10)
        self.assertTrue(all(len(s) == 3 for s in states))
        # sigma2 rất nhỏ: trạng thái gần như truyền Taylor thuần túy
        T = transition_matrix(x[1] - x[0], 3)
        pred = [sum(T[a][b] * states[0][b] for b in range(3))
                for a in range(3)]
        for a in range(3):
            self.assertAlmostEqual(pred[a], states[1][a], places=3)

    def test_diagonal_dynamic_range_clustered(self):
        xu = uniform_design(20)
        xc = clustered_design(20, 1e-5, seed=2)
        Au, _ = normal_equations(xu, make_y(xu), k=3, sigma2=1e-4,
                                 kappa=1e6)
        Ac, _ = normal_equations(xc, make_y(xc), k=3, sigma2=1e-4,
                                 kappa=1e6)
        self.assertGreater(diagonal_dynamic_range(Ac),
                           100 * diagonal_dynamic_range(Au))

    def test_metrics(self):
        self.assertEqual(max_abs_error([1.0, 2.0], [1.5, 2.0]), 0.5)
        self.assertEqual(fraction_within([0.0, 1.0], [0.005, 1.5]), 0.5)


if __name__ == "__main__":
    unittest.main()
