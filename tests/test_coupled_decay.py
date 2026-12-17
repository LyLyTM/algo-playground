"""Test coupled weight decay trong Adam (mô phỏng arXiv:2612.24452)."""

import math
import unittest

from algo_playground.coupled_decay import (
    Adam,
    AdamState,
    accuracy,
    adamw_closed_form,
    adamw_half_life,
    continual_experiment,
    coupled_step_first,
    half_life,
    make_scene,
    mean_row_norm,
    noisy_drift_approx,
    quadratic_coupled_equilibrium,
    simulate_noisy_silent,
    simulate_quadratic,
    simulate_silent,
    train_classifier,
)


class TestSilentScalar(unittest.TestCase):
    def test_first_step_formula(self):
        # Bước đầu từ trạng thái tươi: m_hat = lambda*w, v_hat = (lambda*w)^2.
        for lam, w in [(0.01, 1.0), (0.1, -2.0), (1e-4, 0.5)]:
            traj = simulate_silent(w, 1, lr=1e-3, weight_decay=lam)
            self.assertAlmostEqual(w - traj[1],
                                   coupled_step_first(1e-3, lam, w), places=12)

    def test_first_step_is_lr_sign_when_lambda_w_dominates_eps(self):
        traj = simulate_silent(1.0, 1, lr=1e-3, weight_decay=0.01)
        self.assertAlmostEqual(1.0 - traj[1], 1e-3, delta=1e-9)

    def test_lambda_invariance_fresh_state(self):
        # Phát hiện trung tâm: quỹ đạo coupled gần như không đổi theo lambda
        # qua 5 bậc độ lớn khi trạng thái tươi và lambda*|w| >> eps.
        trajs = [simulate_silent(1.0, 1000, weight_decay=lam)
                 for lam in (1e-4, 1e-3, 0.01, 0.1, 1.0, 10.0)]
        for traj in trajs[1:]:
            for a, b in zip(trajs[0], traj):
                self.assertAlmostEqual(a, b, delta=2e-3)
        self.assertEqual(len({half_life(t) for t in trajs}), 1)

    def test_adamw_matches_closed_form(self):
        traj = simulate_silent(2.0, 500, lr=1e-3, weight_decay=0.1,
                               mode="decoupled")
        self.assertAlmostEqual(traj[-1],
                               adamw_closed_form(2.0, 500, 1e-3, 0.1),
                               places=12)

    def test_adamw_half_life_inverse_lambda(self):
        # AdamW: half-life tỉ lệ nghịch lambda; coupled: không đổi.
        hl_small = half_life(simulate_silent(1.0, 20000, mode="decoupled",
                                             weight_decay=0.1))
        hl_big = half_life(simulate_silent(1.0, 20000, mode="decoupled",
                                           weight_decay=1.0))
        self.assertAlmostEqual(hl_small / hl_big, 10.0, delta=0.1)
        self.assertAlmostEqual(hl_big, adamw_half_life(1e-3, 1.0), delta=2)
        coupled = [half_life(simulate_silent(1.0, 2000, weight_decay=lam))
                   for lam in (0.001, 0.1)]
        self.assertEqual(coupled[0], coupled[1])

    def test_coupled_half_life_scales_with_w0_and_inverse_lr(self):
        # Tuyến tính theo |w0| và 1/lr (không phải hàm mũ như AdamW).
        hl1 = half_life(simulate_silent(1.0, 5000, lr=1e-3))
        hl2 = half_life(simulate_silent(2.0, 5000, lr=1e-3))
        hl_lr = half_life(simulate_silent(1.0, 5000, lr=2e-3))
        self.assertAlmostEqual(hl2 / hl1, 2.0, delta=0.15)
        self.assertAlmostEqual(hl1 / hl_lr, 2.0, delta=0.15)
        # AdamW half-life không phụ thuộc w0.
        hlw1 = half_life(simulate_silent(1.0, 5000, mode="decoupled",
                                         weight_decay=1.0))
        hlw2 = half_life(simulate_silent(5.0, 5000, mode="decoupled",
                                         weight_decay=1.0))
        self.assertEqual(hlw1, hlw2)

    def test_no_decay_no_movement(self):
        for mode, lam in [("none", 0.1), ("coupled", 0.0), ("decoupled", 0.0)]:
            traj = simulate_silent(1.5, 100, mode=mode, weight_decay=lam)
            self.assertTrue(all(w == 1.5 for w in traj))

    def test_grad_none_freezes_but_zero_grad_decays(self):
        opt = Adam(lr=1e-3, weight_decay=0.1, mode="coupled")
        state = AdamState.fresh(2)
        w = opt.step([1.0, -1.0], None, state)
        self.assertEqual(w, [1.0, -1.0])
        self.assertEqual(state.t, 0)
        w2 = opt.step([1.0, -1.0], [0.0, 0.0], state)
        self.assertLess(w2[0], 1.0)
        self.assertGreater(w2[1], -1.0)

    def test_beta2_memory_brakes_tail(self):
        # beta2 lớn: v nhớ gradient quá khứ lớn hơn, đuôi suy giảm chậm lại;
        # beta2 = beta1 thì bước giữ nguyên lr*sign (tuyến tính tới 0).
        fast = simulate_silent(1.0, 1000, beta2=0.9)
        slow = simulate_silent(1.0, 1000, beta2=0.999)
        self.assertLess(fast[1000], 0.01)
        self.assertGreater(slow[1000], 0.2)
        self.assertLess(half_life(fast), half_life(slow))

    def test_eps_regime_breaks_lambda_invariance(self):
        # lambda*|w| ~ eps: bước tỉ lệ lambda, bất biến vỡ.
        small = simulate_silent(0.01, 100, weight_decay=0.01, eps=1e-3)
        big = simulate_silent(0.01, 100, weight_decay=1.0, eps=1e-3)
        self.assertGreater(small[100], big[100] + 0.001)
        # eps mặc định 1e-8 thì cùng cặp lambda lại gần như trùng nhau.
        small2 = simulate_silent(0.01, 100, weight_decay=0.01)
        big2 = simulate_silent(0.01, 100, weight_decay=1.0)
        self.assertAlmostEqual(small2[100], big2[100], delta=1e-4)

    def test_state_shield_scales_with_grad_history(self):
        # v mang theo thang gradient G: half-life tăng mạnh theo G/(lambda*w).
        halves = []
        for g_scale in (0.01, 0.03, 0.1, 0.3):
            traj = simulate_silent(1.0, 6000, weight_decay=0.01,
                                   initial_m=0.01, initial_v=g_scale ** 2,
                                   initial_t=10000)
            halves.append(half_life(traj))
        self.assertEqual(halves, sorted(halves))
        self.assertGreater(halves[-1], 5 * halves[0])

    def test_shield_threshold_is_lambda_times_w_vs_g(self):
        # Cùng G cố định, lambda lớn phá khiên: đây là nơi lambda quan trọng.
        weak = simulate_silent(1.0, 1000, weight_decay=0.001,
                               initial_m=0.001, initial_v=0.1 ** 2,
                               initial_t=10000)
        strong = simulate_silent(1.0, 1000, weight_decay=0.1,
                                 initial_m=0.1, initial_v=0.1 ** 2,
                                 initial_t=10000)
        self.assertGreater(weak[1000], 0.9)
        self.assertLess(strong[1000], weak[1000] - 0.3)

    def test_small_v_history_amplifies_step_above_lr(self):
        # Mặt còn lại của khiên: v lịch sử nhỏ hơn (lambda*w)^2 thì bước
        # coupled vượt lr, half-life ngắn hơn cả trạng thái tươi.
        fresh = simulate_silent(1.0, 2000, weight_decay=0.01)
        diluted = simulate_silent(1.0, 2000, weight_decay=0.01,
                                  initial_m=0.0, initial_v=0.0,
                                  initial_t=10000)
        self.assertGreater(1.0 - diluted[1], 1e-3)
        self.assertLess(half_life(diluted), half_life(fresh))

    def test_momentum_carryover_overshoots_zero(self):
        # beta1 lớn: m còn nhớ hướng cũ sau khi w qua 0, vượt qua phía âm.
        traj = simulate_silent(0.05, 500, lr=1e-3, weight_decay=0.1,
                               beta1=0.99)
        self.assertLess(min(traj), -0.01)
        traj0 = simulate_silent(0.05, 500, lr=1e-3, weight_decay=0.1,
                                beta1=0.0)
        self.assertGreaterEqual(min(traj0), -1e-9)

    def test_lr_schedule_area_controls_coupled_decay(self):
        # Tổng suy giảm coupled theo diện tích sum(lr_t), không theo lambda:
        # hai lịch trình cùng diện tích cho kết quả gần nhau, khác lambda hẳn.
        const = simulate_silent(1.0, 400, lr=1e-3, weight_decay=0.01)
        front = simulate_silent(1.0, 400, lr=1e-3, weight_decay=0.01,
                                lr_schedule=[2e-3] * 200 + [0.0] * 200)
        self.assertAlmostEqual(const[-1], front[-1], delta=0.05)
        self.assertLess(const[-1], 0.75)

    def test_negative_w_symmetric(self):
        pos = simulate_silent(1.0, 500, weight_decay=0.05)
        neg = simulate_silent(-1.0, 500, weight_decay=0.05)
        for a, b in zip(pos, neg):
            self.assertAlmostEqual(a, -b, places=12)


class TestNoisyAndQuadratic(unittest.TestCase):
    def test_noisy_drift_matches_approx(self):
        # Nhiễu gradient sigma >> lambda*w bảo vệ tham số: trôi giảm theo
        # lambda*w/sqrt(sigma^2+(lambda*w)^2).
        for sigma in (0.003, 0.01, 0.03, 0.1):
            finals = [simulate_noisy_silent(1.0, 200, sigma, seed=s)[-1]
                      for s in range(20)]
            mean_final = sum(finals) / len(finals)
            pred = 1.0 - 200 * noisy_drift_approx(1e-3, 0.01, 1.0, sigma)
            self.assertAlmostEqual(mean_final, pred, delta=0.02)

    def test_noise_protects_monotonically(self):
        finals = []
        for sigma in (0.0, 0.01, 0.1, 1.0):
            vals = [simulate_noisy_silent(1.0, 300, sigma, seed=s)[-1]
                    for s in range(10)]
            finals.append(sum(vals) / len(vals))
        self.assertEqual(finals, sorted(finals))

    def test_quadratic_coupled_equilibrium_exact(self):
        traj = simulate_quadratic(0.0, 3000, curvature=1.0, optimum=1.0,
                                  weight_decay=0.1, mode="coupled")
        self.assertAlmostEqual(traj[-1],
                               quadratic_coupled_equilibrium(1.0, 1.0, 0.1),
                               delta=1e-3)

    def test_quadratic_adamw_overshoots_coupled_equilibrium(self):
        # AdamW không cân bằng tại điểm co: bước chuẩn hóa đẩy gần w* hơn,
        # dao động quanh đó với biên độ cỡ lr.
        traj = simulate_quadratic(0.0, 3000, curvature=1.0, optimum=1.0,
                                  weight_decay=0.1, mode="decoupled")
        self.assertGreater(traj[-1], 0.95)
        self.assertLess(max(traj[-100:]) - min(traj[-100:]), 0.01)

    def test_quadratic_no_decay_reaches_optimum(self):
        traj = simulate_quadratic(0.0, 3000, mode="none", weight_decay=0.1)
        self.assertAlmostEqual(traj[-1], 1.0, delta=0.01)


class TestContinual(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scene = make_scene()

    def test_coupled_forgets_adamw_remembers(self):
        coupled = continual_experiment(self.scene, mode="coupled")
        decoupled = continual_experiment(self.scene, mode="decoupled")
        none = continual_experiment(self.scene, mode="none")
        self.assertEqual(coupled.old_acc_before, 1.0)
        self.assertLess(coupled.old_acc, 0.2)
        self.assertEqual(decoupled.old_acc, 1.0)
        self.assertEqual(none.old_acc, 1.0)
        self.assertGreater(coupled.new_acc, 0.95)
        # Hàng cũ coupled bị xóa gần hết chuẩn; AdamW gần như nguyên.
        self.assertLess(coupled.old_row_norm, 0.1 * coupled.old_row_norm_before)
        self.assertGreater(decoupled.old_row_norm,
                           0.8 * decoupled.old_row_norm_before)

    def test_direction_survives_longer_than_magnitude(self):
        # Chuẩn hàng sụp trước hướng: phân loại chỉ trong lớp cũ còn tốt
        # trong khi accuracy toàn cục (so với lớp mới) đã sụp.
        r = continual_experiment(self.scene, mode="coupled", steps=600)
        self.assertGreater(r.old_only_acc, r.old_acc + 0.3)

    def test_lambda_threshold_against_shield_in_classifier(self):
        # lambda nhỏ bị khiên v chặn, lambda lớn phá khiên: quên tăng theo
        # lambda trong continual thật, dù tham số tươi bất biến theo lambda.
        small = continual_experiment(self.scene, mode="coupled",
                                     weight_decay=0.001)
        mid = continual_experiment(self.scene, mode="coupled",
                                   weight_decay=0.01)
        big = continual_experiment(self.scene, mode="coupled",
                                   weight_decay=0.1)
        self.assertGreater(small.old_acc, mid.old_acc)
        self.assertGreaterEqual(mid.old_acc, big.old_acc)
        self.assertGreater(small.old_row_norm, big.old_row_norm)

    def test_unmasked_softmax_partially_protects(self):
        # Không mask: gradient softmax đẩy hàng cũ nhưng cũng nạp v, tạo
        # khiên; chuẩn hàng còn lại lớn hơn trường hợp mask im lặng.
        masked = continual_experiment(self.scene, mode="coupled", masked=True)
        unmasked = continual_experiment(self.scene, mode="coupled", masked=False)
        self.assertGreater(unmasked.old_row_norm, masked.old_row_norm)

    def test_replay_rescues_coupled(self):
        base = continual_experiment(self.scene, mode="coupled")
        replay = continual_experiment(self.scene, mode="coupled",
                                      replay_frac=0.2)
        self.assertGreater(replay.old_acc, base.old_acc + 0.5)
        self.assertGreater(replay.old_row_norm, base.old_row_norm)

    def test_kept_state_can_forget_faster_than_reset(self):
        # Ngược trực giác "khiên": cuối giai đoạn 1 gradient dữ liệu đã nhỏ
        # (model tự tin) nên v mang theo nhỏ hơn (lambda*w)^2, bước coupled
        # bị khuếch đại vượt lr. Reset state lại quên chậm hơn.
        kept = continual_experiment(self.scene, mode="coupled", steps=300)
        reset = continual_experiment(self.scene, mode="coupled", steps=300,
                                     reset_state=True)
        self.assertLess(kept.old_row_norm, reset.old_row_norm)

    def test_frozen_rows_unchanged(self):
        scene = self.scene
        weights = [[0.0] * scene.dim for _ in range(scene.n_classes)]
        train_classifier(weights, scene.old_train, 500, lr=0.01,
                         mode="decoupled",
                         active_classes=list(range(scene.split)))
        before = [row[:] for row in weights]
        train_classifier(weights, scene.new_train, 500, lr=0.003,
                         mode="coupled",
                         active_classes=list(range(scene.split, scene.n_classes)),
                         frozen_classes=frozenset(range(scene.split)))
        for c in range(scene.split):
            self.assertEqual(weights[c], before[c])
        self.assertEqual(accuracy(weights, scene.old_test), 1.0)
        self.assertGreater(mean_row_norm(weights, list(range(scene.split))), 0)

    def test_invalid_mode_rejected(self):
        with self.assertRaises(ValueError):
            Adam(mode="l2-ish")
        with self.assertRaises(ValueError):
            continual_experiment(self.scene, mode="l2-ish")


if __name__ == "__main__":
    unittest.main()
