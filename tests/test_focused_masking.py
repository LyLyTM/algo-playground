"""Test masking tập trung theo prior (mô phỏng FoDi, arXiv:2612.27166)."""

import math

import pytest

from algo_playground.focused_masking import (
    Population,
    allocate_clip_lose,
    allocate_oracle,
    allocate_proportional,
    allocate_topk,
    allocate_uniform,
    gain_by_group,
    make_population,
    marginal_gain,
    mix_allocations,
    noisy_prior,
    run_epochs,
    shifted_prior,
    total_gain,
    type_only_prior,
)


def small_pop() -> Population:
    return Population(
        importance=(2.0, 1.0, 0.5, 0.02, 0.02),
        tau=(1.0, 1.0, 1.0, 1.0, 1.0),
        important=(True, True, True, False, False),
    )


def test_budget_conserved_and_capped():
    pop = make_population(seed=1)
    budget = 0.15 * len(pop)
    allocs = [
        allocate_uniform(len(pop), budget),
        allocate_proportional(list(pop.importance), budget, gamma=1.0),
        allocate_proportional(list(pop.importance), budget, gamma=3.0),
        allocate_topk(list(pop.importance), budget),
        allocate_oracle(pop, budget),
        mix_allocations(
            allocate_proportional(list(pop.importance), budget, 1.0),
            allocate_uniform(len(pop), budget),
            eps=0.2,
        ),
    ]
    for masks in allocs:
        assert sum(masks) == pytest.approx(budget, abs=1e-6)
        assert all(0.0 <= m <= 1.0 for m in masks)


def test_gamma_zero_is_uniform():
    pop = make_population(seed=2)
    budget = 250.0
    focused = allocate_proportional(list(pop.importance), budget, gamma=0.0)
    assert focused == pytest.approx(allocate_uniform(len(pop), budget))


def test_mix_eps_extremes():
    pop = make_population(seed=3)
    budget = 300.0
    focused = allocate_proportional(list(pop.importance), budget, 1.0)
    uniform = allocate_uniform(len(pop), budget)
    assert mix_allocations(focused, uniform, 0.0) == pytest.approx(focused)
    assert mix_allocations(focused, uniform, 1.0) == pytest.approx(uniform)


def test_oracle_is_ceiling_for_all_policies():
    for seed in range(4):
        pop = make_population(seed=seed, sigma_tau=0.8)
        budget = 0.12 * len(pop)
        oracle_gain = total_gain(pop, allocate_oracle(pop, budget))
        candidates = [
            allocate_uniform(len(pop), budget),
            allocate_proportional(list(pop.importance), budget, 0.5),
            allocate_proportional(list(pop.importance), budget, 1.0),
            allocate_proportional(list(pop.importance), budget, 3.0),
            allocate_topk(list(pop.importance), budget),
            allocate_proportional(noisy_prior(pop, 1.0, seed), budget, 1.0),
            allocate_proportional(shifted_prior(pop, 0.5, seed), budget, 1.0),
            allocate_proportional(type_only_prior(pop), budget, 1.0),
        ]
        for masks in candidates:
            assert total_gain(pop, masks) <= oracle_gain + 1e-9


def test_oracle_kkt_marginal_equal_interior():
    pop = make_population(seed=4, sigma_tau=0.5)
    masks = allocate_oracle(pop, 0.1 * len(pop))
    marginals = marginal_gain(pop, masks)
    interior = [g for g, m in zip(marginals, masks) if 1e-9 < m < 1.0 - 1e-9]
    assert interior
    assert max(interior) - min(interior) < 1e-6
    # token không được mask có lợi ích biên không vượt lambda nội bộ
    lam = interior[0]
    for g, m in zip(marginals, masks):
        if m <= 1e-9:
            assert g <= lam + 1e-6
        if m >= 1.0 - 1e-9:
            assert g >= lam - 1e-6


def test_oracle_matches_brute_force_grid():
    pop = small_pop()
    budget = 1.5
    oracle_gain = total_gain(pop, allocate_oracle(pop, budget))
    step = 0.05
    best = 0.0
    # vét cạn lưới 0,05 cho 5 token, tổng đúng ngân sách
    def rec(i, left, masks):
        nonlocal best
        if i == len(pop):
            if abs(left) < 1e-9:
                best = max(best, total_gain(pop, masks))
            return
        k = 0
        while k * step <= min(1.0, left) + 1e-9:
            rec(i + 1, left - k * step, masks + [k * step])
            k += 1
    rec(0, budget, [])
    assert oracle_gain >= best - 1e-9
    assert oracle_gain - best < 0.01  # lưới thô chỉ thua oracle một chút


def test_gain_concave_in_budget():
    pop = make_population(seed=5)
    gains = [
        total_gain(pop, allocate_oracle(pop, rho * len(pop)))
        for rho in (0.05, 0.1, 0.15, 0.2)  # bước ngân sách bằng nhau
    ]
    increments = [gains[i + 1] - gains[i] for i in range(3)]
    assert all(x > 0 for x in increments)
    assert increments[0] > increments[1] > increments[2]


def test_all_important_equal_importance_policies_coincide():
    pop = Population(
        importance=(1.0,) * 50, tau=(1.0,) * 50, important=(True,) * 50
    )
    budget = 10.0
    gains = {
        total_gain(pop, allocate_uniform(50, budget)),
        total_gain(pop, allocate_proportional([1.0] * 50, budget, 2.0)),
        total_gain(pop, allocate_oracle(pop, budget)),
    }
    assert len(gains) == 1


def test_focused_beats_uniform_when_important_rare():
    pop = make_population(seed=0, p_important=0.1)
    budget = 0.15 * len(pop)
    focused = total_gain(pop, allocate_proportional(list(pop.importance), budget, 1.0))
    uniform = total_gain(pop, allocate_uniform(len(pop), budget))
    assert focused > 3.0 * uniform


def test_interior_gamma_beats_topk_at_low_budget():
    # ngân sách nhỏ hơn số token quan trọng: dồn hết vào top-k bão hòa,
    # gamma hữu hạn lan ngân sách tốt hơn
    gains_gamma3, gains_topk = [], []
    for seed in range(5):
        pop = make_population(seed=seed)
        budget = 0.05 * len(pop)
        gains_gamma3.append(
            total_gain(pop, allocate_proportional(list(pop.importance), budget, 3.0))
        )
        gains_topk.append(
            total_gain(pop, allocate_topk(list(pop.importance), budget))
        )
    assert sum(gains_gamma3) > sum(gains_topk)


def test_clip_lose_wastes_budget():
    pop = make_population(seed=0)
    clipped = allocate_clip_lose(list(pop.importance), rho=0.3, gamma=2.0)
    assert sum(clipped) < 0.6 * 0.3 * len(pop)  # mất hơn 40% ngân sách
    capped = allocate_proportional(list(pop.importance), 0.3 * len(pop), 2.0)
    assert total_gain(pop, capped) > total_gain(pop, clipped)


def test_noisy_prior_sigma_zero_is_exact():
    pop = make_population(seed=6)
    assert noisy_prior(pop, 0.0, seed=9) == pytest.approx(list(pop.importance))


def test_shifted_prior_extremes():
    pop = make_population(seed=0)
    budget = 0.15 * len(pop)
    uniform_gain = total_gain(pop, allocate_uniform(len(pop), budget))
    gain_q0 = total_gain(
        pop, allocate_proportional(shifted_prior(pop, 0.0, 0), budget, 1.0)
    )
    gain_q1 = total_gain(
        pop, allocate_proportional(shifted_prior(pop, 1.0, 0), budget, 1.0)
    )
    assert gain_q0 > uniform_gain > gain_q1


def test_floor_insurance_only_pays_when_prior_worse_than_uniform():
    # q = 1: prior tệ hơn đều, sàn eps kéo lợi ích lên
    # q = 0: prior tốt, sàn eps là thuế thuần
    pop = make_population(seed=0)
    budget = 0.15 * len(pop)
    uniform = allocate_uniform(len(pop), budget)
    for q, pays in ((0.0, False), (1.0, True)):
        focused = allocate_proportional(shifted_prior(pop, q, 0), budget, 1.0)
        mixed = mix_allocations(focused, uniform, eps=0.3)
        if pays:
            assert total_gain(pop, mixed) > total_gain(pop, focused)
        else:
            assert total_gain(pop, mixed) < total_gain(pop, focused)


def test_type_only_prior_magnitude_only_pays_when_budget_tight():
    # ngân sách chật (rho=0,05): biết độ lớn a trong nhóm quan trọng thắng rõ
    # ngân sách rộng (rho=0,15): tỉ lệ theo a bão hòa token a lớn, chia đều
    # trong nhóm quan trọng (chỉ biết loại) ngang/thắng gamma=1
    def avg(rho, scores_fn, gamma=1.0):
        vals = []
        for seed in range(5):
            pop = make_population(seed=seed)
            masks = allocate_proportional(scores_fn(pop), rho * len(pop), gamma)
            vals.append(total_gain(pop, masks))
        return sum(vals) / len(vals)

    assert avg(0.05, type_only_prior) < avg(0.05, lambda p: list(p.importance))
    assert avg(0.15, type_only_prior) >= avg(0.15, lambda p: list(p.importance))
    # nhưng gamma chỉnh tay (1,5) lấy lại lợi thế độ lớn ở ngân sách rộng
    assert avg(0.15, lambda p: list(p.importance), gamma=1.5) > avg(
        0.15, type_only_prior
    )


def test_gain_by_group_sums_to_total():
    pop = make_population(seed=7)
    masks = allocate_proportional(list(pop.importance), 300.0, 1.0)
    imp, fil = gain_by_group(pop, masks)
    assert imp + fil == pytest.approx(total_gain(pop, masks))
    assert imp > 10 * fil  # ngân sách tập trung gần hết vào nhóm quan trọng


def test_epochs_static_saturates_uniform_catches_up():
    pop = make_population(seed=0)
    ratio = {}
    for epochs in (1, 20):
        static = total_gain(pop, run_epochs(pop, epochs, 0.15, "static"))
        uniform = total_gain(pop, run_epochs(pop, epochs, 0.15, "uniform"))
        ratio[epochs] = static / uniform
    assert ratio[1] > 3.0
    assert ratio[20] < 1.1


def test_epochs_adaptive_wins_late_oracle_is_ceiling():
    pop = make_population(seed=0)
    for epochs in (1, 5, 20):
        oracle = total_gain(pop, run_epochs(pop, epochs, 0.15, "oracle"))
        for policy in ("uniform", "static", "adaptive"):
            gain = total_gain(pop, run_epochs(pop, epochs, 0.15, policy))
            assert gain <= oracle + 1e-9
    adaptive_20 = total_gain(pop, run_epochs(pop, 20, 0.15, "adaptive"))
    static_20 = total_gain(pop, run_epochs(pop, 20, 0.15, "static"))
    assert adaptive_20 > static_20


def test_epochs_budget_accumulates():
    pop = make_population(seed=8)
    for policy in ("uniform", "static", "adaptive", "oracle"):
        cum = run_epochs(pop, 7, 0.15, policy)
        assert sum(cum) == pytest.approx(7 * 0.15 * len(pop), abs=1e-6)
        assert all(0.0 <= m <= 7.0 for m in cum)


def test_permutation_invariance():
    pop = make_population(seed=9)
    budget = 300.0
    order = list(range(len(pop)))[::-1]
    perm = Population(
        importance=tuple(pop.importance[i] for i in order),
        tau=tuple(pop.tau[i] for i in order),
        important=tuple(pop.important[i] for i in order),
    )
    gain_a = total_gain(pop, allocate_oracle(pop, budget))
    gain_b = total_gain(perm, allocate_oracle(perm, budget))
    assert gain_a == pytest.approx(gain_b, abs=1e-9)


def test_invalid_inputs_raise():
    pop = small_pop()
    with pytest.raises(ValueError):
        allocate_uniform(5, 6.0)
    with pytest.raises(ValueError):
        allocate_proportional([1.0] * 5, 1.0, gamma=-1.0)
    with pytest.raises(ValueError):
        mix_allocations([0.1] * 5, [0.1] * 5, eps=1.5)
    with pytest.raises(ValueError):
        shifted_prior(pop, 1.5)
    with pytest.raises(ValueError):
        run_epochs(pop, 2, 0.15, "khong-biet")
    with pytest.raises(ValueError):
        make_population(n=0)


def test_marginal_at_zero_is_a_over_tau():
    pop = Population(importance=(2.0, 1.0), tau=(0.5, 2.0), important=(True, True))
    assert marginal_gain(pop, [0.0, 0.0]) == pytest.approx([4.0, 0.5])
    # mask đủ lâu thì lợi ích tiến tới tổng độ quan trọng
    assert total_gain(pop, [50.0, 50.0]) == pytest.approx(3.0, abs=1e-9)
    assert math.isfinite(total_gain(pop, [0.0, 0.0]))
