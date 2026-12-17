"""Test suy luận tăng dần: đầu ra khớp oracle chạy-lại-toàn-bộ chính xác,
chi phí bước/bộ nhớ khớp công thức, edit/rollback/fork đúng ngữ nghĩa."""

import math
import random
import unittest

from algo_playground.incremental import (
    FullRecomputeEngine,
    IncrementalEngine,
    SequenceModel,
    checkpoint_cost,
    generate_tokens,
    optimal_checkpoint_interval,
    stale_edit_error,
)


class TestExactness(unittest.TestCase):
    def test_incremental_matches_full_bitwise(self):
        for seed in range(5):
            for dim, m in ((4, 2), (16, 8), (7, 7)):
                model = SequenceModel(dim=dim, input_dim=m, seed=seed)
                tokens = generate_tokens(60, m, seed=100 + seed)
                oracle = model.run_full(tokens)
                eng = IncrementalEngine(model)
                outs = [eng.append(t) for t in tokens]
                self.assertEqual(outs, oracle)  # khớp từng bit, không xấp xỉ

    def test_full_engine_matches_oracle(self):
        model = SequenceModel(dim=8, input_dim=4, seed=1)
        tokens = generate_tokens(40, 4, seed=2)
        eng = FullRecomputeEngine(model)
        outs = [eng.append(t) for t in tokens]
        self.assertEqual(outs, model.run_full(tokens))

    def test_checkpoint_interval_does_not_change_outputs(self):
        model = SequenceModel(dim=8, input_dim=4, seed=3)
        tokens = generate_tokens(50, 4, seed=4)
        oracle = model.run_full(tokens)
        for k in (1, 2, 7, 64, None):
            eng = IncrementalEngine(model, checkpoint_every=k)
            self.assertEqual([eng.append(t) for t in tokens], oracle)


class TestStepCounts(unittest.TestCase):
    def test_append_step_formulas(self):
        model = SequenceModel(dim=8, input_dim=4, seed=0)
        tokens = generate_tokens(100, 4, seed=0)
        full = FullRecomputeEngine(model)
        for t in tokens:
            full.append(t)
        self.assertEqual(full.stats().steps_computed, 100 * 101 // 2)
        inc = IncrementalEngine(model)
        for t in tokens:
            inc.append(t)
        self.assertEqual(inc.stats().steps_computed, 100)
        self.assertEqual(inc.stats().macs, 100 * model.step_macs)
        self.assertEqual(inc.stats().replay_steps, 0)

    def test_memory_accounting(self):
        model = SequenceModel(dim=16, input_dim=8, seed=0)
        tokens = generate_tokens(100, 8, seed=0)
        for k, expected_states in ((1, 101), (10, 11), (100, 2), (None, 0)):
            eng = IncrementalEngine(model, checkpoint_every=k)
            for t in tokens:
                eng.append(t)
            st = eng.stats()
            self.assertEqual(st.states_stored, expected_states, f"k={k}")
            self.assertEqual(st.state_floats, expected_states * 16)
            self.assertEqual(st.token_floats, 100 * 8)


class TestEditRollbackFork(unittest.TestCase):
    def setUp(self):
        self.model = SequenceModel(dim=8, input_dim=4, seed=5)
        self.tokens = generate_tokens(80, 4, seed=6)

    def _engine(self, k=1):
        eng = IncrementalEngine(self.model, checkpoint_every=k)
        for t in self.tokens:
            eng.append(t)
        return eng

    def test_edit_replays_exactly_suffix_with_dense_checkpoints(self):
        for pos in (0, 1, 40, 79):
            eng = self._engine(k=1)
            before = eng.stats().steps_computed
            new = generate_tokens(1, 4, seed=999)[0]
            out = eng.edit(pos, new)
            self.assertEqual(eng.stats().steps_computed - before, 80 - pos)
            edited = list(self.tokens)
            edited[pos] = new
            self.assertEqual(out, self.model.run_full(edited)[-1])

    def test_edit_sparse_checkpoint_replays_at_most_k_minus_1_extra(self):
        k = 16
        for pos in (0, 15, 16, 17, 63, 79):
            eng = self._engine(k=k)
            before = eng.stats().steps_computed
            new = generate_tokens(1, 4, seed=998)[0]
            out = eng.edit(pos, new)
            replay = eng.stats().steps_computed - before
            self.assertGreaterEqual(replay, 80 - pos)
            self.assertLessEqual(replay, 80 - pos + k - 1)
            edited = list(self.tokens)
            edited[pos] = new
            self.assertEqual(out, self.model.run_full(edited)[-1])

    def test_edit_without_checkpoints_replays_from_start(self):
        eng = self._engine(k=None)
        before = eng.stats().steps_computed
        new = generate_tokens(1, 4, seed=997)[0]
        out = eng.edit(79, new)  # sửa token cuối vẫn phát lại cả chuỗi
        self.assertEqual(eng.stats().steps_computed - before, 80)
        edited = list(self.tokens)
        edited[79] = new
        self.assertEqual(out, self.model.run_full(edited)[-1])

    def test_rollback_then_branch_matches_oracle(self):
        for k in (1, 8, None):
            eng = self._engine(k=k)
            eng.rollback(30)
            branch = generate_tokens(25, 4, seed=777)
            outs = [eng.append(t) for t in branch]
            expected = self.model.run_full(self.tokens[:30] + branch)
            self.assertEqual(outs, expected[30:])
            self.assertEqual(len(eng), 55)

    def test_rollback_replay_bounded_by_interval(self):
        eng = self._engine(k=16)
        before = eng.stats().steps_computed
        eng.rollback(50)  # checkpoint gần nhất: 48 -> phát lại 2 bước
        self.assertEqual(eng.stats().steps_computed - before, 2)
        eng2 = self._engine(k=1)
        before = eng2.stats().steps_computed
        eng2.rollback(50)
        self.assertEqual(eng2.stats().steps_computed - before, 0)

    def test_fork_shares_checkpoints_and_is_independent(self):
        eng = self._engine(k=4)
        child = eng.fork()
        # Cùng object tuple: rẽ nhánh không sao chép float trạng thái nào.
        for ln, st in eng._checkpoints.items():
            self.assertIs(child._checkpoints[ln], st)
        new = generate_tokens(1, 4, seed=555)[0]
        child.edit(0, new)
        # Bản gốc không bị ảnh hưởng bởi sửa ở nhánh con.
        self.assertEqual(eng.tokens, self.tokens)
        self.assertEqual(
            self.model.output(eng.state),
            self.model.run_full(self.tokens)[-1],
        )
        edited = [new] + list(self.tokens[1:])
        self.assertEqual(
            self.model.output(child.state),
            self.model.run_full(edited)[-1],
        )

    def test_invalid_positions_raise(self):
        eng = self._engine()
        with self.assertRaises(IndexError):
            eng.edit(80, self.tokens[0])
        with self.assertRaises(IndexError):
            eng.edit(-1, self.tokens[0])
        with self.assertRaises(IndexError):
            eng.rollback(81)
        with self.assertRaises(ValueError):
            IncrementalEngine(self.model, checkpoint_every=0)
        with self.assertRaises(ValueError):
            eng.append((1.0, 2.0))  # sai chiều token


class TestStaleCache(unittest.TestCase):
    def test_no_edit_no_error(self):
        model = SequenceModel(dim=8, input_dim=4, seed=0)
        tokens = generate_tokens(50, 4, seed=0)
        self.assertEqual(stale_edit_error(model, tokens, 10, tokens[10]), 0.0)

    def test_stale_error_decays_with_distance_when_contractive(self):
        # Mô hình co mạnh: sửa token càng xa cuối chuỗi, sai số cache cũ
        # ở đầu ra cuối càng nhỏ (ảnh hưởng phân rã qua từng bước tanh).
        model = SequenceModel(dim=16, input_dim=8, seed=1, scale=0.5)
        tokens = generate_tokens(120, 8, seed=2)
        new = generate_tokens(1, 8, seed=3)[0]
        err_early = stale_edit_error(model, tokens, 90, new)
        err_mid = stale_edit_error(model, tokens, 110, new)
        err_late = stale_edit_error(model, tokens, 119, new)
        self.assertGreater(err_late, err_mid)
        self.assertGreater(err_mid, err_early)
        self.assertLess(err_early, 0.01 * err_late)
        # Xa hơn nữa thì sai số phân rã tới đúng 0.0 trong float64:
        # cache cũ và cache đúng cho đầu ra cuối giống hệt từng bit.
        self.assertEqual(stale_edit_error(model, tokens, 0, new), 0.0)

    def test_stale_error_persists_when_expansive(self):
        # Mô hình giãn: sai số sửa ở đầu chuỗi không phân rã hết.
        errs = []
        for seed in range(6):
            model = SequenceModel(dim=16, input_dim=8, seed=seed, scale=2.5)
            tokens = generate_tokens(120, 8, seed=100 + seed)
            new = generate_tokens(1, 8, seed=200 + seed)[0]
            errs.append(stale_edit_error(model, tokens, 0, new))
        self.assertGreater(sum(errs) / len(errs), 0.1)


class TestCheckpointTradeoff(unittest.TestCase):
    def test_optimal_interval_matches_brute_force(self):
        for n, dim, branches, price in (
            (512, 16, 10, 0.01),
            (512, 16, 100, 0.01),
            (4096, 64, 50, 0.001),
            (128, 8, 5, 0.1),
        ):
            k_star = optimal_checkpoint_interval(n, dim, branches, price)
            grid = [2 ** (i / 4) for i in range(-8, 41)]
            best = min(grid, key=lambda k: checkpoint_cost(
                n, dim, branches, price, k))
            self.assertLess(abs(math.log2(best / k_star)), 0.3)
            # Chi phí tại k* không tệ hơn bất kỳ điểm lưới nào.
            self.assertLessEqual(
                checkpoint_cost(n, dim, branches, price, k_star),
                checkpoint_cost(n, dim, branches, price, best) + 1e-9,
            )

    def test_more_branches_want_denser_checkpoints(self):
        k_few = optimal_checkpoint_interval(1024, 16, branches=5,
                                            float_price=0.01)
        k_many = optimal_checkpoint_interval(1024, 16, branches=500,
                                             float_price=0.01)
        self.assertGreater(k_few, k_many)

    def test_random_edit_rollback_stream_stays_exact(self):
        rng = random.Random(42)
        model = SequenceModel(dim=8, input_dim=4, seed=9)
        eng = IncrementalEngine(model, checkpoint_every=5)
        mirror = []
        for _ in range(300):
            op = rng.random()
            if op < 0.6 or not mirror:
                tok = generate_tokens(1, 4, seed=rng.randrange(10 ** 6))[0]
                eng.append(tok)
                mirror.append(tok)
            elif op < 0.8:
                pos = rng.randrange(len(mirror))
                tok = generate_tokens(1, 4, seed=rng.randrange(10 ** 6))[0]
                eng.edit(pos, tok)
                mirror[pos] = tok
            else:
                length = rng.randrange(len(mirror) + 1)
                eng.rollback(length)
                mirror = mirror[:length]
            self.assertEqual(eng.tokens, mirror)
            if mirror:
                self.assertEqual(
                    model.output(eng.state),
                    model.run_full(mirror)[-1],
                )


if __name__ == "__main__":
    unittest.main()
