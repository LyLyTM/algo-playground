"""Suy luận tăng dần có quản lý trạng thái (mô phỏng InferGen, arXiv:2612.18018).

InferGen biên dịch forward pass lúc huấn luyện thành thực thi suy luận tăng
dần: thay vì chạy lại toàn bộ tiền tố cho mỗi token mới, runtime giữ trạng
thái trung gian và chỉ tính phần mới. Module này thu nhỏ ý tưởng đó xuống
một mô hình chuỗi nhân quả đồ chơi viết bằng Python thuần:

    h_t = tanh(W h_{t-1} + U x_t + b),   y_t = V h_t

Ba cách chạy cùng một mô hình, đầu ra phải khớp nhau *chính xác từng bit*
(cùng thứ tự phép toán) nếu việc vô hiệu hóa cache đúng:

- ``FullRecomputeEngine``: mỗi token mới chạy lại toàn bộ tiền tố từ đầu.
  Không lưu trạng thái nào, chỉ lưu token. Chi phí bước: n(n+1)/2.
- ``IncrementalEngine``: giữ trạng thái hiện tại, mỗi token mới tốn đúng
  một bước. Tùy chọn lưu checkpoint trạng thái mỗi ``checkpoint_every``
  token để hỗ trợ sửa token ở giữa (edit), quay lui (rollback) và rẽ
  nhánh (fork) mà không chạy lại từ đầu.

Điểm mấu chốt mà benchmark đo: tăng dần chỉ rẻ khi dòng token *chỉ nối
thêm*. Sửa một token ở vị trí p làm mọi trạng thái từ p trở đi mất hiệu
lực — chi phí sửa là độ dài hậu tố, không phải một bước. Checkpoint thưa
đánh đổi bộ nhớ (n/k trạng thái) lấy tối đa k-1 bước phát lại (replay)
mỗi lần quay lui/sửa. Và nếu quên vô hiệu hóa (giữ trạng thái cũ sau khi
sửa), sai số đầu ra phân rã hay bùng nổ tùy mô hình co (contractive) hay
giãn — đo ở ``stale_edit_error``.

Đếm chi phí: một "bước" là một lần cập nhật trạng thái, tốn
``step_macs = d*d + d*m`` phép nhân-cộng (W h + U x). Đầu ra y_t = V h_t
không tính vào vì cả hai cách chạy đều phải sinh nó mỗi token.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass


@dataclass(frozen=True)
class EngineStats:
    """Bộ đếm chi phí của một engine tại thời điểm hỏi."""

    steps_computed: int  # tổng số lần cập nhật trạng thái đã chạy
    macs: int  # steps_computed * step_macs của mô hình
    states_stored: int  # số checkpoint trạng thái đang giữ
    state_floats: int  # states_stored * d (chưa tính trạng thái hiện tại)
    token_floats: int  # token đã lưu: len * m
    replay_steps: int  # bước chạy lại do edit/rollback (không phải token mới)


class SequenceModel:
    """Mô hình chuỗi nhân quả h_t = tanh(W h_{t-1} + U x_t + b), y_t = V h_t.

    ``scale`` nhân vào W: scale nhỏ -> mô hình co (contractive, ảnh hưởng
    của token cũ phân rã theo khoảng cách); scale lớn -> giãn, ảnh hưởng
    tồn tại dai. Trọng số sinh tất định theo ``seed``.
    """

    def __init__(self, dim: int = 16, input_dim: int = 8, seed: int = 0,
                 scale: float = 1.0) -> None:
        if dim <= 0 or input_dim <= 0:
            raise ValueError("dim/input_dim phải dương")
        rng = random.Random(seed)
        self.dim = dim
        self.input_dim = input_dim
        sw = scale / math.sqrt(dim)
        su = 1.0 / math.sqrt(input_dim)
        self.W = [[rng.gauss(0.0, sw) for _ in range(dim)] for _ in range(dim)]
        self.U = [[rng.gauss(0.0, su) for _ in range(input_dim)]
                  for _ in range(dim)]
        self.b = [rng.gauss(0.0, 0.1) for _ in range(dim)]
        self.V = [[rng.gauss(0.0, sw) for _ in range(dim)] for _ in range(dim)]

    @property
    def step_macs(self) -> int:
        """Phép nhân-cộng cho một bước cập nhật trạng thái (W h + U x)."""
        return self.dim * self.dim + self.dim * self.input_dim

    def initial_state(self) -> tuple[float, ...]:
        return (0.0,) * self.dim

    def step(self, state: tuple[float, ...],
             token: tuple[float, ...]) -> tuple[float, ...]:
        if len(token) != self.input_dim:
            raise ValueError(f"token phải có {self.input_dim} chiều")
        out = []
        for i in range(self.dim):
            acc = self.b[i]
            wi = self.W[i]
            for j in range(self.dim):
                acc += wi[j] * state[j]
            ui = self.U[i]
            for j in range(self.input_dim):
                acc += ui[j] * token[j]
            out.append(math.tanh(acc))
        return tuple(out)

    def output(self, state: tuple[float, ...]) -> tuple[float, ...]:
        return tuple(
            sum(self.V[i][j] * state[j] for j in range(self.dim))
            for i in range(self.dim)
        )

    def run_full(self, tokens) -> list[tuple[float, ...]]:
        """Oracle: chạy toàn bộ chuỗi từ đầu, trả đầu ra từng vị trí."""
        state = self.initial_state()
        outs = []
        for token in tokens:
            state = self.step(state, token)
            outs.append(self.output(state))
        return outs


def generate_tokens(n: int, input_dim: int, seed: int = 0) -> list[tuple[float, ...]]:
    rng = random.Random(seed)
    return [tuple(rng.gauss(0.0, 1.0) for _ in range(input_dim))
            for _ in range(n)]


class FullRecomputeEngine:
    """Mỗi token mới chạy lại toàn bộ tiền tố. Chỉ lưu token, không trạng thái."""

    def __init__(self, model: SequenceModel) -> None:
        self.model = model
        self.tokens: list[tuple[float, ...]] = []
        self._steps = 0

    def __len__(self) -> int:
        return len(self.tokens)

    def append(self, token: tuple[float, ...]) -> tuple[float, ...]:
        self.tokens.append(tuple(token))
        state = self.model.initial_state()
        for tok in self.tokens:
            state = self.model.step(state, tok)
            self._steps += 1
        return self.model.output(state)

    def stats(self) -> EngineStats:
        return EngineStats(
            steps_computed=self._steps,
            macs=self._steps * self.model.step_macs,
            states_stored=0,
            state_floats=0,
            token_floats=len(self.tokens) * self.model.input_dim,
            replay_steps=0,
        )


class IncrementalEngine:
    """Giữ trạng thái hiện tại; tùy chọn checkpoint để edit/rollback/fork.

    ``checkpoint_every``:
    - ``1``: lưu mọi trạng thái (sửa/quay lui phát lại đúng hậu tố cần thiết).
    - ``k > 1``: lưu trạng thái sau mỗi k token (và trạng thái đầu rỗng);
      sửa/quay lui phát lại thêm tối đa k-1 bước từ checkpoint gần nhất.
    - ``None``: không lưu checkpoint nào ngoài trạng thái hiện tại; sửa
      hoặc quay lui phải phát lại từ đầu (token vẫn được lưu, rẻ hơn
      trạng thái khi m < d).

    Trạng thái là tuple bất biến nên ``fork()`` chia sẻ checkpoint với bản
    gốc theo kiểu copy-on-write: rẽ nhánh không sao chép float nào.
    """

    def __init__(self, model: SequenceModel,
                 checkpoint_every: int | None = 1) -> None:
        if checkpoint_every is not None and checkpoint_every <= 0:
            raise ValueError("checkpoint_every phải dương hoặc None")
        self.model = model
        self.checkpoint_every = checkpoint_every
        self.tokens: list[tuple[float, ...]] = []
        self._state = model.initial_state()
        # checkpoint[length] = trạng thái sau `length` token đầu tiên.
        self._checkpoints: dict[int, tuple[float, ...]] = {}
        if checkpoint_every is not None:
            self._checkpoints[0] = self._state
        self._steps = 0
        self._replay_steps = 0

    def __len__(self) -> int:
        return len(self.tokens)

    @property
    def state(self) -> tuple[float, ...]:
        return self._state

    def _maybe_checkpoint(self) -> None:
        k = self.checkpoint_every
        if k is not None and len(self.tokens) % k == 0:
            self._checkpoints[len(self.tokens)] = self._state

    def append(self, token: tuple[float, ...]) -> tuple[float, ...]:
        token = tuple(token)
        self._state = self.model.step(self._state, token)
        self._steps += 1
        self.tokens.append(token)
        self._maybe_checkpoint()
        return self.model.output(self._state)

    def _state_at(self, length: int) -> tuple[float, ...]:
        """Trạng thái sau `length` token đầu, phát lại từ checkpoint gần nhất.

        Đếm bước phát lại vào stats. Không sửa tokens/state hiện tại.
        """
        if length == len(self.tokens):
            return self._state
        start = 0
        state = self.model.initial_state()
        for cp_len, cp_state in self._checkpoints.items():
            if start < cp_len <= length:
                start, state = cp_len, cp_state
        for i in range(start, length):
            state = self.model.step(state, self.tokens[i])
            self._steps += 1
            self._replay_steps += 1
        return state

    def edit(self, pos: int, token: tuple[float, ...]) -> tuple[float, ...]:
        """Thay token tại `pos`; mọi trạng thái từ pos trở đi bị vô hiệu hóa.

        Chi phí: phát lại hậu tố n-pos bước (cộng tối đa k-1 bước nếu
        checkpoint thưa). Trả đầu ra cuối chuỗi sau khi sửa.
        """
        if not 0 <= pos < len(self.tokens):
            raise IndexError(f"pos {pos} ngoài chuỗi dài {len(self.tokens)}")
        state = self._state_at(pos)
        self.tokens[pos] = tuple(token)
        # Checkpoint sau pos thuộc về chuỗi cũ: bỏ.
        self._checkpoints = {ln: st for ln, st in self._checkpoints.items()
                             if ln <= pos}
        for i in range(pos, len(self.tokens)):
            state = self.model.step(state, self.tokens[i])
            self._steps += 1
            self._replay_steps += 1
            k = self.checkpoint_every
            if k is not None and (i + 1) % k == 0:
                self._checkpoints[i + 1] = state
        self._state = state
        return self.model.output(state)

    def rollback(self, length: int) -> None:
        """Cắt chuỗi còn `length` token, khôi phục trạng thái tại đó."""
        if not 0 <= length <= len(self.tokens):
            raise IndexError(f"length {length} ngoài chuỗi dài {len(self.tokens)}")
        state = self._state_at(length)
        del self.tokens[length:]
        self._checkpoints = {ln: st for ln, st in self._checkpoints.items()
                             if ln <= length}
        self._state = state

    def fork(self) -> "IncrementalEngine":
        """Rẽ nhánh: chia sẻ checkpoint bất biến, không sao chép float nào."""
        child = IncrementalEngine(self.model, self.checkpoint_every)
        child.tokens = list(self.tokens)
        child._state = self._state
        child._checkpoints = dict(self._checkpoints)  # cùng tuple, copy-on-write
        return child

    def stats(self) -> EngineStats:
        return EngineStats(
            steps_computed=self._steps,
            macs=self._steps * self.model.step_macs,
            states_stored=len(self._checkpoints),
            state_floats=len(self._checkpoints) * self.model.dim,
            token_floats=len(self.tokens) * self.model.input_dim,
            replay_steps=self._replay_steps,
        )


def stale_edit_error(model: SequenceModel, tokens, pos: int,
                     new_token: tuple[float, ...]) -> float:
    """Sai số nếu sửa token mà *quên* vô hiệu hóa trạng thái hậu tố.

    So đầu ra cuối đúng (phát lại hậu tố) với đầu ra "cũ" giữ nguyên trạng
    thái trước khi sửa — tức cache không biết token đã đổi. Trả khoảng
    cách Euclid giữa hai đầu ra cuối.
    """
    if not 0 <= pos < len(tokens):
        raise IndexError(f"pos {pos} ngoài chuỗi dài {len(tokens)}")
    edited = list(tokens)
    edited[pos] = tuple(new_token)
    correct = model.run_full(edited)[-1]
    stale = model.run_full(tokens)[-1]
    return math.sqrt(sum((a - b) ** 2 for a, b in zip(correct, stale)))


def optimal_checkpoint_interval(n: int, dim: int, branches: int,
                                float_price: float) -> float:
    """Khoảng checkpoint tối ưu theo mô hình chi phí đơn giản.

    Tổng chi phí (đơn vị bước) ≈ branches * k/2  (phát lại trung bình mỗi
    lần quay lui) + float_price * (n/k) * dim  (bộ nhớ checkpoint, giá
    mỗi float quy ra bước). Đạo hàm bằng 0 cho
    k* = sqrt(2 * float_price * n * dim / branches).
    """
    if n <= 0 or dim <= 0 or branches <= 0 or float_price < 0:
        raise ValueError("n/dim/branches phải dương, float_price không âm")
    return math.sqrt(2.0 * float_price * n * dim / branches)


def checkpoint_cost(n: int, dim: int, branches: int, float_price: float,
                    k: float) -> float:
    """Chi phí mô hình ở khoảng checkpoint k (xem optimal_checkpoint_interval)."""
    if k <= 0:
        raise ValueError("k phải dương")
    return branches * k / 2.0 + float_price * (n / k) * dim
