"""Exactly-once side effects in a durable workflow: what is actually possible.

Inspired by durable agent runtimes with crash recovery, checkpointing and a
shared budget/ledger (e.g. Future AGI Omega, 2026-12-14,
https://github.com/future-agi/omega -- vendor-reported crash-injection
numbers, not reproduced here).  This module isolates the core distributed
systems question those runtimes face, in a form small enough to enumerate
exhaustively:

    A workflow is a DAG of tasks.  Each task performs one external side
    effect (charge a card, send an email, write a row) at a *sink*.  The
    executor can crash at any moment and restart.  Can every effect be
    observed exactly once?

Three strategies, in increasing order of machinery:

``naive``
    No durable state.  A crash restarts the whole workflow from scratch.
``checkpoint``
    After each task's effect, record "done" durably (optionally batched:
    flush every ``checkpoint_every`` completions).  Recovery skips done
    tasks.  The fatal window is *after the effect, before the checkpoint
    is durable*: recovery cannot tell whether the effect happened, so it
    redoes the task and the effect is duplicated.
``ledger``
    Write an *intent* record with an idempotency key durably *before* the
    effect, and "done" after it.  Recovery finds intent-without-done and
    knows the effect may or may not have happened.  If the sink itself
    deduplicates by idempotency key, redoing is safe and the observable
    result is exactly-once (attempts are still at-least-once).  If the
    sink cannot deduplicate, recovery must gamble: ``recovery="redo"``
    duplicates when the effect did happen, ``recovery="skip"`` loses the
    effect when it did not.  No recovery policy wins both cases -- that is
    the impossibility at the heart of exactly-once delivery to a
    non-idempotent sink, and the tests enumerate it cell by cell.

Crash windows per task attempt, in order:

``before_effect``
    Crash before the sink is called.  For ``ledger`` the intent record is
    already durable at this point.
``after_effect``
    The sink applied the effect, but "done" is not yet recorded.  This is
    the dangerous window.
``after_commit``
    "Done" has been recorded (for batched checkpointing it may still sit
    in the volatile buffer -- recording is not the same as durable).

Everything is deterministic given a crash plan (a set of
``(task_id, window)`` pairs, each firing once) or a seed for random
crashes, so every number in the benchmark is reproducible.
"""

from __future__ import annotations

import random
from collections import Counter
from dataclasses import dataclass, field

WINDOWS = ("before_effect", "after_effect", "after_commit")
STRATEGIES = ("naive", "checkpoint", "ledger")


@dataclass(frozen=True)
class WorkflowTask:
    """One DAG node; ``deps`` must appear earlier in the task list."""

    task_id: str
    deps: tuple[str, ...] = ()


@dataclass
class Sink:
    """The external system receiving side effects.

    ``idempotent=True`` means the sink deduplicates by idempotency key:
    applying the same key twice is observable once.  This is a property
    of the *sink* (a payment API with idempotency keys, a database upsert
    by primary key), not something the executor can fake on its own.
    """

    idempotent: bool = False
    effects: list[str] = field(default_factory=list)
    _seen: set[str] = field(default_factory=set)

    def apply(self, key: str) -> bool:
        """Apply an effect; return True if it was newly observable."""
        if self.idempotent and key in self._seen:
            return False
        self._seen.add(key)
        self.effects.append(key)
        return True

    @property
    def duplicates(self) -> int:
        return len(self.effects) - len(set(self.effects))

    def count(self, key: str) -> int:
        return self.effects.count(key)


@dataclass
class RunMetrics:
    strategy: str
    sink_idempotent: bool
    tasks: int
    attempts: int = 0          # task executions started (incl. rework)
    sink_calls: int = 0        # times the sink was called
    observable_effects: int = 0
    duplicates: int = 0        # observable effects beyond the first per task
    lost: int = 0              # tasks whose effect was never observed
    crashes: int = 0
    durable_writes: int = 0    # checkpoint flushes + intent/done records
    effect_counts: dict[str, int] = field(default_factory=dict)

    @property
    def rework(self) -> int:
        return self.attempts - self.tasks

    @property
    def exactly_once(self) -> bool:
        return self.duplicates == 0 and self.lost == 0


class _Crash(Exception):
    pass


def generate_chain(n: int) -> list[WorkflowTask]:
    return [
        WorkflowTask(f"t{i}", (f"t{i-1}",) if i else ()) for i in range(n)
    ]


def generate_layered_dag(
    n: int, width: int = 10, seed: int = 0, extra_edge_prob: float = 0.3
) -> list[WorkflowTask]:
    """Layered DAG: each task depends on 1+ tasks from the previous layer."""
    if n < 1 or width < 1:
        raise ValueError("n and width must be >= 1")
    rng = random.Random(seed)
    tasks: list[WorkflowTask] = []
    prev_layer: list[str] = []
    i = 0
    while i < n:
        layer = [f"t{j}" for j in range(i, min(i + width, n))]
        for task_id in layer:
            if prev_layer:
                deps = {rng.choice(prev_layer)}
                for other in prev_layer:
                    if rng.random() < extra_edge_prob:
                        deps.add(other)
                tasks.append(WorkflowTask(task_id, tuple(sorted(deps))))
            else:
                tasks.append(WorkflowTask(task_id))
        prev_layer = layer
        i += width
    return tasks


def _validate(tasks: list[WorkflowTask]) -> None:
    seen: set[str] = set()
    for task in tasks:
        if task.task_id in seen:
            raise ValueError(f"duplicate task id {task.task_id!r}")
        for dep in task.deps:
            if dep not in seen:
                raise ValueError(
                    f"task {task.task_id!r} depends on {dep!r}, "
                    "which does not appear earlier (list must be topological)"
                )
        seen.add(task.task_id)


def run_workflow(
    tasks: list[WorkflowTask],
    strategy: str = "ledger",
    sink_idempotent: bool = False,
    crash_plan: set[tuple[str, str]] | None = None,
    crash_prob: float = 0.0,
    seed: int = 0,
    checkpoint_every: int = 1,
    recovery: str = "redo",
    max_crashes: int = 100_000,
) -> RunMetrics:
    """Run ``tasks`` to completion under crashes; return exact metrics.

    ``crash_plan`` entries ``(task_id, window)`` fire once, the first time
    execution reaches that point.  ``crash_prob`` instead crashes each
    task attempt with that probability at a uniformly chosen window.
    ``recovery`` only matters for ``ledger`` with a non-idempotent sink.
    """
    if strategy not in STRATEGIES:
        raise ValueError(f"strategy must be one of {STRATEGIES}")
    if recovery not in ("redo", "skip"):
        raise ValueError("recovery must be 'redo' or 'skip'")
    if checkpoint_every < 1:
        raise ValueError("checkpoint_every must be >= 1")
    if not 0.0 <= crash_prob < 1.0:
        raise ValueError("crash_prob must be in [0, 1)")
    _validate(tasks)

    rng = random.Random(seed)
    plan = set(crash_plan or ())
    for task_id, window in plan:
        if window not in WINDOWS:
            raise ValueError(f"unknown crash window {window!r}")

    sink = Sink(idempotent=sink_idempotent)
    metrics = RunMetrics(
        strategy=strategy, sink_idempotent=sink_idempotent, tasks=len(tasks)
    )

    # Durable state (survives crashes) vs volatile state (lost).
    durable_done: set[str] = set()      # checkpoint / ledger "done"
    durable_intent: set[str] = set()    # ledger only
    volatile_done: set[str] = set()     # naive progress / unflushed buffer
    since_flush = 0

    def maybe_crash(task_id: str, window: str) -> None:
        if (task_id, window) in plan:
            plan.discard((task_id, window))
            raise _Crash
        if crash_prob and rng.random() < crash_prob / len(WINDOWS):
            raise _Crash

    def is_done(task_id: str) -> bool:
        if strategy == "naive":
            return task_id in volatile_done
        return task_id in durable_done or task_id in volatile_done

    while True:
        try:
            # Ledger recovery decision for intent-without-done tasks when
            # the sink cannot deduplicate and policy is to skip: mark done
            # without calling the sink (the effect may be lost).
            if strategy == "ledger" and not sink_idempotent and recovery == "skip":
                for task in tasks:
                    if (
                        task.task_id in durable_intent
                        and task.task_id not in durable_done
                    ):
                        durable_done.add(task.task_id)
                        metrics.durable_writes += 1

            for task in tasks:
                if is_done(task.task_id):
                    continue
                if not all(is_done(dep) for dep in task.deps):
                    continue
                metrics.attempts += 1

                if strategy == "ledger" and task.task_id not in durable_intent:
                    durable_intent.add(task.task_id)
                    metrics.durable_writes += 1

                maybe_crash(task.task_id, "before_effect")
                metrics.sink_calls += 1
                sink.apply(task.task_id)
                maybe_crash(task.task_id, "after_effect")

                # Record completion.
                if strategy == "naive":
                    volatile_done.add(task.task_id)
                elif strategy == "ledger":
                    durable_done.add(task.task_id)
                    metrics.durable_writes += 1
                else:  # checkpoint, possibly batched
                    volatile_done.add(task.task_id)
                    since_flush += 1
                    if since_flush >= checkpoint_every:
                        durable_done |= volatile_done
                        volatile_done.clear()
                        since_flush = 0
                        metrics.durable_writes += 1
                maybe_crash(task.task_id, "after_commit")

            # Final flush of a batched checkpoint.
            if strategy == "checkpoint" and volatile_done:
                durable_done |= volatile_done
                volatile_done.clear()
                metrics.durable_writes += 1
            break
        except _Crash:
            metrics.crashes += 1
            if metrics.crashes > max_crashes:
                raise RuntimeError("crash budget exceeded; workflow not converging")
            # Volatile state is lost; durable state survives.
            volatile_done.clear()
            since_flush = 0

    counts = Counter(sink.effects)
    metrics.observable_effects = len(sink.effects)
    metrics.duplicates = sink.duplicates
    metrics.lost = sum(1 for t in tasks if counts.get(t.task_id, 0) == 0)
    metrics.effect_counts = {t.task_id: counts.get(t.task_id, 0) for t in tasks}
    return metrics


def enumerate_single_crashes(
    tasks: list[WorkflowTask], **kwargs
) -> dict[tuple[str, str], RunMetrics]:
    """Run once per (task, window) single crash; the exhaustive table."""
    return {
        (task.task_id, window): run_workflow(
            tasks, crash_plan={(task.task_id, window)}, **kwargs
        )
        for task in tasks
        for window in WINDOWS
    }
