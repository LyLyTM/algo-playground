"""Facet: summarize skipped attention chunks instead of dropping them.

Miniature simulation of Facet (arXiv:2612.23927, 2026-12-15): a sparse
attention scheme that keeps each skipped chunk as a second-order Taylor
summary of the chunk's log-partition function

    L(q) = log sum_i exp(q . k_i)

expanded around an anchor query ``a`` near the real query block.  One exact
row at the anchor gives the log-mass ``L(a)``, the tilted key mean
``grad L(a) = E_p[k]``, the key covariance ``Hess L(a) = Cov_p[k]``, the
tilted value mean ``o(a) = E_p[v]`` and the cross-covariance
``Cov_p[v, k]`` (the Jacobian of the chunk output).  From those, every
nearby query gets an approximate log-mass and output without touching the
chunk's keys again.

Two facts make this more than a heuristic, and both are checked against
brute-force oracles in the tests:

* ``L`` is convex, so the tangent is a lower bound, and
  ``lambda_max(Hess L) = max_u Var_p[u . k] <= D_k^2 / 4`` (Popoviciu, with
  ``D_k`` the key diameter), so
  ``L(a) + g.d <= L(q) <= L(a) + g.d + D_k^2 ||d||^2 / 8``.
  The bracket width shrinks quadratically as the query approaches the
  anchor.
* The output Taylor remainder is bounded by
  ``D_v D_k^2 ||d||^2 / 8`` (third mixed cumulant, bounded by diameters),
  which gives a per-chunk, per-query error bound.  The hybrid policy spends
  its exact-computation budget on the chunks whose bound contribution
  (mass share x bound) is largest -- the decision rule Facet is built on.

Policies compared: exact everything (oracle), prune top-r chunks and drop
the rest, summarize everything from a zero anchor (uniform summary),
summarize from the block anchor (tangent / diagonal / full Hessian), and
hybrid exact-top-r + summarized rest ranked either by error bound or by
mass.  Costs are counted in multiply-adds with the summary setup
(``m d^2`` for the Hessian) amortized over the query block, because that
setup is exactly where the scheme can lose.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field


Vec = list[float]
Mat = list[list[float]]


def _dot(a: Vec, b: Vec) -> float:
    return sum(x * y for x, y in zip(a, b))


def _norm(a: Vec) -> float:
    return math.sqrt(_dot(a, a))


def _diameter(points: list[Vec]) -> float:
    best = 0.0
    for i, p in enumerate(points):
        for q in points[i + 1:]:
            d2 = 0.0
            for x, y in zip(p, q):
                diff = x - y
                d2 += diff * diff
            if d2 > best:
                best = d2
    return math.sqrt(best)


def exact_chunk(keys: list[Vec], values: list[Vec], q: Vec) -> tuple[float, Vec]:
    """Brute-force (log-mass, output) of one chunk at query q."""
    scores = [_dot(q, k) for k in keys]
    top = max(scores)
    weights = [math.exp(s - top) for s in scores]
    total = sum(weights)
    log_mass = top + math.log(total)
    dv = len(values[0])
    out = [0.0] * dv
    for w, v in zip(weights, values):
        for j in range(dv):
            out[j] += w * v[j]
    return log_mass, [x / total for x in out]


@dataclass
class ChunkSummary:
    anchor: Vec
    log_mass: float          # L(a)
    grad: Vec                # E_p[k]
    hess: Mat                # Cov_p[k] (full, diagonal-only, or zero)
    out: Vec                 # E_p[v]
    cross: Mat               # Cov_p[v, k], shape (dv, d)
    key_diameter: float
    value_diameter: float
    size: int
    hess_mode: str = "full"

    @property
    def setup_ops(self) -> float:
        """Multiply-adds to build the summary from the raw chunk."""
        d = len(self.anchor)
        dv = len(self.out)
        m = self.size
        ops = m * d + m * dv            # scores + tilted means
        if self.hess_mode == "full":
            ops += m * d * d
        elif self.hess_mode == "diag":
            ops += m * d
        ops += m * dv * d               # cross-covariance
        return float(ops)

    @property
    def approx_ops(self) -> float:
        """Multiply-adds to evaluate the summary at one query."""
        d = len(self.anchor)
        dv = len(self.out)
        ops = d + dv * d
        if self.hess_mode == "full":
            ops += d * d
        elif self.hess_mode == "diag":
            ops += d
        return float(ops)


def summarize(
    keys: list[Vec], values: list[Vec], anchor: Vec, hess_mode: str = "full"
) -> ChunkSummary:
    """One exact attention row at the anchor, kept as a Taylor summary."""
    if hess_mode not in ("full", "diag", "none"):
        raise ValueError(f"unknown hess_mode {hess_mode!r}")
    d = len(anchor)
    dv = len(values[0])
    scores = [_dot(anchor, k) for k in keys]
    top = max(scores)
    weights = [math.exp(s - top) for s in scores]
    total = sum(weights)
    log_mass = top + math.log(total)
    probs = [w / total for w in weights]

    grad = [0.0] * d
    out = [0.0] * dv
    for p, k, v in zip(probs, keys, values):
        for j in range(d):
            grad[j] += p * k[j]
        for j in range(dv):
            out[j] += p * v[j]

    hess = [[0.0] * d for _ in range(d)]
    cross = [[0.0] * d for _ in range(dv)]
    for p, k, v in zip(probs, keys, values):
        dk = [k[j] - grad[j] for j in range(d)]
        if hess_mode == "full":
            for i in range(d):
                row = hess[i]
                pi = p * dk[i]
                for j in range(d):
                    row[j] += pi * dk[j]
        elif hess_mode == "diag":
            for i in range(d):
                hess[i][i] += p * dk[i] * dk[i]
        for i in range(dv):
            row = cross[i]
            pi = p * (v[i] - out[i])
            for j in range(d):
                row[j] += pi * dk[j]

    return ChunkSummary(
        anchor=list(anchor),
        log_mass=log_mass,
        grad=grad,
        hess=hess,
        out=out,
        cross=cross,
        key_diameter=_diameter(keys),
        value_diameter=_diameter(values),
        size=len(keys),
        hess_mode=hess_mode,
    )


def _delta(summary: ChunkSummary, q: Vec) -> Vec:
    return [x - a for x, a in zip(q, summary.anchor)]


def approx_log_mass(summary: ChunkSummary, q: Vec, order: int = 2) -> float:
    delta = _delta(summary, q)
    value = summary.log_mass + _dot(summary.grad, delta)
    if order >= 2:
        quad = 0.0
        for i, row in enumerate(summary.hess):
            quad += delta[i] * _dot(row, delta)
        value += 0.5 * quad
    return value


def log_mass_bracket(summary: ChunkSummary, q: Vec) -> tuple[float, float]:
    """Certified bracket: tangent below (convexity), curvature cap above."""
    delta = _delta(summary, q)
    lo = summary.log_mass + _dot(summary.grad, delta)
    hi = lo + summary.key_diameter ** 2 * _dot(delta, delta) / 8.0
    return lo, hi


def approx_output(summary: ChunkSummary, q: Vec, order: int = 1) -> Vec:
    if order == 0:
        return list(summary.out)
    delta = _delta(summary, q)
    return [
        summary.out[i] + _dot(summary.cross[i], delta)
        for i in range(len(summary.out))
    ]


def output_error_bound(summary: ChunkSummary, q: Vec) -> float:
    """Bound on ||approx_output(order=1) - exact output|| for this chunk."""
    delta = _delta(summary, q)
    return (
        summary.value_diameter
        * summary.key_diameter ** 2
        * _dot(delta, delta)
        / 8.0
    )


def error_contribution(summary: ChunkSummary, q: Vec, share: float) -> float:
    """Bound-style estimate of this chunk's pull on the global output error.

    Combines the output Taylor remainder with the mass mis-estimate: a
    log-mass error of up to the bracket width rescales the chunk's share,
    moving the output by at most ``share * width * D_v`` to first order.
    """
    lo, hi = log_mass_bracket(summary, q)
    return share * (output_error_bound(summary, q) + (hi - lo) * summary.value_diameter)


# --------------------------------------------------------------------------
# Synthetic scene
# --------------------------------------------------------------------------

@dataclass
class Scene:
    chunks: list[tuple[list[Vec], list[Vec]]]   # (keys, values) per chunk
    queries: list[Vec]
    anchor: Vec

    @property
    def dim(self) -> int:
        return len(self.anchor)

    @property
    def chunk_size(self) -> int:
        return len(self.chunks[0][0])


def make_scene(
    seed: int = 1,
    n_chunks: int = 32,
    chunk_size: int = 64,
    dim: int = 16,
    value_dim: int = 8,
    center_scale: float = 2.0,
    key_spread: float = 0.35,
    value_spread: float = 0.3,
    n_queries: int = 64,
    query_spread: float = 0.15,
    query_scale: float = 1.0,
    needle: bool = False,
) -> Scene:
    """Clustered keys/values; queries form a block around a shared direction.

    Chunk centers sit at ``center_scale`` in random directions, keys jitter
    by ``key_spread`` per coordinate, values are a per-chunk topic vector
    plus noise.  Queries share a base direction (so a few chunks dominate)
    with per-query jitter ``query_spread`` -- the block an anchor summary
    is built for.  ``needle=True`` plants one key exactly along the query
    base inside an otherwise irrelevant chunk.
    """
    rng = random.Random(seed)

    def rand_unit(n: int) -> Vec:
        v = [rng.gauss(0.0, 1.0) for _ in range(n)]
        norm = _norm(v) or 1.0
        return [x / norm for x in v]

    base = [query_scale * x for x in rand_unit(dim)]
    chunks: list[tuple[list[Vec], list[Vec]]] = []
    for _ in range(n_chunks):
        center = [center_scale * x for x in rand_unit(dim)]
        topic = rand_unit(value_dim)
        keys = [
            [center[j] + rng.gauss(0.0, key_spread) for j in range(dim)]
            for _ in range(chunk_size)
        ]
        values = [
            [topic[j] + rng.gauss(0.0, value_spread) for j in range(value_dim)]
            for _ in range(chunk_size)
        ]
        chunks.append((keys, values))

    if needle:
        # A chunk whose center points away from the queries, hiding one key
        # aligned with the query base and a distinctive value.
        keys, values = chunks[-1]
        keys[0] = [2.5 * x for x in base]
        values[0] = [3.0] + [0.0] * (value_dim - 1)

    queries = [
        [base[j] + rng.gauss(0.0, query_spread) for j in range(dim)]
        for _ in range(n_queries)
    ]
    anchor = [
        sum(q[j] for q in queries) / len(queries) for j in range(dim)
    ]
    return Scene(chunks=chunks, queries=queries, anchor=anchor)


# --------------------------------------------------------------------------
# Policies
# --------------------------------------------------------------------------

@dataclass
class Report:
    policy: str
    output_err: float = 0.0        # mean ||approx - exact|| over queries
    log_mass_err: float = 0.0      # mean |approx global L - exact global L|
    exact_chunks: float = 0.0      # mean chunks computed exactly per query
    ops_per_query: float = 0.0     # incl. amortized summary setup
    bound: float = 0.0             # mean certified-style error bound (hybrid)
    details: dict = field(default_factory=dict)


def _combine(parts: list[tuple[float, Vec]]) -> tuple[float, Vec]:
    """Merge (log-mass, output) parts into one (log-mass, output)."""
    top = max(lm for lm, _ in parts)
    weights = [math.exp(lm - top) for lm, _ in parts]
    total = sum(weights)
    dv = len(parts[0][1])
    out = [0.0] * dv
    for w, (_, o) in zip(weights, parts):
        for j in range(dv):
            out[j] += w * o[j]
    return top + math.log(total), [x / total for x in out]


def evaluate(
    scene: Scene,
    policy: str,
    exact_budget: int = 0,
    tol: float | None = None,
) -> Report:
    """Run one policy over the query block and score it against exact.

    Policies: ``exact``, ``prune`` (exact top-r by anchor log-mass, drop
    the rest), ``summary_zero`` (anchor at 0), ``summary_tangent`` /
    ``summary_diag`` / ``summary`` (anchor summaries, order 1 / diagonal /
    full Hessian), ``hybrid`` (exact top-r by error-bound contribution,
    summarize the rest), ``hybrid_mass`` (exact top-r by mass share).
    With ``tol`` set, hybrid keeps taking exact chunks until the remaining
    bound contribution drops below ``tol`` instead of using a fixed budget.
    """
    n_chunks = len(scene.chunks)
    d = scene.dim
    dv = len(scene.chunks[0][1][0])
    m = scene.chunk_size
    n_queries = len(scene.queries)

    if policy == "summary_zero":
        summaries = [
            summarize(keys, values, [0.0] * d) for keys, values in scene.chunks
        ]
    elif policy in ("summary_tangent", "summary_diag", "summary",
                    "hybrid", "hybrid_mass", "prune"):
        mode = {"summary_diag": "diag", "summary_tangent": "none"}.get(policy, "full")
        summaries = [
            summarize(keys, values, scene.anchor, hess_mode=mode)
            for keys, values in scene.chunks
        ]
    elif policy == "exact":
        summaries = []
    else:
        raise ValueError(f"unknown policy {policy!r}")

    setup_ops = sum(s.setup_ops for s in summaries) / max(n_queries, 1)
    exact_chunk_ops = m * (d + dv)

    report = Report(policy=policy)
    for q in scene.queries:
        exact_parts = [exact_chunk(keys, values, q) for keys, values in scene.chunks]
        exact_lm, exact_out = _combine(exact_parts)

        if policy == "exact":
            approx_lm, approx_out = exact_lm, exact_out
            n_exact = n_chunks
            ops = n_chunks * exact_chunk_ops
            bound = 0.0
        elif policy == "prune":
            order = sorted(range(n_chunks),
                           key=lambda c: summaries[c].log_mass, reverse=True)
            keep = sorted(order[:exact_budget]) or [order[0]]
            approx_lm, approx_out = _combine([exact_parts[c] for c in keep])
            n_exact = len(keep)
            ops = n_exact * exact_chunk_ops + setup_ops
            bound = 0.0
        else:
            order_lm = 1 if policy == "summary_tangent" else 2
            approx_parts = [
                (approx_log_mass(s, q, order=order_lm), approx_output(s, q))
                for s in summaries
            ]
            shares_lm, _ = _combine(approx_parts)
            shares = [math.exp(lm - shares_lm) for lm, _ in approx_parts]
            contributions = [
                error_contribution(summaries[c], q, shares[c])
                for c in range(n_chunks)
            ]
            if policy in ("hybrid", "hybrid_mass"):
                key = contributions if policy == "hybrid" else shares
                ranked = sorted(range(n_chunks), key=lambda c: key[c], reverse=True)
                if tol is not None:
                    remaining = sum(contributions)
                    chosen = []
                    for c in ranked:
                        if remaining < tol:
                            break
                        chosen.append(c)
                        remaining -= contributions[c]
                else:
                    chosen = ranked[:exact_budget]
                chosen_set = set(chosen)
                parts = [
                    exact_parts[c] if c in chosen_set else approx_parts[c]
                    for c in range(n_chunks)
                ]
                bound = sum(
                    contributions[c] for c in range(n_chunks) if c not in chosen_set
                )
                n_exact = len(chosen_set)
            else:
                parts = approx_parts
                bound = sum(contributions)
                n_exact = 0
            approx_lm, approx_out = _combine(parts)
            ops = (
                setup_ops
                + (n_chunks - n_exact) * summaries[0].approx_ops
                + n_exact * exact_chunk_ops
            )

        report.output_err += _norm(
            [a - b for a, b in zip(approx_out, exact_out)]
        )
        report.log_mass_err += abs(approx_lm - exact_lm)
        report.exact_chunks += n_exact
        report.ops_per_query += ops
        report.bound += bound

    for attr in ("output_err", "log_mass_err", "exact_chunks",
                 "ops_per_query", "bound"):
        setattr(report, attr, getattr(report, attr) / n_queries)
    return report
