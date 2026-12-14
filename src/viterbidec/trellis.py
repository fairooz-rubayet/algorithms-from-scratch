"""Generic Viterbi dynamic programming over a trellis.

The core routine :func:`viterbi_min_cost` finds the minimum-cost
state path through a time-inhomogeneous trellis described by
per-step transition-cost matrices.  Brute force over all ``S^T``
state sequences is exponential; the Viterbi DP keeps, per (step,
state), only the best predecessor -- O(T * S^2) time and O(T * S)
stored predecessor choices for traceback (the convolutional decoder
in :mod:`~viterbidec.convolutional` uses the same recurrence in a
streaming form specialized to its 64-state trellis).

Ties are broken deterministically: the first (lowest-index)
predecessor achieving the minimum wins, and the final state is the
lowest-index argmin.
"""
from __future__ import annotations

import math
from typing import List, Optional, Sequence, Tuple

Path = List[int]
CostMatrix = Sequence[Sequence[float]]


def viterbi_min_cost(
    initial_costs: Sequence[float],
    step_costs: Sequence[CostMatrix],
) -> Tuple[Path, float]:
    """Minimum-cost path: ``initial[s0] + sum_t step_costs[t][s_{t-1}][s_t]``.

    Returns ``(path, cost)`` with ``len(path) == 1 + len(step_costs)``.
    With no steps, the path is the single best initial state.
    """
    n_states = len(initial_costs)
    if n_states == 0:
        raise ValueError("at least one state is required")
    # dp over current states; backpointers[t][s] = predecessor of s at step t
    dp = [float(c) for c in initial_costs]
    backpointers: List[List[int]] = []
    for mat in step_costs:
        if len(mat) != n_states or any(len(row) != n_states for row in mat):
            raise ValueError("each step matrix must be n_states x n_states")
        new_dp = [math.inf] * n_states
        bp = [0] * n_states
        for prev in range(n_states):
            base = dp[prev]
            if base == math.inf:
                continue
            row = mat[prev]
            for nxt in range(n_states):
                val = base + row[nxt]
                if val < new_dp[nxt]:
                    new_dp[nxt] = val
                    bp[nxt] = prev
        backpointers.append(bp)
        dp = new_dp

    last = min(range(n_states), key=lambda s: dp[s])
    total = dp[last]
    path = [last]
    state = last
    for bp in reversed(backpointers):
        state = bp[state]
        path.append(state)
    path.reverse()
    return path, total


def _neg_log(p: float) -> float:
    if p < 0:
        raise ValueError("probabilities must be non-negative")
    if p == 0:
        return math.inf
    return -math.log(p)


def hmm_viterbi(
    initial_logp: Sequence[float],
    trans_logp: Sequence[Sequence[float]],
    emit_logp: Sequence[Sequence[float]],
) -> Tuple[Path, float]:
    """Most likely hidden-state sequence under an HMM (log domain).

    ``emit_logp[t][s]`` is the log emission probability of timestep
    ``t`` under state ``s``.  Returns ``(path, log_probability)``;
    an empty observation sequence yields ``([], 0.0)``.
    """
    if not emit_logp:
        return [], 0.0
    n_states = len(initial_logp)
    if any(len(row) != n_states for row in emit_logp):
        raise ValueError("each emission row must have one entry per state")
    initial_costs = [-(initial_logp[s] + emit_logp[0][s]) for s in range(n_states)]
    step_costs: List[List[List[float]]] = []
    for t in range(1, len(emit_logp)):
        mat = [
            [-(trans_logp[i][j] + emit_logp[t][j]) for j in range(n_states)]
            for i in range(n_states)
        ]
        step_costs.append(mat)
    path, neg_cost = viterbi_min_cost(initial_costs, step_costs)
    return path, -neg_cost
