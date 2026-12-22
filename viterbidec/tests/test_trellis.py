"""Tests for the generic trellis DP and HMM decoding (vs brute force)."""
import itertools
import math
import random

import pytest

from viterbidec import hmm_viterbi, viterbi_min_cost


def brute_min_cost(initial, steps):
    s_n = len(initial)
    best = (math.inf, None)
    for path in itertools.product(range(s_n), repeat=len(steps) + 1):
        cost = initial[path[0]] + sum(steps[t][path[t]][path[t + 1]] for t in range(len(steps)))
        if cost < best[0]:
            best = (cost, list(path))
    return best


class TestMinCost:
    def test_hand_computed_toy(self):
        initial = [0.0, 5.0]
        steps = [[[0.0, 10.0], [10.0, 0.0]]]
        path, cost = viterbi_min_cost(initial, steps)
        assert path == [0, 0]
        assert cost == 0.0

    def test_no_steps(self):
        path, cost = viterbi_min_cost([3.0, 1.0, 2.0], [])
        assert path == [1]
        assert cost == 1.0

    @pytest.mark.parametrize("seed", range(12))
    def test_matches_brute_force(self, seed):
        rng = random.Random(seed)
        s_n, steps_n = 3, 4
        initial = [rng.uniform(0, 2) for _ in range(s_n)]
        steps = [[[rng.uniform(0, 3) for _ in range(s_n)] for _ in range(s_n)]
                 for _ in range(steps_n)]
        path, cost = viterbi_min_cost(initial, steps)
        bcost, bpath = brute_min_cost(initial, steps)
        assert cost == pytest.approx(bcost)
        assert path == bpath

    def test_shape_validation(self):
        with pytest.raises(ValueError):
            viterbi_min_cost([], [])
        with pytest.raises(ValueError):
            viterbi_min_cost([0.0, 0.0], [[[0.0]]])

    def test_inf_costs_propagate(self):
        inf = math.inf
        path, cost = viterbi_min_cost([inf, 0.0], [[[0.0, inf], [inf, 1.0]]])
        assert path == [1, 1]
        assert cost == 1.0


class TestHmmViterbi:
    def _example(self):
        initial = [math.log(0.8), math.log(0.2)]
        trans = [[math.log(0.9), math.log(0.1)],
                 [math.log(0.2), math.log(0.8)]]
        emit = [[math.log(0.9), math.log(0.3)],
                [math.log(0.1), math.log(0.7)]]
        obs = [0, 0, 1, 1, 0, 1, 1]
        emit_logp = [[emit[s][o] for s in range(2)] for o in obs]
        return initial, trans, emit_logp

    def test_matches_brute_force_probabilities(self):
        initial, trans, emit_logp = self._example()
        path, logp = hmm_viterbi(initial, trans, emit_logp)
        best_path, best_logp = None, -math.inf
        for cand in itertools.product(range(2), repeat=7):
            lp = initial[cand[0]] + emit_logp[0][cand[0]]
            for t in range(1, 7):
                lp += trans[cand[t - 1]][cand[t]] + emit_logp[t][cand[t]]
            if lp > best_logp:
                best_logp, best_path = lp, list(cand)
        assert path == best_path
        assert logp == pytest.approx(best_logp)

    def test_empty_observations(self):
        path, logp = hmm_viterbi([0.0, 0.0], [[0.0, 0.0], [0.0, 0.0]], [])
        assert path == []
        assert logp == 0.0

    def test_extreme_log_probs_no_underflow(self):
        # probabilities ~ e^-1000 would underflow to 0 in prob domain;
        # log-domain decoding must still find the same path.
        initial = [-1000.0, -1000.0 - 5.0]
        trans = [[-1000.0, -1003.0], [-1002.0, -1000.0]]
        emit = [[-1000.0, -1001.0], [-1004.0, -1000.0], [-1000.0, -1002.0]]
        path, logp = hmm_viterbi(initial, trans, emit)
        assert path == [0, 0, 0]
        assert logp < -3000.0

    def test_zero_probability_forbidden_transition(self):
        initial = [0.0, -math.inf]
        trans = [[0.0, -math.inf], [-math.inf, 0.0]]
        emit = [[0.0, -9.0], [-9.0, 0.0]]
        path, _logp = hmm_viterbi(initial, trans, emit)
        assert path == [0, 0]
