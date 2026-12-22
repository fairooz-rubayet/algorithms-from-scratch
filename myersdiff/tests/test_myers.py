"""Tests for the Myers core and the linear-space variant."""
import random
import time

import pytest

from myersdiff import apply_ops, diff_linear_space, edit_distance, myers_diff


def naive_distance(a, b):
    """Independent O(N*M) LCS-DP reference edit distance."""
    n, m = len(a), len(b)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            if a[i - 1] == b[j - 1]:
                dp[i][j] = dp[i - 1][j - 1] + 1
            else:
                dp[i][j] = max(dp[i - 1][j], dp[i][j - 1])
    return n + m - 2 * dp[n][m]


def seeded_pair(seed, n=30, pool=8):
    rng = random.Random(seed)
    alphabet = ["tok%d" % i for i in range(pool)]
    a = [rng.choice(alphabet) for _ in range(n)]
    b = list(a)
    for _ in range(n // 4):
        op = rng.randrange(3)
        idx = rng.randrange(len(b)) if b else 0
        if op == 0 and b:
            del b[idx]
        elif op == 1:
            b.insert(idx, rng.choice(alphabet))
        elif b:
            b[idx] = rng.choice(alphabet)
    return a, b


class TestKnownAnswers:
    def test_identical(self):
        ops = myers_diff(["a", "b"], ["a", "b"])
        assert [t for t, *_ in ops] == ["equal", "equal"]
        assert edit_distance(ops) == 0

    def test_both_empty(self):
        assert myers_diff([], []) == []

    def test_insert_only(self):
        ops = myers_diff([], ["x", "y"])
        assert [t for t, *_ in ops] == ["insert", "insert"]
        assert edit_distance(ops) == 2

    def test_delete_only(self):
        ops = myers_diff(["x", "y"], [])
        assert [t for t, *_ in ops] == ["delete", "delete"]

    def test_append(self):
        ops = myers_diff(["a"], ["a", "b"])
        assert [t for t, *_ in ops] == ["equal", "insert"]

    def test_replace_middle_distance(self):
        ops = myers_diff(["a", "b", "c"], ["a", "x", "c"])
        assert edit_distance(ops) == 2
        assert apply_ops(["a", "b", "c"], ops) == ["a", "x", "c"]

    def test_no_common_lines(self):
        a = ["a", "b"]
        b = ["x", "y", "z"]
        ops = myers_diff(a, b)
        assert edit_distance(ops) == 5
        assert apply_ops(a, ops) == b

    def test_duplicate_lines(self):
        a = ["x", "x", "x"]
        b = ["x", "x"]
        ops = myers_diff(a, b)
        assert edit_distance(ops) == 1
        assert apply_ops(a, ops) == b


class TestRoundTripAndOptimality:
    @pytest.mark.parametrize("seed", range(30))
    def test_apply_reconstructs_b(self, seed):
        a, b = seeded_pair(seed)
        assert apply_ops(a, myers_diff(a, b)) == b

    @pytest.mark.parametrize("seed", range(20))
    def test_distance_matches_naive_lcs(self, seed):
        a, b = seeded_pair(1000 + seed, n=18, pool=5)
        assert edit_distance(myers_diff(a, b)) == naive_distance(a, b)

    @pytest.mark.parametrize("seed", range(15))
    def test_independent_sequences(self, seed):
        rng = random.Random(5000 + seed)
        alphabet = ["p", "q", "r"]
        a = [rng.choice(alphabet) for _ in range(14)]
        b = [rng.choice(alphabet) for _ in range(14)]
        ops = myers_diff(a, b)
        assert apply_ops(a, ops) == b
        assert edit_distance(ops) == naive_distance(a, b)


class TestLinearSpace:
    @pytest.mark.parametrize("seed", range(15))
    def test_distance_matches_myers(self, seed):
        a, b = seeded_pair(2000 + seed, n=22, pool=6)
        lin = diff_linear_space(a, b)
        assert apply_ops(a, lin) == b
        assert edit_distance(lin) == edit_distance(myers_diff(a, b))
        assert edit_distance(lin) == naive_distance(a, b)

    def test_linear_space_edge_cases(self):
        assert diff_linear_space([], []) == []
        assert apply_ops([], diff_linear_space([], ["a"])) == ["a"]
        assert apply_ops(["a"], diff_linear_space(["a"], [])) == []
        same = diff_linear_space(["a", "b"], ["a", "b"])
        assert edit_distance(same) == 0


class TestPerformance:
    def test_20000_lines_small_distance(self):
        n = 20000
        a = ["line %d: value %d" % (i, (i * 7) % 13) for i in range(n)]
        b = []
        for i, line in enumerate(a):
            if i % 500 == 499:
                continue
            if i % 700 == 350:
                b.append("inserted before line %d" % i)
            b.append(line + " (edited)" if i % 900 == 100 else line)
        t0 = time.perf_counter()
        ops = myers_diff(a, b)
        elapsed = time.perf_counter() - t0
        assert apply_ops(a, ops) == b
        assert elapsed < 5.0
