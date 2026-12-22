"""Myers O(ND) diff core plus a linear-space (Hirschberg) variant.

An edit script is a list of ``Op`` tuples ``(tag, a_index, b_index, text)``:

* ``("equal", i, j, line)``  -- ``a[i] == b[j] == line``
* ``("delete", i, None, line)`` -- delete ``a[i]``
* ``("insert", None, j, line)`` -- insert ``b[j]``

Applying a script to ``a`` (keep equals/inserts, drop deletes)
reconstructs ``b`` exactly.

Efficiency
----------
The naive LCS dynamic program costs O(N*M) time **and** memory.  The
Myers greedy algorithm searches by editing distance ``D`` and finds a
shortest script in O(ND) time -- for version-control style diffs where
``D`` (the number of changed lines) is small compared with the file
size, this is dramatically faster.  Common prefixes/suffixes are
stripped first, so unchanged regions cost O(1) each.  The greedy
variant stores one V-array snapshot per edit step (O(D^2) integers
worst case) for backtracking; :func:`diff_linear_space` instead uses
Hirschberg's algorithm with O(min(N, M)) memory at O(N*M) time, for
inputs where memory matters more than speed.
"""
from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

Op = Tuple[str, Optional[int], Optional[int], str]


def _strip_common_prefix(a: Sequence[str], b: Sequence[str]) -> int:
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i


def _strip_common_suffix(a: Sequence[str], b: Sequence[str], start: int) -> int:
    n = min(len(a), len(b))
    s = 0
    while s < n - start and a[len(a) - 1 - s] == b[len(b) - 1 - s]:
        s += 1
    return s


def _myers_core(a: Sequence[str], b: Sequence[str]) -> List[Op]:
    """Shortest edit script for the stripped middle slices (local indices)."""
    n, m = len(a), len(b)
    if n == 0:
        return [("insert", None, j, b[j]) for j in range(m)]
    if m == 0:
        return [("delete", i, None, a[i]) for i in range(n)]

    max_d = n + m
    v = {1: 0}
    trace = []
    found_d = None
    for d in range(max_d + 1):
        trace.append(dict(v))
        for k in range(-d, d + 1, 2):
            if k == -d or (k != d and v.get(k - 1, -1) < v.get(k + 1, -1)):
                x = v.get(k + 1, 0)          # down: insert b[y]
            else:
                x = v.get(k - 1, 0) + 1      # right: delete a[x]
            y = x - k
            while x < n and y < m and a[x] == b[y]:
                x += 1
                y += 1
            v[k] = x
            if x >= n and y >= m:
                found_d = d
                break
        if found_d is not None:
            break

    ops: List[Op] = []
    x, y = n, m
    for d in range(found_d, 0, -1):
        v_prev = trace[d]
        k = x - y
        if k == -d or (k != d and v_prev.get(k - 1, -1) < v_prev.get(k + 1, -1)):
            prev_k = k + 1                   # down move: insertion
        else:
            prev_k = k - 1                   # right move: deletion
        prev_x = v_prev.get(prev_k, 0)
        prev_y = prev_x - prev_k
        while x > prev_x and y > prev_y:     # snake (equals), backwards
            x -= 1
            y -= 1
            ops.append(("equal", x, y, a[x]))
        if prev_k == k + 1:                  # down: b[y-1] was inserted
            y -= 1
            ops.append(("insert", None, y, b[y]))
        else:                                # right: a[x-1] was deleted
            x -= 1
            ops.append(("delete", x, None, a[x]))
    while x > 0 and y > 0:                   # initial snake
        x -= 1
        y -= 1
        ops.append(("equal", x, y, a[x]))
    ops.reverse()
    return ops


def myers_diff(a: Sequence[str], b: Sequence[str]) -> List[Op]:
    """Shortest edit script transforming ``a`` into ``b`` (Myers O(ND))."""
    pre = _strip_common_prefix(a, b)
    suf = _strip_common_suffix(a, b, pre)
    a_mid = a[pre:len(a) - suf] if suf else a[pre:]
    b_mid = b[pre:len(b) - suf] if suf else b[pre:]
    ops: List[Op] = [("equal", i, i, a[i]) for i in range(pre)]
    for tag, i, j, text in _myers_core(a_mid, b_mid):
        ops.append((
            tag,
            i + pre if i is not None else None,
            j + pre if j is not None else None,
            text,
        ))
    for t in range(suf):
        ai = len(a) - suf + t
        bj = len(b) - suf + t
        ops.append(("equal", ai, bj, a[ai]))
    return ops


def edit_distance(ops: Sequence[Op]) -> int:
    """Number of insert+delete operations in a script (the distance D)."""
    return sum(1 for tag, *_ in ops if tag != "equal")


def apply_ops(a: Sequence[str], ops: Sequence[Op]) -> List[str]:
    """Apply an edit script to ``a``; for a script a->b this returns b."""
    out: List[str] = []
    for tag, _i, _j, text in ops:
        if tag == "equal":
            out.append(text)
        elif tag == "insert":
            out.append(text)
        elif tag == "delete":
            continue
        else:
            raise ValueError("unknown op tag %r" % (tag,))
    return out


# ---------------------------------------------------------------------------
# Linear-space variant: Hirschberg's algorithm (O(min(N, M)) memory).
# ---------------------------------------------------------------------------

def _lcs_row(a: Sequence[str], b: Sequence[str]) -> List[int]:
    """``row[j]`` = LCS length of ``a`` and ``b[:j]``; O(len(b)) memory."""
    prev = [0] * (len(b) + 1)
    for i in range(1, len(a) + 1):
        cur = [0] * (len(b) + 1)
        ai = a[i - 1]
        for j in range(1, len(b) + 1):
            if ai == b[j - 1]:
                cur[j] = prev[j - 1] + 1
            else:
                cur[j] = max(prev[j], cur[j - 1])
        prev = cur
    return prev


def _hirschberg_matches(a: Sequence[str], b: Sequence[str]) -> List[Tuple[int, int]]:
    """Matched index pairs of an LCS, computed in O(min(N, M)) space."""
    if not a or not b:
        return []
    if len(a) == 1:
        if a[0] in b:
            return [(0, b.index(a[0]))]
        return []
    mid = len(a) // 2
    fwd = _lcs_row(a[:mid], b)
    rev = _lcs_row(a[mid:][::-1], b[::-1])
    m = len(b)
    best_k, best_val = 0, -1
    for k in range(m + 1):
        val = fwd[k] + rev[m - k]
        if val > best_val:
            best_val, best_k = val, k
    left = _hirschberg_matches(a[:mid], b[:best_k])
    right = [(i + mid, j + best_k) for i, j in _hirschberg_matches(a[mid:], b[best_k:])]
    return left + right


def diff_linear_space(a: Sequence[str], b: Sequence[str]) -> List[Op]:
    """Shortest edit script using O(min(N, M)) memory (Hirschberg).

    Same minimal distance as :func:`myers_diff`; slower (O(N*M) time)
    but never stores a full DP table or trace.
    """
    matches = _hirschberg_matches(a, b)
    ops: List[Op] = []
    ai = bj = 0
    for mi, mj in matches:
        while ai < mi:
            ops.append(("delete", ai, None, a[ai]))
            ai += 1
        while bj < mj:
            ops.append(("insert", None, bj, b[bj]))
            bj += 1
        ops.append(("equal", mi, mj, a[mi]))
        ai, bj = mi + 1, mj + 1
    while ai < len(a):
        ops.append(("delete", ai, None, a[ai]))
        ai += 1
    while bj < len(b):
        ops.append(("insert", None, bj, b[bj]))
        bj += 1
    return ops
