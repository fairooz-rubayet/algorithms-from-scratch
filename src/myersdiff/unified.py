"""Unified-diff rendering and edit-script statistics."""
from __future__ import annotations

from typing import List, NamedTuple, Sequence

from .myers import Op


class DiffStats(NamedTuple):
    added: int
    removed: int
    unchanged: int
    distance: int

    def __str__(self) -> str:
        return "added=%d removed=%d unchanged=%d distance=%d" % (
            self.added, self.removed, self.unchanged, self.distance)


def diff_stats(ops: Sequence[Op]) -> DiffStats:
    added = sum(1 for t, *_ in ops if t == "insert")
    removed = sum(1 for t, *_ in ops if t == "delete")
    unchanged = sum(1 for t, *_ in ops if t == "equal")
    return DiffStats(added, removed, unchanged, added + removed)


def _hunk_ranges(ops: Sequence[Op], context: int) -> List[Tuple[int, int]]:
    """[start, end) op-index ranges for hunks, with merged context."""
    change_idx = [i for i, (t, *_rest) in enumerate(ops) if t != "equal"]
    if not change_idx:
        return []
    groups: List[Tuple[int, int]] = []
    start = max(0, change_idx[0] - context)
    end = min(len(ops), change_idx[0] + context + 1)
    for idx in change_idx[1:]:
        s = max(0, idx - context)
        e = min(len(ops), idx + context + 1)
        if s <= end:  # overlapping/adjacent: extend current hunk
            end = max(end, e)
        else:
            groups.append((start, end))
            start, end = s, e
    groups.append((start, end))
    return groups


def unified_diff(
    ops: Sequence[Op],
    a_name: str = "a",
    b_name: str = "b",
    context: int = 3,
) -> str:
    """Render an edit script as unified diff text (``""`` when identical)."""
    ranges = _hunk_ranges(ops, context)
    if not ranges:
        return ""
    out = ["--- %s" % a_name, "+++ %s" % b_name]

    # a/b line number (0-based next line) at each op index
    a_pos = [0] * (len(ops) + 1)
    b_pos = [0] * (len(ops) + 1)
    for i, (tag, *_r) in enumerate(ops):
        a_pos[i + 1] = a_pos[i] + (0 if tag == "insert" else 1)
        b_pos[i + 1] = b_pos[i] + (0 if tag == "delete" else 1)

    for start, end in ranges:
        a_count = a_pos[end] - a_pos[start]
        b_count = b_pos[end] - b_pos[start]
        a_start = a_pos[start] + 1 if a_count > 0 else a_pos[start]
        b_start = b_pos[start] + 1 if b_count > 0 else b_pos[start]
        out.append("@@ -%d,%d +%d,%d @@" % (a_start, a_count, b_start, b_count))
        for tag, _ai, _bj, text in ops[start:end]:
            prefix = " " if tag == "equal" else ("-" if tag == "delete" else "+")
            out.append(prefix + text)
    return "\n".join(out) + "\n"
