"""myersdiff: Myers O(ND) line diff with a linear-space variant.

Quick start::

    from myersdiff import myers_diff, unified_diff, diff_stats

    a = ["one", "two", "three"]
    b = ["one", "2", "three", "four"]
    ops = myers_diff(a, b)
    print(unified_diff(ops))      # git-style unified diff
    print(diff_stats(ops))        # added/removed/unchanged/distance
"""
from .myers import (
    Op,
    apply_ops,
    diff_linear_space,
    edit_distance,
    myers_diff,
)
from .unified import DiffStats, diff_stats, unified_diff

__version__ = "0.1.0"

__all__ = [
    "Op",
    "DiffStats",
    "myers_diff",
    "diff_linear_space",
    "apply_ops",
    "edit_distance",
    "unified_diff",
    "diff_stats",
    "__version__",
]
