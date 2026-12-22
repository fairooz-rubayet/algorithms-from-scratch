"""Command-line interface: ``myersdiff``.

Usage:
    myersdiff ORIGINAL MODIFIED [--context N] [--linear-space]
    myersdiff --stats ORIGINAL MODIFIED
    myersdiff demo
"""
from __future__ import annotations

import argparse
import random
import sys
import time
from typing import List, Optional, Sequence

from .myers import apply_ops, diff_linear_space, edit_distance, myers_diff
from .unified import diff_stats, unified_diff


def _read_lines(path: str) -> List[str]:
    with open(path, "r", encoding="utf-8") as fh:
        return fh.read().splitlines()


def _demo() -> int:
    print("myersdiff demo")
    print("=" * 72)

    a_doc = [
        "The quick brown fox",
        "jumps over the lazy dog.",
        "Pack my box with",
        "five dozen liquor jugs.",
        "How vexingly quick",
        "daft zebras jump!",
    ]
    b_doc = [
        "The quick red fox",
        "jumps over the lazy dog.",
        "Pack my box with",
        "five dozen liquor jugs",
        "and bright vixens jump;",
        "dozy zebras quack.",
    ]
    ops = myers_diff(a_doc, b_doc)
    assert apply_ops(a_doc, ops) == b_doc
    print("paragraph edit (unified diff, context=1):")
    print(unified_diff(ops, "a/paragraph.txt", "b/paragraph.txt", context=1), end="")
    print("stats:", diff_stats(ops))
    print("-" * 72)

    a_code = [
        "def greet(name):",
        "    return 'hello, ' + name",
        "",
        "print(greet('world'))",
    ]
    b_code = [
        "def greet(name, punct='!'):",
        "    return 'hello, ' + name + punct",
        "",
        "print(greet('world'))",
        "print(greet('there', '?'))",
    ]
    ops = myers_diff(a_code, b_code)
    assert apply_ops(a_code, ops) == b_code
    print("code edit (unified diff, context=3):")
    print(unified_diff(ops, "a/greet.py", "b/greet.py", context=3), end="")
    lin = diff_linear_space(a_code, b_code)
    assert apply_ops(a_code, lin) == b_code
    print("linear-space distance agrees:", edit_distance(lin) == edit_distance(ops))
    print("-" * 72)

    rng = random.Random(42)
    n = 20000
    big_a = ["line %d: value %d" % (i, (i * 7) % 13) for i in range(n)]
    big_b: List[str] = []
    for i, line in enumerate(big_a):
        if i % 500 == 499:
            continue                      # deletion
        if i % 700 == 350:
            big_b.append("inserted before line %d" % i)
        big_b.append(line + " (edited)" if i % 900 == 100 else line)
    t0 = time.perf_counter()
    big_ops = myers_diff(big_a, big_b)
    elapsed = time.perf_counter() - t0
    assert apply_ops(big_a, big_ops) == big_b
    stats = diff_stats(big_ops)
    print("benchmark: %d -> %d lines, distance=%d, myers time=%.3fs (%.0f lines/s)"
          % (len(big_a), len(big_b), stats.distance, elapsed, n / max(elapsed, 1e-9)))
    print("all demo round-trips verified")
    return 0


def _diff_files(args) -> int:
    a = _read_lines(args.original)
    b = _read_lines(args.modified)
    ops = diff_linear_space(a, b) if args.linear_space else myers_diff(a, b)
    if args.stats:
        print(diff_stats(ops))
        return 0
    text = unified_diff(ops, "a/" + args.original, "b/" + args.modified, context=args.context)
    if text:
        sys.stdout.write(text)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="myersdiff", description="Myers O(ND) line diff")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("demo", help="run embedded examples and benchmark")

    p = sub.add_parser("diff", help="diff two files")
    p.add_argument("original")
    p.add_argument("modified")
    p.add_argument("--context", type=int, default=3)
    p.add_argument("--linear-space", action="store_true",
                   help="Hirschberg O(min(N,M))-memory variant")
    p.add_argument("--stats", action="store_true", help="print only statistics")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    # allow bare `myersdiff A B` as shorthand for `myersdiff diff A B`
    argv_list = list(argv) if argv is not None else sys.argv[1:]
    if argv_list and argv_list[0] not in ("demo", "diff", "-h", "--help"):
        argv_list = ["diff"] + argv_list
    args = build_parser().parse_args(argv_list)
    if args.command == "demo":
        return _demo()
    return _diff_files(args)


if __name__ == "__main__":
    sys.exit(main())
