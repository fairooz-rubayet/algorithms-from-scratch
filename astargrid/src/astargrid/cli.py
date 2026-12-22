"""Command-line interface: ``astargrid``.

Usage:
    astargrid demo
    astargrid map.txt [--connectivity 8] [--heuristic octile] [--smooth]
"""
from __future__ import annotations

import argparse
import sys
from typing import List, Optional

from .astar import astar, dijkstra, smooth_path
from .grid import Grid, random_grid


def _fmt_path_len(path) -> int:
    return len(path) if path else 0


def _demo() -> int:
    print("astargrid demo  (A* vs Dijkstra on seeded random maps, 25% obstacles)")
    print("-" * 78)
    print("%-14s %10s %10s %10s %10s %8s" % ("map", "cost", "A* exp", "Dij exp", "A* time", "speedup"))
    print("-" * 78)
    for size, seed in ((60, 102), (180, 202), (300, 303)):
        grid = random_grid(size, size, density=0.25, seed=seed)
        start, goal = grid.start, grid.goal
        assert start is not None and goal is not None
        a = astar(grid, start, goal, connectivity=8)
        d = dijkstra(grid, start, goal, connectivity=8)
        assert a.path is not None and d.path is not None
        assert abs(a.cost - d.cost) < 1e-9, "A* and Dijkstra costs must agree"
        speedup = (d.elapsed_s / a.elapsed_s) if a.elapsed_s > 0 else float("inf")
        print(
            "%-14s %10.2f %10d %10d %8.3fs %7.2fx"
            % ("%dx%d" % (size, size), a.cost, a.expansions, d.expansions, a.elapsed_s, speedup)
        )
    print("-" * 78)
    print("costs identical (optimality cross-check); A* expands far fewer cells.")

    grid = random_grid(28, 14, density=0.18, seed=7)
    start, goal = grid.start, grid.goal
    assert start is not None and goal is not None
    res = astar(grid, start, goal, connectivity=8)
    if res.path is None:
        print("small map: unreachable")
        return 0
    smoothed = smooth_path(grid, res.path, connectivity=8)
    print("\nsmall map (28x14), path overlay:")
    print(grid.render(res.path))
    print(
        "steps: %d (grid path) -> %d (smoothed), cost %.2f"
        % (_fmt_path_len(res.path), _fmt_path_len(smoothed), res.cost)
    )
    return 0


def _run_map(args) -> int:
    with open(args.mapfile, "r", encoding="utf-8") as fh:
        lines = fh.read().splitlines()
    grid = Grid.from_ascii(lines)
    start, goal = grid.start, grid.goal
    assert start is not None and goal is not None
    res = astar(grid, start, goal, connectivity=args.connectivity, heuristic=args.heuristic)
    if res.path is None:
        print("%s: no path from %r to %r (%d expansions)" % (args.mapfile, start, goal, res.expansions))
        return 1
    path = res.path
    if args.smooth:
        path = smooth_path(grid, path, connectivity=args.connectivity)
    print(grid.render(path))
    print(
        "cost=%.3f steps=%d expansions=%d time=%.4fs connectivity=%d"
        % (res.cost, len(path), res.expansions, res.elapsed_s, args.connectivity)
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="astargrid", description="A* pathfinding on 2D grids")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("demo", help="benchmark A* vs Dijkstra on seeded maps")

    p_map = sub.add_parser("map", help="find a path in an ASCII map file")
    p_map.add_argument("mapfile", help="map file ('#', '.', 'S', 'G')")
    p_map.add_argument("--connectivity", type=int, default=8, choices=[4, 8])
    p_map.add_argument("--heuristic", default=None,
                       help="manhattan, euclidean, octile, chebyshev (default: auto)")
    p_map.add_argument("--smooth", action="store_true", help="apply string-pulling smoothing")
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "demo":
        return _demo()
    return _run_map(args)


if __name__ == "__main__":
    sys.exit(main())
