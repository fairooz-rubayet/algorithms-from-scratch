"""A* and Dijkstra search on a :class:`~astargrid.grid.Grid`.

Efficiency notes
----------------
* The open list is a binary heap (``heapq``); a naive ``min()`` scan
  would make the search O(V^2).  A monotonically increasing tie-break
  counter makes pops deterministic and avoids comparing points.
* ``g`` scores and parent pointers live in flat arrays indexed by the
  cell index -- no per-node objects, no dict hashing in the hot loop.
* A* expands only cells the heuristic guides it toward, unlike
  Dijkstra/BFS which expand everything within the goal's radius;
  the demo benchmarks quantify the difference in node expansions.
* :func:`smooth_path` (string pulling) replaces grid-hugging paths
  with straight line-of-sight shortcuts; every shortcut is verified
  cell-by-cell, so smoothing can never produce an invalid path or
  increase the cost.
"""
from __future__ import annotations

import heapq
import math
import time
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple

from .grid import Grid, Point

Heuristic = Callable[[Point, Point], float]


def manhattan(a: Point, b: Point) -> float:
    return float(abs(a[0] - b[0]) + abs(a[1] - b[1]))


def euclidean(a: Point, b: Point) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def octile(a: Point, b: Point) -> float:
    dx = abs(a[0] - b[0])
    dy = abs(a[1] - b[1])
    return (min(dx, dy) * (math.sqrt(2.0) - 1.0)) + max(dx, dy)


def chebyshev(a: Point, b: Point) -> float:
    return float(max(abs(a[0] - b[0]), abs(a[1] - b[1])))


HEURISTICS: Dict[str, Heuristic] = {
    "manhattan": manhattan,
    "euclidean": euclidean,
    "octile": octile,
    "chebyshev": chebyshev,
}

_ZERO = lambda a, b: 0.0  # noqa: E731 - Dijkstra's null heuristic


@dataclass
class SearchResult:
    """Outcome of a grid search."""

    path: Optional[List[Point]]  # None when the goal is unreachable
    cost: float                   # inf when unreachable
    expansions: int               # cells popped from the open list
    elapsed_s: float


def _validate(grid: Grid, start: Point, goal: Point) -> None:
    for label, p in (("start", start), ("goal", goal)):
        if not grid.in_bounds(p[0], p[1]):
            raise ValueError("%s %r is out of bounds" % (label, p))
        if not grid.is_free(p[0], p[1]):
            raise ValueError("%s %r is inside an obstacle" % (label, p))


def _search(
    grid: Grid,
    start: Point,
    goal: Point,
    connectivity: int,
    heuristic: Heuristic,
) -> SearchResult:
    _validate(grid, start, goal)
    t0 = time.perf_counter()
    if start == goal:
        return SearchResult([start], 0.0, 1, time.perf_counter() - t0)

    n = grid.width * grid.height
    inf = float("inf")
    g_score = [inf] * n
    parent = [-1] * n
    s_idx = grid.index(*start)
    g_idx = grid.index(*goal)
    g_score[s_idx] = 0.0

    heap: List[Tuple[float, int, int, float]] = []
    counter = 0
    heapq.heappush(heap, (heuristic(start, goal), counter, s_idx, 0.0))
    expansions = 0

    while heap:
        _f, _c, idx, g_entry = heapq.heappop(heap)
        if g_entry > g_score[idx] + 1e-12:
            continue  # stale heap entry
        expansions += 1
        if idx == g_idx:
            break
        x, y = grid.xy(idx)
        for nx, ny, step in grid.neighbors(x, y, connectivity):
            nidx = grid.index(nx, ny)
            tentative = g_entry + step
            if tentative < g_score[nidx] - 1e-12:
                g_score[nidx] = tentative
                parent[nidx] = idx
                counter += 1
                f = tentative + heuristic((nx, ny), goal)
                heapq.heappush(heap, (f, counter, nidx, tentative))

    elapsed = time.perf_counter() - t0
    if g_score[g_idx] == inf:
        return SearchResult(None, inf, expansions, elapsed)

    path_idx = []
    cur = g_idx
    while cur != -1:
        path_idx.append(cur)
        cur = parent[cur]
    path_idx.reverse()
    return SearchResult([grid.xy(i) for i in path_idx], g_score[g_idx], expansions, elapsed)


def _resolve_heuristic(grid: Grid, connectivity: int, heuristic: Optional[str]) -> Heuristic:
    if connectivity not in (4, 8):
        raise ValueError("connectivity must be 4 or 8")
    if heuristic is None:
        heuristic = "octile" if connectivity == 8 else "manhattan"
    if heuristic not in HEURISTICS:
        raise ValueError(
            "unknown heuristic %r; choose from %s" % (heuristic, sorted(HEURISTICS))
        )
    return HEURISTICS[heuristic]


def astar(
    grid: Grid,
    start: Point,
    goal: Point,
    connectivity: int = 8,
    heuristic: Optional[str] = None,
) -> SearchResult:
    """Optimal A* search between two free cells.

    ``heuristic=None`` picks octile (8-connected) or manhattan
    (4-connected) -- both admissible and consistent, so the returned
    cost is optimal, identical to Dijkstra's.
    """
    h = _resolve_heuristic(grid, connectivity, heuristic)
    return _search(grid, start, goal, connectivity, h)


def dijkstra(grid: Grid, start: Point, goal: Point, connectivity: int = 8) -> SearchResult:
    """Reference Dijkstra search (same heap machinery, zero heuristic)."""
    if connectivity not in (4, 8):
        raise ValueError("connectivity must be 4 or 8")
    return _search(grid, start, goal, connectivity, _ZERO)


def _bresenham(a: Point, b: Point) -> List[Point]:
    points = []
    x0, y0 = a
    x1, y1 = b
    dx = abs(x1 - x0)
    dy = -abs(y1 - y0)
    sx = 1 if x0 < x1 else -1
    sy = 1 if y0 < y1 else -1
    err = dx + dy
    x, y = x0, y0
    while True:
        points.append((x, y))
        if x == x1 and y == y1:
            return points
        e2 = 2 * err
        if e2 >= dy:
            err += dy
            x += sx
        if e2 <= dx:
            err += dx
            y += sy


def line_of_sight(grid: Grid, a: Point, b: Point, connectivity: int = 8) -> bool:
    """True when every Bresenham step a->b is a legal neighbouring move."""
    pts = _bresenham(a, b)
    for p in pts:
        if not grid.is_free(p[0], p[1]):
            return False
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        dx, dy = x1 - x0, y1 - y0
        if dx == 0 and dy == 0:
            continue
        if abs(dx) > 1 or abs(dy) > 1:
            return False
        if connectivity == 4 and dx != 0 and dy != 0:
            return False
        if dx != 0 and dy != 0:  # diagonal: no corner cutting
            if not (grid.is_free(x0 + dx, y0) and grid.is_free(x0, y0 + dy)):
                return False
    return True


def smooth_path(
    grid: Grid, path: List[Point], connectivity: int = 8
) -> List[Point]:
    """String-pulling: greedily replace runs with LOS shortcuts.

    The result always starts/ends at the same cells, stays legal, and
    never costs more than the input path.
    """
    if not path:
        return list(path)
    out = [path[0]]
    anchor = 0
    last = len(path) - 1
    while anchor < last:
        nxt = anchor + 1
        for j in range(last, anchor + 1, -1):
            if line_of_sight(grid, path[anchor], path[j], connectivity):
                nxt = j
                break
        out.append(path[nxt])
        anchor = nxt
    return out
