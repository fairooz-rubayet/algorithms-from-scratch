"""2D grid map representation for A* pathfinding.

A :class:`Grid` stores a flat ``width * height`` array of blocked/free
cells plus optional start/goal markers.  Maps can be built from ASCII
art (``#`` obstacle, ``.`` free, ``S`` start, ``G`` goal) or generated
randomly with a seeded density.  Neighbour generation supports both
4-connectivity (orthogonal moves only, cost 1) and 8-connectivity
(orthogonal + diagonal moves, diagonal cost ``sqrt(2)``) with the
standard no-corner-cutting rule: a diagonal step is allowed only when
*both* orthogonally adjacent cells are free, so paths never squeeze
through a pinched corner.
"""
from __future__ import annotations

import math
import random
from typing import List, Optional, Sequence, Tuple

Point = Tuple[int, int]

_SQRT2 = math.sqrt(2.0)
_ORTHO = ((1, 0, 1.0), (-1, 0, 1.0), (0, 1, 1.0), (0, -1, 1.0))
_DIAG = ((1, 1, _SQRT2), (1, -1, _SQRT2), (-1, 1, _SQRT2), (-1, -1, _SQRT2))


class Grid:
    """A rectangular occupancy grid.

    Attributes:
        width, height: grid dimensions in cells.
        blocked: flat list of bool, index ``y * width + x``.
        start, goal: optional ``(x, y)`` markers from ASCII maps.
    """

    def __init__(
        self,
        width: int,
        height: int,
        blocked: Optional[List[bool]] = None,
        start: Optional[Point] = None,
        goal: Optional[Point] = None,
    ) -> None:
        if width <= 0 or height <= 0:
            raise ValueError("grid dimensions must be positive")
        self.width = width
        self.height = height
        if blocked is None:
            blocked = [False] * (width * height)
        if len(blocked) != width * height:
            raise ValueError("blocked array length must equal width*height")
        self.blocked = list(blocked)
        self.start = start
        self.goal = goal

    # -- coordinates ----------------------------------------------------
    def index(self, x: int, y: int) -> int:
        return y * self.width + x

    def xy(self, idx: int) -> Point:
        return (idx % self.width, idx // self.width)

    def in_bounds(self, x: int, y: int) -> bool:
        return 0 <= x < self.width and 0 <= y < self.height

    def is_free(self, x: int, y: int) -> bool:
        return self.in_bounds(x, y) and not self.blocked[self.index(x, y)]

    # -- construction ---------------------------------------------------
    @classmethod
    def from_ascii(cls, lines: Sequence[str]) -> "Grid":
        """Parse an ASCII map: ``#`` obstacle, ``.`` free, ``S``/``G`` markers."""
        rows = [ln.rstrip("\n").rstrip("\r") for ln in lines]
        rows = [r for r in rows if r.strip() != ""]
        if not rows:
            raise ValueError("empty map")
        width = len(rows[0])
        if any(len(r) != width for r in rows):
            raise ValueError("ragged map: all rows must have the same width")
        blocked: List[bool] = []
        start: Optional[Point] = None
        goal: Optional[Point] = None
        for y, row in enumerate(rows):
            for x, ch in enumerate(row):
                if ch == "#":
                    blocked.append(True)
                elif ch == ".":
                    blocked.append(False)
                elif ch == "S":
                    if start is not None:
                        raise ValueError("map has more than one start 'S'")
                    start = (x, y)
                    blocked.append(False)
                elif ch == "G":
                    if goal is not None:
                        raise ValueError("map has more than one goal 'G'")
                    goal = (x, y)
                    blocked.append(False)
                else:
                    raise ValueError("invalid map character %r at (%d, %d)" % (ch, x, y))
        if start is None or goal is None:
            raise ValueError("map must contain exactly one 'S' and one 'G'")
        return cls(width, len(rows), blocked, start, goal)

    # -- movement -------------------------------------------------------
    def neighbors(self, x: int, y: int, connectivity: int = 8) -> List[Tuple[int, int, float]]:
        """Free neighbours of ``(x, y)`` as ``(nx, ny, cost)`` triples.

        With 8-connectivity a diagonal step is emitted only when both
        orthogonal corner cells are free (no corner cutting).
        """
        out: List[Tuple[int, int, float]] = []
        for dx, dy, cost in _ORTHO:
            nx, ny = x + dx, y + dy
            if self.is_free(nx, ny):
                out.append((nx, ny, cost))
        if connectivity == 8:
            for dx, dy, cost in _DIAG:
                nx, ny = x + dx, y + dy
                if not self.is_free(nx, ny):
                    continue
                if not (self.is_free(x + dx, y) and self.is_free(x, y + dy)):
                    continue  # would cut a blocked corner
                out.append((nx, ny, cost))
        elif connectivity != 4:
            raise ValueError("connectivity must be 4 or 8")
        return out

    # -- rendering ------------------------------------------------------
    def render(self, path: Optional[Sequence[Point]] = None) -> str:
        """ASCII rendering with an optional ``*`` path overlay."""
        path_set = set(path) if path else set()
        rows = []
        for y in range(self.height):
            chars = []
            for x in range(self.width):
                if (x, y) == self.start:
                    chars.append("S")
                elif (x, y) == self.goal:
                    chars.append("G")
                elif not self.is_free(x, y):
                    chars.append("#")
                elif (x, y) in path_set:
                    chars.append("*")
                else:
                    chars.append(".")
            rows.append("".join(chars))
        return "\n".join(rows)


def random_grid(
    width: int,
    height: int,
    density: float = 0.25,
    seed: int = 0,
    start: Optional[Point] = None,
    goal: Optional[Point] = None,
) -> Grid:
    """Seeded random map: each cell blocked with probability ``density``.

    Start and goal (defaulting to opposite corners) are always free.
    """
    if not 0.0 <= density <= 1.0:
        raise ValueError("density must be in [0, 1]")
    rng = random.Random(seed)
    if start is None:
        start = (0, 0)
    if goal is None:
        goal = (width - 1, height - 1)
    blocked: List[bool] = []
    for y in range(height):
        for x in range(width):
            if (x, y) == start or (x, y) == goal:
                blocked.append(False)
            else:
                blocked.append(rng.random() < density)
    return Grid(width, height, blocked, start, goal)
