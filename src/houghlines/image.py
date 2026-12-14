"""Tiny image containers and loaders (no third-party imaging libs).

Images are plain ``list[list[int]]`` grids indexed ``grid[y][x]``:

* **binary** grids hold 0/1 edge pixels (``#`` / ``.`` in ASCII art),
* **gray** grids hold intensities 0..255 (ASCII PGM ``P2`` files).

Only what line detection needs: ASCII-art parsing for binary edge
maps, PGM (P2) read/write, and a Bresenham line drawer for building
test scenes with known ground-truth geometry.
"""
from __future__ import annotations

from typing import List, Sequence

Grid = List[List[int]]


def make_image(width: int, height: int, value: int = 0) -> Grid:
    return [[value] * width for _ in range(height)]


def binary_from_ascii(lines: Sequence[str]) -> Grid:
    """Parse ASCII art: ``#`` -> 1 (edge), ``.`` -> 0.  Blank lines ignored."""
    rows = [ln.rstrip("\n") for ln in lines if ln.strip() != ""]
    if not rows:
        raise ValueError("empty image")
    width = len(rows[0])
    if any(len(r) != width for r in rows):
        raise ValueError("ragged image rows")
    grid: Grid = []
    for row in rows:
        out_row = []
        for ch in row:
            if ch == "#":
                out_row.append(1)
            elif ch == ".":
                out_row.append(0)
            else:
                raise ValueError("invalid image character %r (want '#' or '.')" % ch)
        grid.append(out_row)
    return grid


def image_to_ascii(grid: Sequence[Sequence[int]]) -> str:
    return "\n".join("".join("#" if v else "." for v in row) for row in grid)


def load_pgm(path: str) -> Grid:
    """Load an ASCII PGM (P2) file into a 0..maxval intensity grid."""
    with open(path, "r", encoding="utf-8") as fh:
        text = fh.read()
    tokens: List[str] = []
    for line in text.splitlines():
        if "#" in line:
            line = line[: line.index("#")]  # PGM comments run to end of line
        tokens.extend(line.split())
    if len(tokens) < 4 or tokens[0] != "P2":
        raise ValueError("not an ASCII PGM (P2) file")
    try:
        width, height, maxval = int(tokens[1]), int(tokens[2]), int(tokens[3])
        values = [int(t) for t in tokens[4:]]
    except ValueError as exc:
        raise ValueError("malformed PGM: %s" % exc)
    if width <= 0 or height <= 0 or maxval <= 0:
        raise ValueError("invalid PGM header")
    if len(values) < width * height:
        raise ValueError("PGM pixel data truncated")
    values = values[: width * height]
    return [values[y * width:(y + 1) * width] for y in range(height)]


def save_pgm(grid: Sequence[Sequence[int]], path: str, maxval: int = 255) -> None:
    height = len(grid)
    width = len(grid[0]) if height else 0
    lines = ["P2", "%d %d" % (width, height), str(maxval)]
    for row in grid:
        lines.append(" ".join(str(int(v)) for v in row))
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")


def draw_line(grid: Grid, x0: int, y0: int, x1: int, y1: int, value: int = 1) -> None:
    """Draw a 1px Bresenham line segment into ``grid`` (in place)."""
    height = len(grid)
    width = len(grid[0]) if height else 0
    dx = abs(x1 - x0)
    dy = -abs(y1 - y0)
    sx = 1 if x0 < x1 else -1
    sy = 1 if y0 < y1 else -1
    err = dx + dy
    x, y = x0, y0
    while True:
        if 0 <= x < width and 0 <= y < height:
            grid[y][x] = value
        if x == x1 and y == y1:
            return
        e2 = 2 * err
        if e2 >= dy:
            err += dy
            x += sx
        if e2 <= dx:
            err += dx
            y += sy


def edge_pixels(grid: Sequence[Sequence[int]]) -> List[tuple]:
    """All ``(x, y)`` with a non-zero (edge) value."""
    return [(x, y) for y, row in enumerate(grid) for x, v in enumerate(row) if v]
