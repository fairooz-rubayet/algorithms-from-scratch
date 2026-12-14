"""Sobel gradients and gradient-directed edge extraction.

For a step edge the Sobel gradient points along the edge *normal*,
which is exactly the Hough ``theta`` that edge pixel should vote
for -- gradient-directed voting therefore spends one vote per edge
pixel instead of ``theta_bins`` votes in exhaustive mode.
"""
from __future__ import annotations

import math
from typing import List, NamedTuple, Sequence


class EdgePoint(NamedTuple):
    x: int
    y: int
    gx: float
    gy: float

    @property
    def magnitude(self) -> float:
        return math.hypot(self.gx, self.gy)


def sobel_gradients(gray: Sequence[Sequence[int]]):
    """Return ``(gx, gy)`` Sobel derivative grids (borders are zero)."""
    height = len(gray)
    width = len(gray[0]) if height else 0
    gx = [[0.0] * width for _ in range(height)]
    gy = [[0.0] * width for _ in range(height)]
    for y in range(1, height - 1):
        for x in range(1, width - 1):
            gx[y][x] = (
                -gray[y - 1][x - 1] + gray[y - 1][x + 1]
                - 2 * gray[y][x - 1] + 2 * gray[y][x + 1]
                - gray[y + 1][x - 1] + gray[y + 1][x + 1]
            )
            gy[y][x] = (
                -gray[y - 1][x - 1] - 2 * gray[y - 1][x] - gray[y - 1][x + 1]
                + gray[y + 1][x - 1] + 2 * gray[y + 1][x] + gray[y + 1][x + 1]
            )
    return gx, gy


def edges_from_image(gray: Sequence[Sequence[int]], threshold: float) -> List[EdgePoint]:
    """Pixels whose Sobel magnitude reaches ``threshold`` (with gradients)."""
    gx, gy = sobel_gradients(gray)
    out: List[EdgePoint] = []
    for y, row in enumerate(gray):
        for x in range(len(row)):
            if math.hypot(gx[y][x], gy[y][x]) >= threshold:
                out.append(EdgePoint(x, y, float(gx[y][x]), float(gy[y][x])))
    return out
