"""astargrid: A* pathfinding on 2D grids.

Optimal heuristic search with a binary-heap open list, admissible
heuristics (manhattan / euclidean / octile / chebyshev), a Dijkstra
reference implementation, and string-pulling path smoothing.

Quick start::

    from astargrid import Grid, astar

    grid = Grid.from_ascii([
        "S....",
        ".###.",
        "....G",
    ])
    result = astar(grid, grid.start, grid.goal, connectivity=8)
    print(result.cost, result.expansions)
"""
from .astar import (
    HEURISTICS,
    SearchResult,
    astar,
    chebyshev,
    dijkstra,
    euclidean,
    line_of_sight,
    manhattan,
    octile,
    smooth_path,
)
from .grid import Grid, Point, random_grid

__version__ = "0.1.0"

__all__ = [
    "Grid",
    "Point",
    "SearchResult",
    "HEURISTICS",
    "astar",
    "dijkstra",
    "smooth_path",
    "line_of_sight",
    "manhattan",
    "euclidean",
    "octile",
    "chebyshev",
    "random_grid",
    "__version__",
]
