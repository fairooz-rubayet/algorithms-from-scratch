<p align="center">
  <img src="assets/banner.svg" alt="Crimson moon rising over a neon Neo-Tokyo skyline" width="100%">
</p>

<h1 align="center">🌃 astargrid</h1>

<p align="center">
  <a href="https://github.com/fairooz-rubayet/astargrid/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/fairooz-rubayet/astargrid/actions/workflows/ci.yml/badge.svg"></a>
  <a href="https://www.python.org/downloads/"><img alt="Python 3.9+" src="https://img.shields.io/badge/python-3.9%2B-ff2a4d?labelColor=160a2e"></a>
  <a href="LICENSE"><img alt="License: MIT" src="https://img.shields.io/badge/license-MIT-ff2a95?labelColor=160a2e"></a>
</p>

<p align="center"><sub>🌕 crimson moon protocol · neo-tokyo division 🌃</sub></p>

**A\* pathfinding on 2D grids** — optimal heuristic search with a binary-heap
open list, admissible heuristics, a Dijkstra reference implementation, and
string-pulling path smoothing. Pure Python, zero runtime dependencies.

## Quick start

```bash
git clone https://github.com/fairooz-rubayet/astargrid.git
cd astargrid
pip install -e ".[test]"   # plain `pip install -e .` skips the test deps
```

```python
from astargrid import Grid, astar

grid = Grid.from_ascii([
    "S....",
    ".###.",
    "....G",
])
result = astar(grid, grid.start, grid.goal, connectivity=8)
print(result.cost, result.expansions)   # optimal cost + cells expanded

from astargrid import smooth_path
short = smooth_path(grid, result.path)  # straight-line shortcuts, same endpoints
```

Command line:

```bash
astargrid demo                     # A* vs Dijkstra benchmark on seeded maps
astargrid map.txt --connectivity 8 --smooth   # solve an ASCII map file
```

## How it works

```
ASCII / random map ──▶ flat occupancy array ──▶ A* (heap open list)
                                                     │  f = g + h
                                                     ▼
                                   path ──▶ string-pulling smoothing ──▶ shortcuts
```

1. **Grid** — a flat `width*height` blocked/free array. Moves are
   4-connected (cost 1) or 8-connected (diagonals cost √2) with the
   no-corner-cutting rule: a diagonal step is legal only when both
   orthogonal corner cells are free.
2. **A\*** — the open list is a binary heap (`heapq`) with a monotonic
   tie-break counter, so pops are O(log n) and deterministic. `g`
   scores and parent pointers live in flat arrays — no per-node objects
   or dict hashing in the hot loop.
3. **Heuristics** — manhattan (4-connected), octile (8-connected),
   euclidean, chebyshev; all admissible and consistent for their
   connectivity modes, so the returned cost is **optimal** — identical
   to Dijkstra's (cross-checked in every test).
4. **Smoothing** — string pulling replaces grid-hugging runs with
   verified line-of-sight shortcuts (Bresenham walk, corner rule
   enforced). Cost can only stay equal or drop.

### Why A\* instead of Dijkstra/BFS?

Dijkstra expands every cell within the goal's radius; A\*'s heuristic
steers expansion toward the goal:

| map | A\* expansions | Dijkstra expansions | A\* time | speedup |
|---|---|---|---|---|
| 60×60 | 1,470 | 2,726 | 0.012 s | 1.36× |
| 180×180 | 11,114 | 24,184 | 0.081 s | 1.82× |
| 300×300 | 30,285 | 67,109 | 0.254 s | 1.70× |

*Measured with `astargrid demo` (seeded 25%-obstacle maps, corner to
corner). Times are machine-dependent; expansion counts are exact.*

## Demo results

```
astargrid demo  (A* vs Dijkstra on seeded random maps, 25% obstacles)
------------------------------------------------------------------------------
map                  cost     A* exp    Dij exp    A* time  speedup
------------------------------------------------------------------------------
60x60              100.43       1470       2726    0.012s    1.36x
180x180            297.08      11114      24184    0.081s    1.82x
300x300            500.17      30285      67109    0.254s    1.70x
------------------------------------------------------------------------------
costs identical (optimality cross-check); A* expands far fewer cells.

small map (28x14), path overlay:
S.#.#..#.#.##..#......#..##.
.****.##................#..#
.#...*********.#.......#.###
.#...#........**##.....#....
....#......#.##*#.####.#..#.
..#....##...##.*#.#......#..
............##.*............
.....#.....#....*...###..#..
...##............*.#........
..#..#.#.......#..**........
............##.#.#..*#..#...
.....#......#..#...#**.#.#..
#....#...##..#...#.#..***.#.
.###......#.#.#.....#....**G
steps: 32 (grid path) -> 10 (smoothed), cost 34.73
```

## Package layout

```
src/astargrid/
├── grid.py       # Grid (ASCII parse, neighbours, render) + seeded random maps
├── astar.py      # A*, Dijkstra reference, heuristics, smoothing
└── cli.py        # `astargrid demo` / `astargrid map`
```

## Testing

```bash
pip install -e ".[test]"
pytest
```

**68 tests** cover: ASCII parsing and validation, neighbour rules
(including no-corner-cutting), optimality of A\* vs Dijkstra on 40
seeded maps (both connectivities), heuristic admissibility and the
triangle inequality on sampled maps, unreachable goals, error cases,
determinism, smoothing validity, and CLI behaviour. One smoothing
case skips when its seeded map happens to be unreachable.

## License

[MIT](LICENSE)
