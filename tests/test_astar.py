"""Tests for astargrid.astar: optimality, heuristics, smoothing."""
import math

import pytest

from astargrid import (
    Grid,
    astar,
    chebyshev,
    dijkstra,
    manhattan,
    octile,
    random_grid,
    smooth_path,
)


def path_cost(path):
    total = 0.0
    for (x0, y0), (x1, y1) in zip(path, path[1:]):
        total += math.hypot(x1 - x0, y1 - y0)
    return total


def assert_valid_path(grid, path, start, goal, connectivity):
    assert path[0] == start
    assert path[-1] == goal
    legal = {}
    for x, y in [start]:
        for nx, ny, c in grid.neighbors(x, y, connectivity):
            legal[(nx, ny)] = c
    for (x0, y0), (x1, y1) in zip(path, path[1:]):
        assert grid.is_free(x1, y1)
        opts = {(nx, ny): c for nx, ny, c in grid.neighbors(x0, y0, connectivity)}
        assert (x1, y1) in opts


class TestOptimality:
    @pytest.mark.parametrize("connectivity", [4, 8])
    @pytest.mark.parametrize("seed", [1, 2, 3, 4, 5])
    @pytest.mark.parametrize("density", [0.15, 0.25])
    def test_astar_matches_dijkstra(self, connectivity, seed, density):
        grid = random_grid(24, 24, density=density, seed=seed * 10 + connectivity)
        a = astar(grid, grid.start, grid.goal, connectivity=connectivity)
        d = dijkstra(grid, grid.start, grid.goal, connectivity=connectivity)
        if a.path is None:
            assert d.path is None
            assert math.isinf(a.cost) and math.isinf(d.cost)
        else:
            assert a.cost == pytest.approx(d.cost)
            assert_valid_path(grid, a.path, grid.start, grid.goal, connectivity)

    def test_open_grid_diagonal_cost(self):
        g = Grid.from_ascii(["S.", ".G"])
        res = astar(g, g.start, g.goal, connectivity=8)
        assert res.cost == pytest.approx(math.sqrt(2.0))

    def test_open_grid_manhattan_cost_4conn(self):
        g = Grid.from_ascii(["S..", "...", "..G"])
        res = astar(g, g.start, g.goal, connectivity=4)
        assert res.cost == pytest.approx(4.0)


class TestHeuristicProperties:
    def _check_on_map(self, h, connectivity, size=14):
        # scan seeds until enough sampled nodes can actually reach the goal
        checked = 0
        for seed in (9, 10, 11, 12, 13, 14):
            grid = random_grid(size, size, density=0.2, seed=seed)
            goal = grid.goal
            for y in range(0, size, 3):
                for x in range(0, size, 3):
                    if not grid.is_free(x, y):
                        continue
                    true = dijkstra(grid, (x, y), goal, connectivity=connectivity)
                    if true.path is None:
                        continue
                    assert h((x, y), goal) <= true.cost + 1e-9
                    checked += 1
                    # triangle inequality along every legal edge
                    for nx, ny, c in grid.neighbors(x, y, connectivity):
                        assert h((x, y), goal) <= c + h((nx, ny), goal) + 1e-9
            if checked >= 8:
                break
        assert checked > 0

    def test_manhattan_admissible_4conn(self):
        self._check_on_map(manhattan, 4)

    def test_octile_admissible_8conn(self):
        self._check_on_map(octile, 8)

    def test_euclidean_admissible_both(self):
        self._check_on_map(lambda a, b: math.hypot(a[0] - b[0], a[1] - b[1]), 4)
        self._check_on_map(lambda a, b: math.hypot(a[0] - b[0], a[1] - b[1]), 8)

    def test_chebyshev_admissible_8conn(self):
        self._check_on_map(chebyshev, 8)

    def test_heuristic_zero_at_goal(self):
        for h in (manhattan, octile, chebyshev):
            assert h((3, 3), (3, 3)) == 0.0


class TestEdgeCases:
    def test_start_equals_goal(self):
        g = Grid(3, 3)
        res = astar(g, (1, 1), (1, 1))
        assert res.path == [(1, 1)]
        assert res.cost == 0.0

    def test_walled_off_goal_unreachable(self):
        g = Grid.from_ascii([
            "S....",
            ".###.",
            ".#G#.",
            ".###.",
            ".....",
        ])
        res = astar(g, g.start, g.goal, connectivity=8)
        assert res.path is None
        assert math.isinf(res.cost)

    def test_no_corner_cutting_integration(self):
        # Diagonal S->G would cut two blocked corners: must be unreachable.
        g = Grid.from_ascii(["S#", "#G"])
        res = astar(g, g.start, g.goal, connectivity=8)
        assert res.path is None

    def test_start_in_obstacle_raises(self):
        blocked = [False] * 9
        blocked[0] = True
        g = Grid(3, 3, blocked)
        with pytest.raises(ValueError):
            astar(g, (0, 0), (2, 2))

    def test_goal_out_of_bounds_raises(self):
        g = Grid(3, 3)
        with pytest.raises(ValueError):
            astar(g, (0, 0), (7, 2))

    def test_unknown_heuristic_raises(self):
        g = Grid(3, 3)
        with pytest.raises(ValueError):
            astar(g, (0, 0), (2, 2), heuristic="bogus")

    def test_invalid_connectivity_raises(self):
        g = Grid(3, 3)
        with pytest.raises(ValueError):
            astar(g, (0, 0), (2, 2), connectivity=6)
        with pytest.raises(ValueError):
            dijkstra(g, (0, 0), (2, 2), connectivity=6)

    def test_explicit_heuristic_still_optimal(self):
        grid = random_grid(20, 20, density=0.2, seed=5)
        a = astar(grid, grid.start, grid.goal, connectivity=8, heuristic="euclidean")
        d = dijkstra(grid, grid.start, grid.goal, connectivity=8)
        if a.path is not None:
            assert a.cost == pytest.approx(d.cost)

    def test_deterministic_repeated_runs(self):
        grid = random_grid(20, 20, density=0.25, seed=11)
        r1 = astar(grid, grid.start, grid.goal)
        r2 = astar(grid, grid.start, grid.goal)
        assert r1.path == r2.path
        assert r1.expansions == r2.expansions


class TestEfficiency:
    def test_astar_expands_fewer_than_dijkstra(self):
        grid = Grid(40, 40)
        a = astar(grid, (0, 0), (39, 39), connectivity=8)
        d = dijkstra(grid, (0, 0), (39, 39), connectivity=8)
        assert a.cost == pytest.approx(d.cost)
        assert a.expansions < d.expansions

    def test_large_map_solves(self):
        grid = random_grid(250, 250, density=0.25, seed=77)
        res = astar(grid, grid.start, grid.goal, connectivity=8)
        # seeded map: either a valid optimal path or provably unreachable
        d = dijkstra(grid, grid.start, grid.goal, connectivity=8)
        assert (res.path is None) == (d.path is None)
        if res.path is not None:
            assert res.cost == pytest.approx(d.cost)


class TestSmoothing:
    @pytest.mark.parametrize("seed", [1, 2, 3, 4, 5])
    def test_smoothing_preserves_validity_and_cost(self, seed):
        grid = random_grid(24, 24, density=0.2, seed=seed)
        res = astar(grid, grid.start, grid.goal, connectivity=8)
        if res.path is None:
            pytest.skip("unreachable seeded map")
        smoothed = smooth_path(grid, res.path, connectivity=8)
        assert smoothed[0] == res.path[0]
        assert smoothed[-1] == res.path[-1]
        assert path_cost(smoothed) <= path_cost(res.path) + 1e-9
        for p in smoothed:
            assert grid.is_free(p[0], p[1])

    def test_smoothing_open_grid_shortcut(self):
        g = Grid.from_ascii(["S....", ".....", ".....", "....G"])
        res = astar(g, g.start, g.goal, connectivity=8)
        smoothed = smooth_path(g, res.path, connectivity=8)
        assert len(smoothed) <= len(res.path)
        assert path_cost(smoothed) <= path_cost(res.path) + 1e-9

    def test_smoothing_empty_and_singleton(self):
        g = Grid(3, 3)
        assert smooth_path(g, []) == []
        assert smooth_path(g, [(1, 1)]) == [(1, 1)]
