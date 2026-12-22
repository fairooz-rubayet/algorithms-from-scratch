"""Tests for astargrid.grid: parsing, neighbours, rendering."""
import pytest

from astargrid import Grid, random_grid


class TestFromAscii:
    def test_parses_dimensions_and_markers(self):
        g = Grid.from_ascii(["S..", ".#.", "..G"])
        assert (g.width, g.height) == (3, 3)
        assert g.start == (0, 0)
        assert g.goal == (2, 2)
        assert not g.is_free(1, 1)
        assert g.is_free(0, 0)

    def test_ragged_rows_rejected(self):
        with pytest.raises(ValueError):
            Grid.from_ascii(["S..", ".G"])

    def test_missing_markers_rejected(self):
        with pytest.raises(ValueError):
            Grid.from_ascii(["...", ".#."])
        with pytest.raises(ValueError):
            Grid.from_ascii(["S..", "..."])

    def test_duplicate_markers_rejected(self):
        with pytest.raises(ValueError):
            Grid.from_ascii(["S.S", "..G"])
        with pytest.raises(ValueError):
            Grid.from_ascii(["S..", "G.G"])

    def test_invalid_character_rejected(self):
        with pytest.raises(ValueError):
            Grid.from_ascii(["S.x", "..G"])

    def test_blank_lines_ignored(self):
        g = Grid.from_ascii(["", "S.", ".G", ""])
        assert (g.width, g.height) == (2, 2)

    def test_empty_map_rejected(self):
        with pytest.raises(ValueError):
            Grid.from_ascii([])


class TestNeighbors:
    def test_4connectivity_orthogonal_only(self):
        g = Grid(3, 3)
        got = {(x, y) for x, y, _ in g.neighbors(1, 1, connectivity=4)}
        assert got == {(0, 1), (2, 1), (1, 0), (1, 2)}

    def test_8connectivity_includes_diagonals(self):
        g = Grid(3, 3)
        got = {(x, y): c for x, y, c in g.neighbors(1, 1, connectivity=8)}
        assert len(got) == 8
        assert got[(2, 2)] == pytest.approx(2 ** 0.5)
        assert got[(1, 0)] == 1.0

    def test_no_corner_cutting(self):
        # (1,1) blocked and (2,1) blocked: diagonal (2,0)->(3,1) would cut.
        blocked = [False] * 16
        blocked[1 * 4 + 1] = True
        blocked[1 * 4 + 2] = True
        g = Grid(4, 4, blocked)
        got = {(x, y) for x, y, _ in g.neighbors(2, 0, connectivity=8)}
        assert (3, 1) not in got

    def test_diagonal_allowed_when_corners_free(self):
        g = Grid(4, 4)
        got = {(x, y) for x, y, _ in g.neighbors(2, 0, connectivity=8)}
        assert (3, 1) in got

    def test_invalid_connectivity_rejected(self):
        g = Grid(2, 2)
        with pytest.raises(ValueError):
            g.neighbors(0, 0, connectivity=6)


class TestRandomGrid:
    def test_seeded_determinism(self):
        a = random_grid(20, 20, density=0.3, seed=42)
        b = random_grid(20, 20, density=0.3, seed=42)
        assert a.blocked == b.blocked

    def test_density_roughly_matches(self):
        g = random_grid(100, 100, density=0.30, seed=1)
        frac = sum(g.blocked) / len(g.blocked)
        assert 0.24 < frac < 0.36

    def test_start_goal_always_free(self):
        g = random_grid(10, 10, density=1.0, seed=3)
        assert g.is_free(0, 0)
        assert g.is_free(9, 9)

    def test_zero_density_all_free(self):
        g = random_grid(5, 5, density=0.0, seed=3)
        assert not any(g.blocked)

    def test_bad_density_rejected(self):
        with pytest.raises(ValueError):
            random_grid(5, 5, density=1.5)


class TestRender:
    def test_render_overlay(self):
        g = Grid.from_ascii(["S.", ".G"])
        out = g.render([(0, 0), (1, 0), (1, 1)])
        lines = out.splitlines()
        assert lines[0] == "S*"
        assert lines[1] == ".G"

    def test_render_shows_obstacles(self):
        g = Grid.from_ascii(["S#.", "..G"])
        assert "#" in g.render()
