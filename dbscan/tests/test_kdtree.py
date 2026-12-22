"""Tests for the k-d tree radius query (vs brute force)."""
import math
import random

import pytest

from dbscan import KDTree


def brute(points, q, eps):
    return sorted(
        i for i, p in enumerate(points)
        if math.sqrt(sum((a - b) ** 2 for a, b in zip(p, q))) <= eps
    )


class TestRadiusQuery:
    @pytest.mark.parametrize("seed", range(10))
    def test_matches_brute_force_2d(self, seed):
        rng = random.Random(seed)
        pts = [(rng.uniform(-5, 5), rng.uniform(-5, 5)) for _ in range(60)]
        tree = KDTree(pts)
        for _ in range(5):
            q = (rng.uniform(-5, 5), rng.uniform(-5, 5))
            eps = rng.uniform(0.1, 3.0)
            assert tree.radius_query(q, eps) == brute(pts, q, eps)

    @pytest.mark.parametrize("seed", range(5))
    def test_matches_brute_force_3d(self, seed):
        rng = random.Random(100 + seed)
        pts = [tuple(rng.uniform(-2, 2) for _ in range(3)) for _ in range(50)]
        tree = KDTree(pts)
        q = (rng.uniform(-2, 2), rng.uniform(-2, 2), rng.uniform(-2, 2))
        assert tree.radius_query(q, 1.3) == brute(pts, q, 1.3)

    def test_boundary_point_included(self):
        pts = [(0.0, 0.0), (1.0, 0.0), (2.0, 0.0)]
        tree = KDTree(pts)
        assert tree.radius_query((0.0, 0.0), 1.0) == [0, 1]

    def test_duplicate_points_all_found(self):
        pts = [(1.0, 1.0)] * 5 + [(9.0, 9.0)]
        tree = KDTree(pts)
        assert tree.radius_query((1.0, 1.0), 0.0) == [0, 1, 2, 3, 4]

    def test_results_sorted_and_unique(self):
        rng = random.Random(3)
        pts = [(rng.uniform(0, 3), rng.uniform(0, 3)) for _ in range(40)]
        got = KDTree(pts).radius_query((1.5, 1.5), 2.0)
        assert got == sorted(set(got))

    def test_empty_tree(self):
        assert KDTree([]).radius_query((0.0, 0.0), 1.0) == []

    def test_single_point(self):
        tree = KDTree([(1.0, 2.0)])
        assert tree.radius_query((1.0, 2.0), 0.5) == [0]
        assert tree.radius_query((5.0, 5.0), 0.5) == []

    def test_negative_eps_rejected(self):
        with pytest.raises(ValueError):
            KDTree([(0.0, 0.0)]).radius_query((0.0, 0.0), -1.0)

    def test_dimension_mismatch_rejected(self):
        with pytest.raises(ValueError):
            KDTree([(0.0, 0.0), (1.0,)] )

    def test_query_dimension_mismatch_rejected(self):
        with pytest.raises(ValueError):
            KDTree([(0.0, 0.0)]).radius_query((0.0,), 1.0)
