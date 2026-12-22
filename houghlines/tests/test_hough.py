"""Tests for Hough segment detection on synthetic scenes."""
import math
import random
import time

import pytest

from houghlines import draw_line, edge_pixels, edges_from_image, hough_segments, make_image


def perp_dist(seg, x0, y0, x1, y1):
    mx, my = (seg.x1 + seg.x2) / 2, (seg.y1 + seg.y2) / 2
    dx, dy = x1 - x0, y1 - y0
    return abs((mx - x0) * dy - (my - y0) * dx) / math.hypot(dx, dy)


def angle_diff(a, b):
    d = abs(a % 180.0 - b % 180.0) % 180.0
    return min(d, 180.0 - d)


def matches(seg, truth, dist_tol=2.0, ang_tol=3.0):
    (x0, y0), (x1, y1) = truth
    truth_ang = math.degrees(math.atan2(y1 - y0, x1 - x0)) % 180.0
    return (perp_dist(seg, x0, y0, x1, y1) < dist_tol
            and angle_diff(seg.angle_deg, truth_ang) < ang_tol)


def scene(width, height, lines):
    grid = make_image(width, height)
    for (x0, y0), (x1, y1) in lines:
        draw_line(grid, x0, y0, x1, y1)
    return edge_pixels(grid)


class TestSingleLines:
    def test_horizontal(self):
        pts = scene(120, 80, [((10, 20), (100, 20))])
        segs = hough_segments(pts, 120, 80, threshold=25, min_length=20)
        assert len(segs) == 1
        assert matches(segs[0], ((10, 20), (100, 20)))
        assert segs[0].length >= 80

    def test_vertical(self):
        pts = scene(120, 80, [((60, 10), (60, 70))])
        segs = hough_segments(pts, 120, 80, threshold=25, min_length=20)
        assert len(segs) == 1
        assert matches(segs[0], ((60, 10), (60, 70)))

    def test_diagonal_45(self):
        pts = scene(120, 80, [((10, 70), (90, 10))])
        segs = hough_segments(pts, 120, 80, threshold=25, min_length=20)
        assert len(segs) >= 1
        assert any(matches(s, ((10, 70), (90, 10))) for s in segs)

    def test_slope_line(self):
        pts = scene(120, 80, [((20, 15), (70, 55))])
        segs = hough_segments(pts, 120, 80, threshold=20, min_length=15)
        assert any(matches(s, ((20, 15), (70, 55))) for s in segs)


class TestMultipleLines:
    def test_crossing_lines(self):
        truth = [((10, 40), (110, 40)), ((60, 10), (60, 70))]
        pts = scene(120, 80, truth)
        segs = hough_segments(pts, 120, 80, threshold=25, min_length=20)
        assert len(segs) == 2
        for t in truth:
            assert any(matches(s, t) for s in segs)

    def test_three_parallel_lines(self):
        truth = [((10, 15), (100, 15)), ((10, 30), (100, 30)), ((10, 45), (100, 45))]
        pts = scene(120, 80, truth)
        segs = hough_segments(pts, 120, 80, threshold=25, min_length=20)
        assert len(segs) == 3
        for t in truth:
            assert any(matches(s, t) for s in segs)


class TestRejection:
    def test_blank_image(self):
        assert hough_segments([], 100, 100, threshold=10) == []

    def test_random_noise_few_detections(self):
        rng = random.Random(0)
        pts = set()
        while len(pts) < 1500:
            pts.add((rng.randrange(100), rng.randrange(100)))
        segs = hough_segments(sorted(pts), 100, 100, threshold=40, min_length=20)
        assert len(segs) <= 2

    def test_min_length_too_big(self):
        pts = scene(120, 80, [((10, 20), (100, 20))])
        assert hough_segments(pts, 120, 80, threshold=25, min_length=500) == []


class TestGapHandling:
    def _dashed(self):
        grid = make_image(120, 80)
        for x0, x1 in [(10, 30), (45, 65), (80, 100)]:
            draw_line(grid, x0, 20, x1, 20)
        return edge_pixels(grid)

    def test_small_max_gap_splits(self):
        segs = hough_segments(self._dashed(), 120, 80, threshold=15,
                              min_length=15, max_gap=2)
        assert len(segs) == 3

    def test_large_max_gap_merges(self):
        segs = hough_segments(self._dashed(), 120, 80, threshold=15,
                              min_length=15, max_gap=20)
        assert len(segs) == 1
        assert segs[0].length >= 85


class TestGradientDirected:
    def test_vertical_step_edge(self):
        gray = [[0 if x < 30 else 255 for x in range(60)] for _ in range(40)]
        pts = edges_from_image(gray, threshold=500)
        segs = hough_segments(pts, 60, 40, threshold=20, min_length=20)
        assert len(segs) == 1
        assert angle_diff(segs[0].angle_deg, 90.0) < 3.0

    def test_horizontal_step_edge(self):
        gray = [[0 if y < 20 else 255 for _ in range(80)] for y in range(40)]
        pts = edges_from_image(gray, threshold=500)
        segs = hough_segments(pts, 80, 40, threshold=20, min_length=20)
        assert len(segs) == 1
        assert angle_diff(segs[0].angle_deg, 0.0) < 3.0


class TestProbabilistic:
    def test_seeded_determinism(self):
        pts = scene(120, 80, [((10, 20), (100, 20)), ((90, 10), (90, 70))])
        a = hough_segments(pts, 120, 80, threshold=10, min_length=20,
                           seed=5, sample_fraction=0.3)
        b = hough_segments(pts, 120, 80, threshold=10, min_length=20,
                           seed=5, sample_fraction=0.3)
        assert a == b

    def test_probabilistic_matches_exhaustive(self):
        truth = [((10, 20), (100, 20)), ((90, 10), (90, 70))]
        pts = scene(120, 80, truth)
        full = hough_segments(pts, 120, 80, threshold=25, min_length=20)
        assert len(full) == 2
        prob = hough_segments(pts, 120, 80, threshold=10, min_length=20,
                              seed=1, sample_fraction=0.35)
        for t in truth:
            assert any(matches(s, t) for s in prob)

    def test_invalid_sample_fraction(self):
        with pytest.raises(ValueError):
            hough_segments([(1, 1)], 10, 10, sample_fraction=0.0)
        with pytest.raises(ValueError):
            hough_segments([(1, 1)], 10, 10, sample_fraction=1.5)


class TestPerformance:
    def test_400x400_exhaustive(self):
        lines = [((20, 50), (380, 50)), ((50, 20), (50, 380)),
                 ((30, 350), (370, 60)), ((100, 200), (350, 200))]
        pts = scene(400, 400, lines)
        t0 = time.perf_counter()
        segs = hough_segments(pts, 400, 400, threshold=60, min_length=40, max_gap=4)
        elapsed = time.perf_counter() - t0
        assert elapsed < 5.0
        assert len(segs) >= 4
