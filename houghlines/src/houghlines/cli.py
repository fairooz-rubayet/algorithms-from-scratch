"""Command-line interface: ``houghlines``.

Usage:
    houghlines demo
    houghlines image.pgm|map.txt [--threshold N] [--min-length PX]
                                 [--max-gap PX] [--sample 0.35] [--ascii]
"""
from __future__ import annotations

import argparse
import math
import random
import sys
import time
from typing import List, Optional, Sequence, Tuple

from .gradients import edges_from_image
from .hough import Segment, hough_segments
from .image import binary_from_ascii, draw_line, edge_pixels, load_pgm, make_image

Line = Tuple[Tuple[int, int], Tuple[int, int]]


def _seg_matches(seg: Segment, truth: Line) -> bool:
    (x0, y0), (x1, y1) = truth
    mx, my = (seg.x1 + seg.x2) / 2.0, (seg.y1 + seg.y2) / 2.0
    dx, dy = x1 - x0, y1 - y0
    length = math.hypot(dx, dy)
    if length == 0:
        return False
    dist = abs((mx - x0) * dy - (my - y0) * dx) / length
    ang_truth = math.degrees(math.atan2(dy, dx)) % 180.0
    dang = abs(seg.angle_deg - ang_truth)
    dang = min(dang, 180.0 - dang)
    return dist < 2.0 and dang < 3.0


def _score(segments, truth_lines):
    matched = sum(1 for s in segments if any(_seg_matches(s, t) for t in truth_lines))
    precision = matched / len(segments) if segments else 0.0
    covered = sum(1 for t in truth_lines if any(_seg_matches(s, t) for s in segments))
    recall = covered / len(truth_lines) if truth_lines else 0.0
    return precision, recall


def _fmt(seg: Segment) -> str:
    return "(%.1f,%.1f)->(%.1f,%.1f) len=%.1f angle=%.1fdeg" % (
        seg.x1, seg.y1, seg.x2, seg.y2, seg.length, seg.angle_deg)


def _demo() -> int:
    print("houghlines demo")
    print("-" * 72)
    width, height = 120, 80
    truth: List[Line] = [((10, 20), (100, 20)), ((90, 10), (90, 70)), ((15, 65), (70, 25))]
    grid = make_image(width, height)
    for (x0, y0), (x1, y1) in truth:
        draw_line(grid, x0, y0, x1, y1)
    pts = edge_pixels(grid)

    segs = hough_segments(pts, width, height, threshold=25, min_length=20, max_gap=3)
    prec, rec = _score(segs, truth)
    print("binary scene (exhaustive voting): %d segments, precision=%.2f recall=%.2f"
          % (len(segs), prec, rec))
    for s in segs:
        print("  " + _fmt(s))
    assert rec == 1.0 and prec == 1.0

    segs_p = hough_segments(pts, width, height, threshold=10, min_length=20,
                            max_gap=3, seed=1, sample_fraction=0.35)
    prec_p, rec_p = _score(segs_p, truth)
    print("binary scene (probabilistic, sample=0.35): %d segments, precision=%.2f recall=%.2f"
          % (len(segs_p), prec_p, rec_p))
    assert rec_p == 1.0

    # gradient-directed voting on a step edge
    gray = [[0 if x < 30 else 255 for x in range(60)] for _ in range(40)]
    epts = edges_from_image(gray, threshold=500)
    vsegs = hough_segments(epts, 60, 40, threshold=20, min_length=20, max_gap=3)
    print("gradient step edge: %d segment(s)" % len(vsegs))
    for s in vsegs:
        print("  " + _fmt(s))
    assert len(vsegs) == 1 and abs(vsegs[0].angle_deg - 90.0) < 3.0

    print("-" * 72)
    big_grid = make_image(400, 400)
    big_truth: List[Line] = [((20, 50), (380, 50)), ((50, 20), (50, 380)),
                             ((30, 350), (370, 60)), ((100, 200), (350, 200)),
                             ((200, 30), (200, 370))]
    for (x0, y0), (x1, y1) in big_truth:
        draw_line(big_grid, x0, y0, x1, y1)
    big_pts = edge_pixels(big_grid)
    t0 = time.perf_counter()
    full = hough_segments(big_pts, 400, 400, threshold=60, min_length=40, max_gap=4)
    t_full = time.perf_counter() - t0
    t0 = time.perf_counter()
    sampled = hough_segments(big_pts, 400, 400, threshold=8, min_length=40,
                             max_gap=4, seed=2, sample_fraction=0.1)
    t_samp = time.perf_counter() - t0
    print("benchmark 400x400 (%d edge px): exhaustive %.2fs -> %d segments; "
          "sampled(0.1) %.2fs -> %d segments"
          % (len(big_pts), t_full, len(full), t_samp, len(sampled)))
    print("all demo checks passed")
    return 0


def _load_points(path: str):
    if path.lower().endswith(".pgm"):
        gray = load_pgm(path)
        height = len(gray)
        width = len(gray[0]) if height else 0
        pts = [(x, y) for y in range(height) for x in range(width) if gray[y][x] >= 128]
        return pts, width, height, path
    with open(path, "r", encoding="utf-8") as fh:
        grid = binary_from_ascii(fh.read().splitlines())
    height = len(grid)
    width = len(grid[0]) if height else 0
    return edge_pixels(grid), width, height, path


def _run(args) -> int:
    pts, width, height, _p = _load_points(args.image)
    segs = hough_segments(
        pts, width, height,
        threshold=args.threshold, min_length=args.min_length, max_gap=args.max_gap,
        seed=args.seed, sample_fraction=args.sample,
    )
    print("%s: %dx%d, %d edge pixels -> %d segments"
          % (args.image, width, height, len(pts), len(segs)))
    for s in segs:
        print("  " + _fmt(s))
    if args.ascii:
        grid = make_image(width, height)
        for x, y in pts:
            grid[y][x] = 1
        overlay = [row[:] for row in grid]
        for s in segs:
            draw_line(overlay, round(s.x1), round(s.y1), round(s.x2), round(s.y2), value=2)
        for row in overlay:
            print("".join("*" if v == 2 else ("#" if v else ".") for v in row))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="houghlines", description="Probabilistic Hough line detection")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("demo", help="ground-truth scenes + benchmark")
    p = sub.add_parser("detect", help="detect segments in a PGM/binary image")
    p.add_argument("image")
    p.add_argument("--threshold", type=int, default=30)
    p.add_argument("--min-length", type=float, default=20.0)
    p.add_argument("--max-gap", type=float, default=3.0)
    p.add_argument("--sample", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--ascii", action="store_true", help="print ASCII overlay")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "demo":
        return _demo()
    return _run(args)


if __name__ == "__main__":
    sys.exit(main())
