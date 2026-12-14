"""Hough-transform line-segment detection.

Every edge point votes for the ``(theta, rho)`` lines through it,
where ``rho = x*cos(theta) + y*sin(theta)`` is the distance from
the origin along the line normal.  Collinear points share one
``(theta, rho)`` cell, so true lines appear as accumulator peaks.

Efficiency
----------
* **Gradient-directed voting**: a point carrying a Sobel gradient
  votes only for its normal angle -- 1 vote instead of
  ``theta_bins`` (180x fewer) in exhaustive mode.
* **Probabilistic sampling**: with ``sample_fraction < 1`` a seeded
  random subset of points votes, trading a little peak crispness
  for a proportional speedup; peaks are then verified/segmented
  against the *full* point set.
* Trigonometric tables per theta bin are precomputed once, and the
  accumulator is a flat list -- the inner voting loop is arithmetic
  and list indexing only.
"""
from __future__ import annotations

import math
import random
from typing import List, NamedTuple, Sequence, Tuple


class Segment(NamedTuple):
    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def length(self) -> float:
        return math.hypot(self.x2 - self.x1, self.y2 - self.y1)

    @property
    def angle_deg(self) -> float:
        return math.degrees(math.atan2(self.y2 - self.y1, self.x2 - self.x1)) % 180.0


def _normalize(points):
    xs, ys, normals = [], [], []
    for p in points:
        xs.append(int(p[0]))
        ys.append(int(p[1]))
        if hasattr(p, "gx") and hasattr(p, "gy"):
            normals.append(math.atan2(p.gy, p.gx) % math.pi)
        else:
            normals.append(None)
    return xs, ys, normals


def hough_segments(
    points: Sequence,
    width: int,
    height: int,
    threshold: int = 30,
    min_length: float = 20.0,
    max_gap: float = 3.0,
    theta_bins: int = 180,
    seed: int = 0,
    sample_fraction: float = 1.0,
) -> List[Segment]:
    """Detect line segments from edge points.

    ``points`` yields ``(x, y)`` tuples or gradient-carrying
    ``EdgePoint``\\ s.  ``threshold`` is the minimum accumulator
    votes for a peak; segments shorter than ``min_length`` or
    split by gaps over ``max_gap`` pixels are discarded.
    """
    if not (0.0 < sample_fraction <= 1.0):
        raise ValueError("sample_fraction must be in (0, 1]")
    xs, ys, normals = _normalize(points)
    n = len(xs)
    if n == 0:
        return []

    sample_idx = list(range(n))
    if sample_fraction < 1.0:
        k = max(1, int(sample_fraction * n))
        sample_idx = sorted(random.Random(seed).sample(range(n), min(k, n)))

    diag = int(math.ceil(math.hypot(width, height)))
    rho_bins = 2 * diag + 1
    cos_t = [math.cos((b + 0.5) * math.pi / theta_bins) for b in range(theta_bins)]
    sin_t = [math.sin((b + 0.5) * math.pi / theta_bins) for b in range(theta_bins)]
    acc = [[0] * rho_bins for _ in range(theta_bins)]

    for idx in sample_idx:
        x, y = xs[idx], ys[idx]
        normal = normals[idx]
        if normal is not None:
            b = int(normal / math.pi * theta_bins) % theta_bins
            rho = int(round(x * cos_t[b] + y * sin_t[b])) + diag
            if 0 <= rho < rho_bins:
                acc[b][rho] += 1
        else:
            for b in range(theta_bins):
                rho = int(round(x * cos_t[b] + y * sin_t[b])) + diag
                if 0 <= rho < rho_bins:
                    acc[b][rho] += 1

    peaks = []
    for b in range(theta_bins):
        row = acc[b]
        for r, votes in enumerate(row):
            if votes >= threshold:
                peaks.append((votes, b, r))
    peaks.sort(key=lambda t: (-t[0], t[1], t[2]))

    accepted: List[Tuple[int, int]] = []
    for _votes, b, r in peaks:
        suppressed = False
        for ab, ar in accepted:
            db = abs(b - ab)
            db = min(db, theta_bins - db)
            if db <= 1 and abs(r - ar) <= 1:
                suppressed = True
                break
        if not suppressed:
            accepted.append((b, r))

    segments: List[Segment] = []
    for b, r in accepted:
        theta = (b + 0.5) * math.pi / theta_bins
        rho = float(r - diag)
        c, s = math.cos(theta), math.sin(theta)
        proj = []
        for x, y in zip(xs, ys):
            if abs(x * c + y * s - rho) <= 1.0:
                proj.append(-x * s + y * c)
        if not proj:
            continue
        proj.sort()
        runs = []
        start = prev = proj[0]
        for t in proj[1:]:
            if t - prev > max_gap + 1.0:
                runs.append((start, prev))
                start = t
            prev = t
        runs.append((start, prev))
        for t0, t1 in runs:
            if t1 - t0 >= min_length:
                segments.append(Segment(
                    rho * c - t0 * s, rho * s + t0 * c,
                    rho * c - t1 * s, rho * s + t1 * c,
                ))

    # Segment-level de-duplication: adjacent accumulator bins often
    # describe the same physical line with slightly different (theta,rho).
    def _is_dup(a: Segment, b: Segment) -> bool:
        dang = abs(a.angle_deg - b.angle_deg) % 180.0
        dang = min(dang, 180.0 - dang)
        if dang >= 3.5:
            return False
        mx, my = (a.x1 + a.x2) / 2.0, (a.y1 + a.y2) / 2.0
        dx, dy = b.x2 - b.x1, b.y2 - b.y1
        blen = math.hypot(dx, dy)
        if blen == 0:
            return False
        if abs((mx - b.x1) * dy - (my - b.y1) * dx) / blen >= 1.5:
            return False
        # require overlap along the line direction (collinear but disjoint
        # segments, e.g. dashes of one dashed line, are NOT duplicates)
        ux, uy = dx / blen, dy / blen
        ta0 = (a.x1 - b.x1) * ux + (a.y1 - b.y1) * uy
        ta1 = (a.x2 - b.x1) * ux + (a.y2 - b.y1) * uy
        lo, hi = min(ta0, ta1), max(ta0, ta1)
        overlap = min(hi, blen) - max(lo, 0.0)
        return overlap > 0.5 * min(a.length, blen)

    kept: List[Segment] = []
    for seg in sorted(segments, key=lambda s: -s.length):
        if not any(_is_dup(seg, other) for other in kept):
            kept.append(seg)
    segments = kept

    def sort_key(seg: Segment):
        ang = math.radians(seg.angle_deg)
        normal = (ang + math.pi / 2.0) % math.pi
        rho_n = seg.x1 * math.cos(normal) + seg.y1 * math.sin(normal)
        return (round(normal, 6), round(rho_n, 6), seg.x1, seg.y1)

    segments.sort(key=sort_key)
    return segments
