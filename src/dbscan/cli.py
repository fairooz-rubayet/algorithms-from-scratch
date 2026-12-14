"""Command-line interface: ``dbscan``.

Usage:
    dbscan demo
    dbscan run data.csv --eps 0.5 --min-samples 5 [--labels]
"""
from __future__ import annotations

import argparse
import csv
import math
import random
import sys
import time
from typing import List, Optional, Sequence, Tuple

from .clustering import DBSCAN, cluster_stats, dbscan_naive

Point = Tuple[float, float]


def _blobs(seed=1, per=50, centers=((0.0, 0.0), (6.0, 0.0), (3.0, 5.0)), spread=0.6):
    rng = random.Random(seed)
    pts: List[Point] = []
    truth: List[int] = []
    for ci, (cx, cy) in enumerate(centers):
        for _ in range(per):
            pts.append((rng.gauss(cx, spread), rng.gauss(cy, spread)))
            truth.append(ci)
    return pts, truth


def _moons(seed=3, per=60):
    rng = random.Random(seed)
    pts: List[Point] = []
    truth: List[int] = []
    for i in range(per):
        ang = math.pi * i / (per - 1)
        pts.append((2.0 * math.cos(ang) + rng.gauss(0, 0.03),
                    2.0 * math.sin(ang) + rng.gauss(0, 0.03)))
        truth.append(0)
    for i in range(per):
        ang = math.pi + math.pi * i / (per - 1)
        pts.append((2.0 + 2.0 * math.cos(ang) + rng.gauss(0, 0.03),
                    -0.8 + 2.0 * math.sin(ang) + rng.gauss(0, 0.03)))
        truth.append(1)
    return pts, truth


def _ring_and_center(seed=4):
    rng = random.Random(seed)
    pts: List[Point] = []
    truth: List[int] = []
    for i in range(80):
        ang = 2 * math.pi * i / 80
        pts.append((3.0 * math.cos(ang) + rng.gauss(0, 0.05),
                    3.0 * math.sin(ang) + rng.gauss(0, 0.05)))
        truth.append(0)
    for _ in range(25):
        pts.append((rng.gauss(0, 0.25), rng.gauss(0, 0.25)))
        truth.append(1)
    return pts, truth


def _purity_ok(truth, labels, n_clusters):
    """Each true group maps to one dominant label; groups don't share labels.

    Points with truth < 0 (deliberate outliers) are excluded from purity.
    """
    mapping = {}
    used = set()
    for t in sorted(set(truth)):
        if t < 0:
            continue
        labs = [labels[i] for i in range(len(truth)) if truth[i] == t]
        best = max(set(labs), key=labs.count)
        frac = labs.count(best) / len(labs)
        if frac < 0.9 or best in used:
            return False
        mapping[t] = best
        used.add(best)
    return len(mapping) == n_clusters


def _report(name: str, pts, truth, eps, min_samples, expected):
    model = DBSCAN(eps=eps, min_samples=min_samples)
    labels = model.fit_predict(pts)
    naive = dbscan_naive(pts, eps, min_samples)
    agree = labels == naive
    stats = cluster_stats(labels)
    ok = _purity_ok(truth, labels, expected) and stats["n_clusters"] == expected
    print("%-18s clusters=%d sizes=%s noise=%d naive-agrees=%s recovery=%s"
          % (name, stats["n_clusters"], list(stats["clusters"].values()),
             stats["noise"], agree, "OK" if ok else "FAIL"))
    assert agree, "%s: k-d tree labels differ from naive reference" % name
    assert ok, "%s: clustering does not match ground truth" % name


def _demo() -> int:
    print("dbscan demo (k-d tree DBSCAN vs naive reference)")
    print("-" * 78)
    pts, truth = _blobs()
    rng = random.Random(2)
    pts = pts + [(rng.uniform(-3, 9), rng.uniform(-3, 8)) for _ in range(8)]
    truth = truth + [-1] * 8
    _report("blobs+outliers", pts, truth, eps=0.9, min_samples=5, expected=3)

    pts, truth = _moons()
    _report("moons", pts, truth, eps=0.45, min_samples=4, expected=2)

    pts, truth = _ring_and_center()
    _report("ring+center", pts, truth, eps=0.6, min_samples=4, expected=2)
    print("-" * 78)

    big, _ = _blobs(seed=9, per=500, centers=((0, 0), (7, 0), (3, 6), (10, 6)), spread=0.8)
    t0 = time.perf_counter()
    fast = DBSCAN(eps=1.0, min_samples=5).fit_predict(big)
    t_fast = time.perf_counter() - t0
    t0 = time.perf_counter()
    slow = dbscan_naive(big, 1.0, 5)
    t_slow = time.perf_counter() - t0
    assert fast == slow
    print("benchmark: %d points -> %d clusters; kd-tree %.3fs vs naive %.3fs (%.1fx)"
          % (len(big), cluster_stats(fast)["n_clusters"], t_fast, t_slow,
             t_slow / max(t_fast, 1e-9)))
    print("all demo checks passed")
    return 0


def _read_csv(path: str) -> List[Point]:
    pts: List[Point] = []
    with open(path, "r", encoding="utf-8", newline="") as fh:
        for row in csv.reader(fh):
            if not row or all(not c.strip() for c in row):
                continue
            try:
                pts.append((float(row[0]), float(row[1])))
            except ValueError:
                continue  # header row
    return pts


def _run(args) -> int:
    pts = _read_csv(args.data)
    model = DBSCAN(eps=args.eps, min_samples=args.min_samples)
    labels = model.fit_predict(pts)
    stats = cluster_stats(labels)
    print("points=%d clusters=%d noise=%d" % (len(pts), stats["n_clusters"], stats["noise"]))
    for cid, size in stats["clusters"].items():
        print("  cluster %d: %d points" % (cid, size))
    if args.labels:
        for (x, y), lbl in zip(pts, labels):
            print("%.6g,%.6g,%d" % (x, y, lbl))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="dbscan", description="DBSCAN clustering (k-d tree accelerated)")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("demo", help="seeded datasets + speedup benchmark")
    p = sub.add_parser("run", help="cluster a CSV file with x,y columns")
    p.add_argument("data")
    p.add_argument("--eps", type=float, default=0.5)
    p.add_argument("--min-samples", type=int, default=5)
    p.add_argument("--labels", action="store_true", help="print x,y,label per point")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "demo":
        return _demo()
    return _run(args)


if __name__ == "__main__":
    sys.exit(main())
