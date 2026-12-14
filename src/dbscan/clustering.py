"""DBSCAN density-based clustering (Ester et al., 1996).

Semantics: a point is a **core** point when at least ``min_samples``
points (itself included) lie within ``eps``.  Clusters grow by
breadth-first expansion from core points; non-core points reached by
expansion are **border** points; everything else is **noise**
(label ``-1``).  Label assignment is deterministic: cluster ids are
 handed out in the order core points are first met scanning the input.

Efficiency: region queries -- O(n) of them -- are answered by a
balanced k-d tree (:class:`~dbscan.kdtree.KDTree`) instead of an
O(n) scan each, taking expected total time from O(n^2) to roughly
O(n log n) in low dimensions.  :func:`dbscan_naive` keeps the O(n^2)
reference implementation so tests and the demo can prove the two
agree label-for-label.
"""
from __future__ import annotations

import math
from collections import deque
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from .kdtree import KDTree

Point = Tuple[float, ...]
RegionQuery = Callable[[int], List[int]]


def _euclidean(a: Point, b: Point) -> float:
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


def _run_dbscan(n: int, min_samples: int, region_query: RegionQuery) -> List[int]:
    labels: List[Optional[int]] = [None] * n
    cluster_id = 0
    for i in range(n):
        if labels[i] is not None:
            continue
        neighbors = region_query(i)
        if len(neighbors) < min_samples:
            labels[i] = -1  # provisional noise; may become border later
            continue
        # expand a new cluster
        labels[i] = cluster_id
        queue = deque(neighbors)
        queued = set(neighbors)
        while queue:
            j = queue.popleft()
            if labels[j] == -1:
                labels[j] = cluster_id  # border point rescued from noise
            if labels[j] is not None:
                continue
            labels[j] = cluster_id
            sub = region_query(j)
            if len(sub) >= min_samples:  # j is core: absorb its neighbours
                for k in sub:
                    if labels[k] is None or (labels[k] == -1 and k not in queued):
                        queue.append(k)
                        queued.add(k)
        cluster_id += 1
    return [int(lbl) for lbl in labels]  # type: ignore[arg-type]


class DBSCAN:
    """DBSCAN with k-d-tree-accelerated region queries.

    Parameters:
        eps: neighbourhood radius (Euclidean).
        min_samples: minimum points (including self) for a core point.
        use_kdtree: use the k-d tree when True (default); fall back to
            brute force for tiny inputs or when set False.

    After :meth:`fit`, ``labels_`` holds the cluster per point
    (``-1`` = noise) and ``core_sample_mask_`` marks core points.
    """

    def __init__(self, eps: float = 0.5, min_samples: int = 5, use_kdtree: bool = True) -> None:
        if eps < 0:
            raise ValueError("eps must be non-negative")
        if min_samples < 1:
            raise ValueError("min_samples must be at least 1")
        self.eps = eps
        self.min_samples = min_samples
        self.use_kdtree = use_kdtree
        self.labels_: List[int] = []
        self.core_sample_mask_: List[bool] = []

    def fit(self, points: Sequence[Sequence[float]]) -> "DBSCAN":
        pts: List[Point] = [tuple(float(v) for v in p) for p in points]
        n = len(pts)
        self.labels_ = []
        self.core_sample_mask_ = [False] * n
        if n == 0:
            return self

        if self.use_kdtree and n >= 32:
            tree = KDTree(pts)

            def region_query(i: int) -> List[int]:
                return tree.radius_query(pts[i], self.eps)

            self.labels_ = _run_dbscan(n, self.min_samples, region_query)
            # early-exit threshold counts: much cheaper than full queries
            self.core_sample_mask_ = [
                tree.exists_at_least(pts[i], self.eps, self.min_samples)
                for i in range(n)
            ]
            return self

        def region_query(i: int) -> List[int]:
            return [j for j in range(n) if _euclidean(pts[i], pts[j]) <= self.eps]

        self.labels_ = _run_dbscan(n, self.min_samples, region_query)
        self.core_sample_mask_ = [
            len(region_query(i)) >= self.min_samples for i in range(n)
        ]
        return self

    def fit_predict(self, points: Sequence[Sequence[float]]) -> List[int]:
        return self.fit(points).labels_


def dbscan_naive(
    points: Sequence[Sequence[float]], eps: float, min_samples: int
) -> List[int]:
    """O(n^2) reference DBSCAN (brute-force region queries)."""
    pts: List[Point] = [tuple(float(v) for v in p) for p in points]
    n = len(pts)
    if n == 0:
        return []

    def region_query(i: int) -> List[int]:
        return [j for j in range(n) if _euclidean(pts[i], pts[j]) <= eps]

    return _run_dbscan(n, min_samples, region_query)


def cluster_stats(labels: Sequence[int]) -> Dict[str, object]:
    """Summarise a labelling: map cluster id -> size, plus noise count."""
    sizes: Dict[int, int] = {}
    noise = 0
    for lbl in labels:
        if lbl == -1:
            noise += 1
        else:
            sizes[lbl] = sizes.get(lbl, 0) + 1
    return {"clusters": dict(sorted(sizes.items())), "noise": noise, "n_clusters": len(sizes)}
