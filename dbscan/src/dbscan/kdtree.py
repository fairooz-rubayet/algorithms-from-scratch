"""Balanced k-d tree with Euclidean radius queries.

The tree is built by recursively splitting on the median coordinate
(axis cycles with depth), giving height O(log n).  A radius query
visits the near child always and the far child only when the splitting
plane is within ``eps`` of the query point -- expected O(log n + k)
for k hits in low dimensions, versus O(n) for a brute-force scan.

Efficiency
----------
Balance guarantees worst-case height O(log n) (no degenerate trees
from sorted input).  Median selection uses :func:`sorted` per level,
so build cost is O(n log n) overall; for the data sizes here that is
far cheaper than the O(n^2) all-pairs scan it replaces in DBSCAN
region queries.
"""
from __future__ import annotations

import math
from typing import List, Optional, Sequence, Tuple

Point = Tuple[float, ...]


class _Node:
    __slots__ = ("index", "axis", "left", "right")

    def __init__(self, index: int, axis: int) -> None:
        self.index = index
        self.axis = axis
        self.left: Optional["_Node"] = None
        self.right: Optional["_Node"] = None


class KDTree:
    """Balanced k-d tree over a fixed point set.

    Nodes store indices into the original point list, so query results
    are original indices (sorted ascending for determinism).
    """

    def __init__(self, points: Sequence[Sequence[float]]) -> None:
        self.points: List[Point] = [tuple(float(v) for v in p) for p in points]
        self.dim = len(self.points[0]) if self.points else 0
        for p in self.points:
            if len(p) != self.dim:
                raise ValueError("all points must have the same dimension")
        self._root = self._build(list(range(len(self.points))), depth=0)

    def _build(self, indices: List[int], depth: int) -> Optional[_Node]:
        if not indices:
            return None
        axis = depth % self.dim if self.dim else 0
        indices.sort(key=lambda i: self.points[i][axis])
        mid = len(indices) // 2
        node = _Node(indices[mid], axis)
        node.left = self._build(indices[:mid], depth + 1)
        node.right = self._build(indices[mid + 1:], depth + 1)
        return node

    def __len__(self) -> int:
        return len(self.points)

    def radius_query(self, point: Sequence[float], eps: float) -> List[int]:
        """Sorted indices of points with Euclidean distance <= eps."""
        if eps < 0:
            raise ValueError("eps must be non-negative")
        if self._root is None:
            return []
        q = tuple(float(v) for v in point)
        if len(q) != self.dim:
            raise ValueError("query point dimension mismatch")
        out: List[int] = []
        self._query(self._root, q, eps, out)
        out.sort()
        return out

    def exists_at_least(self, point: Sequence[float], eps: float, k: int) -> bool:
        """True when at least ``k`` points lie within ``eps`` (early exit).

        Cheaper than :meth:`radius_query` when only a threshold count
        matters (e.g. DBSCAN core-point tests): the search stops as
        soon as ``k`` hits are found.
        """
        if self._root is None:
            return False
        q = tuple(float(v) for v in point)
        counter = [0]
        return self._exists(self._root, q, eps, k, counter)

    def _exists(self, node: _Node, q: Point, eps: float, k: int, counter: List[int]) -> bool:
        p = self.points[node.index]
        dist = math.sqrt(sum((a - b) ** 2 for a, b in zip(p, q)))
        if dist <= eps:
            counter[0] += 1
            if counter[0] >= k:
                return True
        diff = q[node.axis] - p[node.axis]
        near, far = (node.left, node.right) if diff <= 0 else (node.right, node.left)
        if near is not None and self._exists(near, q, eps, k, counter):
            return True
        if far is not None and abs(diff) <= eps:
            return self._exists(far, q, eps, k, counter)
        return False

    def _query(self, node: _Node, q: Point, eps: float, out: List[int]) -> None:
        p = self.points[node.index]
        dist = math.sqrt(sum((a - b) ** 2 for a, b in zip(p, q)))
        if dist <= eps:
            out.append(node.index)
        diff = q[node.axis] - p[node.axis]
        near, far = (node.left, node.right) if diff <= 0 else (node.right, node.left)
        if near is not None:
            self._query(near, q, eps, out)
        if far is not None and abs(diff) <= eps:
            self._query(far, q, eps, out)
