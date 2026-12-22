"""dbscan: density-based clustering accelerated with a k-d tree.

Quick start::

    from dbscan import DBSCAN

    points = [(0.0, 0.0), (0.1, 0.0), (0.0, 0.1),          # cluster A
              (5.0, 5.0), (5.1, 5.0), (5.0, 5.1),          # cluster B
              (9.0, 0.0)]                                  # noise
    labels = DBSCAN(eps=0.5, min_samples=3).fit_predict(points)
    # [0, 0, 0, 1, 1, 1, -1]
"""
from .clustering import DBSCAN, cluster_stats, dbscan_naive
from .kdtree import KDTree

__version__ = "0.1.0"

__all__ = [
    "DBSCAN",
    "KDTree",
    "dbscan_naive",
    "cluster_stats",
    "__version__",
]
