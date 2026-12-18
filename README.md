<p align="center">
  <img src="assets/banner.svg" alt="Crimson moon rising over a neon Neo-Tokyo skyline" width="100%">
</p>

<h1 align="center">🌃 dbscan</h1>

<p align="center">
  <a href="https://github.com/fairooz-rubayet/dbscan/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/fairooz-rubayet/dbscan/actions/workflows/ci.yml/badge.svg"></a>
  <a href="https://www.python.org/downloads/"><img alt="Python 3.9+" src="https://img.shields.io/badge/python-3.9%2B-ff2a4d?labelColor=160a2e"></a>
  <a href="LICENSE"><img alt="License: MIT" src="https://img.shields.io/badge/license-MIT-ff2a95?labelColor=160a2e"></a>
</p>

<p align="center"><sub>🌕 crimson moon protocol · neo-tokyo division 🌃</sub></p>

**DBSCAN density-based clustering accelerated with a balanced k-d tree** —
core/border/noise labelling that finds arbitrarily shaped clusters, with a
brute-force reference implementation kept for label-for-label cross-checks.
Pure Python, zero runtime dependencies.

## Quick start

```bash
git clone https://github.com/fairooz-rubayet/dbscan.git
cd dbscan
pip install -e ".[test]"   # plain `pip install -e .` skips the test deps
```

```python
from dbscan import DBSCAN, cluster_stats

points = [(0.0, 0.0), (0.1, 0.0), (0.0, 0.1),   # cluster A
          (5.0, 5.0), (5.1, 5.0), (5.0, 5.1),   # cluster B
          (9.0, 0.0)]                           # noise
model = DBSCAN(eps=0.5, min_samples=3).fit(points)
print(model.labels_)                            # [0, 0, 0, 1, 1, 1, -1]
print(cluster_stats(model.labels_))             # {'clusters': {0: 3, 1: 3}, 'noise': 1, ...}
```

Command line:

```bash
dbscan demo                                   # seeded datasets + benchmark
dbscan run data.csv --eps 0.5 --min-samples 5 # cluster an x,y CSV
dbscan run data.csv --labels                  # also print x,y,label per point
```

## How it works

```
points ──▶ balanced k-d tree ──▶ eps-neighbourhood queries ──▶ BFS expansion
                                                                │ core/border/noise
                                                                ▼
                                                      labels (-1 = noise)
```

1. **Core points** have at least `min_samples` points (themselves
   included) within `eps`; clusters grow breadth-first from cores,
   reached non-core points become border points, the rest is noise.
2. **k-d tree** — points are stored in a median-split balanced tree.
   A radius query descends the near child always and the far child
   only when the splitting plane is within `eps`, visiting roughly
   O(log n + hits) nodes instead of scanning all n points.
3. **Core mask** uses an early-exit threshold count
   (`exists_at_least`): stop as soon as `min_samples` neighbours are
   found instead of enumerating the whole neighbourhood.

### Why the k-d tree?

Naive DBSCAN answers O(n) region queries by scanning all points each
time: O(n²). With the tree, expected cost drops to about O(n log n)
in low dimensions. Measured on the demo benchmark (2,000 seeded
points, 4 clusters): **0.66 s with the k-d tree vs 4.0 s naive
(6.0×)** — and the labels are identical, verified in both the demo
and the test suite. (Wall times are machine-dependent; the label
agreement is exact.)

## Demo results

```
blobs+outliers     clusters=3 sizes=[50, 51, 50] noise=7 naive-agrees=True recovery=OK
moons              clusters=2 sizes=[60, 60] noise=0 naive-agrees=True recovery=OK
ring+center        clusters=2 sizes=[80, 25] noise=0 naive-agrees=True recovery=OK
------------------------------------------------------------------------------
benchmark: 2000 points -> 4 clusters; kd-tree 0.664s vs naive 4.001s (6.0x)
all demo checks passed
```

* **moons** — two interleaved arcs that centroid methods merge but
  density connects correctly into two clusters.
* **ring+center** — a hollow ring separates cleanly from its centre.

## Package layout

```
src/dbscan/
├── kdtree.py       # balanced k-d tree, radius queries, threshold counts
├── clustering.py   # DBSCAN + naive reference + cluster statistics
└── cli.py          # `dbscan demo` / `dbscan run`
```

## Testing

```bash
pip install -e ".[test]"
pytest
```

**62 tests** cover: k-d tree radius queries vs brute force (2D/3D,
boundary points, duplicates, empty/singleton trees), ground-truth
recovery on blobs/moons/ring shapes, outlier-as-noise, parameter
edges (eps→0, eps huge, min_samples=1), exact label equivalence with
the naive O(n²) reference on 20 seeded datasets, determinism, the
core-sample mask, CLI behaviour, and a 10,000-point performance case.

## License

[MIT](LICENSE)
