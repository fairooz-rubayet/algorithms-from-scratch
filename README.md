<p align="center">
  <img src="assets/banner.svg" alt="Crimson moon rising over a neon Neo-Tokyo skyline" width="100%">
</p>

<h1 align="center">🌃 houghlines</h1>

<p align="center">
  <a href="https://github.com/fairooz-rubayet/houghlines/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/fairooz-rubayet/houghlines/actions/workflows/ci.yml/badge.svg"></a>
  <a href="https://www.python.org/downloads/"><img alt="Python 3.9+" src="https://img.shields.io/badge/python-3.9%2B-ff2a4d?labelColor=160a2e"></a>
  <a href="LICENSE"><img alt="License: MIT" src="https://img.shields.io/badge/license-MIT-ff2a95?labelColor=160a2e"></a>
</p>

<p align="center"><sub>🌕 crimson moon protocol · neo-tokyo division 🌃</sub></p>

**Probabilistic Hough line-segment detection** — gradient-directed and
random-sample voting in `(θ, ρ)` space, peak extraction with non-maximum
suppression, and gap-aware segment linking. Dependency-free Python (no
OpenCV/numpy): images are plain lists, PGM/ASCII I/O included.

## Quick start

```bash
git clone https://github.com/fairooz-rubayet/houghlines.git
cd houghlines
pip install -e ".[test]"   # plain `pip install -e .` skips the test deps
```

```python
from houghlines import hough_segments
from houghlines.image import draw_line, edge_pixels, make_image

grid = make_image(120, 80)
draw_line(grid, 10, 20, 100, 20)                 # ground-truth line
segs = hough_segments(edge_pixels(grid), 120, 80, threshold=25, min_length=20)
print(segs[0].length)                            # ~90
```

Command line:

```bash
houghlines demo                                  # ground-truth scenes + benchmark
houghlines detect scene.pgm --threshold 30 --min-length 20 [--ascii]
houghlines detect map.txt --sample 0.35 --seed 1 # probabilistic mode
```

## How it works

```
edge points ──▶ vote (θ,ρ) accumulator ──▶ peak NMS ──▶ project support
                     ▲                              points on line, split
        gradient θ ──┘  (1 vote)                    at gaps > max_gap
        or all θ bins (180 votes)                   ──▶ segments ≥ min_length
```

1. **Voting** — each edge point votes for lines `ρ = x·cosθ + y·sinθ`.
   Points carrying a Sobel gradient vote only for their normal angle
   (1 vote instead of 180); plain binary points vote all θ bins.
2. **Probabilistic sampling** — `sample_fraction < 1` votes a seeded
   random subset (deterministic per seed); peaks are still segmented
   against the full point set.
3. **Peaks** — accumulator cells above `threshold`, non-maximum
   suppressed in (θ, ρ); a segment-level de-duplication then removes
   adjacent-bin re-descriptions of one physical line (requiring real
   overlap along the line, so collinear dashes stay separate).
4. **Linking** — supporting points are projected onto the line,
   sorted, and split into runs at gaps > `max_gap`; runs shorter
   than `min_length` are discarded.

### Efficiency

Precomputed per-bin trig tables and a flat accumulator keep the inner
loop to arithmetic + indexing. On the demo's 400×400 scene (1,649 edge
pixels): exhaustive voting 0.10 s vs 10%-sampled 0.02 s, both finding
the planted lines (6–7 segments for 5 lines; crossings can split one
line into two collinear pieces).

## Demo results

```
binary scene (exhaustive voting): 3 segments, precision=1.00 recall=1.00
  (70.0,25.0)->(14.6,64.5) len=68.0 angle=144.5deg
  (100.0,19.1)->(10.0,19.9) len=90.0 angle=179.5deg
  (90.6,70.0)->(90.1,10.0) len=60.0 angle=89.5deg
binary scene (probabilistic, sample=0.35): 4 segments, precision=0.75 recall=1.00
gradient step edge: 1 segment(s)
  (29.0,1.0)->(28.7,38.0) len=37.0 angle=90.5deg
------------------------------------------------------------------------
benchmark 400x400 (1649 edge px): exhaustive 0.10s -> 6 segments; sampled(0.1) 0.02s -> 7 segments
all demo checks passed
```

## Package layout

```
src/houghlines/
├── image.py     # ASCII/PGM I/O, Bresenham drawing, edge pixels
├── gradients.py # Sobel gradients + gradient-carrying edge points
├── hough.py     # voting, peak NMS, dedup, segment linking
└── cli.py       # `houghlines demo` / `detect`
```

## Testing

```bash
pip install -e ".[test]"
pytest
```

**39 tests** cover: binary/PGM I/O (comments, truncation, ragged rows),
Bresenham drawing, Sobel responses on step edges, single-line recovery
(horizontal/vertical/diagonal/sloped) within 2 px / 3°, crossing and
parallel line sets, blank/noise rejection, gap splitting vs merging,
gradient-directed step-edge detection, seeded probabilistic
determinism and equivalence with exhaustive voting, CLI behaviour, and
a 400×400 performance case.

## License

[MIT](LICENSE)
