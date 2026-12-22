# algorithms-from-scratch

Classic algorithms implemented from first principles in pure Python
(standard library only), each as a self-contained, tested package.
Consolidated from seven standalone repositories with history preserved
(`git subtree`, one import commit per project).

**Status:** local consolidation proposal — original repositories are
untouched and nothing here has been pushed. Publication (and archival
of the originals) requires the maintainer's approval.

## Projects

| Directory | Algorithm | Highlights |
|---|---|---|
| `astargrid/` | A* pathfinding on grids | Heuristic search with path smoothing; benchmark helpers |
| `dbscan/` | DBSCAN clustering | Density-based clustering accelerated with a k-d tree |
| `houghlines/` | Probabilistic Hough transform | Line-segment detection with visualisation data out |
| `lzcompress/` | LZ77 + Huffman codec | DEFLATE-style hash-chain matching, canonical Huffman codes, bit-level I/O |
| `myersdiff/` | Myers O(ND) diff | Linear-space refinement, unified-diff output |
| `reedesolomon/` | Reed-Solomon over GF(256) | Encoder/decoder with erasure support; bounded-distance decoding that raises instead of silently miscorrecting in tests |
| `viterbidec/` | Viterbi decoding | HMM sequence decoding and convolutional codes |

Each subfolder keeps its original README (design, usage, API, limits),
tests, and LICENSE (MIT) exactly as imported.

## Testing

```bash
for d in */; do (cd "$d" && python -m pytest -q) || exit 1; done
```

CI (`.github/workflows/ci.yml`) runs the same loop on Python 3.11/3.12.
Verified at consolidation time: all seven suites pass locally.

Independent spot-checks run during the portfolio audit (not part of the
imported test suites): randomized Reed-Solomon trials corrected
300/300 codewords with <=3 symbol errors and 100/100 with 6 erasures
(RS(15,9)), and LZ round-tripped empty/random/structured inputs of
0–20,000 bytes exactly.

## Why consolidate

Individually these were seven small repositories with identical
structure (src layout, tests, CI, MIT). As one collection they read as
what they are: a from-scratch algorithms series (search, clustering,
vision, compression, coding theory). History is preserved per project,
so blame/log inside each subfolder still reaches the original commits.
