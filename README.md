<p align="center">
  <img src="assets/banner.svg" alt="Crimson moon rising over a neon Neo-Tokyo skyline" width="100%">
</p>

<h1 align="center">🌃 myersdiff</h1>

<p align="center">
  <a href="https://github.com/fairooz-rubayet/myersdiff/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/fairooz-rubayet/myersdiff/actions/workflows/ci.yml/badge.svg"></a>
  <a href="https://www.python.org/downloads/"><img alt="Python 3.9+" src="https://img.shields.io/badge/python-3.9%2B-ff2a4d?labelColor=160a2e"></a>
  <a href="LICENSE"><img alt="License: MIT" src="https://img.shields.io/badge/license-MIT-ff2a95?labelColor=160a2e"></a>
</p>

<p align="center"><sub>🌕 crimson moon protocol · neo-tokyo division 🌃</sub></p>

**Myers O(ND) line diff** — the algorithm behind `git diff`, implemented with
common-prefix/suffix stripping, a Hirschberg linear-space variant, and
standard unified-diff output. Pure Python, zero runtime dependencies.

## Quick start

```bash
git clone https://github.com/fairooz-rubayet/myersdiff.git
cd myersdiff
pip install -e ".[test]"   # plain `pip install -e .` skips the test deps
```

```python
from myersdiff import myers_diff, unified_diff, diff_stats, apply_ops

a = ["one", "two", "three"]
b = ["one", "2", "three", "four"]
ops = myers_diff(a, b)
print(unified_diff(ops, "a/file.txt", "b/file.txt"))
assert apply_ops(a, ops) == b
print(diff_stats(ops))   # added=2 removed=1 unchanged=2 distance=3
```

Command line:

```bash
myersdiff ORIGINAL MODIFIED              # unified diff
myersdiff --stats ORIGINAL MODIFIED      # just the counts
myersdiff diff A B --linear-space        # O(min(N,M))-memory variant
myersdiff demo                           # examples + 20k-line benchmark
```

## How it works

```
lines a, b ──▶ strip common prefix/suffix ──▶ Myers greedy search by D
                                                        │ V-arrays + trace
                                                        ▼
                              edit script ──▶ apply / stats / unified diff
```

1. **Strip** the common prefix and suffix — unchanged file regions cost
   O(1) and never enter the search.
2. **Myers greedy search** — for edit distance `D = 0, 1, 2, ...` it
   computes, per diagonal `k`, the furthest point reachable with `D`
   edits plus free "snake" matches. The first `D` that reaches the end
   is optimal by construction; V-array snapshots per step allow
   backtracking the actual script.
3. **Linear-space variant** — Hirschberg's algorithm recovers an LCS
   (hence a shortest script) with O(min(N, M)) memory instead of an
   O(N·M) table or the greedy trace.

### Why not the naive DP?

A classic LCS table needs N·M cells: for the 20,000-line benchmark
below that is 4×10⁸ cells before a single edit is emitted. Myers
searches by *distance*, so its cost scales with how much changed
(D=115 here), not with file size squared:

| case | method | work |
|---|---|---|
| 20,000 → 19,989 lines, D=115 | naive DP | ~4×10⁸ table cells |
| same | Myers (this package) | 0.016 s wall clock |

## Demo results

```
paragraph edit (unified diff, context=1):
--- a/paragraph.txt
+++ b/paragraph.txt
@@ -1,6 +1,6 @@
-The quick brown fox
+The quick red fox
 jumps over the lazy dog.
 Pack my box with
-five dozen liquor jugs.
-How vexingly quick
-daft zebras jump!
+five dozen liquor jugs
+and bright vixens jump;
+dozy zebras quack.
stats: added=4 removed=4 unchanged=2 distance=8
------------------------------------------------------------------------
code edit (unified diff, context=3):
--- a/greet.py
+++ b/greet.py
@@ -1,4 +1,5 @@
-def greet(name):
-    return 'hello, ' + name
+def greet(name, punct='!'):
+    return 'hello, ' + name + punct
 
 print(greet('world'))
+print(greet('there', '?'))
linear-space distance agrees: True
------------------------------------------------------------------------
benchmark: 20000 -> 19989 lines, distance=115, myers time=0.016s (1274437 lines/s)
all demo round-trips verified
```

## Package layout

```
src/myersdiff/
├── myers.py     # Myers O(ND) core + Hirschberg linear-space variant, apply
├── unified.py   # unified-diff rendering + DiffStats
└── cli.py       # `myersdiff A B` / `--stats` / `demo`
```

## Testing

```bash
pip install -e ".[test]"
pytest
```

**107 tests** cover: hand-computed known-answer scripts, apply
round-trips on 30 seeded mutated pairs, edit-distance equivalence
against an independent naive LCS-DP reference (20 seeded cases +
independent-sequence cases), linear-space equivalence, unified-diff
hunk-header arithmetic (file edges, empty files, hunk merging/splitting),
statistics, CLI behaviour, and a 20,000-line performance case.

## License

[MIT](LICENSE)
