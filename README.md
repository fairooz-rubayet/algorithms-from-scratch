<p align="center">
  <img src="assets/banner.svg" alt="Crimson moon rising over a neon Neo-Tokyo skyline" width="100%">
</p>

<h1 align="center">🌃 viterbidec</h1>

<p align="center">
  <a href="https://github.com/fairooz-rubayet/viterbidec/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/fairooz-rubayet/viterbidec/actions/workflows/ci.yml/badge.svg"></a>
  <a href="https://www.python.org/downloads/"><img alt="Python 3.9+" src="https://img.shields.io/badge/python-3.9%2B-ff2a4d?labelColor=160a2e"></a>
  <a href="LICENSE"><img alt="License: MIT" src="https://img.shields.io/badge/license-MIT-ff2a95?labelColor=160a2e"></a>
</p>

<p align="center"><sub>🌕 crimson moon protocol · neo-tokyo division 🌃</sub></p>

**Viterbi decoding** — the dynamic-programming algorithm that finds the
most likely state path through a trellis instead of searching all
``S^T`` paths exponentially. Ships a generic trellis/HMM decoder plus a
K=7 rate-1/2 convolutional codec (the NASA/Voyager standard) with
hard-decision Viterbi decoding. Pure Python, zero runtime dependencies.

## Quick start

```bash
git clone https://github.com/fairooz-rubayet/viterbidec.git
cd viterbidec
pip install -e ".[test]"   # plain `pip install -e .` skips the test deps
```

```python
from viterbidec import ConvCode, binary_symmetric_channel

code = ConvCode()                       # K=7, polys 0o171 / 0o133
bits = [1, 0, 1, 1, 0, 0, 1, 0]
wire = code.encode(bits)                # + zero-tail termination
noisy = binary_symmetric_channel(wire, 0.03, seed=7)
assert code.decode(noisy) == bits       # errors corrected exactly
```

Command line:

```bash
viterbidec demo        # HMM toy (vs brute force) + BER table + benchmark
viterbidec simulate --bits 10000 --bers 0.01,0.03,0.05,0.1 --seed 7
```

## How it works

```
states ──▶ per-step trellis ──▶ DP: best cost to each state
                                    │ store argmin predecessor per (step,state)
                                    ▼
                          traceback from best final state
```

1. **Generic DP** (`trellis.py`) — `viterbi_min_cost` minimises
   initial + per-step transition costs; `hmm_viterbi` wraps it in the
   log domain so vanishing probabilities (e.g. e⁻¹⁰⁰⁰) never underflow
   to zero. Deterministic tie-breaking (lowest index wins).
2. **Convolutional code** (`convolutional.py`) — rate-1/2, K=7,
   zero-tail termination; the 64-state transition table
   `(next_state, out1, out2)` is precomputed once, so decoding is
   table lookups + Hamming metrics: O(64) work per received bit pair
   instead of re-deriving parity taps 128 times per step.

### Why not brute force?

Enumerating paths costs S^T sequence evaluations (2⁷=128 for the demo
toy — fine there, and the tests cross-check against it). The DP keeps
only the best predecessor per state: O(T·S²) time. For the
convolutional code that turns an impossible 2^20000 search into
~0.5 s for 20,000 info bits.

Channel-coding gain (demo, 4,000 info bits):

| channel p | raw BER | decoded BER |
|---|---|---|
| 0.01 | 0.0117 | 0.0000 |
| 0.03 | 0.0312 | 0.0000 |
| 0.05 | 0.0497 | 0.0060 |
| 0.10 | 0.0987 | 0.0710 |

## Demo results

```
HMM toy: observations [0,0,1,1,0,1,1]
  viterbi path   : [0, 0, 0, 0, 0, 0, 0]
  brute-force max: identical (logp=-5.9873)
----------------------------------------------------------
simulate: 4000 info bits, K=7 rate-1/2, seed=7
p             raw BER  decoded BER
------------------------------------
0.00           0.0000       0.0000
0.01           0.0117       0.0000
0.03           0.0312       0.0000
0.05           0.0497       0.0060
0.10           0.0987       0.0710
----------------------------------------------------------
benchmark: 20000 info bits: encode 0.002s, decode 0.499s (40047 info bit/s)
all demo checks passed
```

## Package layout

```
src/viterbidec/
├── trellis.py        # generic min-cost Viterbi DP + HMM log-domain wrapper
├── convolutional.py  # ConvCode (K=7), BSC helper, BER
└── cli.py            # `viterbidec demo` / `simulate`
```

## Testing

```bash
pip install -e ".[test]"
pytest
```

**43 tests** cover: DP optimality vs brute-force enumeration on seeded
trellises, hand-computed toy paths, log-domain decoding with extreme
log-probabilities, forbidden (zero-probability) transitions,
convolutional encode→decode identity (including empty/1-bit inputs and
a custom constraint length), single-bit and burst correction, BSC
decoded-BER < raw-BER assertions, input validation, CLI behaviour, and
a 25,000-bit decode performance case.

## License

[MIT](LICENSE)
