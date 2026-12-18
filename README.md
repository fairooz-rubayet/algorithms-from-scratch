<p align="center">
  <img src="assets/banner.svg" alt="Crimson moon rising over a neon Neo-Tokyo skyline" width="100%">
</p>

<h1 align="center">🌃 reedesolomon</h1>

<p align="center">
  <a href="https://github.com/fairooz-rubayet/reedesolomon/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/fairooz-rubayet/reedesolomon/actions/workflows/ci.yml/badge.svg"></a>
  <a href="https://www.python.org/downloads/"><img alt="Python 3.9+" src="https://img.shields.io/badge/python-3.9%2B-ff2a4d?labelColor=160a2e"></a>
  <a href="LICENSE"><img alt="License: MIT" src="https://img.shields.io/badge/license-MIT-ff2a95?labelColor=160a2e"></a>
</p>

<p align="center"><sub>🌕 crimson moon protocol · neo-tokyo division 🌃</sub></p>

**Reed–Solomon error correction over GF(256)** — systematic encoding plus
Berlekamp–Massey/Chien/Forney decoding with erasure support and
always-verified corrections (never silently mis-decodes). The code family
behind QR codes, CDs/DVDs, and deep-space links. Pure Python, zero runtime
dependencies.

## Quick start

```bash
git clone https://github.com/fairooz-rubayet/reedesolomon.git
cd reedesolomon
pip install -e ".[test]"   # plain `pip install -e .` skips the test deps
```

```python
from reedesolomon import RSCode, UncorrectableError

code = RSCode(255, 223)              # 32 parity bytes -> corrects 16 errors
msg = b"hello reed-solomon!" .ljust(223, b" ")
cw = bytearray(code.encode(msg))
cw[10] ^= 0xFF                        # corrupt a byte
assert code.decode(bytes(cw)) == msg  # recovered exactly

try:
    code.decode(bytes(cw), erasures=[10, 42])   # known-bad positions cost half
except UncorrectableError:
    pass  # only when damage exceeds 2*errors + erasures <= nsym
```

Command line (files processed in `(n, k)` blocks):

```bash
reedesolomon encode FILE --n 255 --k 31 -o out.bin
reedesolomon decode FILE --n 255 --k 31 -o out.bin [--erase 3,17,250]
reedesolomon demo                      # correction table + benchmark
```

## How it works

```
message ──▶ systematic encode (generator g(x)=∏(x−α^i)) ──▶ codeword = msg ∥ parity
                                                                      │
noisy word ──▶ syndromes ──▶ Berlekamp–Massey ──▶ Chien search ──▶ Forney magnitudes
                                                                      │
                                                    verify syndromes = 0 ──▶ message
```

1. **GF(256)** arithmetic via log/antilog tables (primitive polynomial
   0x11d): multiplication is two lookups and an add.
2. **Encode** by polynomial long division: parity is the remainder of
   `msg·x^nsym` modulo the generator, so every codeword vanishes at
   α⁰…α^(nsym−1) (asserted directly in tests).
3. **Decode** — syndromes → Berlekamp–Massey locator polynomial →
   Chien search finds the erroneous positions → Forney gives their
   magnitudes. Erasures fold in through the erasure locator and
   Forney syndromes.
4. **Verify** — the corrected word's syndromes are recomputed and must
   be zero; over-budget damage raises `UncorrectableError` instead of
   returning plausible-looking garbage.

Budget: **2·errors + erasures ≤ nsym** (known-position damage costs half).

## Demo results

```
RS(15,9): nsym=6, corrects 3 errors
     0 random symbol errors -> recovered
     1 random symbol errors -> recovered
     3 random symbol errors -> recovered
     4 random symbol errors -> uncorrectable (expected)
     6 erasures (known positions) -> recovered
RS(255,223): nsym=32, corrects 16 errors
    ...
    16 random symbol errors -> recovered
    17 random symbol errors -> uncorrectable (expected)
    32 erasures (known positions) -> recovered
RS(255,31): nsym=224, corrects 112 errors
    ...
   112 random symbol errors -> recovered
   113 random symbol errors -> uncorrectable (expected)
   224 erasures (known positions) -> recovered
------------------------------------------------------------------------
benchmark: 200 x RS(255,223): encode 1.150s, decode(5 errors each) 1.990s
```

## Package layout

```
src/reedesolomon/
├── galois.py        # GF(256) tables/arithmetic + polynomial helpers
├── reed_solomon.py  # RSCode: encode, BM/Chien/Forney decode, erasures
└── cli.py           # `reedesolomon encode|decode|demo`
```

## Testing

```bash
pip install -e ".[test]"
pytest
```

**54 tests** cover: field axioms (inverse/log-exp round-trips over all
255 elements, primitivity of α=2), the codeword root-vanishing property,
exact recovery at the t-error boundary for four (n, k) configurations,
full-nsym erasure recovery, mixed error+erasure budgets, over-budget
detection, validation errors, CLI block round-trips with corruption and
erasure flags, and a 200-block decode benchmark.

## License

[MIT](LICENSE)
