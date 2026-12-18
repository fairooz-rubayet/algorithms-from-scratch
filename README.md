<p align="center">
  <img src="assets/banner.svg" alt="Crimson moon rising over a neon Neo-Tokyo skyline" width="100%">
</p>

<h1 align="center">🌃 lzcompress</h1>

<p align="center">
  <a href="https://github.com/fairooz-rubayet/lzcompress/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/fairooz-rubayet/lzcompress/actions/workflows/ci.yml/badge.svg"></a>
  <a href="https://www.python.org/downloads/"><img alt="Python 3.9+" src="https://img.shields.io/badge/python-3.9%2B-ff2a4d?labelColor=160a2e"></a>
  <a href="LICENSE"><img alt="License: MIT" src="https://img.shields.io/badge/license-MIT-ff2a95?labelColor=160a2e"></a>
</p>

<p align="center"><sub>🌕 crimson moon protocol · neo-tokyo division 🌃</sub></p>

**Lossless LZ77 + canonical Huffman compression** — a DEFLATE-style codec
(hash-chain match finding feeding a length-limited canonical Huffman tree)
in dependency-free Python. Pure Python, zero runtime dependencies.

## Quick start

```bash
git clone https://github.com/fairooz-rubayet/lzcompress.git
cd lzcompress
pip install -e ".[test]"   # plain `pip install -e .` skips the test deps
```

```python
from lzcompress import compress, decompress

data = b"abcabcabcabcabcabcabcabc"
blob = compress(data)
assert decompress(blob) == data
print(len(data), "->", len(blob), "bytes")
```

Command line:

```bash
lzcompress encode FILE [-o OUT]     # FILE -> FILE.lzc, prints ratio/throughput
lzcompress decode FILE [-o OUT]     # inverse; verified byte-for-byte in tests
lzcompress demo                     # samples + 512 KiB benchmark
```

## How it works

```
bytes ──▶ LZ77 tokenize ──▶ symbol stream ──▶ canonical Huffman ──▶ bitstream
          (hash chains)     lit 0-255,        (lengths in header,
                             match = 256       codes rebuilt on decode)
```

1. **LZ77 tokenize** — 3-byte prefixes are hashed to chains of recent
   positions; each position follows at most `max_chain` (default 32)
   candidates inside a 4 KiB sliding window instead of scanning the
   whole window (the naive matcher is O(window) per byte). Overlapping
   matches (length > distance) are supported.
2. **Symbol stream** — literals are symbols 0–255; a match is the single
   symbol 256 followed by raw extra bits (12-bit distance−1, 8-bit
   length−3), so one Huffman tree prices both literal skew and match
   frequency.
3. **Canonical Huffman** — code lengths are built from frequencies,
   limited to 15 bits (DEFLATE-style) with Kraft-sum repair, then
   canonical codes are assigned from lengths alone. The header stores
   only `(symbol, length)` pairs — decoder rebuilds identical codes.
4. **Bit packing** — MSB-first everywhere; decoding stops at the
   header's original length and raises `ValueError` on bad magic,
   truncated headers, invalid codes, or impossible distances.

### Measured performance

512 KiB of English text compresses to **5,327 bytes** (~100×) at
1.7 MB/s encode / 9.1 MB/s decode in pure Python (see demo). Highly
repetitive input hits ratio 0.08; incompressible random data expands
by the header overhead only (inherent to any lossless codec).

## Demo results

```
sample                   original compressed    ratio
------------------------------------------------------------------------
repetitive paragraph         1800        148   0.0822  round-trip OK
json config                  1048        189   0.1803  round-trip OK
seeded random bytes          4096       4864   1.1875  round-trip OK
natural text x4               312        158   0.5064  round-trip OK
------------------------------------------------------------------------
benchmark: 512 KiB text -> 5327 bytes; encode 0.293s (1.7 MB/s), decode 0.054s (9.1 MB/s)
all demo round-trips verified
```

## Package layout

```
src/lzcompress/
├── lz77.py     # hash-chain LZ77 tokenizer
├── huffman.py  # canonical Huffman lengths/codes with 15-bit limit
├── bitio.py    # MSB-first BitWriter / BitReader
├── codec.py    # compress / decompress + LZHC stream format
└── cli.py      # `lzcompress encode|decode|demo`
```

## Testing

```bash
pip install -e ".[test]"
pytest
```

**67 tests** cover: bit packing/alignment edge cases, Huffman Kraft
equality, prefix-freeness, the entropy bound, 15-bit length limiting,
tokenizer equivalence against a naive O(n·window) reference matcher,
exact round-trips (empty, 1-byte, repetitive, text, JSON-like, seeded
random, long-range repeats), corruption detection (bad magic,
truncation), CLI round-trips, and 1 MiB / 512 KiB performance cases.

## License

[MIT](LICENSE)
