"""DEFLATE-style codec: LZ77 tokens + canonical Huffman entropy coding.

Symbol stream: literal bytes are symbols 0..255; every match is the
single symbol 256 followed by raw extra bits (12-bit distance-1,
8-bit length-3).  One Huffman tree over this 257-symbol alphabet
therefore exploits both literal skew and match frequency.

Stream format (all header integers big-endian)::

    "LZHC" | u32 original_length | u16 symbol_count
    | per symbol: u16 symbol, u8 code_length         (header table)
    | Huffman-coded token stream (MSB-first bits)

The decoder rebuilds canonical codes from the lengths alone and
stops after ``original_length`` output bytes, so corrupt/truncated
streams fail loudly instead of decoding garbage silently.
"""
from __future__ import annotations

from collections import Counter
from typing import Dict, Optional

from .bitio import BitReader, BitWriter
from .huffman import build_code_lengths, canonical_codes
from .lz77 import tokenize

MAGIC = b"LZHC"
MATCH_SYMBOL = 256
DIST_BITS = 12
LEN_BITS = 8
MAX_CODE_LEN = 15


def compress(
    data: bytes,
    window_size: int = 4096,
    max_match_length: int = 258,
    max_chain: Optional[int] = 32,
) -> bytes:
    """Compress ``data`` losslessly (see module docstring for format)."""
    tokens = tokenize(data, window_size, max_match_length, max_chain)
    header = bytearray(MAGIC)
    header += len(data).to_bytes(4, "big")
    if not data:
        header += (0).to_bytes(2, "big")
        return bytes(header)

    symbols = [t.value if t.is_literal else MATCH_SYMBOL for t in tokens]
    lengths = build_code_lengths(Counter(symbols), MAX_CODE_LEN)
    codes = canonical_codes(lengths)

    header += len(lengths).to_bytes(2, "big")
    for sym in sorted(lengths):
        header += sym.to_bytes(2, "big")
        header.append(lengths[sym])

    writer = BitWriter()
    for tok in tokens:
        sym = tok.value if tok.is_literal else MATCH_SYMBOL
        code, clen = codes[sym]
        writer.write_bits(code, clen)
        if not tok.is_literal:
            writer.write_bits(tok.value - 1, DIST_BITS)
            writer.write_bits(tok.length - 3, LEN_BITS)
    return bytes(header) + writer.finish()


def decompress(blob: bytes) -> bytes:
    """Inverse of :func:`compress`; raises ValueError on corrupt input."""
    if len(blob) < 10 or blob[:4] != MAGIC:
        raise ValueError("bad header: not an LZHC stream")
    orig_len = int.from_bytes(blob[4:8], "big")
    n_sym = int.from_bytes(blob[8:10], "big")
    offset = 10
    lengths: Dict[int, int] = {}
    for _ in range(n_sym):
        if offset + 3 > len(blob):
            raise ValueError("truncated header")
        sym = int.from_bytes(blob[offset:offset + 2], "big")
        lengths[sym] = blob[offset + 2]
        offset += 3
    if orig_len == 0:
        return b""

    codes = canonical_codes(lengths)
    decode_map = {(ln, cd): sym for sym, (cd, ln) in codes.items()}
    reader = BitReader(blob[offset:])
    out = bytearray()
    while len(out) < orig_len:
        code = 0
        sym = None
        for length in range(1, MAX_CODE_LEN + 1):
            code = (code << 1) | reader.read_bit()
            hit = decode_map.get((length, code))
            if hit is not None:
                sym = hit
                break
        if sym is None:
            raise ValueError("invalid Huffman code in stream")
        if sym < 256:
            out.append(sym)
        else:
            dist = reader.read_bits(DIST_BITS) + 1
            length = reader.read_bits(LEN_BITS) + 3
            if dist > len(out):
                raise ValueError("match distance beyond start of output")
            for _ in range(length):
                out.append(out[len(out) - dist])
    if len(out) != orig_len:
        raise ValueError("decoded length mismatch")
    return bytes(out)
