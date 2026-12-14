"""lzcompress: lossless LZ77 + canonical Huffman compression.

Quick start::

    from lzcompress import compress, decompress

    blob = compress(b"abcabcabcabcabcabcabcabc")
    assert decompress(blob) == b"abcabcabcabcabcabcabcabc"
    len(blob) < 24        # matches collapse to a handful of tokens
"""
from .bitio import BitReader, BitWriter
from .codec import decompress, compress
from .huffman import build_code_lengths, canonical_codes
from .lz77 import Token, tokenize

__version__ = "0.1.0"

__all__ = [
    "compress",
    "decompress",
    "tokenize",
    "Token",
    "BitWriter",
    "BitReader",
    "build_code_lengths",
    "canonical_codes",
    "__version__",
]
