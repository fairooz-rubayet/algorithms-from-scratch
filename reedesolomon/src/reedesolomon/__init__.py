"""reedesolomon: Reed-Solomon error correction over GF(256).

Quick start::

    from reedesolomon import RSCode

    code = RSCode(255, 223)              # 32 parity bytes, corrects 16 errors
    cw = bytearray(code.encode(b"hello ..." padded to 223 bytes))
    cw[10] ^= 0xFF                       # corrupt a byte
    assert code.decode(bytes(cw)) == original_message
"""
from .galois import (
    EXP,
    LOG,
    gf_div,
    gf_inverse,
    gf_mul,
    gf_pow,
    poly_eval_high,
    poly_mul,
)
from .reed_solomon import RSCode, UncorrectableError

__version__ = "0.1.0"

__all__ = [
    "RSCode",
    "UncorrectableError",
    "EXP",
    "LOG",
    "gf_mul",
    "gf_div",
    "gf_pow",
    "gf_inverse",
    "poly_mul",
    "poly_eval_high",
    "__version__",
]
