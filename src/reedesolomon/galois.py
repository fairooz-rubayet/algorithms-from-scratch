"""GF(2^8) arithmetic with primitive polynomial x^8+x^4+x^3+x^2+1 (0x11d).

Multiplication uses log/antilog tables: ``a*b = exp(log a + log b)``
-- O(1) table lookups instead of 8x8 bit-lifting schoolbook
multiplication.  Polynomials are coefficient lists; two orientations
are used, each documented at the call site:

* **high-first** (index 0 = highest degree) for encoding/division,
* **low-first** (index 0 = constant term) for Berlekamp-Massey and
  Forney (formal power series in the syndrome index).
"""
from __future__ import annotations

from typing import List, Sequence

_POLY = 0x11D

EXP = [0] * 512
LOG = [0] * 256


def _build_tables() -> None:
    x = 1
    for i in range(255):
        EXP[i] = x
        LOG[x] = i
        x <<= 1
        if x & 0x100:
            x ^= _POLY
    for i in range(255, 512):
        EXP[i] = EXP[i - 255]


_build_tables()


def gf_mul(x: int, y: int) -> int:
    if x == 0 or y == 0:
        return 0
    return EXP[LOG[x] + LOG[y]]


def gf_div(x: int, y: int) -> int:
    if y == 0:
        raise ZeroDivisionError("GF division by zero")
    if x == 0:
        return 0
    return EXP[(LOG[x] - LOG[y]) % 255]


def gf_pow(x: int, power: int) -> int:
    if power == 0:
        return 1
    if x == 0:
        return 0
    return EXP[(LOG[x] * power) % 255]


def gf_inverse(x: int) -> int:
    if x == 0:
        raise ZeroDivisionError("0 has no GF inverse")
    return EXP[255 - LOG[x]]


def gf_alpha_power(i: int) -> int:
    """alpha^i where alpha = 2 is the primitive element."""
    return EXP[i % 255]


# -- polynomials ------------------------------------------------------------

def poly_mul(p: Sequence[int], q: Sequence[int]) -> List[int]:
    """Convolution (valid for both orientations)."""
    if not p or not q:
        return [0]
    out = [0] * (len(p) + len(q) - 1)
    for i, a in enumerate(p):
        if a:
            for j, b in enumerate(q):
                if b:
                    out[i + j] ^= gf_mul(a, b)
    return out


def poly_add_low(p: Sequence[int], q: Sequence[int]) -> List[int]:
    """Add two low-first polynomials (align constant terms)."""
    n = max(len(p), len(q))
    out = [0] * n
    for i in range(n):
        v = 0
        if i < len(p):
            v ^= p[i]
        if i < len(q):
            v ^= q[i]
        out[i] = v
    return out


def poly_eval_high(p: Sequence[int], x: int) -> int:
    """Evaluate a high-first polynomial at ``x`` (Horner)."""
    result = 0
    for c in p:
        result = gf_mul(result, x) ^ c
    return result


def poly_eval_low(p: Sequence[int], x: int) -> int:
    """Evaluate a low-first polynomial at ``x`` (Horner from the top)."""
    result = 0
    for c in reversed(p):
        result = gf_mul(result, x) ^ c
    return result


def poly_mod_high(dividend: Sequence[int], divisor: Sequence[int]) -> List[int]:
    """Remainder of high-first division (divisor has leading coeff 1)."""
    a = list(dividend)
    dlen = len(divisor)
    for i in range(len(a) - dlen + 1):
        coef = a[i]
        if coef:
            for j in range(dlen):
                a[i + j] ^= gf_mul(divisor[j], coef)
    return a[-(dlen - 1):] if dlen > 1 else []
