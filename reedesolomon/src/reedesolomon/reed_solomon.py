"""Systematic Reed-Solomon encoding/decoding over GF(256).

Encoding uses the generator ``g(x) = prod_{i=0}^{nsym-1} (x - alpha^i)``
(alpha = 2); the codeword is the message followed by `nsym` parity
bytes such that the whole codeword polynomial vanishes at every
``alpha^i``.  Decoding follows the classical pipeline:

1. **Syndromes** ``S_i = r(alpha^i)`` -- all zero iff no errors.
2. **Erasures** (optional): multiply by the erasure locator Gamma and
   drop the first ``|erasures|`` coefficients (Forney syndromes).
3. **Berlekamp-Massey** on the (Forney) syndromes -> error locator.
4. **Chien search** -> positions of errors (+ known erasures).
5. **Forney** -> error magnitudes from the error evaluator
   ``Omega(x) = S(x) Lambda(x) mod x^nsym``, ``e_j = X_j * Omega(X_j^-1)
   / Lambda'(X_j^-1)`` with ``X_j = alpha^{n-1-j}``.
6. **Verify**: syndromes of the corrected word must vanish, else
   raise :class:`UncorrectableError` -- never silently mis-decode.

Correctable budget: ``2 * errors + erasures <= nsym``.
"""
from __future__ import annotations

from typing import List, Optional, Sequence

from .galois import (
    gf_alpha_power,
    gf_div,
    gf_inverse,
    gf_mul,
    poly_add_low,
    poly_eval_high,
    poly_eval_low,
    poly_mod_high,
    poly_mul,
)


class UncorrectableError(ValueError):
    """Raised when a received word cannot be corrected within budget."""


def _shift_scale(p: Sequence[int], coef: int, shift: int) -> List[int]:
    return [0] * shift + [gf_mul(coef, c) for c in p]


def _berlekamp_massey(synd: Sequence[int]) -> List[int]:
    """Error locator (low-first, constant term 1) for a syndrome sequence."""
    C = [1]
    B = [1]
    L = 0
    m = 1
    b = 1
    for n_idx in range(len(synd)):
        d = synd[n_idx]
        for i in range(1, L + 1):
            if i < len(C) and C[i]:
                d ^= gf_mul(C[i], synd[n_idx - i])
        if d == 0:
            m += 1
        elif 2 * L <= n_idx:
            T = C[:]
            C = poly_add_low(C, _shift_scale(B, gf_div(d, b), m))
            L = n_idx + 1 - L
            B = T
            b = d
            m = 1
        else:
            C = poly_add_low(C, _shift_scale(B, gf_div(d, b), m))
            m += 1
    C = C[:L + 1]
    if len(C) < L + 1:
        C += [0] * (L + 1 - len(C))
    return C


class RSCode:
    """A systematic Reed-Solomon code RS(n, k) over GF(256)."""

    def __init__(self, n: int, k: int) -> None:
        if not (1 <= k < n <= 255):
            raise ValueError("need 1 <= k < n <= 255")
        self.n = n
        self.k = k
        self.nsym = n - k
        gen = [1]
        for i in range(self.nsym):
            gen = poly_mul(gen, [1, gf_alpha_power(i)])
        self.generator = gen

    # -- encoding -------------------------------------------------------
    def encode(self, message: bytes) -> bytes:
        if len(message) != self.k:
            raise ValueError("message must be exactly k=%d bytes" % self.k)
        dividend = list(message) + [0] * self.nsym
        parity = poly_mod_high(dividend, self.generator)
        return bytes(message) + bytes(parity)

    # -- decoding -------------------------------------------------------
    def _syndromes(self, cw: Sequence[int]) -> List[int]:
        return [poly_eval_high(cw, gf_alpha_power(i)) for i in range(self.nsym)]

    def decode(self, codeword: bytes, erasures: Optional[Sequence[int]] = None) -> bytes:
        """Return the corrected k-byte message.

        Raises :class:`UncorrectableError` when the errors exceed the
        correction budget (``2*e + s <= nsym``).
        """
        if len(codeword) != self.n:
            raise ValueError("codeword must be exactly n=%d bytes" % self.n)
        erased = list(erasures or [])
        for pos in erased:
            if not (0 <= pos < self.n):
                raise ValueError("erasure position %d out of range" % pos)
        if len(set(erased)) != len(erased):
            raise ValueError("duplicate erasure positions")
        if len(erased) > self.nsym:
            raise UncorrectableError("too many erasures for nsym=%d" % self.nsym)

        cw = bytearray(codeword)
        for pos in erased:
            cw[pos] = 0  # unknown value: treat as 0, magnitude restores it

        synd = self._syndromes(cw)
        if erased or any(synd):
            cw = self._correct(cw, synd, erased)
            if any(self._syndromes(cw)):
                raise UncorrectableError("correction failed syndrome verification")
        return bytes(cw[: self.k])

    def _correct(self, cw: bytearray, synd: List[int], erased: List[int]) -> bytearray:
        n, nsym = self.n, self.nsym
        # erasure locator Gamma(x) = prod (1 + X_j x), low-first
        gamma = [1]
        for pos in erased:
            Xj = gf_alpha_power(n - 1 - pos)
            gamma = poly_mul(gamma, [1, Xj])
        # Forney syndromes: coefficients of S(x)*Gamma(x) from degree |E| on
        s_poly = list(synd)  # S_0 + S_1 x + ... (low-first)
        prod = poly_mul(s_poly, gamma)
        forney = prod[len(erased):nsym] if erased else prod[:nsym]
        err_loc = _berlekamp_massey(forney)
        lam = poly_mul(err_loc, gamma) if erased else err_loc
        # trim trailing zeros of lambda (degree = #errata)
        while len(lam) > 1 and lam[-1] == 0:
            lam.pop()
        degree = len(lam) - 1

        # Chien search: positions j with Lambda(X_j^-1) == 0
        positions: List[int] = []
        for j in range(n):
            xj_inv = gf_inverse(gf_alpha_power(n - 1 - j))
            if poly_eval_low(lam, xj_inv) == 0:
                positions.append(j)
        if len(positions) != degree:
            raise UncorrectableError(
                "locator degree %d does not match %d roots found" % (degree, len(positions))
            )

        # Omega(x) = S(x) Lambda(x) mod x^nsym ; Lambda' formal derivative
        omega = poly_mul(s_poly, lam)[:nsym]
        deriv_low = [lam[i] if i % 2 == 1 else 0 for i in range(1, len(lam))]
        # (index i-1 in deriv_low holds the x^(i-1) coefficient) -- already low-first.
        out = bytearray(cw)
        for j in positions:
            Xj = gf_alpha_power(n - 1 - j)
            xj_inv = gf_inverse(Xj)
            denom = poly_eval_low(deriv_low, xj_inv)
            if denom == 0:
                raise UncorrectableError("zero Forney denominator at position %d" % j)
            magnitude = gf_mul(Xj, gf_div(poly_eval_low(omega, xj_inv), denom))
            out[j] ^= magnitude
        return out
