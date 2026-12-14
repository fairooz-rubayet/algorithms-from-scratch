"""Tests for GF(256) arithmetic and polynomial helpers."""
import random

import pytest

from reedesolomon.galois import (
    EXP,
    LOG,
    gf_div,
    gf_inverse,
    gf_mul,
    gf_pow,
    poly_eval_high,
    poly_mul,
)


class TestFieldArithmetic:
    def test_identity_and_zero(self):
        for a in (1, 2, 53, 200, 255):
            assert gf_mul(a, 1) == a
            assert gf_mul(a, 0) == 0

    def test_commutative_and_associative_samples(self):
        rng = random.Random(1)
        for _ in range(50):
            a, b, c = (rng.randrange(256) for _ in range(3))
            assert gf_mul(a, b) == gf_mul(b, a)
            assert gf_mul(gf_mul(a, b), c) == gf_mul(a, gf_mul(b, c))

    def test_inverse(self):
        for a in range(1, 256):
            assert gf_mul(a, gf_inverse(a)) == 1

    def test_log_exp_roundtrip(self):
        for a in range(1, 256):
            assert EXP[LOG[a]] == a

    def test_generator_cycle(self):
        seen = [gf_pow(2, i) for i in range(255)]
        assert len(set(seen)) == 255  # 2 is primitive: visits all non-zero
        assert gf_pow(2, 255) == 1

    def test_division(self):
        rng = random.Random(2)
        for _ in range(50):
            a = rng.randrange(256)
            b = rng.randrange(1, 256)
            assert gf_mul(gf_div(a, b), b) == a

    def test_divide_by_zero(self):
        with pytest.raises(ZeroDivisionError):
            gf_div(1, 0)
        with pytest.raises(ZeroDivisionError):
            gf_inverse(0)


class TestPolynomials:
    def test_mul_naive(self):
        def naive(p, q):
            out = [0] * (len(p) + len(q) - 1)
            for i, a in enumerate(p):
                for j, b in enumerate(q):
                    out[i + j] ^= gf_mul(a, b)
            return out

        rng = random.Random(3)
        for _ in range(20):
            p = [rng.randrange(256) for _ in range(rng.randrange(1, 6))]
            q = [rng.randrange(256) for _ in range(rng.randrange(1, 6))]
            assert poly_mul(p, q) == naive(p, q)

    def test_eval_high(self):
        # (x - 3)(x - 5) = x^2 - 8x + 15 in GF(256); roots at 3 and 5
        poly = poly_mul([1, 3], [1, 5])
        assert poly_eval_high(poly, 3) == 0
        assert poly_eval_high(poly, 5) == 0
        assert poly_eval_high(poly, 1) != 0
