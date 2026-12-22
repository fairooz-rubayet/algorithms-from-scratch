"""Tests for RSCode encode/decode (errors, erasures, over-budget)."""
import random
import time

import pytest

from reedesolomon import RSCode, UncorrectableError
from reedesolomon.galois import gf_alpha_power, poly_eval_high

CONFIGS = [(15, 9), (31, 21), (63, 45), (255, 223)]


def corrupt(rng, cw, positions, mask=0xA5):
    bad = bytearray(cw)
    for pos in positions:
        bad[pos] ^= mask if mask else (rng.randbytes(1)[0] or 1)
    return bytes(bad)


class TestEncoding:
    @pytest.mark.parametrize("k,n", [(k, n) for n, k in CONFIGS])
    def test_systematic_and_length(self, k, n):
        code = RSCode(n, k)
        msg = random.Random(n).randbytes(k)
        cw = code.encode(msg)
        assert len(cw) == n
        assert cw[:k] == msg

    @pytest.mark.parametrize("n,k", CONFIGS)
    def test_codeword_vanishes_at_roots(self, n, k):
        # defining property: every codeword polynomial is 0 at alpha^i
        code = RSCode(n, k)
        cw = code.encode(random.Random(n * 3).randbytes(k))
        for i in range(code.nsym):
            assert poly_eval_high(list(cw), gf_alpha_power(i)) == 0

    def test_zero_message_zero_codeword(self):
        code = RSCode(15, 9)
        assert code.encode(bytes(9)) == bytes(15)

    def test_wrong_message_length(self):
        with pytest.raises(ValueError):
            RSCode(15, 9).encode(b"short")

    @pytest.mark.parametrize("n,k", [(9, 9), (5, 10), (0, 5), (256, 200)])
    def test_invalid_config(self, n, k):
        with pytest.raises(ValueError):
            RSCode(n, k)


class TestErrorCorrection:
    @pytest.mark.parametrize("n,k", CONFIGS)
    def test_corrects_t_errors(self, n, k):
        code = RSCode(n, k)
        t = code.nsym // 2
        rng = random.Random(100 + n)
        msg = rng.randbytes(k)
        cw = code.encode(msg)
        bad = corrupt(rng, cw, rng.sample(range(n), t), mask=0)
        assert code.decode(bad) == msg

    @pytest.mark.parametrize("seed", range(10))
    def test_random_trials_small_code(self, seed):
        code = RSCode(31, 21)
        rng = random.Random(seed)
        msg = rng.randbytes(21)
        cw = code.encode(msg)
        bad = corrupt(rng, cw, rng.sample(range(31), 5), mask=0)
        assert code.decode(bad) == msg

    def test_parity_only_corruption(self):
        code = RSCode(31, 21)
        rng = random.Random(5)
        msg = rng.randbytes(21)
        cw = code.encode(msg)
        bad = corrupt(rng, cw, list(range(21, 26)), mask=0)  # 5 parity bytes
        assert code.decode(bad) == msg

    def test_clean_decode(self):
        code = RSCode(63, 45)
        msg = random.Random(1).randbytes(45)
        assert code.decode(code.encode(msg)) == msg

    def test_beyond_budget_raises(self):
        code = RSCode(15, 9)  # nsym=6, t=3; 5 errors exceed budget
        msg = bytes(range(9))
        cw = code.encode(msg)
        bad = corrupt(random.Random(0), cw, [0, 2, 5, 9, 13], mask=0xA5)
        with pytest.raises(UncorrectableError):
            code.decode(bad)


class TestErasures:
    @pytest.mark.parametrize("n,k", CONFIGS)
    def test_corrects_nsym_erasures(self, n, k):
        code = RSCode(n, k)
        rng = random.Random(200 + n)
        msg = rng.randbytes(k)
        cw = bytearray(code.encode(msg))
        epos = rng.sample(range(n), code.nsym)
        for pos in epos:
            cw[pos] = 0xFF  # garbage value at known-bad positions
        assert code.decode(bytes(cw), erasures=epos) == msg

    @pytest.mark.parametrize("s", [2, 4])
    def test_mixed_errors_and_erasures(self, s):
        code = RSCode(63, 45)  # nsym=18
        nsym = code.nsym
        errors = (nsym - s) // 2
        rng = random.Random(300 + s)
        msg = rng.randbytes(45)
        cw = bytearray(code.encode(msg))
        epos = rng.sample(range(63), s)
        for pos in epos:
            cw[pos] = 0
        rest = [p for p in range(63) if p not in epos]
        bad = corrupt(rng, bytes(cw), rng.sample(rest, errors), mask=0)
        assert code.decode(bad, erasures=epos) == msg

    def test_too_many_erasures(self):
        code = RSCode(15, 9)
        with pytest.raises(UncorrectableError):
            code.decode(bytes(15), erasures=list(range(7)))

    def test_erasure_validation(self):
        code = RSCode(15, 9)
        with pytest.raises(ValueError):
            code.decode(bytes(15), erasures=[15])
        with pytest.raises(ValueError):
            code.decode(bytes(15), erasures=[3, 3])

    def test_wrong_codeword_length(self):
        with pytest.raises(ValueError):
            RSCode(15, 9).decode(b"short")


class TestPerformance:
    def test_200_blocks_with_errors(self):
        code = RSCode(255, 223)
        rng = random.Random(9)
        blocks = [rng.randbytes(223) for _ in range(200)]
        damaged = []
        for b in blocks:
            cw = bytearray(code.encode(b))
            for pos in rng.sample(range(255), 5):
                cw[pos] ^= rng.randbytes(1)[0] or 1
            damaged.append(bytes(cw))
        t0 = time.perf_counter()
        for cw, orig in zip(damaged, blocks):
            assert code.decode(cw) == orig
        assert time.perf_counter() - t0 < 5.0
