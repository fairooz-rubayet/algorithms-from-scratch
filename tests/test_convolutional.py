"""Tests for the K=7 convolutional code and hard-decision Viterbi decode."""
import random
import time

import pytest

from viterbidec import ConvCode, binary_symmetric_channel, bit_error_rate


class TestIdentity:
    @pytest.mark.parametrize("n", [0, 1, 2, 7, 37, 100, 500])
    def test_noiseless_roundtrip(self, n):
        code = ConvCode()
        rng = random.Random(n)
        bits = [rng.randrange(2) for _ in range(n)]
        assert code.decode(code.encode(bits)) == bits

    def test_encode_output_length(self):
        code = ConvCode()
        enc = code.encode([1, 0, 1])
        assert len(enc) == 2 * (3 + 6)  # info + zero tail, rate 1/2

    def test_zero_input_zero_output(self):
        code = ConvCode()
        assert code.encode([0] * 10) == [0] * 32

    def test_custom_constraint_length(self):
        code = ConvCode(constraint_length=5)
        rng = random.Random(4)
        bits = [rng.randrange(2) for _ in range(50)]
        assert code.decode(code.encode(bits)) == bits


class TestCorrection:
    def test_single_bit_errors_corrected(self):
        code = ConvCode()
        rng = random.Random(5)
        bits = [rng.randrange(2) for _ in range(200)]
        enc = code.encode(bits)
        for pos in (0, 3, 50, 199, 400):
            noisy = list(enc)
            noisy[pos] ^= 1
            assert code.decode(noisy) == bits

    def test_burst_of_five_corrected(self):
        code = ConvCode()
        rng = random.Random(6)
        bits = [rng.randrange(2) for _ in range(200)]
        enc = code.encode(bits)
        noisy = list(enc)
        for pos in range(100, 105):
            noisy[pos] ^= 1
        assert code.decode(noisy) == bits

    @pytest.mark.parametrize("p", [0.01, 0.03])
    def test_bsc_decoded_ber_below_raw(self, p):
        code = ConvCode()
        rng = random.Random(7)
        bits = [rng.randrange(2) for _ in range(4000)]
        enc = code.encode(bits)
        noisy = binary_symmetric_channel(enc, p, seed=99)
        decoded = code.decode(noisy)
        assert bit_error_rate(bits, decoded) < bit_error_rate(enc, noisy)
        assert bit_error_rate(bits, decoded) == 0.0

    def test_bsc_ber_005_improves(self):
        code = ConvCode()
        rng = random.Random(8)
        bits = [rng.randrange(2) for _ in range(4000)]
        enc = code.encode(bits)
        noisy = binary_symmetric_channel(enc, 0.05, seed=3)
        decoded = code.decode(noisy)
        assert bit_error_rate(bits, decoded) < 0.2 * bit_error_rate(enc, noisy)


class TestValidation:
    def test_odd_length_rejected(self):
        with pytest.raises(ValueError):
            ConvCode().decode([0, 1, 0])

    def test_too_short_rejected(self):
        with pytest.raises(ValueError):
            ConvCode().decode([0] * 10)  # < tail*2 bits

    def test_invalid_constraint_length(self):
        with pytest.raises(ValueError):
            ConvCode(constraint_length=1)

    def test_bsc_p_validation(self):
        with pytest.raises(ValueError):
            binary_symmetric_channel([0, 1], 1.5)

    def test_ber_length_mismatch(self):
        with pytest.raises(ValueError):
            bit_error_rate([0, 1], [0])


class TestPerformance:
    def test_decode_25000_bits(self):
        code = ConvCode()
        rng = random.Random(10)
        bits = [rng.randrange(2) for _ in range(25000)]
        enc = code.encode(bits)
        t0 = time.perf_counter()
        decoded = code.decode(enc)
        elapsed = time.perf_counter() - t0
        assert decoded == bits
        assert elapsed < 15.0
