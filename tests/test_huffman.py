"""Tests for canonical Huffman code construction."""
import math

import pytest

from lzcompress import build_code_lengths, canonical_codes


def kraft(lengths):
    return sum(2.0 ** -l for l in lengths.values())


def is_prefix_free(codes):
    strs = {sym: format(code, "0%db" % ln) for sym, (code, ln) in codes.items()}
    items = list(strs.values())
    for i, a in enumerate(items):
        for j, b in enumerate(items):
            if i != j and b.startswith(a):
                return False
    return True


class TestCodeLengths:
    def test_empty(self):
        assert build_code_lengths({}) == {}

    def test_single_symbol(self):
        assert build_code_lengths({65: 100}) == {65: 1}

    def test_two_symbols(self):
        lengths = build_code_lengths({97: 5, 98: 9})
        assert lengths == {97: 1, 98: 1}

    def test_kraft_equality(self):
        freqs = {i: f for i, f in enumerate([1, 2, 4, 8, 16, 32, 64])}
        lengths = build_code_lengths(freqs)
        assert kraft(lengths) == pytest.approx(1.0)

    def test_max_length_limit(self):
        freqs = {i: 2 ** i for i in range(20)}
        lengths = build_code_lengths(freqs, max_len=15)
        assert max(lengths.values()) <= 15
        assert kraft(lengths) <= 1.0 + 1e-12

    def test_average_length_within_entropy_bound(self):
        freqs = {97: 50, 98: 25, 99: 12, 100: 6, 101: 3, 102: 2, 103: 1, 104: 1}
        total = sum(freqs.values())
        entropy = -sum((f / total) * math.log2(f / total) for f in freqs.values())
        lengths = build_code_lengths(freqs)
        avg = sum(freqs[s] * lengths[s] for s in freqs) / total
        assert entropy <= avg < entropy + 1.0


class TestCanonicalCodes:
    def test_assignment_order(self):
        lengths = {98: 2, 97: 2, 99: 1}
        codes = canonical_codes(lengths)
        assert codes[99] == (0, 1)
        assert codes[97] == (0b10, 2)
        assert codes[98] == (0b11, 2)

    @pytest.mark.parametrize("freqs", [
        {0: 10, 1: 10},
        {i: i + 1 for i in range(30)},
        {i: 2 ** (i % 7) for i in range(50)},
    ])
    def test_prefix_free(self, freqs):
        codes = canonical_codes(build_code_lengths(freqs))
        assert is_prefix_free(codes)

    def test_codes_fit_lengths(self):
        lengths = build_code_lengths({i: 3 ** (i % 5) + 1 for i in range(40)})
        for sym, (code, ln) in canonical_codes(lengths).items():
            assert ln == lengths[sym]
            assert 0 <= code < (1 << ln)
