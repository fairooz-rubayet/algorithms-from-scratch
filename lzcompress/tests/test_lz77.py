"""Tests for the LZ77 tokenizer (vs a naive reference matcher)."""
import random

import pytest

from lzcompress import tokenize
from lzcompress.lz77 import Token


def naive_tokenize(data, window_size=4096, max_match_length=258):
    n = len(data)
    toks = []
    i = 0
    while i < n:
        best_len, best_dist = 2, 0
        for j in range(i - 1, max(-1, i - window_size - 1), -1):
            length = 0
            while (length < max_match_length and i + length < n
                   and data[j + length] == data[i + length]):
                length += 1
            if length > best_len:
                best_len, best_dist = length, i - j
        if best_len >= 3:
            toks.append(Token(False, best_dist, best_len))
            i += best_len
        else:
            toks.append(Token(True, data[i], 1))
            i += 1
    return toks


class TestTokenizer:
    def test_empty(self):
        assert tokenize(b"") == []

    def test_all_literals_when_no_repeats(self):
        toks = tokenize(b"abcdef")
        assert all(t.is_literal for t in toks)
        assert [t.value for t in toks] == list(b"abcdef")

    def test_simple_repeat(self):
        toks = tokenize(b"abcabcabcabc")
        assert toks[:3] == [Token(True, 97, 1), Token(True, 98, 1), Token(True, 99, 1)]
        assert toks[3] == Token(False, 3, 9)

    def test_overlapping_run(self):
        toks = tokenize(b"a" * 20)
        assert toks[0] == Token(True, 97, 1)
        assert toks[1] == Token(False, 1, 19)

    def test_window_limit_blocks_far_match(self):
        data = b"ABC" + b"\x00" * 5000 + b"ABC"
        toks = tokenize(data, window_size=4096)
        assert toks[-1] == Token(True, 67, 1)  # final 'C' is a literal
        assert toks[-2] == Token(True, 66, 1)
        assert toks[-3] == Token(True, 65, 1)

    def test_large_window_allows_far_match(self):
        data = b"ABC" + b"\x00" * 5000 + b"ABC"
        toks = tokenize(data, window_size=8192)
        assert toks[-1].is_literal is False
        assert toks[-1].value == 5003

    @pytest.mark.parametrize("seed", range(12))
    def test_equivalent_to_naive(self, seed):
        rng = random.Random(3100 + seed)
        alphabet = b"abcd"
        data = bytes(rng.choice(alphabet) for _ in range(120))
        fast = tokenize(data, max_chain=None)
        slow = naive_tokenize(data)
        assert fast == slow

    def test_max_match_length_respected(self):
        toks = tokenize(b"ab" * 5000, max_match_length=100)
        for t in toks:
            if not t.is_literal:
                assert t.length <= 100
