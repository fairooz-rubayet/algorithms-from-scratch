"""Tests for the full compress/decompress codec."""
import random
import time

import pytest

from lzcompress import compress, decompress

TEXT = (b"The quick brown fox jumps over the lazy dog. " * 30)
JSONISH = (b'{"host":"alpha","port":8080,"hosts":["a","b","a"],"alpha":1}' * 20)


def roundtrip(data, **kw):
    assert decompress(compress(data, **kw)) == data


class TestRoundTrip:
    def test_empty(self):
        assert decompress(compress(b"")) == b""

    def test_one_byte(self):
        roundtrip(b"x")

    def test_two_distinct(self):
        roundtrip(b"ab")

    def test_highly_repetitive_ratio(self):
        data = b"abcabcabc" * 1000
        blob = compress(data)
        assert decompress(blob) == data
        assert len(blob) < 0.1 * len(data)

    def test_english_like_text(self):
        roundtrip(TEXT)

    def test_json_like(self):
        roundtrip(JSONISH)

    def test_random_bytes(self):
        roundtrip(random.Random(42).randbytes(10000))

    def test_binary_long_range_repeat(self):
        rng = random.Random(7)
        block = rng.randbytes(500)
        data = block + rng.randbytes(2000) + block
        roundtrip(data)

    def test_all_byte_values(self):
        roundtrip(bytes(range(256)) * 20)

    def test_custom_window(self):
        roundtrip(TEXT, window_size=64)

    @pytest.mark.parametrize("seed", range(8))
    def test_seeded_mixed(self, seed):
        rng = random.Random(900 + seed)
        words = [b"alpha", b"beta", b"gamma", b"delta", b" "]
        data = b"".join(rng.choice(words) for _ in range(2000))
        roundtrip(data)


class TestCorruption:
    def test_bad_magic(self):
        blob = bytearray(compress(b"hello world hello"))
        blob[0] = 0x58
        with pytest.raises(ValueError):
            decompress(bytes(blob))

    def test_truncated_header(self):
        with pytest.raises(ValueError):
            decompress(compress(b"hello")[:5])

    def test_empty_blob(self):
        with pytest.raises(ValueError):
            decompress(b"")

    def test_truncated_payload(self):
        blob = compress(random.Random(3).randbytes(4000))
        with pytest.raises(ValueError):
            decompress(blob[:-3])


class TestPerformance:
    def test_1mb_random_roundtrip(self):
        data = random.Random(11).randbytes(1 << 20)
        t0 = time.perf_counter()
        blob = compress(data)
        back = decompress(blob)
        elapsed = time.perf_counter() - t0
        assert back == data
        # Generous bound: correctness is the real check; wall-clock varies on shared CI runners.
        assert elapsed < 30.0

    def test_512kib_text_roundtrip(self):
        data = (TEXT * 400)[:512 * 1024]
        t0 = time.perf_counter()
        blob = compress(data)
        back = decompress(blob)
        elapsed = time.perf_counter() - t0
        assert back == data
        assert elapsed < 10.0
        assert len(blob) < 0.2 * len(data)
