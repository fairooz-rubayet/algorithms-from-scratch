"""Tests for bit-level stream I/O."""
import pytest

from lzcompress import BitReader, BitWriter


def roundtrip(writes):
    w = BitWriter()
    for value, count in writes:
        w.write_bits(value, count)
    r = BitReader(w.finish())
    return [r.read_bits(c) for _v, c in writes]


class TestBitWriterReader:
    def test_msb_first_packing(self):
        w = BitWriter()
        w.write_bits(0b101, 3)
        w.write_bits(0b1, 1)
        assert w.finish() == bytes([0b10110000])

    def test_roundtrip_various_widths(self):
        writes = [(0, 1), (1, 1), (5, 3), (255, 8), (4095, 12), (258, 9), (0, 4)]
        assert roundtrip(writes) == [v for v, _c in writes]

    def test_zero_count_write_and_read(self):
        assert roundtrip([(7, 0), (3, 2)]) == [0, 3]

    def test_value_too_wide_rejected(self):
        with pytest.raises(ValueError):
            BitWriter().write_bits(256, 8)

    def test_negative_value_rejected(self):
        with pytest.raises(ValueError):
            BitWriter().write_bits(-1, 4)

    def test_alignment_across_bytes(self):
        writes = [(0xFF, 8)] * 3 + [(0, 5), (31, 5)]
        assert roundtrip(writes) == [v for v, _c in writes]

    def test_read_beyond_end_raises(self):
        r = BitReader(b"\x80")
        assert r.read_bits(8) == 0x80
        with pytest.raises(ValueError):
            r.read_bit()

    def test_empty_stream(self):
        assert BitWriter().finish() == b""
        with pytest.raises(ValueError):
            BitReader(b"").read_bit()

    def test_finish_pads_zeros(self):
        w = BitWriter()
        w.write_bits(1, 1)
        assert w.finish() == b"\x80"
