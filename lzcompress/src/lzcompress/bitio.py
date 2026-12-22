"""MSB-first bit stream writer/reader.

Bits are packed most-significant-first (the DEFLATE convention):
``write_bits(0b101, 3)`` followed by ``write_bits(0b1, 1)`` produces
the byte ``0b10110000`` after flushing (zero padding in the low bits
of the final byte).
"""
from __future__ import annotations

from typing import List


class BitWriter:
    """Accumulates bits into a bytearray."""

    def __init__(self) -> None:
        self._buf = bytearray()
        self._acc = 0
        self._nbits = 0  # valid bits currently in _acc

    def write_bits(self, value: int, count: int) -> None:
        if count < 0:
            raise ValueError("count must be non-negative")
        if count == 0:
            return
        if value < 0 or value >= (1 << count):
            raise ValueError("value %r does not fit in %d bits" % (value, count))
        self._acc = (self._acc << count) | value
        self._nbits += count
        while self._nbits >= 8:
            self._nbits -= 8
            self._buf.append((self._acc >> self._nbits) & 0xFF)
            self._acc &= (1 << self._nbits) - 1 if self._nbits else 0

    def write_bit(self, bit: int) -> None:
        self.write_bits(bit & 1, 1)

    def finish(self) -> bytes:
        """Flush, zero-padding the final partial byte."""
        if self._nbits:
            self._buf.append((self._acc << (8 - self._nbits)) & 0xFF)
            self._acc = 0
            self._nbits = 0
        return bytes(self._buf)


class BitReader:
    """Reads MSB-first bits; raises ValueError past the end."""

    def __init__(self, data: bytes) -> None:
        self._data = data
        self._pos = 0  # byte index
        self._acc = 0
        self._nbits = 0

    def _fill(self, need: int) -> None:
        while self._nbits < need:
            if self._pos >= len(self._data):
                raise ValueError("unexpected end of bit stream")
            self._acc = (self._acc << 8) | self._data[self._pos]
            self._pos += 1
            self._nbits += 8

    def read_bits(self, count: int) -> int:
        if count < 0:
            raise ValueError("count must be non-negative")
        if count == 0:
            return 0
        self._fill(count)
        self._nbits -= count
        value = (self._acc >> self._nbits) & ((1 << count) - 1)
        self._acc &= (1 << self._nbits) - 1 if self._nbits else 0
        return value

    def read_bit(self) -> int:
        return self.read_bits(1)

    @property
    def remaining_bytes(self) -> int:
        return len(self._data) - self._pos
