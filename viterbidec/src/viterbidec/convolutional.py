"""Rate-1/2 convolutional code (K=7, NASA polynomials) and its decoder.

The encoder is a 7-tap feedforward shift register: each input bit
produces two output bits by parity against generator taps
``0x171``/``0x133`` (octal 171/133, the Voyager-era standard).
Six zero tail bits flush the register so the decoder knows the
trellis must end in state 0.

Decoding is hard-decision Viterbi over the 64-state trellis with
Hamming branch metrics -- the streaming specialization of the
generic DP in :mod:`~viterbidec.trellis`: O(states) work per input
bit, predecessor choices stored for traceback, final state pinned
to the zero-tail state.  A binary symmetric channel helper with a
seeded RNG is included for BER experiments.
"""
from __future__ import annotations

import random
from typing import List, Sequence, Tuple


def _parity(x: int) -> int:
    return bin(x).count("1") & 1


class ConvCode:
    """K=7 rate-1/2 convolutional code."""

    def __init__(self, poly1: int = 0o171, poly2: int = 0o133, constraint_length: int = 7) -> None:
        if constraint_length < 2:
            raise ValueError("constraint length must be at least 2")
        self.poly1 = poly1
        self.poly2 = poly2
        self.K = constraint_length
        self.n_states = 1 << (constraint_length - 1)
        self.tail_length = constraint_length - 1
        # Precomputed trellis: _trans[state][bit] = (next_state, out1, out2).
        # The decode hot loop is then pure table lookups and additions.
        self._trans: List[List[Tuple[int, int, int]]] = []
        for state in range(self.n_states):
            row = []
            for bit in (0, 1):
                window = (bit << (constraint_length - 1)) | state
                nxt = (bit << (constraint_length - 2)) | (state >> 1)
                row.append((nxt, _parity(window & poly1), _parity(window & poly2)))
            self._trans.append(row)

    def encode(self, bits: Sequence[int]) -> List[int]:
        """Encode info bits; zero-tail termination appends K-1 zero bits."""
        state = 0
        out: List[int] = []
        trans = self._trans
        for bit in list(bits) + [0] * self.tail_length:
            nxt, o1, o2 = trans[state][bit & 1]
            out.append(o1)
            out.append(o2)
            state = nxt
        return out

    def decode(self, received: Sequence[int]) -> List[int]:
        """Viterbi-decode a received bit stream (hard decisions).

        Returns the info bits (zero tail stripped).  The received
        length must be even and include the tail.
        """
        if len(received) % 2:
            raise ValueError("received length must be even (rate 1/2 pairs)")
        steps = len(received) // 2
        if steps < self.tail_length:
            raise ValueError("received stream too short for zero-tail codeword")
        inf = float("inf")
        dp = [inf] * self.n_states
        dp[0] = 0.0
        trans = self._trans
        n_states = self.n_states
        # predecessors[t][next_state] = (prev_state, input_bit)
        backpointers: List[List[int]] = []
        emit_bits: List[List[int]] = []
        for t in range(steps):
            r1, r2 = received[2 * t] & 1, received[2 * t + 1] & 1
            new_dp = [inf] * n_states
            bp = [0] * n_states
            eb = [0] * n_states
            for prev in range(n_states):
                base = dp[prev]
                if base == inf:
                    continue
                row = trans[prev]
                nxt0, o10, o20 = row[0]
                metric = base + (o10 != r1) + (o20 != r2)
                if metric < new_dp[nxt0]:
                    new_dp[nxt0] = metric
                    bp[nxt0] = prev
                    eb[nxt0] = 0
                nxt1, o11, o21 = row[1]
                metric = base + (o11 != r1) + (o21 != r2)
                if metric < new_dp[nxt1]:
                    new_dp[nxt1] = metric
                    bp[nxt1] = prev
                    eb[nxt1] = 1
            backpointers.append(bp)
            emit_bits.append(eb)
            dp = new_dp

        # zero tail: final state must be 0
        bits_rev: List[int] = []
        state = 0
        for t in range(steps - 1, -1, -1):
            bits_rev.append(emit_bits[t][state])
            state = backpointers[t][state]
        bits_rev.reverse()
        return bits_rev[: steps - self.tail_length]


def binary_symmetric_channel(bits: Sequence[int], p: float, seed: int = 0) -> List[int]:
    """Flip each bit independently with probability ``p`` (seeded)."""
    if not 0.0 <= p <= 1.0:
        raise ValueError("p must be in [0, 1]")
    rng = random.Random(seed)
    return [(b & 1) ^ (1 if rng.random() < p else 0) for b in bits]


def bit_error_rate(a: Sequence[int], b: Sequence[int]) -> float:
    if len(a) != len(b):
        raise ValueError("cannot compare sequences of different lengths")
    if not a:
        return 0.0
    return sum(1 for x, y in zip(a, b) if (x & 1) != (y & 1)) / len(a)
