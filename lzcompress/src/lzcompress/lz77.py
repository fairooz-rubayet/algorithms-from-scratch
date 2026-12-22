"""LZ77 tokenization with hash-chain match finding.

A naive matcher compares the current position against every position
in the sliding window -- O(window) work per input byte.  Instead we
hash each 3-byte sequence to the most recent position having that
prefix and follow a chain of older positions with the same hash
(``prev`` links), examining at most ``max_chain`` candidates.  This
finds the same longest match in the overwhelming majority of cases
at a fraction of the cost (the same trade-off zlib makes); pass
``max_chain=None`` for an exhaustive search.
"""
from __future__ import annotations

from typing import List, NamedTuple, Optional


class Token(NamedTuple):
    is_literal: bool
    value: int    # literal byte, or match distance when not literal
    length: int   # 1 for literals; match length otherwise


def tokenize(
    data: bytes,
    window_size: int = 4096,
    max_match_length: int = 258,
    max_chain: Optional[int] = 32,
) -> List[Token]:
    """Split ``data`` into literal/match tokens.

    Matches have length >= 3 and distance <= ``window_size``; overlapping
    matches (length > distance) are allowed and decode byte-by-byte.
    """
    n = len(data)
    tokens: List[Token] = []
    if n == 0:
        return tokens
    head = {}
    prev = [-1] * n

    def insert(i: int) -> None:
        if i + 2 < n:
            key = (data[i] << 16) | (data[i + 1] << 8) | data[i + 2]
            prev[i] = head.get(key, -1)
            head[key] = i

    i = 0
    while i < n:
        best_len = 2  # require >= 3 to emit a match
        best_dist = 0
        if i + 2 < n:
            key = (data[i] << 16) | (data[i + 1] << 8) | data[i + 2]
            j = head.get(key, -1)
            steps = 0
            while j >= 0 and i - j <= window_size:
                if max_chain is not None and steps >= max_chain:
                    break
                length = 0
                while (length < max_match_length and i + length < n
                       and data[j + length] == data[i + length]):
                    length += 1
                if length > best_len:
                    best_len = length
                    best_dist = i - j
                    if length >= max_match_length:
                        break
                j = prev[j]
                steps += 1
        if best_len >= 3:
            tokens.append(Token(False, best_dist, best_len))
            for p in range(i, i + best_len):
                insert(p)
            i += best_len
        else:
            tokens.append(Token(True, data[i], 1))
            insert(i)
            i += 1
    return tokens
