"""Canonical Huffman codes with a maximum code length.

Code *lengths* come from a textbook Huffman tree over symbol
frequencies; if any length exceeds ``max_len`` (15, the DEFLATE
limit), lengths are clamped and the Kraft sum repaired back to a
complete prefix code.  *Canonical* assignment (sort by
``(length, symbol)``, count upward, shift on length growth) then
derives the actual codes from lengths alone -- which is all the
stream header needs to store, and all the decoder needs to rebuild
the table.
"""
from __future__ import annotations

import heapq
from typing import Dict, List, Tuple


def _huffman_lengths(freqs: Dict[int, int]) -> Dict[int, int]:
    """Code lengths from an unconstrained Huffman tree."""
    if not freqs:
        return {}
    if len(freqs) == 1:
        return {next(iter(freqs)): 1}
    # nodes: (freq, tiebreak, symbol_or_None, left, right)
    heap: List[Tuple[int, int, object]] = []
    counter = 0
    for sym in sorted(freqs):
        heapq.heappush(heap, (freqs[sym], counter, ("leaf", sym)))
        counter += 1
    while len(heap) > 1:
        f1, _t1, n1 = heapq.heappop(heap)
        f2, _t2, n2 = heapq.heappop(heap)
        heapq.heappush(heap, (f1 + f2, counter, ("node", n1, n2)))
        counter += 1
    lengths: Dict[int, int] = {}

    def walk(node, depth):
        if node[0] == "leaf":
            lengths[node[1]] = max(depth, 1)
        else:
            walk(node[1], depth + 1)
            walk(node[2], depth + 1)

    walk(heap[0][2], 0)
    return lengths


def _kraft_units(lengths: Dict[int, int], max_len: int) -> int:
    """Kraft sum scaled by 2**max_len (complete code == 2**max_len)."""
    return sum(1 << (max_len - l) for l in lengths.values())


def limit_lengths(lengths: Dict[int, int], max_len: int = 15) -> Dict[int, int]:
    """Clamp lengths to ``max_len`` and repair the Kraft sum to complete."""
    if len(lengths) <= 1:
        return dict(lengths)
    out = {s: min(l, max_len) for s, l in lengths.items()}
    target = 1 << max_len
    # Too many short codes (kraft > target): lengthen the shortest codes.
    while _kraft_units(out, max_len) > target:
        cand = min((l for l in out.values() if l < max_len), default=None)
        if cand is None:
            break
        for s in sorted(out):
            if out[s] == cand:
                out[s] += 1
                break
    # Incomplete (kraft < target): shorten the longest codes.
    while _kraft_units(out, max_len) < target:
        cand = max(out.values(), default=0)
        if cand <= 1:
            break
        for s in sorted(out, reverse=True):
            if out[s] == cand:
                out[s] -= 1
                break
    return out


def build_code_lengths(freqs: Dict[int, int], max_len: int = 15) -> Dict[int, int]:
    """Length-limited Huffman code lengths for a frequency table."""
    if not freqs:
        return {}
    if len(freqs) == 1:
        return {next(iter(freqs)): 1}
    return limit_lengths(_huffman_lengths(freqs), max_len)


def canonical_codes(lengths: Dict[int, int]) -> Dict[int, Tuple[int, int]]:
    """Map symbol -> (code, length) via canonical assignment."""
    codes: Dict[int, Tuple[int, int]] = {}
    code = 0
    prev_len = 0
    for sym, length in sorted(lengths.items(), key=lambda kv: (kv[1], kv[0])):
        code <<= (length - prev_len)
        codes[sym] = (code, length)
        code += 1
        prev_len = length
    return codes
