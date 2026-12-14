"""Command-line interface: ``viterbidec``.

Usage:
    viterbidec demo
    viterbidec simulate --bits 10000 --bers 0.01,0.03,0.05,0.1 --seed 7
"""
from __future__ import annotations

import argparse
import itertools
import math
import random
import sys
import time
from typing import List, Optional, Sequence

from .convolutional import ConvCode, binary_symmetric_channel, bit_error_rate
from .trellis import hmm_viterbi


def _hmm_toy():
    """2-state HMM example checked against brute-force enumeration."""
    # states: 0="calm", 1="storm"; observations: fair/rainy symbols 0/1
    initial = [math.log(0.8), math.log(0.2)]
    trans = [[math.log(0.9), math.log(0.1)],
             [math.log(0.2), math.log(0.8)]]
    emit = [[math.log(0.9), math.log(0.3)],
            [math.log(0.1), math.log(0.7)]]
    obs = [0, 0, 1, 1, 0, 1, 1]
    emit_logp = [[emit[s][o] for s in range(2)] for o in obs]
    path, logp = hmm_viterbi(initial, trans, emit_logp)

    best_path, best_logp = None, -math.inf
    for cand in itertools.product(range(2), repeat=len(obs)):
        lp = initial[cand[0]] + emit_logp[0][cand[0]]
        for t in range(1, len(obs)):
            lp += trans[cand[t - 1]][cand[t]] + emit_logp[t][cand[t]]
        if lp > best_logp:
            best_logp, best_path = lp, list(cand)
    assert path == best_path and abs(logp - best_logp) < 1e-12
    return path, logp


def _simulate(bits_n: int, bers: List[float], seed: int) -> int:
    code = ConvCode()
    rng = random.Random(seed)
    bits = [rng.randrange(2) for _ in range(bits_n)]
    encoded = code.encode(bits)
    print("simulate: %d info bits, K=7 rate-1/2, seed=%d" % (bits_n, seed))
    print("%-8s %12s %12s" % ("p", "raw BER", "decoded BER"))
    print("-" * 36)
    for p in bers:
        noisy = binary_symmetric_channel(encoded, p, seed=seed * 1000 + int(p * 1000))
        decoded = code.decode(noisy)
        raw_ber = bit_error_rate(encoded, noisy)
        dec_ber = bit_error_rate(bits, decoded)
        print("%-8.2f %12.4f %12.4f" % (p, raw_ber, dec_ber))
    return 0


def _demo() -> int:
    print("viterbidec demo")
    print("-" * 58)
    path, logp = _hmm_toy()
    print("HMM toy: observations [0,0,1,1,0,1,1]")
    print("  viterbi path   : %s" % path)
    print("  brute-force max: identical (logp=%.4f)" % logp)
    print("-" * 58)
    _simulate(4000, [0.0, 0.01, 0.03, 0.05, 0.10], seed=7)
    print("-" * 58)
    code = ConvCode()
    rng = random.Random(3)
    bits = [rng.randrange(2) for _ in range(20000)]
    t0 = time.perf_counter()
    enc = code.encode(bits)
    t_enc = time.perf_counter() - t0
    t0 = time.perf_counter()
    dec = code.decode(enc)
    t_dec = time.perf_counter() - t0
    assert dec == bits
    print("benchmark: 20000 info bits: encode %.3fs, decode %.3fs (%.0f info bit/s)"
          % (t_enc, t_dec, 20000 / max(t_dec, 1e-9)))
    print("all demo checks passed")
    return 0


def _parse_bers(text: str) -> List[float]:
    return [float(x) for x in text.split(",") if x.strip()]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="viterbidec", description="Viterbi decoding (HMM + convolutional)")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("demo", help="HMM toy + convolutional BER table + benchmark")
    p = sub.add_parser("simulate", help="BER comparison over a binary symmetric channel")
    p.add_argument("--bits", type=int, default=10000)
    p.add_argument("--bers", type=_parse_bers, default=_parse_bers("0.01,0.03,0.05,0.1"))
    p.add_argument("--seed", type=int, default=7)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "demo":
        return _demo()
    return _simulate(args.bits, args.bers, args.seed)


if __name__ == "__main__":
    sys.exit(main())
