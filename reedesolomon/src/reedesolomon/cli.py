"""Command-line interface: ``reedesolomon``.

Usage:
    reedesolomon encode FILE --n 255 --k 31 -o out.bin
    reedesolomon decode FILE --n 255 --k 31 -o out.bin [--erase 3,17,250]
    reedesolomon demo

Files are processed in (n, k) blocks.  ``--erase`` positions are
positions within each block.
"""
from __future__ import annotations

import argparse
import random
import sys
import time
from typing import List, Optional, Sequence

from .reed_solomon import RSCode, UncorrectableError


def _blocks(data: bytes, size: int):
    return [data[i:i + size] for i in range(0, len(data), size)]


def _encode(args) -> int:
    code = RSCode(args.n, args.k)
    with open(args.input, "rb") as fh:
        data = fh.read()
    if len(data) % args.k:
        raise SystemExit("input length %d is not a multiple of k=%d" % (len(data), args.k))
    out = b"".join(code.encode(b) for b in _blocks(data, args.k))
    with open(args.output, "wb") as fh:
        fh.write(out)
    print("%s: %d -> %d bytes (RS(%d,%d), %d blocks)"
          % (args.input, len(data), len(out), args.n, args.k, len(out) // args.n))
    return 0


def _decode(args) -> int:
    code = RSCode(args.n, args.k)
    with open(args.input, "rb") as fh:
        data = fh.read()
    if len(data) % args.n:
        raise SystemExit("input length %d is not a multiple of n=%d" % (len(data), args.n))
    erasures = None
    if args.erase:
        erasures = [int(x) for x in args.erase.split(",") if x.strip()]
    try:
        out = b"".join(
            code.decode(b, erasures=erasures) for b in _blocks(data, args.n)
        )
    except UncorrectableError as exc:
        print("decode failed: %s" % exc, file=sys.stderr)
        return 1
    with open(args.output, "wb") as fh:
        fh.write(out)
    print("%s: %d -> %d bytes (RS(%d,%d))" % (args.input, len(data), len(out), args.n, args.k))
    return 0


def _demo() -> int:
    print("reedesolomon demo")
    print("-" * 72)
    rng = random.Random(2024)
    for (n, k) in [(15, 9), (255, 223), (255, 31)]:
        code = RSCode(n, k)
        nsym, t = code.nsym, code.nsym // 2
        msg = rng.randbytes(k)
        cw = code.encode(msg)
        print("RS(%d,%d): nsym=%d, corrects %d errors" % (n, k, nsym, t))
        for faults in (0, 1, t, t + 1):
            bad = bytearray(cw)
            for pos in rng.sample(range(n), faults):
                bad[pos] ^= rng.randbytes(1)[0] or 1
            try:
                ok = code.decode(bytes(bad)) == msg
                verdict = "recovered" if ok else "WRONG RESULT"
            except UncorrectableError:
                verdict = "uncorrectable (expected)" if faults > t else "FAIL: not corrected"
            print("  %4d random symbol errors -> %s" % (faults, verdict))
            assert verdict != "WRONG RESULT" and not verdict.startswith("FAIL")
        # erasure channel: nsym known-bad positions
        bad = bytearray(cw)
        epos = rng.sample(range(n), nsym)
        for pos in epos:
            bad[pos] = 0
        assert code.decode(bytes(bad), erasures=epos) == msg
        print("  %4d erasures (known positions) -> recovered" % nsym)
    print("-" * 72)
    code = RSCode(255, 223)
    blocks = [rng.randbytes(223) for _ in range(200)]
    t0 = time.perf_counter()
    encoded = [code.encode(b) for b in blocks]
    t_enc = time.perf_counter() - t0
    damaged = []
    for cw in encoded:
        b = bytearray(cw)
        for pos in rng.sample(range(255), 5):
            b[pos] ^= rng.randbytes(1)[0] or 1
        damaged.append(bytes(b))
    t0 = time.perf_counter()
    for b, orig in zip(damaged, blocks):
        assert code.decode(b) == orig
    t_dec = time.perf_counter() - t0
    print("benchmark: 200 x RS(255,223): encode %.3fs, decode(5 errors each) %.3fs"
          % (t_enc, t_dec))
    print("all demo checks passed")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="reedesolomon", description="Reed-Solomon error correction")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("demo", help="error/erasure correction table + benchmark")

    p_enc = sub.add_parser("encode", help="encode a file in (n,k) blocks")
    p_enc.add_argument("input")
    p_enc.add_argument("-o", "--output", required=True)
    p_enc.add_argument("--n", type=int, default=255)
    p_enc.add_argument("--k", type=int, default=31)

    p_dec = sub.add_parser("decode", help="decode a file in (n,k) blocks")
    p_dec.add_argument("input")
    p_dec.add_argument("-o", "--output", required=True)
    p_dec.add_argument("--n", type=int, default=255)
    p_dec.add_argument("--k", type=int, default=31)
    p_dec.add_argument("--erase", default=None, help="comma-separated in-block erasure positions")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "demo":
        return _demo()
    if args.command == "encode":
        return _encode(args)
    return _decode(args)


if __name__ == "__main__":
    sys.exit(main())
