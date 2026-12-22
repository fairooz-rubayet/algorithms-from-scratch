"""Command-line interface: ``lzcompress``.

Usage:
    lzcompress encode FILE [-o OUT]
    lzcompress decode FILE [-o OUT]
    lzcompress demo
"""
from __future__ import annotations

import argparse
import random
import sys
import time
from typing import List, Optional, Sequence

from .codec import compress, decompress


def _encode(args) -> int:
    with open(args.input, "rb") as fh:
        data = fh.read()
    out_path = args.output or (args.input + ".lzc")
    t0 = time.perf_counter()
    blob = compress(data, window_size=args.window_size, max_chain=args.max_chain)
    elapsed = time.perf_counter() - t0
    with open(out_path, "wb") as fh:
        fh.write(blob)
    ratio = (len(blob) / len(data)) if data else 0.0
    print("%s: %d -> %d bytes (ratio %.4f) in %.3fs -> %s"
          % (args.input, len(data), len(blob), ratio, elapsed, out_path))
    return 0


def _decode(args) -> int:
    with open(args.input, "rb") as fh:
        blob = fh.read()
    out_path = args.output or (args.input[:-4] if args.input.endswith(".lzc") else args.input + ".out")
    t0 = time.perf_counter()
    data = decompress(blob)
    elapsed = time.perf_counter() - t0
    with open(out_path, "wb") as fh:
        fh.write(data)
    print("%s: %d -> %d bytes in %.3fs -> %s"
          % (args.input, len(blob), len(data), elapsed, out_path))
    return 0


def _demo() -> int:
    print("lzcompress demo")
    print("-" * 72)
    print("%-22s %10s %10s %8s" % ("sample", "original", "compressed", "ratio"))
    print("-" * 72)
    rng = random.Random(42)
    samples = [
        ("repetitive paragraph",
         (b"The quick brown fox jumps over the lazy dog. " * 40)),
        ("json config",
         b'{"name":"svc","retries":5,"timeout":30,"features":{"a":true,"b":false},'
         b'"hosts":["alpha","beta","alpha","gamma"],"alpha":1,"beta":2}' * 8),
        ("seeded random bytes", rng.randbytes(4096)),
        ("natural text x4",
         b"Pack my box with five dozen liquor jugs. How vexingly quick daft zebras jump! " * 4),
    ]
    for name, data in samples:
        blob = compress(data)
        back = decompress(blob)
        assert back == data, "round-trip failed for %s" % name
        ratio = len(blob) / len(data) if data else 0.0
        print("%-22s %10d %10d %8.4f  round-trip OK" % (name, len(data), len(blob), ratio))
    print("-" * 72)
    big = (b"Lorem ipsum dolor sit amet, consectetur adipiscing elit. " * 9000)[:512 * 1024]
    t0 = time.perf_counter()
    blob = compress(big)
    t_enc = time.perf_counter() - t0
    t0 = time.perf_counter()
    back = decompress(blob)
    t_dec = time.perf_counter() - t0
    assert back == big
    mb = len(big) / (1024 * 1024)
    print("benchmark: 512 KiB text -> %d bytes; encode %.3fs (%.1f MB/s), decode %.3fs (%.1f MB/s)"
          % (len(blob), t_enc, mb / max(t_enc, 1e-9), t_dec, mb / max(t_dec, 1e-9)))
    print("all demo round-trips verified")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="lzcompress", description="LZ77 + Huffman compression")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("demo", help="compress embedded samples and benchmark")

    p_enc = sub.add_parser("encode", help="compress a file")
    p_enc.add_argument("input")
    p_enc.add_argument("-o", "--output", default=None)
    p_enc.add_argument("--window-size", type=int, default=4096)
    p_enc.add_argument("--max-chain", type=int, default=32)

    p_dec = sub.add_parser("decode", help="decompress a file")
    p_dec.add_argument("input")
    p_dec.add_argument("-o", "--output", default=None)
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
