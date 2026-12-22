"""Tests for the lzcompress CLI."""
from lzcompress.cli import main


class TestCli:
    def test_demo_succeeds(self, capsys):
        assert main(["demo"]) == 0
        out = capsys.readouterr().out
        assert "round-trip OK" in out
        assert "all demo round-trips verified" in out

    def test_encode_decode_files(self, tmp_path, capsys):
        src = tmp_path / "data.txt"
        payload = b"hello hello hello, compressible world! " * 50
        src.write_bytes(payload)
        enc = tmp_path / "data.lzc"
        assert main(["encode", str(src), "-o", str(enc)]) == 0
        out = capsys.readouterr().out
        assert "ratio" in out
        assert enc.exists() and enc.stat().st_size < len(payload)

        dec = tmp_path / "back.txt"
        assert main(["decode", str(enc), "-o", str(dec)]) == 0
        assert dec.read_bytes() == payload

    def test_encode_default_output_name(self, tmp_path):
        src = tmp_path / "x.bin"
        src.write_bytes(b"\x00\x01\x02" * 100)
        assert main(["encode", str(src)]) == 0
        assert (tmp_path / "x.bin.lzc").exists()

    def test_decode_default_output_strips_lzc(self, tmp_path):
        src = tmp_path / "y.bin"
        src.write_bytes(b"pattern pattern pattern" * 20)
        assert main(["encode", str(src), "-o", str(tmp_path / "y.lzc")]) == 0
        assert main(["decode", str(tmp_path / "y.lzc")]) == 0
        assert (tmp_path / "y").read_bytes() == src.read_bytes()
