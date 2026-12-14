"""Tests for the reedesolomon CLI."""
from reedesolomon.cli import main


class TestCli:
    def test_demo_succeeds(self, capsys):
        assert main(["demo"]) == 0
        out = capsys.readouterr().out
        assert "recovered" in out
        assert "all demo checks passed" in out

    def test_encode_decode_files(self, tmp_path, capsys):
        src = tmp_path / "msg.bin"
        payload = bytes(range(62))  # two RS(255,31) blocks -> use k=31
        src.write_bytes(payload)
        enc = tmp_path / "enc.bin"
        assert main(["encode", str(src), "-o", str(enc), "--n", "255", "--k", "31"]) == 0
        assert enc.stat().st_size == 510
        dec = tmp_path / "dec.bin"
        assert main(["decode", str(enc), "-o", str(dec), "--n", "255", "--k", "31"]) == 0
        assert dec.read_bytes() == payload

    def test_decode_corrects_corruption(self, tmp_path):
        src = tmp_path / "msg.bin"
        payload = b"hello reed-solomon world!!"  # 26 bytes -> RS(15,9) needs multiple of 9
        payload = payload + b"#" * ((9 - len(payload) % 9) % 9)
        src.write_bytes(payload)
        enc = tmp_path / "enc.bin"
        assert main(["encode", str(src), "-o", str(enc), "--n", "15", "--k", "9"]) == 0
        blob = bytearray(enc.read_bytes())
        blob[1] ^= 0xFF
        blob[16] ^= 0x0F
        enc.write_bytes(bytes(blob))
        dec = tmp_path / "dec.bin"
        assert main(["decode", str(enc), "-o", str(dec), "--n", "15", "--k", "9"]) == 0
        assert dec.read_bytes() == payload

    def test_decode_with_erasures(self, tmp_path):
        src = tmp_path / "msg.bin"
        payload = bytes(range(18))  # 2 blocks of RS(15,9)
        src.write_bytes(payload)
        enc = tmp_path / "enc.bin"
        assert main(["encode", str(src), "-o", str(enc), "--n", "15", "--k", "9"]) == 0
        blob = bytearray(enc.read_bytes())
        for blk_start in (0, 15):
            for pos in range(6):  # erase nsym=6 positions in each block
                blob[blk_start + pos] = 0
        enc.write_bytes(bytes(blob))
        dec = tmp_path / "dec.bin"
        assert main(["decode", str(enc), "-o", str(dec), "--n", "15", "--k", "9",
                     "--erase", "0,1,2,3,4,5"]) == 0
        assert dec.read_bytes() == payload
