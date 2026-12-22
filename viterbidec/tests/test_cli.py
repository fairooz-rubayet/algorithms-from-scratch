"""Tests for the viterbidec CLI."""
from viterbidec.cli import main


class TestCli:
    def test_demo_succeeds(self, capsys):
        assert main(["demo"]) == 0
        out = capsys.readouterr().out
        assert "brute-force max: identical" in out
        assert "all demo checks passed" in out

    def test_simulate_table(self, capsys):
        assert main(["simulate", "--bits", "2000", "--bers", "0.05", "--seed", "7"]) == 0
        out = capsys.readouterr().out
        assert "decoded BER" in out
        assert "0.05" in out
