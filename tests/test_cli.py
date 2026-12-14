"""Tests for the myersdiff CLI."""
from myersdiff.cli import main


class TestCli:
    def test_demo_succeeds(self, capsys):
        assert main(["demo"]) == 0
        out = capsys.readouterr().out
        assert "benchmark:" in out
        assert "all demo round-trips verified" in out

    def test_diff_files(self, tmp_path, capsys):
        fa = tmp_path / "a.txt"
        fb = tmp_path / "b.txt"
        fa.write_text("one\ntwo\nthree\n", encoding="utf-8")
        fb.write_text("one\n2\nthree\nfour\n", encoding="utf-8")
        assert main(["diff", str(fa), str(fb)]) == 0
        out = capsys.readouterr().out
        assert "-two" in out
        assert "+2" in out
        assert "@@" in out

    def test_bare_shorthand(self, tmp_path, capsys):
        fa = tmp_path / "a.txt"
        fb = tmp_path / "b.txt"
        fa.write_text("x\n", encoding="utf-8")
        fb.write_text("y\n", encoding="utf-8")
        assert main([str(fa), str(fb)]) == 0
        assert "-x" in capsys.readouterr().out

    def test_stats_flag(self, tmp_path, capsys):
        fa = tmp_path / "a.txt"
        fb = tmp_path / "b.txt"
        fa.write_text("a\nb\nc\n", encoding="utf-8")
        fb.write_text("a\nx\nc\nd\n", encoding="utf-8")
        assert main(["diff", str(fa), str(fb), "--stats"]) == 0
        out = capsys.readouterr().out
        assert "added=2" in out and "removed=1" in out

    def test_linear_space_flag(self, tmp_path, capsys):
        fa = tmp_path / "a.txt"
        fb = tmp_path / "b.txt"
        fa.write_text("a\nb\n", encoding="utf-8")
        fb.write_text("a\nc\n", encoding="utf-8")
        assert main(["diff", str(fa), str(fb), "--linear-space"]) == 0
        assert "+c" in capsys.readouterr().out

    def test_identical_files_print_nothing(self, tmp_path, capsys):
        fa = tmp_path / "a.txt"
        fa.write_text("same\n", encoding="utf-8")
        assert main(["diff", str(fa), str(fa)]) == 0
        assert capsys.readouterr().out == ""
