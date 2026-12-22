"""Tests for the houghlines CLI."""
from houghlines.cli import main
from houghlines.image import draw_line, make_image, save_pgm


class TestCli:
    def test_demo_succeeds(self, capsys):
        assert main(["demo"]) == 0
        out = capsys.readouterr().out
        assert "precision=1.00 recall=1.00" in out
        assert "all demo checks passed" in out

    def test_detect_pgm(self, tmp_path, capsys):
        grid = make_image(100, 60)
        draw_line(grid, 10, 30, 90, 30, value=255)
        path = tmp_path / "scene.pgm"
        save_pgm(grid, str(path))
        assert main(["detect", str(path), "--threshold", "30", "--min-length", "20"]) == 0
        out = capsys.readouterr().out
        assert "1 segments" in out
        assert "len=" in out

    def test_detect_ascii_with_overlay(self, tmp_path, capsys):
        grid = make_image(40, 15)
        draw_line(grid, 5, 7, 35, 7)
        path = tmp_path / "scene.txt"
        path.write_text("\n".join("".join("#" if v else "." for v in row) for row in grid),
                        encoding="utf-8")
        assert main(["detect", str(path), "--threshold", "15", "--min-length", "10",
                     "--ascii"]) == 0
        out = capsys.readouterr().out
        assert "*" in out  # overlay draws the detected segment
