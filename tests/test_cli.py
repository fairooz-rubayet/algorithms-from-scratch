"""Tests for the astargrid CLI."""
from astargrid.cli import main


class TestCli:
    def test_demo_succeeds(self, capsys):
        assert main(["demo"]) == 0
        out = capsys.readouterr().out
        assert "costs identical" in out
        assert "A* exp" in out

    def test_map_command(self, tmp_path, capsys):
        mapfile = tmp_path / "map.txt"
        mapfile.write_text("S....\n.###.\n....G\n", encoding="utf-8")
        assert main(["map", str(mapfile)]) == 0
        out = capsys.readouterr().out
        assert "S" in out and "G" in out
        assert "cost=" in out

    def test_map_command_smooth(self, tmp_path, capsys):
        mapfile = tmp_path / "map.txt"
        mapfile.write_text("S.....\n......\n.....G\n", encoding="utf-8")
        assert main(["map", str(mapfile), "--smooth", "--connectivity", "4"]) == 0
        out = capsys.readouterr().out
        assert "cost=" in out

    def test_map_unreachable_returns_1(self, tmp_path, capsys):
        mapfile = tmp_path / "map.txt"
        mapfile.write_text("S#\n#G\n", encoding="utf-8")
        assert main(["map", str(mapfile)]) == 1
        assert "no path" in capsys.readouterr().out
