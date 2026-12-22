"""Tests for the dbscan CLI."""
from dbscan.cli import main


class TestCli:
    def test_demo_succeeds(self, capsys):
        assert main(["demo"]) == 0
        out = capsys.readouterr().out
        assert "naive-agrees=True" in out
        assert "all demo checks passed" in out

    def test_run_csv(self, tmp_path, capsys):
        data = tmp_path / "data.csv"
        rows = ["x,y", "0.0,0.0", "0.1,0.0", "0.0,0.1", "0.1,0.1",
                "5.0,5.0", "5.1,5.0", "5.0,5.1", "5.1,5.1", "9.0,0.0"]
        data.write_text("\n".join(rows) + "\n", encoding="utf-8")
        assert main(["run", str(data), "--eps", "0.5", "--min-samples", "3"]) == 0
        out = capsys.readouterr().out
        assert "points=9" in out
        assert "clusters=2" in out

    def test_run_csv_labels(self, tmp_path, capsys):
        data = tmp_path / "data.csv"
        data.write_text("0,0\n0.1,0\n10,10\n", encoding="utf-8")
        assert main(["run", str(data), "--eps", "0.5", "--min-samples", "1", "--labels"]) == 0
        out = capsys.readouterr().out
        # first two points are within eps -> one cluster; the far point is its own
        assert "clusters=2" in out
        assert ",0" in out and ",1" in out
