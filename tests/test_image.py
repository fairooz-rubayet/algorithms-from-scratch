"""Tests for image containers, ASCII/PGM I/O, and line drawing."""
import pytest

from houghlines.image import (
    binary_from_ascii,
    draw_line,
    edge_pixels,
    image_to_ascii,
    load_pgm,
    make_image,
    save_pgm,
)


class TestAscii:
    def test_parse(self):
        g = binary_from_ascii(["#..", ".#.", "..#"])
        assert g[0][0] == 1 and g[1][1] == 1 and g[2][2] == 1
        assert g[0][1] == 0

    def test_roundtrip(self):
        lines = ["#....#", ".####.", "......"]
        assert image_to_ascii(binary_from_ascii(lines)) == "\n".join(lines)

    def test_ragged_rejected(self):
        with pytest.raises(ValueError):
            binary_from_ascii(["#.", ".#.", "#"])

    def test_invalid_char_rejected(self):
        with pytest.raises(ValueError):
            binary_from_ascii(["#x", ".."])

    def test_blank_lines_ignored(self):
        g = binary_from_ascii(["", "#.", ".#", ""])
        assert len(g) == 2


class TestPgm:
    def test_roundtrip(self, tmp_path):
        grid = [[0, 128, 255], [10, 20, 30]]
        path = tmp_path / "img.pgm"
        save_pgm(grid, str(path))
        assert load_pgm(str(path)) == grid

    def test_comment_lines(self, tmp_path):
        path = tmp_path / "c.pgm"
        path.write_text("P2\n# a comment\n2 2\n255\n0 255 # inline\n255 0\n", encoding="utf-8")
        assert load_pgm(str(path)) == [[0, 255], [255, 0]]

    def test_bad_magic_rejected(self, tmp_path):
        path = tmp_path / "bad.pgm"
        path.write_text("P5\n1 1\n255\n0\n", encoding="utf-8")
        with pytest.raises(ValueError):
            load_pgm(str(path))

    def test_truncated_rejected(self, tmp_path):
        path = tmp_path / "trunc.pgm"
        path.write_text("P2\n3 3\n255\n1 2 3\n", encoding="utf-8")
        with pytest.raises(ValueError):
            load_pgm(str(path))


class TestDrawLine:
    def test_horizontal(self):
        g = make_image(10, 5)
        draw_line(g, 2, 2, 7, 2)
        assert edge_pixels(g) == [(x, 2) for x in range(2, 8)]

    def test_vertical(self):
        g = make_image(5, 10)
        draw_line(g, 3, 1, 3, 6)
        assert edge_pixels(g) == [(3, y) for y in range(1, 7)]

    def test_diagonal_45(self):
        g = make_image(8, 8)
        draw_line(g, 1, 1, 6, 6)
        assert edge_pixels(g) == [(i, i) for i in range(1, 7)]

    def test_make_image_dimensions(self):
        g = make_image(4, 3, value=7)
        assert len(g) == 3 and len(g[0]) == 4 and g[2][3] == 7
