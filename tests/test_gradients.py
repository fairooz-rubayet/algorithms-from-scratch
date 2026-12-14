"""Tests for Sobel gradients and edge extraction."""
from houghlines.gradients import EdgePoint, edges_from_image, sobel_gradients


def step_image(vertical=True, w=60, h=40):
    if vertical:
        return [[0 if x < w // 2 else 255 for x in range(w)] for _ in range(h)]
    return [[0 if y < h // 2 else 255 for _ in range(w)] for y in range(h)]


class TestSobel:
    def test_vertical_step_gradient_horizontal(self):
        gx, gy = sobel_gradients(step_image(True))
        # boundary columns respond strongly in gx, ~0 in gy
        assert gx[20][29] > 500
        assert gx[20][30] > 500
        assert abs(gy[20][29]) < 1e-9
        assert abs(gy[20][30]) < 1e-9

    def test_horizontal_step_gradient_vertical(self):
        gx, gy = sobel_gradients(step_image(False))
        assert gy[19][30] > 500
        assert abs(gx[19][30]) < 1e-9

    def test_constant_image_zero_gradient(self):
        gx, gy = sobel_gradients([[128] * 10 for _ in range(10)])
        assert all(v == 0.0 for row in gx for v in row)
        assert all(v == 0.0 for row in gy for v in row)


class TestEdgesFromImage:
    def test_threshold_filters(self):
        img = step_image(True)
        strong = edges_from_image(img, threshold=500)
        assert strong
        assert all(isinstance(p, EdgePoint) for p in strong)
        assert all(p.magnitude >= 500 for p in strong)

    def test_constant_image_no_edges(self):
        assert edges_from_image([[7] * 8 for _ in range(8)], threshold=1.0) == []

    def test_edgepoint_magnitude(self):
        p = EdgePoint(1, 2, 3.0, 4.0)
        assert p.magnitude == 5.0
