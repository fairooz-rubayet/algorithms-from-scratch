"""houghlines: probabilistic Hough line-segment detection.

Quick start::

    from houghlines import hough_segments
    from houghlines.image import draw_line, edge_pixels, make_image

    grid = make_image(100, 60)
    draw_line(grid, 10, 10, 90, 10)
    segs = hough_segments(edge_pixels(grid), 100, 60,
                          threshold=30, min_length=20)
    print(segs[0].length)   # ~80
"""
from .gradients import EdgePoint, edges_from_image, sobel_gradients
from .hough import Segment, hough_segments
from .image import (
    Grid,
    binary_from_ascii,
    draw_line,
    edge_pixels,
    image_to_ascii,
    load_pgm,
    make_image,
    save_pgm,
)

__version__ = "0.1.0"

__all__ = [
    "Segment",
    "hough_segments",
    "EdgePoint",
    "edges_from_image",
    "sobel_gradients",
    "Grid",
    "make_image",
    "draw_line",
    "edge_pixels",
    "binary_from_ascii",
    "image_to_ascii",
    "load_pgm",
    "save_pgm",
    "__version__",
]
