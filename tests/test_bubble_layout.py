from math import cos, pi, sin

from app.pipeline.detection.base import DetectionBox
from app.pipeline.postprocess.bubble_layout import (
    layout_rect_in_polygon,
    point_in_polygon,
    smooth_bubble_polygon,
)


def _box(x_min: int, y_min: int, x_max: int, y_max: int) -> DetectionBox:
    return DetectionBox(x_min=x_min, y_min=y_min, x_max=x_max, y_max=y_max, backend="test")


def test_layout_rect_in_diamond_stays_inside_polygon() -> None:
    diamond = ((40, 10), (70, 40), (40, 70), (10, 40))
    left, top, right, bottom = layout_rect_in_polygon(_box(10, 10, 70, 70), diamond)

    assert right - left >= 4
    assert bottom - top >= 4
    for x, y in ((left, top), (right, top), (right, bottom), (left, bottom)):
        assert point_in_polygon(x, y, diamond)


def test_layout_rect_without_polygon_uses_box_inset() -> None:
    left, top, right, bottom = layout_rect_in_polygon(_box(0, 0, 100, 50), None)
    assert left == 4
    assert top == 4
    assert right == 96
    assert bottom == 46


def test_smooth_bubble_polygon_reduces_vertices_without_expanding_bbox() -> None:
    center_x, center_y, radius = 50, 50, 40
    noisy = tuple(
        (
            int(round(center_x + (radius + (2 if index % 2 == 0 else 0)) * cos(2 * pi * index / 64))),
            int(round(center_y + (radius + (2 if index % 2 == 0 else 0)) * sin(2 * pi * index / 64))),
        )
        for index in range(64)
    )
    original_xs = [point[0] for point in noisy]
    original_ys = [point[1] for point in noisy]
    smoothed = smooth_bubble_polygon(noisy)

    assert smoothed is not None
    assert len(smoothed) < len(noisy)
    assert min(point[0] for point in smoothed) >= min(original_xs)
    assert max(point[0] for point in smoothed) <= max(original_xs)
    assert min(point[1] for point in smoothed) >= min(original_ys)
    assert max(point[1] for point in smoothed) <= max(original_ys)
