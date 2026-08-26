from __future__ import annotations

import cv2
import numpy as np

from app.pipeline.detection.base import DetectionBox, DetectionPolygon

DEFAULT_INSET_RATIO = 0.08
_MIN_LAYOUT_EDGE = 4
_MIN_SMOOTH_EDGE = 8


def _polygon_bbox(polygon: DetectionPolygon) -> tuple[int, int, int, int]:
    xs = [int(point[0]) for point in polygon]
    ys = [int(point[1]) for point in polygon]
    return min(xs), min(ys), max(xs), max(ys)


def point_in_polygon(x: float, y: float, polygon: DetectionPolygon) -> bool:
    if len(polygon) < 3:
        return False
    contour = np.array(polygon, dtype=np.int32)
    return float(cv2.pointPolygonTest(contour, (float(x), float(y)), False)) >= 0.0


def box_inset_rect(text_box: DetectionBox, inset_ratio: float = DEFAULT_INSET_RATIO) -> tuple[int, int, int, int]:
    width = max(0, text_box.x_max - text_box.x_min)
    height = max(0, text_box.y_max - text_box.y_min)
    inset = max(2, int(round(inset_ratio * min(width, height)))) if min(width, height) else 2
    left = text_box.x_min + inset
    top = text_box.y_min + inset
    right = text_box.x_max - inset
    bottom = text_box.y_max - inset
    if right - left < _MIN_LAYOUT_EDGE or bottom - top < _MIN_LAYOUT_EDGE:
        return text_box.x_min, text_box.y_min, text_box.x_max, text_box.y_max
    return left, top, right, bottom


def smooth_bubble_polygon(
    polygon: DetectionPolygon | None,
    *,
    epsilon_ratio: float = 0.018,
    close_ksize: int = 5,
) -> DetectionPolygon | None:
    if polygon is None or len(polygon) < 3:
        return polygon

    integer_polygon: DetectionPolygon = tuple((int(x), int(y)) for x, y in polygon)
    x_min, y_min, x_max, y_max = _polygon_bbox(integer_polygon)
    width = x_max - x_min
    height = y_max - y_min
    if width < _MIN_SMOOTH_EDGE or height < _MIN_SMOOTH_EDGE:
        return integer_polygon

    pad = close_ksize + 2
    mask = np.zeros((height + (2 * pad) + 1, width + (2 * pad) + 1), dtype=np.uint8)
    local_points = np.array(
        [[x - x_min + pad, y - y_min + pad] for x, y in integer_polygon],
        dtype=np.int32,
    )
    cv2.fillPoly(mask, [local_points], 255)
    kernel = np.ones((close_ksize, close_ksize), dtype=np.uint8)
    closed = cv2.bitwise_and(cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel), mask)
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return integer_polygon

    best_contour = max(contours, key=cv2.contourArea)
    epsilon = max(1.0, epsilon_ratio * cv2.arcLength(best_contour, True))
    approx = cv2.approxPolyDP(best_contour, epsilon, True)
    if len(approx) < 3:
        return integer_polygon

    smoothed: list[tuple[int, int]] = []
    for point in approx[:, 0, :]:
        smoothed.append((int(point[0]) + x_min - pad, int(point[1]) + y_min - pad))
    if len(smoothed) < 3:
        return integer_polygon
    return tuple(smoothed)


def _rect_inside_polygon(
    left: int,
    top: int,
    right: int,
    bottom: int,
    polygon: DetectionPolygon,
) -> bool:
    if right - left < _MIN_LAYOUT_EDGE or bottom - top < _MIN_LAYOUT_EDGE:
        return False
    mid_x = (left + right) / 2.0
    mid_y = (top + bottom) / 2.0
    samples = (
        (left, top),
        (right, top),
        (right, bottom),
        (left, bottom),
        (mid_x, top),
        (mid_x, bottom),
        (left, mid_y),
        (right, mid_y),
    )
    return all(point_in_polygon(x, y, polygon) for x, y in samples)


def layout_rect_in_polygon(
    text_box: DetectionBox,
    polygon: DetectionPolygon | None,
    inset_ratio: float = DEFAULT_INSET_RATIO,
) -> tuple[int, int, int, int]:
    fallback = box_inset_rect(text_box, inset_ratio=inset_ratio)
    if polygon is None or len(polygon) < 3:
        return fallback

    poly_x_min, poly_y_min, poly_x_max, poly_y_max = _polygon_bbox(polygon)
    left = max(text_box.x_min, poly_x_min)
    top = max(text_box.y_min, poly_y_min)
    right = min(text_box.x_max, poly_x_max)
    bottom = min(text_box.y_max, poly_y_max)
    if right - left < _MIN_LAYOUT_EDGE or bottom - top < _MIN_LAYOUT_EDGE:
        return fallback

    width = right - left
    height = bottom - top
    base_inset = max(2, int(round(inset_ratio * min(width, height))))
    low = 0
    high = max(width, height) // 2
    best: tuple[int, int, int, int] | None = None
    while low <= high:
        extra = (low + high) // 2
        inset = base_inset + extra
        candidate = (left + inset, top + inset, right - inset, bottom - inset)
        cand_left, cand_top, cand_right, cand_bottom = candidate
        if cand_right - cand_left < _MIN_LAYOUT_EDGE or cand_bottom - cand_top < _MIN_LAYOUT_EDGE:
            high = extra - 1
            continue
        if _rect_inside_polygon(cand_left, cand_top, cand_right, cand_bottom, polygon):
            best = candidate
            high = extra - 1
        else:
            low = extra + 1
    return best if best is not None else fallback
