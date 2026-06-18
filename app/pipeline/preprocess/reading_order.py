from typing import Literal

from app.pipeline.detection.base import DetectionBox

ReadingOrder = Literal["rtl", "ltr", "auto"]


def resolve_reading_order(reading_order: ReadingOrder, source_language: str) -> Literal["rtl", "ltr"]:
    if reading_order != "auto":
        return reading_order
    if source_language in {"japanese", "chinese", "korean"}:
        return "rtl"
    return "rtl"


def sort_boxes_reading_order(
    boxes: list[DetectionBox],
    order: Literal["rtl", "ltr"] = "rtl",
) -> list[DetectionBox]:
    if len(boxes) <= 1:
        return list(boxes)

    rows = _cluster_rows(boxes, order=order)
    ordered_rows = _sort_rows(rows)

    result: list[DetectionBox] = []
    for row in ordered_rows:
        if order == "rtl":
            row.sort(key=lambda box: -_center_x(box))
        else:
            row.sort(key=_center_x)
        result.extend(row)
    return result


def _center_x(box: DetectionBox) -> float:
    return (box.x_min + box.x_max) / 2


def _center_y(box: DetectionBox) -> float:
    return (box.y_min + box.y_max) / 2


def _box_height(box: DetectionBox) -> int:
    return max(1, box.y_max - box.y_min)


def _vertical_overlap_ratio(upper: DetectionBox, lower: DetectionBox) -> float:
    overlap = max(0, min(upper.y_max, lower.y_max) - max(upper.y_min, lower.y_min))
    return overlap / min(_box_height(upper), _box_height(lower))


def _row_envelope(row: list[DetectionBox]) -> DetectionBox:
    return DetectionBox(
        x_min=min(box.x_min for box in row),
        y_min=min(box.y_min for box in row),
        x_max=max(box.x_max for box in row),
        y_max=max(box.y_max for box in row),
        backend=row[0].backend,
    )


def _cluster_rows(boxes: list[DetectionBox], order: Literal["rtl", "ltr"]) -> list[list[DetectionBox]]:
    if order == "rtl":
        seeds = sorted(boxes, key=lambda box: (_center_y(box), -_center_x(box)))
    else:
        seeds = sorted(boxes, key=lambda box: (_center_y(box), _center_x(box)))

    heights = sorted(_box_height(box) for box in boxes)
    median_height = heights[len(heights) // 2]
    center_threshold = median_height * 0.75

    rows: list[list[DetectionBox]] = []
    for box in seeds:
        best_index: int | None = None
        best_score = -1.0
        for index, row in enumerate(rows):
            envelope = _row_envelope(row)
            overlap = _vertical_overlap_ratio(box, envelope)
            center_distance = abs(_center_y(box) - _center_y(envelope))
            center_match = center_distance <= center_threshold
            score = overlap + (0.5 if center_match else 0.0)
            if score > best_score and (overlap >= 0.2 or center_match):
                best_score = score
                best_index = index

        if best_index is None:
            rows.append([box])
        else:
            rows[best_index].append(box)

    return rows


def _sort_rows(rows: list[list[DetectionBox]]) -> list[list[DetectionBox]]:
    return sorted(rows, key=lambda row: _center_y(_row_envelope(row)))
