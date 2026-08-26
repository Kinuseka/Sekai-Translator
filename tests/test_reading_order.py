from app.pipeline.detection.base import DetectionBox
from app.pipeline.preprocess.reading_order import resolve_reading_order, sort_boxes_reading_order


def _box(x_min: int, y_min: int, x_max: int, y_max: int) -> DetectionBox:
    return DetectionBox(x_min=x_min, y_min=y_min, x_max=x_max, y_max=y_max, backend="test")


def test_rtl_two_column_reading_order() -> None:
    right_top = _box(700, 50, 900, 150)
    right_bottom = _box(710, 250, 910, 350)
    left_top = _box(100, 60, 300, 160)
    left_bottom = _box(110, 260, 310, 360)
    shuffled = [left_bottom, right_top, left_top, right_bottom]

    ordered = sort_boxes_reading_order(shuffled, order="rtl")

    assert ordered == [right_top, left_top, right_bottom, left_bottom]


def test_rtl_same_row_prefers_rightmost_first() -> None:
    right = _box(600, 100, 800, 200)
    left = _box(100, 110, 300, 210)
    ordered = sort_boxes_reading_order([left, right], order="rtl")
    assert ordered == [right, left]


def test_ltr_two_column_reading_order() -> None:
    left_top = _box(100, 60, 300, 160)
    left_bottom = _box(110, 260, 310, 360)
    right_top = _box(700, 50, 900, 150)
    right_bottom = _box(710, 250, 910, 350)
    shuffled = [right_bottom, left_top, right_top, left_bottom]

    ordered = sort_boxes_reading_order(shuffled, order="ltr")

    assert ordered == [left_top, right_top, left_bottom, right_bottom]


def test_resolve_reading_order_auto_uses_rtl_for_japanese() -> None:
    assert resolve_reading_order("auto", "japanese") == "rtl"
    assert resolve_reading_order("auto", "chinese") == "rtl"
    assert resolve_reading_order("ltr", "japanese") == "ltr"


def test_resolve_reading_order_auto_uses_ltr_for_non_cjk_source() -> None:
    assert resolve_reading_order("auto", "auto") == "ltr"
