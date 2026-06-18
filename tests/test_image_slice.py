from app.pipeline.detection.base import DetectionBox
from app.pipeline.preprocess.image_slice import normalize_boxes


def test_normalize_boxes_preserves_and_clips_segmentation() -> None:
    boxes = [
        DetectionBox(
            x_min=-5,
            y_min=-5,
            x_max=20,
            y_max=20,
            backend="speech-bubble-segmentation",
            role="bubble",
            segmentation=((-2, -2), (12, 1), (1, 11)),
        )
    ]

    normalized = normalize_boxes(boxes, width=10, height=10)

    assert len(normalized) == 1
    assert normalized[0].segmentation == ((0, 0), (10, 1), (1, 10))


def test_normalize_boxes_drops_invalid_segmentation_after_clipping() -> None:
    boxes = [
        DetectionBox(
            x_min=0,
            y_min=0,
            x_max=10,
            y_max=10,
            backend="speech-bubble-segmentation",
            role="bubble",
            segmentation=((0, 0), (0, 0), (0, 0)),
        )
    ]

    normalized = normalize_boxes(boxes, width=10, height=10)

    assert len(normalized) == 1
    assert normalized[0].segmentation is None
