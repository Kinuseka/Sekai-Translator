from app.pipeline.detection.base import DetectionBox
from app.pipeline.runner import PipelineRunner, _apply_anime_containment_skip, _nms


class _AnimeDetector:
    name = "anime-text-yolo"

    def __init__(self, boxes: list[DetectionBox]) -> None:
        self._boxes = boxes

    def detect(self, image, confidence, iou):  # type: ignore[no-untyped-def]
        return list(self._boxes)


def test_apply_anime_containment_skip_drops_parent_boxes() -> None:
    boxes = [
        DetectionBox(0, 0, 100, 100, backend="anime-text-yolo", role="text"),
        DetectionBox(10, 10, 90, 90, backend="anime-text-yolo", role="text"),
        DetectionBox(120, 10, 180, 70, backend="anime-text-yolo", role="text"),
    ]

    filtered = _apply_anime_containment_skip(boxes, containment_threshold=0.85)

    assert len(filtered) == 2
    assert filtered[0].x_min == 10
    assert filtered[1].x_min == 120


def test_apply_anime_containment_skip_is_order_robust() -> None:
    boxes = [
        DetectionBox(10, 10, 90, 90, backend="anime-text-yolo", role="text", score=0.99),
        DetectionBox(0, 0, 100, 100, backend="anime-text-yolo", role="text", score=0.1),
    ]

    filtered = _apply_anime_containment_skip(boxes, containment_threshold=0.85)

    assert len(filtered) == 1
    assert filtered[0].x_min == 10


def test_apply_anime_containment_skip_respects_threshold_override() -> None:
    boxes = [
        DetectionBox(0, 0, 100, 100, backend="anime-text-yolo", role="text"),
        DetectionBox(0, 0, 100, 80, backend="anime-text-yolo", role="text"),
    ]

    kept_at_default = _apply_anime_containment_skip(boxes, containment_threshold=0.85)
    dropped_at_lower = _apply_anime_containment_skip(boxes, containment_threshold=0.75)

    assert len(kept_at_default) == 2
    assert len(dropped_at_lower) == 1
    assert dropped_at_lower[0].x_max == 100


def test_collect_mixed_detections_can_disable_anime_containment_skip() -> None:
    runner = PipelineRunner.__new__(PipelineRunner)
    boxes = [
        DetectionBox(0, 0, 100, 100, backend="anime-text-yolo", role="text"),
        DetectionBox(10, 10, 90, 90, backend="anime-text-yolo", role="text"),
    ]

    kept_when_disabled = runner._collect_mixed_detections(
        image=None,
        detectors=[_AnimeDetector(boxes)],
        confidence=0.2,
        iou=0.5,
        anime_containment_skip_enabled=False,
        anime_containment_skip_threshold=0.85,
    )
    kept_when_enabled = runner._collect_mixed_detections(
        image=None,
        detectors=[_AnimeDetector(boxes)],
        confidence=0.2,
        iou=0.5,
        anime_containment_skip_enabled=True,
        anime_containment_skip_threshold=0.85,
    )

    assert len(kept_when_disabled) == 2
    assert len(kept_when_enabled) == 1
    assert kept_when_enabled[0].x_min == 10


def test_nms_prefers_inner_box_when_score_ties() -> None:
    boxes = [
        DetectionBox(0, 0, 100, 100, backend="anime-text-yolo", role="text", score=0.9),
        DetectionBox(10, 10, 90, 90, backend="anime-text-yolo", role="text", score=0.9),
    ]
    kept = _nms(boxes, iou_threshold=0.5)
    assert len(kept) == 1
    assert kept[0].x_min == 10
