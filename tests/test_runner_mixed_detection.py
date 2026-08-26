from io import BytesIO

from PIL import Image
import numpy as np
import pytest

from app.api.schemas.pipeline import TranslateRequest
from app.core.config import Settings
from app.core.errors import DetectionError
from app.pipeline.detection.base import DetectionBox
from app.pipeline.runner import PipelineRunner


class _FailingDetector:
    name = "failing-detector"

    def detect(self, image, confidence, iou):  # type: ignore[no-untyped-def]
        raise RuntimeError("init/load failed")


class _WorkingDetector:
    name = "working-detector"

    def detect(self, image, confidence, iou):  # type: ignore[no-untyped-def]
        return [DetectionBox(0, 0, 10, 10, backend=self.name, role="text")]


class _BubbleDetector:
    name = "speech-bubble-segmentation"

    def detect(self, image, confidence, iou):  # type: ignore[no-untyped-def]
        return [DetectionBox(0, 0, 12, 12, backend=self.name, role="bubble")]


class _MaskDetector:
    name = "comic-text-detector"

    def detect(self, image, confidence, iou):  # type: ignore[no-untyped-def]
        return [
            DetectionBox(
                1,
                1,
                11,
                11,
                backend=self.name,
                role="text_mask",
                segmentation=((1, 1), (11, 1), (11, 11)),
            )
        ]


class _LineDetector:
    name = "comic-text-detector"

    def detect(self, image, confidence, iou):  # type: ignore[no-untyped-def]
        return [DetectionBox(3, 3, 8, 8, backend=self.name, role="text_line", label="text_line")]


class _PanelLayoutDetector:
    name = "PP-DocLayoutV3"

    def detect(self, image, confidence, iou):  # type: ignore[no-untyped-def]
        return [
            DetectionBox(0, 0, 30, 30, backend=self.name, role="layout", label="panel"),
            DetectionBox(35, 0, 70, 30, backend=self.name, role="layout", label="panel"),
        ]


class _BubbleGroupingDetector:
    name = "comic-text-bubble-detector"

    def detect(self, image, confidence, iou):  # type: ignore[no-untyped-def]
        return [
            DetectionBox(0, 0, 30, 30, backend=self.name, role="bubble", label="bubble"),
            DetectionBox(5, 5, 15, 15, backend=self.name, role="text", label="text_bubble"),
            DetectionBox(35, 5, 45, 15, backend=self.name, role="text", label="text_free"),
        ]


class _AnimeTextAcrossPanelsDetector:
    name = "anime-text-yolo"

    def detect(self, image, confidence, iou):  # type: ignore[no-untyped-def]
        return [
            DetectionBox(38, 2, 48, 10, backend=self.name, role="text"),
            DetectionBox(3, 2, 13, 10, backend=self.name, role="text"),
            DetectionBox(3, 12, 13, 20, backend=self.name, role="text"),
        ]


class _AnimePrimaryDetector:
    name = "anime-text-yolo"

    def detect(self, image, confidence, iou):  # type: ignore[no-untyped-def]
        del image, confidence, iou
        return [DetectionBox(2, 2, 12, 12, backend=self.name, role="text", label="anime_text")]


class _EmptyAnimeDetector:
    name = "anime-text-yolo"

    def detect(self, image, confidence, iou):  # type: ignore[no-untyped-def]
        del image, confidence, iou
        return []


class _ComicTextBlockDetector:
    name = "comic-text-detector"

    def detect(self, image, confidence, iou):  # type: ignore[no-untyped-def]
        del image, confidence, iou
        return [DetectionBox(4, 4, 20, 20, backend=self.name, role="text_block")]


class _ComicBubbleTextOnlyDetector:
    name = "comic-text-bubble-detector"

    def detect(self, image, confidence, iou):  # type: ignore[no-untyped-def]
        del image, confidence, iou
        return [DetectionBox(20, 2, 32, 12, backend=self.name, role="text", label="text_bubble")]


class _RecordingDetector:
    name = "anime-text-yolo"

    def __init__(self) -> None:
        self.last_confidence = None
        self.last_iou = None

    def detect(self, image, confidence, iou):  # type: ignore[no-untyped-def]
        self.last_confidence = confidence
        self.last_iou = iou
        return [DetectionBox(0, 0, 10, 10, backend=self.name, role="text")]


class _RecordingComicTextDetector:
    name = "comic-text-detector"

    def __init__(self) -> None:
        self.last_confidence = None
        self.last_iou = None

    def detect(self, image, confidence, iou):  # type: ignore[no-untyped-def]
        self.last_confidence = confidence
        self.last_iou = iou
        return [DetectionBox(0, 0, 10, 10, backend=self.name, role="text_mask")]


class _RuntimeOverrideComicTextDetector:
    name = "comic-text-detector"

    def __init__(self) -> None:
        self.last_block_imgsz = None
        self.last_mask_merge_binary_thresh = None

    def detect(  # type: ignore[no-untyped-def]
        self,
        image,
        confidence,
        iou,
        block_imgsz=None,
        mask_merge_binary_thresh=None,
    ):
        del image, confidence, iou
        self.last_block_imgsz = block_imgsz
        self.last_mask_merge_binary_thresh = mask_merge_binary_thresh
        return [DetectionBox(0, 0, 10, 10, backend=self.name, role="text_mask")]


def test_collect_mixed_detections_skips_failed_backends_if_others_work() -> None:
    runner = PipelineRunner.__new__(PipelineRunner)
    image = Image.new("RGB", (32, 32), color=(255, 255, 255))

    detections = runner._collect_mixed_detections(
        image=image,
        detectors=[_FailingDetector(), _WorkingDetector()],
        confidence=0.2,
        iou=0.5,
        anime_containment_skip_enabled=True,
        anime_containment_skip_threshold=0.85,
    )

    assert len(detections) == 1
    assert detections[0].backend == "working-detector"


def test_collect_mixed_detections_raises_when_all_backends_fail() -> None:
    runner = PipelineRunner.__new__(PipelineRunner)
    image = Image.new("RGB", (32, 32), color=(255, 255, 255))

    try:
        runner._collect_mixed_detections(
            image=image,
            detectors=[_FailingDetector()],
            confidence=0.2,
            iou=0.5,
            anime_containment_skip_enabled=True,
            anime_containment_skip_threshold=0.85,
        )
        raised = None
    except DetectionError as exc:
        raised = exc

    assert raised is not None
    assert raised.stage == "detection"


def test_collect_mixed_detections_tracks_bubble_mask_candidates() -> None:
    runner = PipelineRunner.__new__(PipelineRunner)
    image = Image.new("RGB", (32, 32), color=(255, 255, 255))

    detections = runner._collect_mixed_detections(
        image=image,
        detectors=[_WorkingDetector(), _BubbleDetector()],
        confidence=0.2,
        iou=0.5,
        anime_containment_skip_enabled=True,
        anime_containment_skip_threshold=0.85,
    )

    assert len(detections) == 1
    assert detections[0].role == "text"
    assert len(runner._last_bubble_mask_candidates) == 1
    assert runner._last_bubble_mask_candidates[0].backend == "speech-bubble-segmentation"


def test_collect_mixed_detections_tracks_comic_text_masks() -> None:
    runner = PipelineRunner.__new__(PipelineRunner)
    image = Image.new("RGB", (32, 32), color=(255, 255, 255))

    detections = runner._collect_mixed_detections(
        image=image,
        detectors=[_WorkingDetector(), _MaskDetector()],
        confidence=0.2,
        iou=0.5,
        anime_containment_skip_enabled=True,
        anime_containment_skip_threshold=0.85,
    )

    assert len(detections) == 1
    assert detections[0].backend == "working-detector"
    assert len(runner._last_text_mask_candidates) == 1
    assert runner._last_text_mask_candidates[0].backend == "comic-text-detector"


def test_collect_mixed_detections_tracks_comic_text_lines() -> None:
    runner = PipelineRunner.__new__(PipelineRunner)
    image = Image.new("RGB", (32, 32), color=(255, 255, 255))

    detections = runner._collect_mixed_detections(
        image=image,
        detectors=[_WorkingDetector(), _LineDetector()],
        confidence=0.2,
        iou=0.5,
        anime_containment_skip_enabled=True,
        anime_containment_skip_threshold=0.85,
    )

    assert len(detections) == 1
    assert detections[0].backend == "working-detector"
    assert len(runner._last_text_line_candidates) == 1
    assert runner._last_text_line_candidates[0].role == "text_line"


def test_collect_mixed_detections_tracks_text_type_regions() -> None:
    runner = PipelineRunner.__new__(PipelineRunner)
    image = Image.new("RGB", (64, 32), color=(255, 255, 255))

    detections = runner._collect_mixed_detections(
        image=image,
        detectors=[_BubbleGroupingDetector()],
        confidence=0.2,
        iou=0.5,
        anime_containment_skip_enabled=True,
        anime_containment_skip_threshold=0.85,
    )

    assert len(detections) == 2
    assert len(runner._last_text_type_regions) == 3
    assert {box.label for box in runner._last_text_type_regions} == {"bubble", "text_bubble", "text_free"}


def test_collect_mixed_detections_applies_per_detector_threshold_overrides() -> None:
    runner = PipelineRunner.__new__(PipelineRunner)
    image = Image.new("RGB", (32, 32), color=(255, 255, 255))
    detector = _RecordingDetector()

    detections = runner._collect_mixed_detections(
        image=image,
        detectors=[detector],
        confidence=0.2,
        iou=0.5,
        detector_confidence_overrides={"anime-text-yolo": 0.41},
        detector_iou_overrides={"anime-text-yolo": 0.77},
        anime_containment_skip_enabled=True,
        anime_containment_skip_threshold=0.85,
    )

    assert len(detections) == 1
    assert detector.last_confidence == 0.41
    assert detector.last_iou == 0.77


def test_collect_mixed_detections_uses_backend_defaults_without_overrides() -> None:
    runner = PipelineRunner.__new__(PipelineRunner)
    image = Image.new("RGB", (32, 32), color=(255, 255, 255))
    detector = _RecordingComicTextDetector()

    runner._collect_mixed_detections(
        image=image,
        detectors=[detector],
        confidence=0.01,
        iou=0.99,
        anime_containment_skip_enabled=True,
        anime_containment_skip_threshold=0.85,
    )

    assert detector.last_confidence == 0.40
    assert detector.last_iou == 0.35


def test_collect_mixed_detections_applies_ctd_runtime_overrides() -> None:
    runner = PipelineRunner.__new__(PipelineRunner)
    image = Image.new("RGB", (32, 32), color=(255, 255, 255))
    detector = _RuntimeOverrideComicTextDetector()

    runner._collect_mixed_detections(
        image=image,
        detectors=[detector],
        confidence=0.2,
        iou=0.5,
        detector_runtime_overrides={
            "comic-text-detector": {
                "block_imgsz": 1792,
                "mask_merge_binary_thresh": 52,
            }
        },
        anime_containment_skip_enabled=True,
        anime_containment_skip_threshold=0.85,
    )

    assert detector.last_block_imgsz == 1792
    assert detector.last_mask_merge_binary_thresh == 52


def test_panel_first_sort_and_bubble_grouping_helpers() -> None:
    from app.pipeline.runner import _group_text_boxes_by_bubble, _sort_text_boxes_panel_first

    text_boxes = _AnimeTextAcrossPanelsDetector().detect(None, 0.2, 0.5)
    grouped = _group_text_boxes_by_bubble(
        text_boxes,
        _BubbleGroupingDetector().detect(None, 0.2, 0.5),
    )
    assert len(grouped) == 3
    left_panel_grouped = [box for box in grouped if box.x_max <= 30]
    assert len(left_panel_grouped) == 2
    assert left_panel_grouped[0].y_min < left_panel_grouped[1].y_min

    ordered = _sort_text_boxes_panel_first(
        grouped,
        _PanelLayoutDetector().detect(None, 0.2, 0.5),
        order="rtl",
    )

    # Right panel should still be emitted before left panel in RTL order.
    assert ordered[0].x_min >= 35
    assert ordered[1].x_min < 35
    assert ordered[2].x_min < 35
    assert ordered[1].y_min < ordered[2].y_min


def test_geometry_region_payload_preserves_contour_points() -> None:
    from app.pipeline.runner import (
        _crop_first_text_mask_contour,
        _geometry_region_payload,
        _select_best_text_mask_contour,
        _tighten_text_box_with_lines,
    )

    bubble_region = _geometry_region_payload(
        DetectionBox(
            1,
            2,
            10,
            12,
            backend="speech-bubble-segmentation",
            role="bubble",
            segmentation=((1, 2), (10, 2), (10, 12)),
        )
    )

    assert bubble_region.backend == "speech-bubble-segmentation"
    assert bubble_region.bubble_contour is not None
    assert len(bubble_region.bubble_contour) == 3
    assert bubble_region.text_mask_contour is None

    text_mask_region = _geometry_region_payload(
        DetectionBox(
            1,
            2,
            10,
            12,
            backend="comic-text-detector",
            role="text_mask",
            segmentation=((1, 2), (10, 2), (10, 12)),
        )
    )
    assert text_mask_region.text_mask_contour is not None
    assert len(text_mask_region.text_mask_contour) == 3

    text_type_region = _geometry_region_payload(
        DetectionBox(
            1,
            2,
            10,
            12,
            backend="comic-text-bubble-detector",
            role="text",
            label="text_free",
        )
    )
    assert text_type_region.text_type == "text_free"

    rectangle_fallback = _select_best_text_mask_contour(
        DetectionBox(2, 2, 6, 6, backend="anime-text-yolo", role="text"),
        [DetectionBox(1, 1, 8, 8, backend="comic-text-detector", role="text_mask")],
    )
    assert rectangle_fallback is not None
    assert len(rectangle_fallback) == 4

    tightened = _tighten_text_box_with_lines(
        DetectionBox(1, 1, 12, 12, backend="anime-text-yolo", role="text"),
        [
            DetectionBox(3, 4, 9, 11, backend="comic-text-detector", role="text_line"),
            DetectionBox(20, 20, 22, 22, backend="comic-text-detector", role="text_line"),
        ],
    )
    assert tightened.x_min == 3
    assert tightened.y_min == 4
    assert tightened.x_max == 9
    assert tightened.y_max == 11

    class _ComicTextDetectorWithLocalMask:
        name = "comic-text-detector"

        def build_text_mask_polygon_for_box(self, image, box):  # type: ignore[no-untyped-def]
            del image
            return ((box.x_min, box.y_min), (box.x_max, box.y_min), (box.x_max, box.y_max))

    crop_first_contour = _crop_first_text_mask_contour(
        image=Image.new("RGB", (16, 16), color=(255, 255, 255)),
        text_box=DetectionBox(2, 3, 7, 8, backend="anime-text-yolo", role="text"),
        comic_text_detector=_ComicTextDetectorWithLocalMask(),
    )
    assert crop_first_contour == ((2, 3), (7, 3), (7, 8))

    assert (
        _crop_first_text_mask_contour(
            image=Image.new("RGB", (16, 16), color=(255, 255, 255)),
            text_box=DetectionBox(2, 3, 7, 8, backend="working-detector", role="text"),
            comic_text_detector=_ComicTextDetectorWithLocalMask(),
        )
        is None
    )

    class _ComicTextDetectorWithTinyMask:
        name = "comic-text-detector"

        def build_text_mask_polygon_for_box(self, image, box):  # type: ignore[no-untyped-def]
            del image, box
            return ((3, 3), (4, 3), (4, 4), (3, 4))

    assert (
        _crop_first_text_mask_contour(
            image=Image.new("RGB", (32, 32), color=(255, 255, 255)),
            text_box=DetectionBox(2, 3, 20, 24, backend="anime-text-yolo", role="text"),
            comic_text_detector=_ComicTextDetectorWithTinyMask(),
        )
        is None
    )


def test_build_koharu_style_text_mask_candidates_dilates_masks() -> None:
    from app.pipeline.runner import _build_koharu_style_text_mask_candidates

    image = Image.new("RGB", (64, 64), color=(255, 255, 255))
    text_mask_candidates = [
        DetectionBox(
            10,
            10,
            20,
            20,
            backend="comic-text-detector",
            role="text_mask",
            segmentation=((10, 10), (20, 10), (20, 20), (10, 20)),
        )
    ]
    koharu_candidates = _build_koharu_style_text_mask_candidates(
        image=image,
        text_mask_candidates=text_mask_candidates,
        fallback_candidates=[],
    )

    assert len(koharu_candidates) >= 1
    assert koharu_candidates[0].backend == "comic-text-detector"
    assert (koharu_candidates[0].role or "").lower() == "text_mask"
    assert koharu_candidates[0].segmentation is not None
    # Dilation should not shrink original bounds.
    assert koharu_candidates[0].x_min <= 10
    assert koharu_candidates[0].y_min <= 10
    assert koharu_candidates[0].x_max >= 20
    assert koharu_candidates[0].y_max >= 20


def test_build_koharu_style_text_mask_candidates_clips_to_text_blocks() -> None:
    from app.pipeline.runner import _build_koharu_style_text_mask_candidates

    image = Image.new("RGB", (64, 64), color=(255, 255, 255))
    text_mask_candidates = [
        DetectionBox(
            8,
            8,
            18,
            18,
            backend="comic-text-detector",
            role="text_mask",
            segmentation=((8, 8), (18, 8), (18, 18), (8, 18)),
        ),
        DetectionBox(
            40,
            8,
            52,
            18,
            backend="comic-text-detector",
            role="text_mask",
            segmentation=((40, 8), (52, 8), (52, 18), (40, 18)),
        ),
    ]

    koharu_candidates = _build_koharu_style_text_mask_candidates(
        image=image,
        text_mask_candidates=text_mask_candidates,
        fallback_candidates=[],
        text_blocks=[DetectionBox(6, 6, 20, 20, backend="comic-text-bubble-detector", role="text")],
    )

    assert koharu_candidates
    assert max(candidate.x_max for candidate in koharu_candidates) < 30


def test_collect_mixed_detections_prefers_koharu_profile_text_source() -> None:
    runner = PipelineRunner.__new__(PipelineRunner)
    image = Image.new("RGB", (64, 32), color=(255, 255, 255))

    koharu_detections = runner._collect_mixed_detections(
        image=image,
        detectors=[_AnimePrimaryDetector(), _ComicBubbleTextOnlyDetector()],
        confidence=0.2,
        iou=0.5,
        profile_name="koharu_hybrid",
        anime_containment_skip_enabled=True,
        anime_containment_skip_threshold=0.85,
    )

    default_detections = runner._collect_mixed_detections(
        image=image,
        detectors=[_AnimePrimaryDetector(), _ComicBubbleTextOnlyDetector()],
        confidence=0.2,
        iou=0.5,
        anime_containment_skip_enabled=True,
        anime_containment_skip_threshold=0.85,
    )

    assert len(koharu_detections) == 1
    assert koharu_detections[0].backend == "comic-text-bubble-detector"
    assert len(default_detections) == 1
    assert default_detections[0].backend == "anime-text-yolo"


def test_collect_mixed_detections_falls_back_when_anime_finds_no_text() -> None:
    runner = PipelineRunner.__new__(PipelineRunner)
    image = Image.new("RGB", (32, 32), color=(255, 255, 255))

    detections = runner._collect_mixed_detections(
        image=image,
        detectors=[_EmptyAnimeDetector(), _ComicBubbleTextOnlyDetector()],
        confidence=0.2,
        iou=0.5,
        anime_containment_skip_enabled=True,
        anime_containment_skip_threshold=0.85,
    )

    assert len(detections) == 1
    assert detections[0].backend == "comic-text-bubble-detector"


def test_collect_mixed_detections_uses_ctd_text_block_as_fallback() -> None:
    runner = PipelineRunner.__new__(PipelineRunner)
    image = Image.new("RGB", (32, 32), color=(255, 255, 255))

    detections = runner._collect_mixed_detections(
        image=image,
        detectors=[_EmptyAnimeDetector(), _ComicTextBlockDetector()],
        confidence=0.2,
        iou=0.5,
        anime_containment_skip_enabled=True,
        anime_containment_skip_threshold=0.85,
    )

    assert len(detections) == 1
    assert detections[0].role == "text_block"


def test_run_raises_when_detection_produces_no_ocr_regions(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    import app.pipeline.runner as runner_module

    image_buffer = BytesIO()
    Image.new("RGB", (8, 8), color=(255, 255, 255)).save(image_buffer, format="PNG")

    runner = PipelineRunner.__new__(PipelineRunner)
    runner.settings = Settings()
    monkeypatch.setattr(runner_module, "build_detectors", lambda backends, settings: [])

    with pytest.raises(DetectionError) as exc_info:
        runner.run(image_buffer.getvalue(), TranslateRequest())
    assert exc_info.value.message == "Detection produced no OCR regions."


class _StageBubbleDetector:
    name = "comic-text-bubble-detector"

    def __init__(self, calls: list[str]) -> None:
        self.calls = calls

    def detect(self, image, confidence, iou):  # type: ignore[no-untyped-def]
        del image, confidence, iou
        self.calls.append("text_boxes")
        return [
            DetectionBox(2, 2, 18, 18, backend=self.name, role="text", label="text_bubble"),
            DetectionBox(1, 1, 20, 20, backend=self.name, role="bubble", label="bubble"),
        ]


class _StageComicTextDetector:
    name = "comic-text-detector"

    def __init__(self, calls: list[str], *, emit_masks: bool = True) -> None:
        self.calls = calls
        self.emit_masks = emit_masks

    def detect(self, image, confidence, iou):  # type: ignore[no-untyped-def]
        del image, confidence, iou
        self.calls.append("ctd_detect")
        return []

    def build_segmentation_mask_for_image(self, image):  # type: ignore[no-untyped-def]
        self.calls.append("segment_mask")
        mask = np.zeros((image.height, image.width), dtype=np.uint8)
        mask[3:17, 3:17] = 255
        return mask

    def extract_text_mask_detections_from_segmentation(self, *, binary_mask, text_blocks):  # type: ignore[no-untyped-def]
        del binary_mask
        self.calls.append("segment_extract")
        if not self.emit_masks or not text_blocks:
            return []
        return [
            DetectionBox(
                3,
                3,
                17,
                17,
                backend=self.name,
                role="text_mask",
                label="text_mask",
                segmentation=((3, 3), (17, 3), (17, 17), (3, 17)),
            )
        ]


class _StageBubbleSegDetector:
    name = "speech-bubble-segmentation"

    def __init__(self, calls: list[str]) -> None:
        self.calls = calls

    def detect(self, image, confidence, iou):  # type: ignore[no-untyped-def]
        del image, confidence, iou
        self.calls.append("bubble_mask")
        return [DetectionBox(1, 1, 20, 20, backend=self.name, role="bubble", label="speech_bubble")]


def test_collect_koharu_staged_detections_enforces_stage_order() -> None:
    runner = PipelineRunner.__new__(PipelineRunner)
    image = Image.new("RGB", (32, 32), color=(255, 255, 255))
    calls: list[str] = []

    detections = runner._collect_koharu_staged_detections(
        image=image,
        detectors=[
            _StageBubbleDetector(calls),
            _StageComicTextDetector(calls, emit_masks=True),
            _StageBubbleSegDetector(calls),
        ],
        confidence=0.2,
        iou=0.5,
        strict_mode=True,
    )

    assert detections
    assert calls == ["text_boxes", "segment_mask", "segment_extract", "bubble_mask"]
    assert runner._last_text_mask_candidates
    assert runner._last_bubble_mask_candidates


def test_collect_koharu_staged_detections_fail_fast_on_missing_masks() -> None:
    runner = PipelineRunner.__new__(PipelineRunner)
    image = Image.new("RGB", (32, 32), color=(255, 255, 255))
    calls: list[str] = []

    try:
        runner._collect_koharu_staged_detections(
            image=image,
            detectors=[
                _StageBubbleDetector(calls),
                _StageComicTextDetector(calls, emit_masks=False),
                _StageBubbleSegDetector(calls),
            ],
            confidence=0.2,
            iou=0.5,
            strict_mode=True,
        )
        raised = None
    except DetectionError as exc:
        raised = exc

    assert raised is not None
    assert raised.stage == "detection"
