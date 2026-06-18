from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from app.pipeline.detection.base import DetectionBox
from app.pipeline.detection.comic_text_full import ComicTextFullAdapter
from app.pipeline.detection.comic_text_full import refine_koharu_style_mask_to_text_blocks
from app.pipeline.detection.multi_backend import (
    _clamp_and_filter_regions,
    _class_count_from_safetensors_metadata,
    _class_names_from_safetensors_metadata,
    _extract_segmentation_polygon,
    _infer_safetensors_family,
    _infer_yolov5_variant,
    _merge_slice_regions,
    _merge_text_regions,
    _resolve_yolov5_base_yamls,
    ComicTextDetector,
    normalize_comic_text_type,
)
from app.pipeline.detection.yolov5_legacy import infer_legacy_yolov5_class_count


def test_infer_yolov5_variant_from_filename() -> None:
    assert _infer_yolov5_variant("yolo-v5.safetensors", {}) == "yolov5s"
    assert _infer_yolov5_variant("comic_yolo-v5m.safetensors", {}) == "yolov5m"


def test_infer_yolov5_variant_from_metadata_scale() -> None:
    metadata = {"yaml": '{"scale":"l"}'}
    assert _infer_yolov5_variant("model.safetensors", metadata) == "yolov5l"


def test_class_count_from_safetensors_metadata_uses_nc_then_names() -> None:
    assert _class_count_from_safetensors_metadata({"yaml": '{"nc": 2}'}) == 2
    assert _class_count_from_safetensors_metadata({"names": '{"0":"text","1":"bubble"}'}) == 2


def test_class_names_from_safetensors_metadata() -> None:
    parsed = _class_names_from_safetensors_metadata({"names": '{"0":"text_block"}'})
    assert parsed == {0: "text_block"}


def test_normalize_comic_text_type_maps_model_classes() -> None:
    assert normalize_comic_text_type("bubble") == "bubble"
    assert normalize_comic_text_type("0") == "bubble"
    assert normalize_comic_text_type("text_bubble") == "text_bubble"
    assert normalize_comic_text_type("1") == "text_bubble"
    assert normalize_comic_text_type("text_free") == "text_free"
    assert normalize_comic_text_type("2") == "text_free"
    assert normalize_comic_text_type("unknown") is None


def test_resolve_yolov5_base_yamls_prefers_non_u_first(tmp_path: Path) -> None:
    v5_dir = tmp_path / "cfg" / "models" / "v5"
    v5_dir.mkdir(parents=True)
    (v5_dir / "yolov5s.yaml").write_text("nc: 80", encoding="utf-8")
    (v5_dir / "yolov5.yaml").write_text("nc: 80", encoding="utf-8")
    (v5_dir / "yolov5su.yaml").write_text("nc: 80", encoding="utf-8")

    resolved = _resolve_yolov5_base_yamls(tmp_path, "yolov5s")
    assert [path.name for path in resolved] == ["yolov5s.yaml", "yolov5.yaml", "yolov5su.yaml"]


class _FakeMasks:
    def __init__(self, polygons) -> None:  # type: ignore[no-untyped-def]
        self.xy = polygons


def test_infer_safetensors_family_detects_yolov8_segment_and_legacy_yolov5() -> None:
    yolov8_keys = {"model.22.cv2.0.0.conv.weight": None, "model.22.proto.cv1.conv.weight": None}
    yolov5_keys = {"model.24.m.0.weight": None, "model.24.anchors": None}
    assert _infer_safetensors_family(yolov8_keys) == "yolov8_segment"
    assert _infer_safetensors_family(yolov5_keys) == "yolov5_legacy_detect"
    assert _infer_safetensors_family({"model.0.conv.weight": None}) == "unknown"


def test_infer_legacy_yolov5_class_count_from_detect_head() -> None:
    state_dict = {"model.24.m.0.weight": type("Tensor", (), {"shape": (21, 128, 1, 1)})()}
    assert infer_legacy_yolov5_class_count(state_dict) == 2


def test_extract_segmentation_polygon_returns_rounded_points() -> None:
    masks = _FakeMasks(polygons=[[(1.2, 2.8), (3.1, 4.9), (6.0, 1.0)]])
    polygon = _extract_segmentation_polygon(masks, 0)
    assert polygon == ((1, 3), (3, 5), (6, 1))


def test_extract_segmentation_polygon_handles_missing_or_short_data() -> None:
    assert _extract_segmentation_polygon(None, 0) is None
    masks = _FakeMasks(polygons=[[(1.0, 2.0), (3.0, 4.0)]])
    assert _extract_segmentation_polygon(masks, 0) is None


def test_comic_text_detector_build_text_mask_polygon_for_box_returns_none_when_unavailable() -> None:
    detector = ComicTextDetector.__new__(ComicTextDetector)
    detector.model = None
    polygon = detector.build_text_mask_polygon_for_box(
        image=None,  # type: ignore[arg-type]
        box=None,  # type: ignore[arg-type]
    )
    assert polygon is None


def test_comic_text_detector_build_text_mask_polygon_for_box_delegates_to_model() -> None:
    class _FakeModel:
        def build_text_mask_polygon_for_box(self, image, box):  # type: ignore[no-untyped-def]
            del image, box
            return ((1, 1), (2, 1), (2, 2))

    detector = ComicTextDetector.__new__(ComicTextDetector)
    detector.model = _FakeModel()
    polygon = detector.build_text_mask_polygon_for_box(
        image=None,  # type: ignore[arg-type]
        box=None,  # type: ignore[arg-type]
    )
    assert polygon == ((1, 1), (2, 1), (2, 2))


def test_comic_text_full_adapter_build_text_mask_polygon_for_gray_is_local_to_box() -> None:
    adapter = ComicTextFullAdapter.__new__(ComicTextFullAdapter)
    gray = np.full((20, 20), 255, dtype=np.uint8)
    gray[2:10, 2:6] = 0
    gray[2:10, 12:16] = 0

    left_polygon = adapter.build_text_mask_polygon_for_gray(
        gray=gray,
        x_min=0,
        y_min=0,
        x_max=10,
        y_max=12,
    )
    right_polygon = adapter.build_text_mask_polygon_for_gray(
        gray=gray,
        x_min=10,
        y_min=0,
        x_max=20,
        y_max=12,
    )

    assert left_polygon is not None
    assert right_polygon is not None
    assert max(point[0] for point in left_polygon) < 10
    assert min(point[0] for point in right_polygon) >= 10


def test_comic_text_full_adapter_build_text_mask_polygon_for_box_stays_near_bbox_seed() -> None:
    adapter = ComicTextFullAdapter.__new__(ComicTextFullAdapter)
    canvas = np.full((32, 32), 255, dtype=np.uint8)
    canvas[5:20, 4:10] = 0
    canvas[5:20, 22:28] = 0
    image = Image.fromarray(canvas, mode="L").convert("RGB")

    polygon = adapter.build_text_mask_polygon_for_box(
        image=image,
        box=DetectionBox(2, 3, 14, 24, backend="anime-text-yolo", role="text"),
    )

    assert polygon is not None
    assert max(point[0] for point in polygon) < 20


def test_comic_text_full_adapter_detect_forwards_configured_imgsz() -> None:
    class _FakeModel:
        def __init__(self) -> None:
            self.last_kwargs = None

        def predict(self, image, **kwargs):  # type: ignore[no-untyped-def]
            del image
            self.last_kwargs = kwargs
            return [type("Result", (), {"boxes": None, "names": {}})()]

    adapter = ComicTextFullAdapter.__new__(ComicTextFullAdapter)
    fake_model = _FakeModel()
    adapter.block_model = fake_model
    adapter.block_imgsz = 2048
    adapter.mask_merge_binary_thresh = 40

    image = Image.fromarray(np.full((8, 8, 3), 255, dtype=np.uint8), mode="RGB")
    detections = adapter.detect(image=image, confidence=0.2, iou=0.5)

    assert detections == []
    assert fake_model.last_kwargs is not None
    assert fake_model.last_kwargs["imgsz"] == 2048


def test_comic_text_full_adapter_tilt_alignment_keeps_local_polygon() -> None:
    adapter = ComicTextFullAdapter.__new__(ComicTextFullAdapter)
    adapter.mask_merge_binary_thresh = 40

    canvas = np.full((80, 80), 255, dtype=np.uint8)
    tilted_box = np.array([[20, 36], [44, 26], [52, 44], [28, 54]], dtype=np.int32)
    cv2.fillConvexPoly(canvas, tilted_box, 0)
    # Add distant text-like blob that should stay out of the seeded bbox.
    canvas[15:35, 60:74] = 0
    image = Image.fromarray(canvas, mode="L").convert("RGB")

    polygon = adapter.build_text_mask_polygon_for_box(
        image=image,
        box=DetectionBox(16, 22, 56, 60, backend="anime-text-yolo", role="text"),
    )

    assert polygon is not None
    assert max(point[0] for point in polygon) < 60


def test_merge_slice_regions_deduplicates_contained_boxes() -> None:
    duplicate_a = DetectionBox(
        10,
        20,
        40,
        60,
        backend="comic-text-bubble-detector",
        role="text",
        label="text_bubble",
        score=0.7,
    )
    duplicate_b = DetectionBox(
        12,
        22,
        38,
        58,
        backend="comic-text-bubble-detector",
        role="text",
        label="text_bubble",
        score=0.9,
    )

    merged = _merge_slice_regions([duplicate_a, duplicate_b], image_height=200)
    assert len(merged) == 1
    assert merged[0].score == 0.9


def test_merge_text_regions_combines_overlapping_text_boxes() -> None:
    regions = [
        DetectionBox(
            8,
            8,
            28,
            24,
            backend="comic-text-bubble-detector",
            role="text",
            label="text_bubble",
            score=0.8,
        ),
        DetectionBox(
            12,
            10,
            30,
            26,
            backend="comic-text-bubble-detector",
            role="text",
            label="text_free",
            score=0.6,
        ),
    ]
    merged = _merge_text_regions(regions)
    assert len(merged) == 1
    assert merged[0].x_min <= 8
    assert merged[0].y_min <= 8
    assert merged[0].x_max >= 30
    assert merged[0].y_max >= 26


def test_clamp_and_filter_regions_removes_tiny_and_out_of_bounds() -> None:
    regions = [
        DetectionBox(-4, -3, 9, 8, backend="comic-text-bubble-detector", role="text"),
        DetectionBox(2, 2, 5, 5, backend="comic-text-bubble-detector", role="text"),
    ]
    cleaned = _clamp_and_filter_regions(regions, image_width=20, image_height=20)
    assert len(cleaned) == 1
    assert cleaned[0].x_min == 0
    assert cleaned[0].y_min == 0
    assert cleaned[0].x_max == 9
    assert cleaned[0].y_max == 8


def test_refine_koharu_style_mask_to_text_blocks_clips_far_components() -> None:
    mask = np.zeros((40, 40), dtype=np.uint8)
    mask[8:16, 6:14] = 255
    mask[10:18, 28:36] = 255

    refined = refine_koharu_style_mask_to_text_blocks(
        binary_mask=mask,
        text_blocks=[DetectionBox(4, 6, 16, 20, backend="anime-text-yolo", role="text")],
    )

    assert refined[12, 10] > 0
    assert refined[12, 32] == 0
