from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image

from app.core.config import Settings
from app.pipeline.detection.anime_text_yolo import AnimeTextYOLODetector
from app.pipeline.detection.base import DetectionBox
from app.pipeline.detection.comic_text_full import ComicTextFullAdapter, refine_koharu_style_mask_to_text_blocks


ASSET_DIR = Path(__file__).resolve().parent / "assets" / "comic-text-detector"
BASE_IMAGE_PATH = ASSET_DIR / "AisazuNihaIrarenai-003.jpg"
BBOX_IMAGE_PATH = ASSET_DIR / "AisazuNihaIrarenai-003-bboxes.jpg"
EXPECTED_MASK_PATH = ASSET_DIR / "AisazuNihaIrarenai-003-mask.png"
ARTIFACT_DIR = Path(__file__).resolve().parent / "artifacts" / "comic-text-detector"


def _load_image(path: Path, flags: int) -> np.ndarray:
    image = cv2.imread(str(path), flags)
    if image is None:
        raise AssertionError(f"Failed to load asset: {path}")
    return image


def _intersection_over_union(a: np.ndarray, b: np.ndarray) -> float:
    a_bool = a.astype(bool)
    b_bool = b.astype(bool)
    intersection = np.logical_and(a_bool, b_bool).sum()
    union = np.logical_or(a_bool, b_bool).sum()
    if union <= 0:
        return 0.0
    return float(intersection) / float(union)


def test_merge_mask_list_uses_configured_binary_threshold() -> None:
    adapter = ComicTextFullAdapter.__new__(ComicTextFullAdapter)
    adapter.mask_merge_binary_thresh = 40
    pred_mask = np.zeros((7, 7), dtype=np.uint8)
    pred_mask[2:5, 2:5] = 100
    candidate_mask = np.zeros_like(pred_mask)
    candidate_mask[2:5, 2:5] = 255

    merged = adapter._merge_mask_list(mask_list=[(candidate_mask, 0)], pred_mask=pred_mask)

    assert np.count_nonzero(merged) > 0


def _box_iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    x1 = max(ax1, bx1)
    y1 = max(ay1, by1)
    x2 = min(ax2, bx2)
    y2 = min(ay2, by2)
    if x2 <= x1 or y2 <= y1:
        return 0.0
    inter = (x2 - x1) * (y2 - y1)
    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
    denom = area_a + area_b - inter
    if denom <= 0:
        return 0.0
    return inter / denom


def _write_debug_artifacts(
    *,
    base_bgr: np.ndarray,
    extracted_bboxes: list[tuple[int, int, int, int]],
    anime_bboxes: list[tuple[int, int, int, int]],
    anime_error: str | None,
    refine_window_tilt_overlay: np.ndarray,
    ctd_mask_mode: str,
    expected_binary: np.ndarray,
    predicted_binary: np.ndarray,
    iou: float,
) -> None:
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    expected_u8 = (expected_binary * 255).astype(np.uint8)
    predicted_u8 = (predicted_binary * 255).astype(np.uint8)
    diff_u8 = cv2.bitwise_xor(expected_u8, predicted_u8)

    overlay = base_bgr.copy()
    predicted_only = np.logical_and(predicted_binary.astype(bool), np.logical_not(expected_binary.astype(bool)))
    expected_only = np.logical_and(expected_binary.astype(bool), np.logical_not(predicted_binary.astype(bool)))
    overlap = np.logical_and(predicted_binary.astype(bool), expected_binary.astype(bool))
    overlay[predicted_only] = (0, 0, 255)  # red: predicted only
    overlay[expected_only] = (255, 0, 0)  # blue: expected only
    overlay[overlap] = (0, 255, 0)  # green: overlap

    cv2.putText(
        overlay,
        f"IoU={iou:.4f}",
        (16, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 255),
        2,
        cv2.LINE_AA,
    )

    cv2.imwrite(str(ARTIFACT_DIR / "predicted_mask.png"), predicted_u8)
    cv2.imwrite(str(ARTIFACT_DIR / "expected_mask.png"), expected_u8)
    cv2.imwrite(str(ARTIFACT_DIR / "diff_mask.png"), diff_u8)
    cv2.imwrite(str(ARTIFACT_DIR / "overlay.png"), overlay)
    cv2.imwrite(str(ARTIFACT_DIR / "source_no_bbox.png"), base_bgr)

    with_bbox = base_bgr.copy()
    for x_min, y_min, x_max, y_max in extracted_bboxes:
        cv2.rectangle(with_bbox, (x_min, y_min), (x_max, y_max), (0, 200, 255), 2)
    cv2.putText(
        with_bbox,
        f"Extracted bboxes: {len(extracted_bboxes)}",
        (16, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 200, 255),
        2,
        cv2.LINE_AA,
    )
    cv2.imwrite(str(ARTIFACT_DIR / "source_with_bbox.png"), with_bbox)

    anime_bbox = base_bgr.copy()
    for x_min, y_min, x_max, y_max in anime_bboxes:
        cv2.rectangle(anime_bbox, (x_min, y_min), (x_max, y_max), (255, 0, 255), 2)
    title = f"anime-text-yolo bboxes: {len(anime_bboxes)}"
    if anime_error:
        title = f"anime-text-yolo unavailable: {anime_error}"
    cv2.putText(
        anime_bbox,
        title[:100],
        (16, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 0, 255),
        2,
        cv2.LINE_AA,
    )
    cv2.imwrite(str(ARTIFACT_DIR / "source_with_anime_text_yolo_bbox.png"), anime_bbox)
    cv2.putText(
        refine_window_tilt_overlay,
        f"ctd_mask_mode={ctd_mask_mode}",
        (16, 48),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 0),
        2,
        cv2.LINE_AA,
    )
    cv2.imwrite(str(ARTIFACT_DIR / "source_with_refine_window_and_tilt.png"), refine_window_tilt_overlay)


def _try_detect_anime_text_yolo_boxes(base_bgr: np.ndarray) -> tuple[list[tuple[int, int, int, int]], str | None]:
    try:
        # Respect runtime/env configuration (including HF auto-download).
        settings = Settings()
        detector = AnimeTextYOLODetector(settings=settings)
        if detector.model is None:
            return [], detector.init_error or "model unavailable"
        rgb = cv2.cvtColor(base_bgr, cv2.COLOR_BGR2RGB)
        detections = detector.detect(Image.fromarray(rgb), confidence=0.2, iou=0.5)
        boxes = [(box.x_min, box.y_min, box.x_max, box.y_max) for box in detections]
        return boxes, None
    except Exception as exc:
        return [], str(exc)


def _extract_text_block_boxes_from_overlay(overlay_bgr: np.ndarray) -> list[tuple[int, int, int, int]]:
    hsv = cv2.cvtColor(overlay_bgr, cv2.COLOR_BGR2HSV)
    # The bboxes visualization draws text-block rectangles in green tones.
    green_mask = cv2.inRange(hsv, (35, 40, 40), (95, 255, 255))
    green_mask = cv2.morphologyEx(green_mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8), iterations=2)
    contours, _ = cv2.findContours(green_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    candidates: list[tuple[int, int, int, int]] = []
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        if w < 12 or h < 12:
            continue
        area = w * h
        if area < 200:
            continue
        candidates.append((x, y, x + w, y + h))

    deduped: list[tuple[int, int, int, int]] = []
    for candidate in sorted(candidates, key=lambda box: (box[2] - box[0]) * (box[3] - box[1]), reverse=True):
        if any(_box_iou(candidate, existing) >= 0.9 for existing in deduped):
            continue
        deduped.append(candidate)
    return deduped


def _build_refine_window_tilt_overlay(
    *,
    base_bgr: np.ndarray,
    extracted_bboxes: list[tuple[int, int, int, int]],
    adapter: ComicTextFullAdapter,
) -> np.ndarray:
    overlay = base_bgr.copy()
    gray = cv2.cvtColor(base_bgr, cv2.COLOR_BGR2GRAY)
    image_height, image_width = gray.shape

    for idx, (x_min, y_min, x_max, y_max) in enumerate(extracted_bboxes, start=1):
        cv2.rectangle(overlay, (x_min, y_min), (x_max, y_max), (0, 200, 255), 2)
        try:
            wx1, wy1, wx2, wy2 = adapter._enlarge_window_like_mit(  # type: ignore[attr-defined]
                x_min=x_min,
                y_min=y_min,
                x_max=x_max,
                y_max=y_max,
                image_width=image_width,
                image_height=image_height,
                ratio=2.5,
                aspect_ratio=1.0,
            )
            cv2.rectangle(overlay, (wx1, wy1), (wx2, wy2), (255, 255, 0), 1)

            roi = gray[y_min:y_max, x_min:x_max]
            if roi.size == 0:
                raise ValueError("empty bbox ROI")
            _, local_binary = cv2.threshold(roi, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
            local_binary = cv2.morphologyEx(local_binary, cv2.MORPH_OPEN, np.ones((2, 2), dtype=np.uint8))
            local_binary = cv2.morphologyEx(local_binary, cv2.MORPH_CLOSE, np.ones((3, 3), dtype=np.uint8))
            seed_mask = np.zeros_like(gray, dtype=np.uint8)
            seed_mask[y_min:y_max, x_min:x_max] = local_binary
            tilt_deg = adapter._estimate_mask_tilt_degrees(seed_mask)  # type: ignore[attr-defined]
            label = f"#{idx} tilt={tilt_deg:.1f}"
        except Exception as exc:
            label = f"#{idx} tilt=n/a ({str(exc)[:24]})"

        text_anchor = (max(0, x_min), max(15, y_min - 4))
        cv2.putText(
            overlay,
            label,
            text_anchor,
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (255, 255, 0),
            1,
            cv2.LINE_AA,
        )

    cv2.putText(
        overlay,
        f"bbox={len(extracted_bboxes)}  yellow=seed  cyan=window",
        (16, 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 0),
        2,
        cv2.LINE_AA,
    )
    return overlay


def test_refine_koharu_style_mask_to_text_blocks_rejects_distant_cluster() -> None:
    mask = np.zeros((48, 48), dtype=np.uint8)
    mask[10:18, 8:16] = 255
    mask[12:20, 34:42] = 255

    refined = refine_koharu_style_mask_to_text_blocks(
        binary_mask=mask,
        text_blocks=[DetectionBox(6, 8, 20, 22, backend="anime-text-yolo", role="text")],
    )

    assert refined[14, 12] > 0
    assert refined[14, 38] == 0


@pytest.mark.xfail(
    strict=True,
    reason="Known mismatch: generated local mask contours do not yet match dmMaze asset mask output.",
)
def test_dmmaze_sample_mask_regression_matches_expected_asset() -> None:
    base_bgr = _load_image(BASE_IMAGE_PATH, cv2.IMREAD_COLOR)
    bbox_overlay_bgr = _load_image(BBOX_IMAGE_PATH, cv2.IMREAD_COLOR)
    expected_mask_gray = _load_image(EXPECTED_MASK_PATH, cv2.IMREAD_GRAYSCALE)

    boxes = _extract_text_block_boxes_from_overlay(bbox_overlay_bgr)
    assert len(boxes) > 0
    anime_boxes, anime_error = _try_detect_anime_text_yolo_boxes(base_bgr)

    adapter = ComicTextFullAdapter.__new__(ComicTextFullAdapter)
    # __new__ bypasses __init__; set required runtime defaults explicitly for helper methods.
    adapter.mask_merge_binary_thresh = 40
    base_rgb = cv2.cvtColor(base_bgr, cv2.COLOR_BGR2RGB)
    base_image = Image.fromarray(base_rgb)

    predicted_mask = np.zeros_like(expected_mask_gray, dtype=np.uint8)
    for x_min, y_min, x_max, y_max in boxes:
        polygon = adapter.build_text_mask_polygon_for_box(
            image=base_image,
            box=DetectionBox(
                x_min=x_min,
                y_min=y_min,
                x_max=x_max,
                y_max=y_max,
                backend="comic-text-detector",
                role="text",
            ),
        )
        if not polygon:
            continue
        contour = np.array(polygon, dtype=np.int32).reshape((-1, 1, 2))
        cv2.fillPoly(predicted_mask, [contour], 255)

    refine_window_tilt_overlay = _build_refine_window_tilt_overlay(
        base_bgr=base_bgr,
        extracted_bboxes=boxes,
        adapter=adapter,
    )

    expected_binary = (expected_mask_gray > 127).astype(np.uint8)
    predicted_binary = (predicted_mask > 127).astype(np.uint8)
    iou = _intersection_over_union(predicted_binary, expected_binary)
    _write_debug_artifacts(
        base_bgr=base_bgr,
        extracted_bboxes=boxes,
        anime_bboxes=anime_boxes,
        anime_error=anime_error,
        refine_window_tilt_overlay=refine_window_tilt_overlay,
        ctd_mask_mode="refine",
        expected_binary=expected_binary,
        predicted_binary=predicted_binary,
        iou=iou,
    )
    # Golden expectation from dmMaze assets: generated mask should strongly overlap.
    assert iou >= 0.70
