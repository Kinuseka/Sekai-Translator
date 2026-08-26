import inspect
from time import perf_counter
from typing import Any, Callable, Iterable
from uuid import uuid4

import cv2
import numpy as np
from PIL import Image, ImageDraw

from app.api.schemas.pipeline import (
    BBox,
    GeometryRegion,
    Point,
    RegionResult,
    RegionTextStyle,
    TokenUsage,
    TranslatedImageOutput,
    TranslateRequest,
    TranslateResponse,
)
from app.core.config import Settings
from app.core.errors import (
    DetectionError,
    InpaintError,
    OCRError,
    PipelineError,
    RenderError,
    StyleAnalysisError,
    TranslationError,
)
from app.pipeline.detection.base import DetectionBox
from app.pipeline.detection.comic_text_full import refine_koharu_style_mask_to_text_blocks
from app.pipeline.detection.factory import build_detectors
from app.pipeline.detection.multi_backend import normalize_comic_text_type
from app.pipeline.ocr.manga_ocr_engine import MangaOCREngine
from app.pipeline.postprocess.inpaint import inpaint_text_regions
from app.pipeline.postprocess.render_text import RenderRegion, encode_image_png, render_translated_image
from app.pipeline.postprocess.style_analysis import StyleHint, analyze_region_styles
from app.pipeline.preprocess.image_slice import crop_regions, decode_image, normalize_boxes
from app.pipeline.preprocess.reading_order import resolve_reading_order, sort_boxes_reading_order
from app.pipeline.profiles import resolve_profile
from app.pipeline.translation.openai_client import OpenAITranslationClient

ProgressCallback = Callable[[dict[str, Any]], None]

_BACKEND_DEFAULT_CONFIDENCE: dict[str, float] = {
    "anime-text-yolo": 0.20,
    "comic-text-bubble-detector": 0.50,
    "comic-text-detector": 0.40,
    "PP-DocLayoutV3": 0.25,
    "speech-bubble-segmentation": 0.25,
}

_BACKEND_DEFAULT_IOU: dict[str, float] = {
    "anime-text-yolo": 0.50,
    "comic-text-bubble-detector": 0.50,
    "comic-text-detector": 0.35,
    "PP-DocLayoutV3": 0.50,
    "speech-bubble-segmentation": 0.50,
}


def _box_area(box: DetectionBox) -> int:
    return max(0, box.x_max - box.x_min) * max(0, box.y_max - box.y_min)


def _intersection_area(a: DetectionBox, b: DetectionBox) -> int:
    x_min = max(a.x_min, b.x_min)
    y_min = max(a.y_min, b.y_min)
    x_max = min(a.x_max, b.x_max)
    y_max = min(a.y_max, b.y_max)
    if x_max <= x_min or y_max <= y_min:
        return 0
    return (x_max - x_min) * (y_max - y_min)


def _iou(a: DetectionBox, b: DetectionBox) -> float:
    intersection = _intersection_area(a, b)
    if intersection == 0:
        return 0.0
    union = _box_area(a) + _box_area(b) - intersection
    if union <= 0:
        return 0.0
    return intersection / union


def _is_contained(inner: DetectionBox, outer: DetectionBox, threshold: float = 0.85) -> bool:
    inner_area = _box_area(inner)
    outer_area = _box_area(outer)
    if inner_area <= 0 or outer_area <= 0 or inner_area >= outer_area:
        return False
    overlap = _intersection_area(inner, outer)
    strictly_inside = (
        inner.x_min > outer.x_min
        and inner.y_min > outer.y_min
        and inner.x_max < outer.x_max
        and inner.y_max < outer.y_max
    )
    return strictly_inside or (overlap / outer_area) >= threshold


def _nms(boxes: list[DetectionBox], iou_threshold: float) -> list[DetectionBox]:
    ordered = sorted(
        boxes,
        key=lambda item: ((item.score if item.score is not None else 0.0), -_box_area(item)),
        reverse=True,
    )
    kept: list[DetectionBox] = []
    for candidate in ordered:
        should_skip = False
        for existing in kept:
            if _iou(candidate, existing) >= iou_threshold:
                should_skip = True
                break
        if not should_skip:
            kept.append(candidate)
    return kept


def _apply_anime_containment_skip(
    boxes: list[DetectionBox],
    *,
    containment_threshold: float,
) -> list[DetectionBox]:
    if len(boxes) <= 1:
        return list(boxes)

    dropped_indices: set[int] = set()
    for index, inner_box in enumerate(boxes):
        for parent_index, parent_box in enumerate(boxes):
            if index == parent_index:
                continue
            if _is_contained(inner_box, parent_box, threshold=containment_threshold):
                dropped_indices.add(parent_index)

    return [box for index, box in enumerate(boxes) if index not in dropped_indices]


def _is_bubble_mask_candidate(box: DetectionBox) -> bool:
    return (box.role or "").lower() == "bubble" and box.backend in {
        "speech-bubble-segmentation",
        "comic-text-bubble-detector",
    }


def _is_text_mask_candidate(box: DetectionBox) -> bool:
    return box.backend == "comic-text-detector" and (box.role or "").lower() == "text_mask"


def _is_text_line_candidate(box: DetectionBox) -> bool:
    return box.backend == "comic-text-detector" and (box.role or "").lower() == "text_line"


def _is_text_type_region(box: DetectionBox) -> bool:
    return box.backend == "comic-text-bubble-detector"


def _is_panel_region_candidate(box: DetectionBox) -> bool:
    if box.backend != "PP-DocLayoutV3":
        return False
    label = (box.label or "").lower()
    if not label:
        return True
    return any(token in label for token in ("panel", "figure", "image", "illustration", "frame", "comic"))


def _center_x(box: DetectionBox) -> float:
    return (box.x_min + box.x_max) / 2


def _center_y(box: DetectionBox) -> float:
    return (box.y_min + box.y_max) / 2


def _contains_point(box: DetectionBox, x: float, y: float) -> bool:
    return box.x_min <= x <= box.x_max and box.y_min <= y <= box.y_max


def _best_container_index(box: DetectionBox, containers: list[DetectionBox]) -> int | None:
    if not containers:
        return None

    center_x = _center_x(box)
    center_y = _center_y(box)
    for index, container in enumerate(containers):
        if _contains_point(container, center_x, center_y):
            return index

    best_index: int | None = None
    best_overlap = 0.0
    for index, container in enumerate(containers):
        overlap_area = _intersection_area(box, container)
        if overlap_area <= 0:
            continue
        ratio = overlap_area / max(1, _box_area(box))
        if ratio > best_overlap:
            best_overlap = ratio
            best_index = index
    return best_index


def _box_polygon(box: DetectionBox) -> tuple[tuple[int, int], ...]:
    return (
        (box.x_min, box.y_min),
        (box.x_max, box.y_min),
        (box.x_max, box.y_max),
        (box.x_min, box.y_max),
    )


def _polygon_area(polygon: tuple[tuple[int, int], ...]) -> float:
    if len(polygon) < 3:
        return 0.0
    area = 0.0
    point_count = len(polygon)
    for index in range(point_count):
        x1, y1 = polygon[index]
        x2, y2 = polygon[(index + 1) % point_count]
        area += (x1 * y2) - (x2 * y1)
    return abs(area) / 2.0


def _is_reasonable_local_text_mask_contour(
    text_box: DetectionBox,
    contour: tuple[tuple[int, int], ...],
) -> bool:
    if len(contour) < 3:
        return False
    box_area = max(1.0, float(_box_area(text_box)))
    contour_area = _polygon_area(contour)
    if contour_area <= 0:
        return False
    area_ratio = contour_area / box_area
    # Reject tiny noisy fragments from local thresholding.
    if area_ratio < 0.12:
        return False
    contour_x_min = min(point[0] for point in contour)
    contour_y_min = min(point[1] for point in contour)
    contour_x_max = max(point[0] for point in contour)
    contour_y_max = max(point[1] for point in contour)
    contour_width = max(0, contour_x_max - contour_x_min)
    contour_height = max(0, contour_y_max - contour_y_min)
    box_width = max(1, text_box.x_max - text_box.x_min)
    box_height = max(1, text_box.y_max - text_box.y_min)
    width_ratio = contour_width / box_width
    height_ratio = contour_height / box_height
    # Keep local contour only if it spans a meaningful part of the OCR box
    # in at least one axis; otherwise fallback to overlap-based contour.
    return max(width_ratio, height_ratio) >= 0.6


def _group_text_boxes_by_bubble(
    text_boxes: list[DetectionBox],
    bubble_regions: list[DetectionBox],
    *,
    order: str = "rtl",
) -> list[DetectionBox]:
    if len(text_boxes) <= 1 or not bubble_regions:
        return text_boxes

    grouped_indices: dict[int, list[DetectionBox]] = {}
    ungrouped: list[DetectionBox] = []
    for text_box in text_boxes:
        bubble_index = _best_container_index(text_box, bubble_regions)
        if bubble_index is None:
            ungrouped.append(text_box)
            continue
        grouped_indices.setdefault(bubble_index, []).append(text_box)

    grouped: list[DetectionBox] = []
    for boxes in grouped_indices.values():
        grouped.extend(sort_boxes_reading_order(boxes, order=order))

    return grouped + ungrouped


def _select_best_text_mask_contour(
    text_box: DetectionBox,
    text_mask_boxes: list[DetectionBox],
) -> tuple[tuple[int, int], ...] | None:
    best_candidate: DetectionBox | None = None
    best_score = 0.0
    for candidate in text_mask_boxes:
        overlap = _intersection_area(text_box, candidate)
        if overlap <= 0:
            continue
        text_area = max(1, _box_area(text_box))
        candidate_area = max(1, _box_area(candidate))
        overlap_ratio = overlap / text_area
        iou_score = overlap / (text_area + candidate_area - overlap)
        score = overlap_ratio + iou_score
        if score > best_score:
            best_score = score
            best_candidate = candidate
    if best_candidate is None:
        return None
    return best_candidate.segmentation or _box_polygon(best_candidate)


def _tighten_text_box_with_lines(
    text_box: DetectionBox,
    text_line_boxes: list[DetectionBox],
) -> DetectionBox:
    overlapping_lines = [candidate for candidate in text_line_boxes if _intersection_area(text_box, candidate) > 0]
    if not overlapping_lines:
        return text_box

    x_min = max(text_box.x_min, min(box.x_min for box in overlapping_lines))
    y_min = max(text_box.y_min, min(box.y_min for box in overlapping_lines))
    x_max = min(text_box.x_max, max(box.x_max for box in overlapping_lines))
    y_max = min(text_box.y_max, max(box.y_max for box in overlapping_lines))
    if x_max <= x_min or y_max <= y_min:
        return text_box
    return DetectionBox(
        x_min=x_min,
        y_min=y_min,
        x_max=x_max,
        y_max=y_max,
        backend=text_box.backend,
        role=text_box.role,
        label=text_box.label,
        score=text_box.score,
        segmentation=text_box.segmentation,
    )


def _select_best_bubble_contour(
    text_box: DetectionBox,
    bubble_boxes: list[DetectionBox],
) -> tuple[tuple[int, int], ...] | None:
    best_candidate: DetectionBox | None = None
    best_score = 0.0
    for bubble in bubble_boxes:
        overlap = _intersection_area(text_box, bubble)
        if overlap <= 0:
            continue
        text_area = max(1, _box_area(text_box))
        overlap_ratio = overlap / text_area
        if overlap_ratio > best_score:
            best_score = overlap_ratio
            best_candidate = bubble
    if best_candidate is None:
        return None
    return best_candidate.segmentation or _box_polygon(best_candidate)


def _sort_text_boxes_panel_first(
    text_boxes: list[DetectionBox],
    panel_regions: list[DetectionBox],
    *,
    order: str,
) -> list[DetectionBox]:
    if len(text_boxes) <= 1:
        return list(text_boxes)
    if not panel_regions:
        return sort_boxes_reading_order(text_boxes, order=order)

    sorted_panels = sort_boxes_reading_order(panel_regions, order=order)
    panel_assignments: dict[int, list[DetectionBox]] = {index: [] for index in range(len(sorted_panels))}
    unassigned: list[DetectionBox] = []
    for text_box in text_boxes:
        panel_index = _best_container_index(text_box, sorted_panels)
        if panel_index is None:
            unassigned.append(text_box)
            continue
        panel_assignments[panel_index].append(text_box)

    ordered_text: list[DetectionBox] = []
    for panel_index in range(len(sorted_panels)):
        panel_text_boxes = panel_assignments.get(panel_index, [])
        if not panel_text_boxes:
            continue
        ordered_text.extend(sort_boxes_reading_order(panel_text_boxes, order=order))

    if unassigned:
        ordered_text.extend(sort_boxes_reading_order(unassigned, order=order))
    return ordered_text


def _emit_progress(
    callback: ProgressCallback | None,
    *,
    stage: str,
    timings: dict[str, float],
    status: str = "completed",
    extra: dict[str, Any] | None = None,
) -> None:
    if callback is None:
        return
    payload = {
        "type": "stage",
        "stage": stage,
        "status": status,
        "timing_ms": timings.get(stage),
        "timings_ms": dict(timings),
    }
    if extra:
        payload.update(extra)
    callback(payload)


def _has_mask_overlap(text_box: DetectionBox, masks: list[DetectionBox]) -> bool:
    return any(_intersection_area(text_box, candidate) > 0 for candidate in masks)


class PipelineRunner:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.ocr_engine = MangaOCREngine()
        self.translation_client = OpenAITranslationClient(settings)
        self._last_bubble_mask_candidates: list[DetectionBox] = []
        self._last_text_mask_candidates: list[DetectionBox] = []
        self._last_panel_regions: list[DetectionBox] = []
        self._last_bubble_group_regions: list[DetectionBox] = []
        self._last_bubble_contour_regions: list[DetectionBox] = []
        self._last_text_type_regions: list[DetectionBox] = []
        self._last_text_line_candidates: list[DetectionBox] = []

    def _resolve_parity_strict_mode(self, *, payload: TranslateRequest, profile_name: str) -> bool:
        if payload.params.parity_strict_mode is not None:
            return payload.params.parity_strict_mode
        if profile_name == "koharu_full_parity":
            return True
        return self.settings.parity_strict_mode

    def _resolve_mask_contract_mode(self, *, payload: TranslateRequest, profile_name: str) -> str:
        if payload.params.mask_contract_mode is not None:
            return payload.params.mask_contract_mode
        if profile_name == "koharu_full_parity":
            return "koharu_parity"
        return self.settings.mask_contract_mode

    def _resolve_contour_contract_mode(self, *, payload: TranslateRequest, profile_name: str) -> str:
        if payload.params.contour_contract_mode is not None:
            return payload.params.contour_contract_mode
        if profile_name == "koharu_full_parity":
            return "required_when_mask_present"
        return self.settings.contour_contract_mode

    def _resolve_font_analysis_mode(self, *, payload: TranslateRequest, profile_name: str) -> str:
        if payload.params.font_analysis_mode is not None:
            return payload.params.font_analysis_mode
        if payload.params.infer_text_style is not None:
            return "heuristic" if payload.params.infer_text_style else "off"
        if profile_name == "koharu_full_parity":
            return "model"
        return self.settings.font_analysis_mode

    def _resolve_detector_runtime_overrides(
        self,
        *,
        payload: TranslateRequest,
    ) -> dict[str, dict[str, int]]:
        overrides: dict[str, dict[str, int]] = {}
        comic_text_overrides: dict[str, int] = {}
        if payload.params.ctd_block_imgsz is not None:
            comic_text_overrides["block_imgsz"] = payload.params.ctd_block_imgsz
        if payload.params.ctd_mask_merge_binary_thresh is not None:
            comic_text_overrides["mask_merge_binary_thresh"] = payload.params.ctd_mask_merge_binary_thresh
        if comic_text_overrides:
            overrides["comic-text-detector"] = comic_text_overrides
        return overrides

    def _collect_koharu_staged_detections(
        self,
        *,
        image: Image.Image,
        detectors: Iterable,
        confidence: float,
        iou: float,
        strict_mode: bool,
        detector_confidence_overrides: dict[str, float] | None = None,
        detector_iou_overrides: dict[str, float] | None = None,
        detector_runtime_overrides: dict[str, dict[str, int]] | None = None,
    ) -> list[DetectionBox]:
        detectors_by_name = {getattr(detector, "name", ""): detector for detector in detectors}
        self._last_bubble_mask_candidates = []
        self._last_text_mask_candidates = []
        self._last_panel_regions = []
        self._last_bubble_group_regions = []
        self._last_bubble_contour_regions = []
        self._last_text_type_regions = []
        self._last_text_line_candidates = []

        text_boxes: list[DetectionBox] = []
        bubble_detector = detectors_by_name.get("comic-text-bubble-detector")
        if bubble_detector is not None:
            bubble_outputs = self._run_detector(
                detector=bubble_detector,
                image=image,
                confidence=confidence,
                iou=iou,
                detector_confidence_overrides=detector_confidence_overrides,
                detector_iou_overrides=detector_iou_overrides,
                detector_runtime_overrides=detector_runtime_overrides,
            )
            text_boxes = [box for box in bubble_outputs if (box.role or "").lower() == "text"]
            self._last_bubble_group_regions = [
                box
                for box in bubble_outputs
                if box.backend == "comic-text-bubble-detector" and (box.role or "").lower() == "bubble"
            ]
            self._last_bubble_contour_regions = [
                box for box in bubble_outputs if (box.role or "").lower() == "bubble"
            ]
            self._last_text_type_regions = [box for box in bubble_outputs if _is_text_type_region(box)]

        if not text_boxes:
            anime_detector = detectors_by_name.get("anime-text-yolo")
            if anime_detector is not None:
                anime_outputs = self._run_detector(
                    detector=anime_detector,
                    image=image,
                    confidence=confidence,
                    iou=iou,
                    detector_confidence_overrides=detector_confidence_overrides,
                    detector_iou_overrides=detector_iou_overrides,
                    detector_runtime_overrides=detector_runtime_overrides,
                )
                text_boxes = [box for box in anime_outputs if (box.role or "").lower() == "text"]

        if strict_mode and not text_boxes:
            raise DetectionError(
                stage="detection",
                message="Koharu staged detection did not produce text boxes.",
                details={},
            )

        ctd_detector = detectors_by_name.get("comic-text-detector")
        if ctd_detector is not None:
            try:
                segmentation_mask = ctd_detector.build_segmentation_mask_for_image(image)
                self._last_text_mask_candidates = ctd_detector.extract_text_mask_detections_from_segmentation(
                    binary_mask=segmentation_mask,
                    text_blocks=text_boxes,
                )
            except Exception:
                ctd_outputs = self._run_detector(
                    detector=ctd_detector,
                    image=image,
                    confidence=confidence,
                    iou=iou,
                    detector_confidence_overrides=detector_confidence_overrides,
                    detector_iou_overrides=detector_iou_overrides,
                    detector_runtime_overrides=detector_runtime_overrides,
                )
                self._last_text_mask_candidates = [
                    box for box in ctd_outputs if _is_text_mask_candidate(box)
                ]
                self._last_text_line_candidates = [
                    box for box in ctd_outputs if _is_text_line_candidate(box)
                ]

        bubble_seg_detector = detectors_by_name.get("speech-bubble-segmentation")
        if bubble_seg_detector is not None:
            bubble_mask_outputs = self._run_detector(
                detector=bubble_seg_detector,
                image=image,
                confidence=confidence,
                iou=iou,
                detector_confidence_overrides=detector_confidence_overrides,
                detector_iou_overrides=detector_iou_overrides,
                detector_runtime_overrides=detector_runtime_overrides,
            )
            self._last_bubble_mask_candidates = [
                box for box in bubble_mask_outputs if _is_bubble_mask_candidate(box)
            ]
            self._last_bubble_contour_regions.extend(
                [box for box in bubble_mask_outputs if (box.role or "").lower() == "bubble"]
            )

        self._last_text_mask_candidates = _nms(
            self._last_text_mask_candidates, iou_threshold=max(0.05, iou)
        )
        self._last_text_line_candidates = _nms(
            self._last_text_line_candidates, iou_threshold=max(0.05, iou)
        )
        self._last_bubble_mask_candidates = _nms(
            self._last_bubble_mask_candidates, iou_threshold=max(0.05, iou)
        )
        self._last_bubble_contour_regions = _nms(
            self._last_bubble_contour_regions, iou_threshold=max(0.05, iou)
        )
        self._last_text_type_regions = _nms(
            self._last_text_type_regions, iou_threshold=max(0.05, iou)
        )

        if strict_mode and not self._last_text_mask_candidates:
            raise DetectionError(
                stage="detection",
                message="Koharu staged segmentation did not produce text masks.",
                details={},
            )
        if strict_mode and not self._last_bubble_mask_candidates:
            raise DetectionError(
                stage="detection",
                message="Koharu staged bubble segmentation did not produce bubble masks.",
                details={},
            )
        return _nms(text_boxes, iou_threshold=max(0.05, iou))

    def run(
        self,
        image_bytes: bytes,
        payload: TranslateRequest,
        progress_callback: ProgressCallback | None = None,
    ) -> TranslateResponse:
        timings: dict[str, float] = {}
        request_id = str(uuid4())

        t0 = perf_counter()
        image = decode_image(image_bytes)
        timings["decode"] = (perf_counter() - t0) * 1000
        _emit_progress(progress_callback, stage="decode", timings=timings)

        t0 = perf_counter()
        profile_selection = resolve_profile(
            payload.profile,
            payload.detector_backends,
            payload.detector_execution_mode,
        )
        strict_mode = self._resolve_parity_strict_mode(
            payload=payload,
            profile_name=profile_selection.profile.name,
        )
        mask_contract_mode = self._resolve_mask_contract_mode(
            payload=payload,
            profile_name=profile_selection.profile.name,
        )
        contour_contract_mode = self._resolve_contour_contract_mode(
            payload=payload,
            profile_name=profile_selection.profile.name,
        )
        font_analysis_mode = self._resolve_font_analysis_mode(
            payload=payload,
            profile_name=profile_selection.profile.name,
        )
        detector_runtime_overrides = self._resolve_detector_runtime_overrides(payload=payload)
        backends = profile_selection.backends
        detectors = build_detectors(backends, self.settings)
        comic_text_detector = next(
            (detector for detector in detectors if getattr(detector, "name", None) == "comic-text-detector"),
            None,
        )
        use_staged_parity = (
            profile_selection.execution_mode == "mixed"
            and (
                profile_selection.profile.name in {"koharu_hybrid", "koharu_full_parity"}
                or strict_mode
                or mask_contract_mode == "koharu_parity"
            )
        )
        if use_staged_parity:
            detections = self._collect_koharu_staged_detections(
                image=image,
                detectors=detectors,
                confidence=payload.params.confidence,
                iou=payload.params.iou,
                strict_mode=strict_mode,
                detector_confidence_overrides=payload.params.detector_confidence_overrides,
                detector_iou_overrides=payload.params.detector_iou_overrides,
                detector_runtime_overrides=detector_runtime_overrides,
            )
        else:
            detections = self._collect_detections(
                image=image,
                detectors=detectors,
                confidence=payload.params.confidence,
                iou=payload.params.iou,
                profile_name=profile_selection.profile.name,
                detector_confidence_overrides=payload.params.detector_confidence_overrides,
                detector_iou_overrides=payload.params.detector_iou_overrides,
                detector_runtime_overrides=detector_runtime_overrides,
                execution_mode=profile_selection.execution_mode,
                anime_containment_skip_enabled=(
                    payload.params.anime_containment_skip_enabled
                    if payload.params.anime_containment_skip_enabled is not None
                    else self.settings.anime_containment_skip_enabled
                ),
                anime_containment_skip_threshold=(
                    payload.params.anime_containment_skip_threshold
                    if payload.params.anime_containment_skip_threshold is not None
                    else self.settings.anime_containment_skip_threshold
                ),
            )
        if not detections:
            raise DetectionError(
                stage="detection",
                message="Detection produced no OCR regions.",
                details={"strict_mode": strict_mode},
            )
        reading_order = resolve_reading_order(
            payload.params.reading_order,
            payload.params.source_language,
        )
        if profile_selection.execution_mode == "mixed":
            detections = _group_text_boxes_by_bubble(
                detections,
                self._last_bubble_group_regions,
                order=reading_order,
            )
            detections = _sort_text_boxes_panel_first(
                detections,
                self._last_panel_regions,
                order=reading_order,
            )
        else:
            detections = sort_boxes_reading_order(detections, order=reading_order)

        if self._last_text_line_candidates:
            detections = [
                _tighten_text_box_with_lines(box, self._last_text_line_candidates) for box in detections
            ]

        bubble_preview_boxes = normalize_boxes(self._last_bubble_contour_regions, image.width, image.height)
        text_mask_preview_boxes = normalize_boxes(self._last_text_mask_candidates, image.width, image.height)
        text_type_preview_boxes = normalize_boxes(self._last_text_type_regions, image.width, image.height)
        bubble_regions = [_geometry_region_payload(box) for box in bubble_preview_boxes]
        text_type_regions = [_geometry_region_payload(box) for box in text_type_preview_boxes]
        timings["detection"] = (perf_counter() - t0) * 1000
        _emit_progress(
            progress_callback,
            stage="detection",
            timings=timings,
            extra={
                "regions_preview": [_preview_region_payload(box) for box in detections],
                "bubble_regions_preview": [_preview_region_payload(box) for box in bubble_preview_boxes],
                "text_mask_regions_preview": [_preview_region_payload(box) for box in text_mask_preview_boxes],
                "text_type_regions_preview": [_preview_region_payload(box) for box in text_type_preview_boxes],
                "detection_count": len(detections),
                "strict_mode": strict_mode,
                "mask_contract_mode": mask_contract_mode,
                "font_analysis_mode": font_analysis_mode,
            },
        )

        t0 = perf_counter()
        crops = crop_regions(image, detections, payload.params.crop_padding)
        if strict_mode and not crops:
            raise OCRError(stage="ocr", message="No crops available for OCR in strict mode.", details={})
        crop_images = [crop for _, crop in crops]
        text_mask_candidates = normalize_boxes(self._last_text_mask_candidates, image.width, image.height)
        bubble_mask_candidates = normalize_boxes(self._last_bubble_mask_candidates, image.width, image.height)
        if mask_contract_mode == "koharu_parity":
            inpaint_candidates = text_mask_candidates
            if strict_mode and not inpaint_candidates:
                raise InpaintError(
                    stage="inpaint",
                    message="Mask contract requires text masks for inpainting.",
                    details={},
                )
        elif payload.params.ctd_mask_mode == "koharu_threshold_dilate":
            inpaint_candidates = _build_koharu_style_text_mask_candidates(
                image=image,
                text_mask_candidates=text_mask_candidates,
                fallback_candidates=bubble_mask_candidates,
                text_blocks=detections,
            )
        else:
            inpaint_candidates = text_mask_candidates or bubble_mask_candidates
        timings["slice"] = (perf_counter() - t0) * 1000
        _emit_progress(progress_callback, stage="slice", timings=timings)

        t0 = perf_counter()
        try:
            source_texts = self.ocr_engine.recognize(crop_images)
        except Exception as exc:
            raise OCRError(stage="ocr", message="OCR stage failed.", details={"error": str(exc)}) from exc
        timings["ocr"] = (perf_counter() - t0) * 1000
        _emit_progress(progress_callback, stage="ocr", timings=timings)

        t0 = perf_counter()
        try:
            translation_result = self.translation_client.translate(
                source_texts,
                model=payload.params.openai_model or self.settings.openai_model,
                temperature=payload.params.openai_temperature,
                api_key=payload.params.openai_api_key,
                base_url=payload.params.openai_base_url,
                organization=payload.params.openai_organization,
                project=payload.params.openai_project,
                source_language=payload.params.source_language,
                destination_language=payload.params.destination_language,
                suggestion_count=payload.params.multi_suggest,
            )
        except Exception as exc:
            raise TranslationError(
                stage="translation",
                message="Translation stage failed.",
                details={"error": str(exc)},
            ) from exc
        timings["translation"] = (perf_counter() - t0) * 1000
        _emit_progress(progress_callback, stage="translation", timings=timings)

        translated_texts = translation_result.translations
        suggestions = translation_result.suggestions or [None] * len(translated_texts)

        t0 = perf_counter()
        if font_analysis_mode == "off":
            style_hints = [None for _ in crop_images]
        else:
            try:
                # In model mode, heuristic inference is intentionally not mixed in.
                style_hints = analyze_region_styles(crop_images, mode=font_analysis_mode)
            except Exception as exc:
                if strict_mode:
                    raise StyleAnalysisError(
                        stage="style_analysis",
                        message="Font analysis stage failed in strict mode.",
                        details={"error": str(exc), "mode": font_analysis_mode},
                    ) from exc
                style_hints = [None for _ in crop_images]
        timings["style_analysis"] = (perf_counter() - t0) * 1000
        _emit_progress(
            progress_callback,
            stage="style_analysis",
            timings=timings,
            extra={"font_analysis_mode": font_analysis_mode},
        )

        inpaint_enabled = (
            payload.params.enable_inpaint
            if payload.params.enable_inpaint is not None
            else self.settings.inpaint_enabled
        )
        inpaint_mask_padding = (
            payload.params.inpaint_mask_padding
            if payload.params.inpaint_mask_padding is not None
            else self.settings.inpaint_mask_padding
        )
        t0 = perf_counter()
        inpaint_result = inpaint_text_regions(
            image,
            inpaint_candidates if (strict_mode or mask_contract_mode == "koharu_parity") else (inpaint_candidates or [box for box, _ in crops]),
            enabled=inpaint_enabled,
            backend_name=self.settings.inpaint_backend,
            model_id=self.settings.inpaint_lama_model_id,
            model_path=self.settings.inpaint_lama_model_path,
            model_filename=self.settings.inpaint_lama_filename,
            hf_auto_download=self.settings.hf_auto_download,
            hf_token=self.settings.hf_token,
            mask_padding=inpaint_mask_padding,
        )
        if strict_mode and inpaint_enabled and not inpaint_result.applied:
            raise InpaintError(
                stage="inpaint",
                message="Inpaint stage failed in strict mode.",
                details={"reason": inpaint_result.reason or "unknown"},
            )
        if inpaint_enabled:
            timings["inpaint"] = (perf_counter() - t0) * 1000
            _emit_progress(progress_callback, stage="inpaint", timings=timings)

        if payload.params.fill_background is not None:
            fill_background = payload.params.fill_background
        elif self.settings.render_fill_background is not None:
            fill_background = self.settings.render_fill_background
        else:
            fill_background = not inpaint_result.applied

        t0 = perf_counter()
        try:
            layout_polygons = [
                _select_best_bubble_contour(box, bubble_preview_boxes) for (box, _) in crops
            ]
            render_regions = [
                RenderRegion(
                    box=box,
                    translated_text=translated,
                    style=style_hint,
                    layout_polygon=polygon,
                )
                for (box, _), translated, style_hint, polygon in zip(
                    crops, translated_texts, style_hints, layout_polygons
                )
            ]
            rendered_image = render_translated_image(
                inpaint_result.image,
                render_regions,
                fill_background=fill_background,
            )
            mime_type, base64_data = encode_image_png(rendered_image)
            translated_image = TranslatedImageOutput(
                mime_type=mime_type,
                base64_data=base64_data,
                width=rendered_image.width,
                height=rendered_image.height,
            )
        except Exception as exc:
            raise RenderError(
                stage="render",
                message="Image render stage failed.",
                details={"error": str(exc)},
            ) from exc
        timings["render"] = (perf_counter() - t0) * 1000
        _emit_progress(progress_callback, stage="render", timings=timings)

        regions: list[RegionResult] = []
        for index, ((box, _), source, translated, region_suggestions) in enumerate(
            zip(crops, source_texts, translated_texts, suggestions)
        ):
            style_hint = style_hints[len(regions)] if len(style_hints) > len(regions) else None
            text_mask_contour = _crop_first_text_mask_contour(
                image=image,
                text_box=box,
                comic_text_detector=comic_text_detector,
            ) or _select_best_text_mask_contour(box, text_mask_candidates)
            if (
                text_mask_contour is None
                and contour_contract_mode == "required_when_mask_present"
                and _has_mask_overlap(box, text_mask_candidates)
            ):
                text_mask_contour = _box_polygon(box)
            if (
                strict_mode
                and contour_contract_mode == "required_when_mask_present"
                and _has_mask_overlap(box, text_mask_candidates)
                and text_mask_contour is None
            ):
                raise DetectionError(
                    stage="detection",
                    message="Contour contract violated: missing text mask contour.",
                    details={},
                )
            bubble_contour = (
                layout_polygons[index]
                if index < len(layout_polygons)
                else _select_best_bubble_contour(box, bubble_preview_boxes)
            )
            regions.append(
                RegionResult(
                    bbox=BBox(
                        x_min=box.x_min,
                        y_min=box.y_min,
                        x_max=box.x_max,
                        y_max=box.y_max,
                    ),
                    text_mask_contour=_polygon_to_points_payload(text_mask_contour),
                    bubble_contour=_polygon_to_points_payload(bubble_contour),
                    source_text=source,
                    translated_text=translated,
                    translation_suggestions=region_suggestions,
                    backend=box.backend,
                    text_type=normalize_comic_text_type(box.label)
                    if _is_text_type_region(box)
                    else None,
                    style=_style_hint_to_payload(style_hint),
                )
            )

        return TranslateResponse(
            request_id=request_id,
            profile_used=payload.profile,
            models_used=backends,
            timings_ms=timings,
            regions=regions,
            bubble_regions=bubble_regions,
            text_type_regions=text_type_regions,
            translated_image=translated_image,
            token_usage=(
                TokenUsage(
                    prompt_tokens=translation_result.usage.prompt_tokens,
                    completion_tokens=translation_result.usage.completion_tokens,
                    total_tokens=translation_result.usage.total_tokens,
                )
                if translation_result.usage is not None
                else None
            ),
        )

    def _run_detector(
        self,
        *,
        detector,
        image,
        confidence: float,
        iou: float,
        detector_confidence_overrides: dict[str, float] | None = None,
        detector_iou_overrides: dict[str, float] | None = None,
        detector_runtime_overrides: dict[str, dict[str, int]] | None = None,
    ) -> list[DetectionBox]:
        detector_name = getattr(detector, "name", "")
        backend_default_confidence = _BACKEND_DEFAULT_CONFIDENCE.get(detector_name, confidence)
        backend_default_iou = _BACKEND_DEFAULT_IOU.get(detector_name, iou)
        effective_confidence = (
            detector_confidence_overrides.get(detector_name, backend_default_confidence)
            if detector_confidence_overrides
            else backend_default_confidence
        )
        effective_iou = (
            detector_iou_overrides.get(detector_name, backend_default_iou)
            if detector_iou_overrides
            else backend_default_iou
        )
        runtime_kwargs: dict[str, int] = {}
        if detector_runtime_overrides:
            candidate_overrides = detector_runtime_overrides.get(detector_name, {})
            if candidate_overrides:
                try:
                    signature = inspect.signature(detector.detect)
                    for key, value in candidate_overrides.items():
                        if key in signature.parameters:
                            runtime_kwargs[key] = value
                except Exception:
                    runtime_kwargs = {}
        try:
            return detector.detect(
                image=image,
                confidence=effective_confidence,
                iou=effective_iou,
                **runtime_kwargs,
            )
        except Exception as exc:
            raise DetectionError(
                stage="detection",
                message=f"Detector '{detector.name}' failed.",
                details={"error": str(exc)},
            ) from exc

    def _collect_detections(
        self,
        *,
        image,
        detectors: Iterable,
        confidence: float,
        iou: float,
        profile_name: str | None = None,
        detector_confidence_overrides: dict[str, float] | None = None,
        detector_iou_overrides: dict[str, float] | None = None,
        detector_runtime_overrides: dict[str, dict[str, int]] | None = None,
        execution_mode: str,
        anime_containment_skip_enabled: bool,
        anime_containment_skip_threshold: float,
    ) -> list[DetectionBox]:
        self._last_bubble_mask_candidates = []
        self._last_text_mask_candidates = []
        self._last_panel_regions = []
        self._last_bubble_group_regions = []
        self._last_bubble_contour_regions = []
        self._last_text_type_regions = []
        self._last_text_line_candidates = []
        if execution_mode == "single":
            detections: list[DetectionBox] = []
            for detector in detectors:
                current = self._run_detector(
                    detector=detector,
                    image=image,
                    confidence=confidence,
                    iou=iou,
                    detector_confidence_overrides=detector_confidence_overrides,
                    detector_iou_overrides=detector_iou_overrides,
                    detector_runtime_overrides=detector_runtime_overrides,
                )
                if detector.name == "anime-text-yolo" and anime_containment_skip_enabled:
                    current = _apply_anime_containment_skip(
                        current,
                        containment_threshold=anime_containment_skip_threshold,
                    )
                detections.extend(current)
            self._last_bubble_mask_candidates = [
                box for box in detections if _is_bubble_mask_candidate(box)
            ]
            self._last_text_mask_candidates = [box for box in detections if _is_text_mask_candidate(box)]
            self._last_panel_regions = [box for box in detections if _is_panel_region_candidate(box)]
            self._last_text_line_candidates = [box for box in detections if _is_text_line_candidate(box)]
            self._last_bubble_group_regions = [
                box
                for box in detections
                if box.backend == "comic-text-bubble-detector" and (box.role or "").lower() == "bubble"
            ]
            self._last_bubble_contour_regions = [box for box in detections if (box.role or "").lower() == "bubble"]
            self._last_text_type_regions = [box for box in detections if _is_text_type_region(box)]
            single_text_boxes = [box for box in detections if (box.role or "").lower() in {"text", "text_line"}]
            if single_text_boxes:
                return _nms(single_text_boxes, iou_threshold=max(0.05, iou))
            return detections
        return self._collect_mixed_detections(
            image=image,
            detectors=detectors,
            confidence=confidence,
            iou=iou,
            profile_name=profile_name,
            detector_confidence_overrides=detector_confidence_overrides,
            detector_iou_overrides=detector_iou_overrides,
            detector_runtime_overrides=detector_runtime_overrides,
            anime_containment_skip_enabled=anime_containment_skip_enabled,
            anime_containment_skip_threshold=anime_containment_skip_threshold,
        )

    def _collect_mixed_detections(
        self,
        *,
        image,
        detectors: Iterable,
        confidence: float,
        iou: float,
        profile_name: str | None = None,
        detector_confidence_overrides: dict[str, float] | None = None,
        detector_iou_overrides: dict[str, float] | None = None,
        detector_runtime_overrides: dict[str, dict[str, int]] | None = None,
        anime_containment_skip_enabled: bool,
        anime_containment_skip_threshold: float,
    ) -> list[DetectionBox]:
        primary_text_boxes: list[DetectionBox] = []
        koharu_profile_text_boxes: list[DetectionBox] = []
        fallback_text_boxes: list[DetectionBox] = []
        panel_regions: list[DetectionBox] = []
        bubble_group_regions: list[DetectionBox] = []
        bubble_contour_regions: list[DetectionBox] = []
        bubble_mask_candidates: list[DetectionBox] = []
        text_mask_candidates: list[DetectionBox] = []
        text_line_candidates: list[DetectionBox] = []
        text_type_regions: list[DetectionBox] = []
        fallback_boxes: list[DetectionBox] = []
        detection_errors: list[DetectionError] = []
        anime_selected = False

        for detector in detectors:
            if getattr(detector, "name", "") == "anime-text-yolo":
                anime_selected = True
            try:
                current = self._run_detector(
                    detector=detector,
                    image=image,
                    confidence=confidence,
                    iou=iou,
                    detector_confidence_overrides=detector_confidence_overrides,
                    detector_iou_overrides=detector_iou_overrides,
                    detector_runtime_overrides=detector_runtime_overrides,
                )
            except DetectionError as exc:
                detection_errors.append(exc)
                continue
            fallback_boxes.extend(current)
            for box in current:
                role = (box.role or "text").lower()
                if _is_text_mask_candidate(box):
                    text_mask_candidates.append(box)
                if _is_text_line_candidate(box):
                    text_line_candidates.append(box)
                if _is_panel_region_candidate(box):
                    panel_regions.append(box)
                if box.backend == "comic-text-bubble-detector" and role == "bubble":
                    bubble_group_regions.append(box)
                if role == "bubble":
                    bubble_contour_regions.append(box)
                if _is_bubble_mask_candidate(box):
                    bubble_mask_candidates.append(box)
                if _is_text_type_region(box):
                    text_type_regions.append(box)

                if role == "text":
                    if box.backend == "anime-text-yolo":
                        primary_text_boxes.append(box)
                    elif box.backend == "comic-text-bubble-detector":
                        koharu_profile_text_boxes.append(box)
                    else:
                        fallback_text_boxes.append(box)
                elif role == "text_block":
                    fallback_text_boxes.append(box)
                elif role not in {"bubble", "layout", "text_mask", "text_line"}:
                    fallback_text_boxes.append(box)

        if not fallback_boxes and detection_errors:
            raise detection_errors[0]

        self._last_bubble_mask_candidates = _nms(
            bubble_mask_candidates, iou_threshold=max(0.05, iou)
        )
        self._last_text_mask_candidates = _nms(
            text_mask_candidates, iou_threshold=max(0.05, iou)
        )
        self._last_text_line_candidates = _nms(
            text_line_candidates, iou_threshold=max(0.05, iou)
        )
        self._last_panel_regions = _nms(panel_regions, iou_threshold=max(0.05, iou))
        self._last_bubble_group_regions = _nms(
            bubble_group_regions, iou_threshold=max(0.05, iou)
        )
        self._last_bubble_contour_regions = _nms(
            bubble_contour_regions, iou_threshold=max(0.05, iou)
        )
        self._last_text_type_regions = _nms(text_type_regions, iou_threshold=max(0.05, iou))

        if profile_name in {"koharu_hybrid", "koharu_full_parity"}:
            text_boxes = koharu_profile_text_boxes or primary_text_boxes or fallback_text_boxes
            anime_is_primary = bool(primary_text_boxes) and text_boxes is primary_text_boxes
        else:
            text_boxes = primary_text_boxes or koharu_profile_text_boxes or fallback_text_boxes
            anime_is_primary = anime_selected and bool(primary_text_boxes) and text_boxes is primary_text_boxes

        if anime_is_primary and anime_containment_skip_enabled:
            text_boxes = _apply_anime_containment_skip(
                text_boxes,
                containment_threshold=anime_containment_skip_threshold,
            )
        if anime_is_primary:
            return list(text_boxes)
        if not text_boxes:
            return []
        return _nms(text_boxes, iou_threshold=max(0.05, iou))


def serialize_error(exc: Exception) -> dict:
    if isinstance(exc, PipelineError):
        return exc.as_dict()
    return {"stage": "unknown", "message": str(exc), "details": {}}


def _style_hint_to_payload(style_hint: StyleHint | None) -> RegionTextStyle | None:
    if style_hint is None:
        return None
    return RegionTextStyle(
        background_color=style_hint.background_color,
        text_color=style_hint.text_color,
        stroke_color=style_hint.stroke_color,
        stroke_width_px=style_hint.stroke_width_px,
        font_path=style_hint.font_path,
        font_size_px=style_hint.font_size_px,
        direction=style_hint.direction,
        source=style_hint.source,
        confidence=style_hint.confidence,
    )


def _polygon_to_points_payload(polygon: tuple[tuple[int, int], ...] | None) -> list[Point] | None:
    if not polygon:
        return None
    return [Point(x=int(x), y=int(y)) for x, y in polygon]


def _preview_region_payload(box: DetectionBox) -> dict[str, Any]:
    contour_points = box.segmentation or _box_polygon(box)
    contour_payload = [{"x": int(x), "y": int(y)} for x, y in contour_points]
    role = (box.role or "").lower()
    text_type = normalize_comic_text_type(box.label) if _is_text_type_region(box) else None
    return {
        "bbox": {
            "x_min": box.x_min,
            "y_min": box.y_min,
            "x_max": box.x_max,
            "y_max": box.y_max,
        },
        "backend": box.backend,
        "role": box.role,
        "label": box.label,
        "text_type": text_type,
        "bubble_contour": contour_payload if role == "bubble" else None,
        "text_mask_contour": contour_payload if _is_text_mask_candidate(box) else None,
    }


def _geometry_region_payload(box: DetectionBox) -> GeometryRegion:
    contour = _polygon_to_points_payload(box.segmentation or _box_polygon(box))
    role = (box.role or "").lower()
    return GeometryRegion(
        bbox=BBox(
            x_min=box.x_min,
            y_min=box.y_min,
            x_max=box.x_max,
            y_max=box.y_max,
        ),
        bubble_contour=contour if role == "bubble" else None,
        text_mask_contour=contour if _is_text_mask_candidate(box) else None,
        backend=box.backend,
        role=box.role,
        label=box.label,
        text_type=normalize_comic_text_type(box.label) if _is_text_type_region(box) else None,
        score=box.score,
    )


def _crop_first_text_mask_contour(
    *,
    image,
    text_box: DetectionBox,
    comic_text_detector: Any | None,
) -> tuple[tuple[int, int], ...] | None:
    if text_box.backend != "anime-text-yolo" or comic_text_detector is None:
        return None
    local_mask_builder = getattr(comic_text_detector, "build_text_mask_polygon_for_box", None)
    if not callable(local_mask_builder):
        return None
    contour = local_mask_builder(image, text_box)
    if contour is None:
        return None
    if not _is_reasonable_local_text_mask_contour(text_box, contour):
        return None
    return contour


def _build_koharu_style_text_mask_candidates(
    *,
    image: Image.Image,
    text_mask_candidates: list[DetectionBox],
    fallback_candidates: list[DetectionBox],
    text_blocks: list[DetectionBox] | None = None,
) -> list[DetectionBox]:
    """Build inpaint candidates from CTD masks using threshold+dilate style postprocess."""
    if not text_mask_candidates:
        return fallback_candidates

    mask = Image.new("L", image.size, 0)
    draw = ImageDraw.Draw(mask)
    for box in text_mask_candidates:
        if box.segmentation and len(box.segmentation) >= 3:
            draw.polygon(list(box.segmentation), fill=255)
        else:
            draw.rectangle((box.x_min, box.y_min, box.x_max, box.y_max), fill=255)

    mask_np = np.array(mask, dtype=np.uint8)
    _, binary = cv2.threshold(mask_np, 127, 255, cv2.THRESH_BINARY)
    dilated = refine_koharu_style_mask_to_text_blocks(
        binary_mask=binary,
        text_blocks=text_blocks or [],
    )
    contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return text_mask_candidates or fallback_candidates

    candidates: list[DetectionBox] = []
    for contour in contours:
        area = cv2.contourArea(contour)
        if area < 8.0:
            continue
        x, y, w, h = cv2.boundingRect(contour)
        if w <= 0 or h <= 0:
            continue
        epsilon = 0.01 * cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, epsilon, True)
        if len(approx) >= 3:
            polygon = tuple((int(point[0][0]), int(point[0][1])) for point in approx)
        else:
            polygon = (
                (int(x), int(y)),
                (int(x + w), int(y)),
                (int(x + w), int(y + h)),
                (int(x), int(y + h)),
            )
        candidates.append(
            DetectionBox(
                x_min=int(x),
                y_min=int(y),
                x_max=int(x + w),
                y_max=int(y + h),
                backend="comic-text-detector",
                role="text_mask",
                label="text_mask",
                segmentation=polygon,
            )
        )

    return candidates or (text_mask_candidates or fallback_candidates)
