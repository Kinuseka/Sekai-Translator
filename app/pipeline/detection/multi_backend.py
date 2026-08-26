import logging
import json
import math
import re
import tempfile
from pathlib import Path
from typing import Callable, Literal

from PIL import Image

from app.core.config import Settings
from app.pipeline.detection.comic_text_full import ComicTextFullAdapter
from app.pipeline.detection.yolov5_legacy import infer_legacy_yolov5_class_count, load_legacy_yolov5_from_state_dict
from app.pipeline.detection.base import DetectionBox, DetectionPolygon, DetectorBackend
from app.pipeline.postprocess.bubble_layout import smooth_bubble_polygon

logger = logging.getLogger(__name__)
_YOLOV5_VARIANT_PATTERN = re.compile(r"yolo[-_]?v?5([nsmlx])", re.IGNORECASE)


class StubDetector(DetectorBackend):
    def __init__(self, name: str) -> None:
        self.name = name

    def detect(self, image: Image.Image, confidence: float, iou: float) -> list[DetectionBox]:
        raise NotImplementedError(f"Detector backend '{self.name}' is not implemented yet.")


def _resolve_weights_path(
    *,
    configured_path: str | None,
    hf_auto_download: bool,
    repo_id: str,
    filename: str,
    hf_token: str | None,
    detector_name: str,
) -> str:
    if configured_path:
        candidate = Path(configured_path)
        if candidate.exists():
            return str(candidate)
        raise FileNotFoundError(f"Configured weights file not found for {detector_name}: {candidate}")

    if not hf_auto_download:
        raise RuntimeError(
            f"{detector_name} weights are not configured. "
            f"Set a local weights path or enable SEKAI_TRANSLATOR_HF_AUTO_DOWNLOAD=true "
            f"to fetch {repo_id}/{filename}."
        )

    try:
        from huggingface_hub import hf_hub_download  # type: ignore
    except Exception as exc:
        raise RuntimeError("huggingface_hub is required for auto-download support.") from exc

    downloaded_path = hf_hub_download(
        repo_id=repo_id,
        filename=filename,
        token=hf_token,
    )
    return str(downloaded_path)


class UltralyticsDetector(DetectorBackend):
    name = "ultralytics-detector"
    default_role = "text"
    default_label = "text_block"

    def __init__(
        self,
        *,
        detector_name: str,
        configured_path: str | None,
        hf_auto_download: bool,
        repo_id: str,
        filename: str,
        hf_token: str | None,
        default_role: str,
        default_label: str,
        task: Literal["detect", "segment"] = "detect",
    ) -> None:
        self.name = detector_name
        self.default_role = default_role
        self.default_label = default_label
        self.task = task
        self.model = None
        self.init_error: str | None = None
        try:
            weights_path = _resolve_weights_path(
                configured_path=configured_path,
                hf_auto_download=hf_auto_download,
                repo_id=repo_id,
                filename=filename,
                hf_token=hf_token,
                detector_name=self.name,
            )
            self.model = self._load_model(weights_path)
        except Exception as exc:  # pragma: no cover - runtime dependency
            self.init_error = str(exc)
            logger.warning("%s unavailable: %s", self.name, exc)

    def _load_model(self, weights_path: str):
        try:
            from safetensors import safe_open  # type: ignore
            from safetensors.torch import load_file  # type: ignore
            from ultralytics import YOLO  # type: ignore
        except Exception as exc:
            raise RuntimeError("ultralytics is required for YOLO detector backends.") from exc

        if Path(weights_path).suffix.lower() != ".safetensors":
            return YOLO(weights_path, task=self.task)

        with safe_open(weights_path, framework="pt") as reader:
            metadata = reader.metadata() or {}

        class_count = _class_count_from_safetensors_metadata(metadata)
        state_dict = load_file(weights_path)
        family = _infer_safetensors_family(state_dict)
        model: object | None = None
        load_error: Exception | None = None

        if family == "yolov8_segment":
            model = _load_yolov8_segment_from_state_dict(
                state_dict,
                class_count=class_count,
                task=self.task,
                detector_name=self.name,
            )
        elif family == "yolov5_legacy_detect":
            legacy_class_count = infer_legacy_yolov5_class_count(state_dict)
            if legacy_class_count is not None:
                class_count = legacy_class_count
            model = _load_yolov5_legacy_from_state_dict(
                state_dict,
                class_count=class_count,
                weights_path=weights_path,
                metadata=metadata,
                task=self.task,
                detector_name=self.name,
            )
        elif self.task == "segment":
            try:
                model = _load_yolov8_segment_from_state_dict(
                    state_dict,
                    class_count=class_count,
                    task=self.task,
                    detector_name=self.name,
                )
            except Exception as exc:
                load_error = exc

        if model is None:
            try:
                model = _load_yolov5_legacy_from_state_dict(
                    state_dict,
                    class_count=class_count,
                    weights_path=weights_path,
                    metadata=metadata,
                    task=self.task,
                    detector_name=self.name,
                )
            except Exception as exc:
                if load_error is not None:
                    raise RuntimeError(
                        f"Failed to load safetensors weights for {self.name}. "
                        "Tried YOLOv8 segmentation and YOLOv5 legacy loaders."
                    ) from exc
                raise

        class_names = _class_names_from_safetensors_metadata(metadata)
        if class_names and hasattr(model, "model"):
            model.model.names = class_names
        return model

    def detect(self, image: Image.Image, confidence: float, iou: float) -> list[DetectionBox]:
        if self.model is None:
            raise RuntimeError(f"{self.name} is unavailable: {self.init_error or 'unknown initialization error'}")

        results = self.model.predict(image, conf=confidence, iou=iou, verbose=False)
        detections: list[DetectionBox] = []
        for result in results:
            boxes = getattr(result, "boxes", None)
            masks = getattr(result, "masks", None)
            names = getattr(result, "names", None) or {}
            if boxes is None:
                continue
            for index, box in enumerate(boxes):
                xyxy = box.xyxy[0].tolist()
                cls_id = int(box.cls[0].item()) if getattr(box, "cls", None) is not None else None
                label = names.get(cls_id, self.default_label) if cls_id is not None else self.default_label
                score = float(box.conf[0].item()) if getattr(box, "conf", None) is not None else None
                segmentation = _extract_segmentation_polygon(masks, index)
                detections.append(
                    DetectionBox(
                        x_min=int(xyxy[0]),
                        y_min=int(xyxy[1]),
                        x_max=int(xyxy[2]),
                        y_max=int(xyxy[3]),
                        backend=self.name,
                        role=self.default_role,
                        label=str(label),
                        score=score,
                        segmentation=segmentation,
                    )
                )
        return detections


class TransformersObjectDetector(DetectorBackend):
    name = "transformers-detector"

    def __init__(
        self,
        *,
        detector_name: str,
        model_id: str,
        hf_token: str | None,
        default_role: str,
        role_for_label: Callable[[str], str] | None = None,
    ) -> None:
        self.name = detector_name
        self.model_id = model_id
        self.hf_token = hf_token
        self.default_role = default_role
        self.role_for_label = role_for_label
        self.processor = None
        self.model = None
        self.id2label: dict[int, str] = {}
        self.init_error: str | None = None
        try:
            self.processor, self.model = self._load_model(model_id)
            raw_id2label = getattr(self.model.config, "id2label", {}) or {}
            self.id2label = {int(k): str(v) for k, v in raw_id2label.items()}
        except Exception as exc:  # pragma: no cover - runtime dependency
            self.init_error = str(exc)
            logger.warning("%s unavailable: %s", self.name, exc)

    def _load_model(self, model_id: str):
        try:
            from transformers import AutoImageProcessor, AutoModelForObjectDetection  # type: ignore
        except Exception as exc:
            raise RuntimeError("transformers is required for this detector backend.") from exc

        processor = AutoImageProcessor.from_pretrained(model_id, token=self.hf_token)
        model = AutoModelForObjectDetection.from_pretrained(model_id, token=self.hf_token)
        return processor, model

    def detect(self, image: Image.Image, confidence: float, iou: float) -> list[DetectionBox]:
        del iou  # Unused by transformer post-processing.
        if self.model is None or self.processor is None:
            raise RuntimeError(f"{self.name} is unavailable: {self.init_error or 'unknown initialization error'}")

        inputs = self.processor(images=image, return_tensors="pt")
        outputs = self.model(**inputs)
        target_sizes = [image.size[::-1]]
        results = self.processor.post_process_object_detection(
            outputs,
            threshold=confidence,
            target_sizes=target_sizes,
        )[0]

        detections: list[DetectionBox] = []
        for score, label_id, box in zip(results["scores"], results["labels"], results["boxes"]):
            label = self.id2label.get(int(label_id), str(int(label_id)))
            role = self.role_for_label(label) if self.role_for_label else self.default_role
            coords = [int(round(value)) for value in box.tolist()]
            detections.append(
                DetectionBox(
                    x_min=coords[0],
                    y_min=coords[1],
                    x_max=coords[2],
                    y_max=coords[3],
                    backend=self.name,
                    role=role,
                    label=label,
                    score=float(score.item()),
                )
            )
        return detections


COMIC_TEXT_TYPE_LABELS: dict[str, str] = {
    # ogkalu/comic-text-and-bubble-detector class ids:
    # 0: bubble, 1: text_bubble (text inside bubbles), 2: text_free (text outside bubbles)
    "0": "bubble",
    "bubble": "bubble",
    "1": "text_bubble",
    "text_bubble": "text_bubble",
    "2": "text_free",
    "text_free": "text_free",
}


def normalize_comic_text_type(label: str | None) -> str | None:
    if not label:
        return None
    normalized = label.lower().strip().replace(" ", "_").replace("-", "_")
    if normalized in COMIC_TEXT_TYPE_LABELS:
        return COMIC_TEXT_TYPE_LABELS[normalized]
    if normalized.startswith("label_"):
        return COMIC_TEXT_TYPE_LABELS.get(normalized.removeprefix("label_"))
    return None


def _role_for_comic_bubble_label(label: str) -> str:
    text_type = normalize_comic_text_type(label)
    if text_type == "bubble":
        return "bubble"
    if text_type in {"text_bubble", "text_free"}:
        return "text"
    normalized = label.lower().strip()
    if "layout" in normalized:
        return "layout"
    if "bubble" in normalized and "text" not in normalized:
        return "bubble"
    return "text"


def _detection_to_coords(box: DetectionBox) -> tuple[float, float, float, float]:
    return float(box.x_min), float(box.y_min), float(box.x_max), float(box.y_max)


def _box_area_from_coords(box: tuple[float, float, float, float]) -> float:
    return max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])


def _calculate_iou(
    box1: tuple[float, float, float, float],
    box2: tuple[float, float, float, float],
) -> float:
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])
    intersection_area = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    union_area = _box_area_from_coords(box1) + _box_area_from_coords(box2) - intersection_area
    if union_area <= 0.0:
        return 0.0
    return intersection_area / union_area


def _is_mostly_contained(
    outer: tuple[float, float, float, float],
    inner: tuple[float, float, float, float],
    threshold: float,
) -> bool:
    inner_area = _box_area_from_coords(inner)
    if inner_area <= 0.0 or _box_area_from_coords(outer) < inner_area:
        return False
    x1 = max(outer[0], inner[0])
    y1 = max(outer[1], inner[1])
    x2 = min(outer[2], inner[2])
    y2 = min(outer[3], inner[3])
    overlap = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    return (overlap / inner_area) >= threshold


def _contained_relation(
    box1: tuple[float, float, float, float],
    box2: tuple[float, float, float, float],
    threshold: float,
) -> tuple[bool, bool]:
    area1 = _box_area_from_coords(box1)
    area2 = _box_area_from_coords(box2)
    if area1 <= 0.0 or area2 <= 0.0:
        return False, False
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])
    overlap = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    containment_ratio = overlap / min(area1, area2)
    if containment_ratio < threshold:
        return False, False
    return True, area1 >= area2


def _merge_boxes(
    box1: tuple[float, float, float, float],
    box2: tuple[float, float, float, float],
) -> tuple[float, float, float, float]:
    return (
        min(box1[0], box2[0]),
        min(box1[1], box2[1]),
        max(box1[2], box2[2]),
        max(box1[3], box2[3]),
    )


def _replace_detection_box(
    box: DetectionBox,
    coords: tuple[float, float, float, float],
    *,
    score: float | None = None,
    segmentation: DetectionPolygon | None = None,
) -> DetectionBox:
    return DetectionBox(
        x_min=int(round(coords[0])),
        y_min=int(round(coords[1])),
        x_max=int(round(coords[2])),
        y_max=int(round(coords[3])),
        backend=box.backend,
        role=box.role,
        label=box.label,
        score=score if score is not None else box.score,
        segmentation=segmentation,
    )


def _shift_detection_box(box: DetectionBox, *, y_offset: int) -> DetectionBox:
    shifted_segmentation = (
        tuple((int(x), int(y + y_offset)) for x, y in box.segmentation)
        if box.segmentation
        else None
    )
    return DetectionBox(
        x_min=box.x_min,
        y_min=box.y_min + y_offset,
        x_max=box.x_max,
        y_max=box.y_max + y_offset,
        backend=box.backend,
        role=box.role,
        label=box.label,
        score=box.score,
        segmentation=shifted_segmentation,
    )


def _detection_merge_key(box: DetectionBox) -> tuple[str, str]:
    return ((box.role or "").lower(), (box.label or "").lower())


def _clamp_and_filter_regions(
    regions: list[DetectionBox],
    image_width: int,
    image_height: int,
) -> list[DetectionBox]:
    clamped: list[DetectionBox] = []
    for region in regions:
        coords = _detection_to_coords(region)
        bounded = (
            max(0.0, min(coords[0], float(image_width))),
            max(0.0, min(coords[1], float(image_height))),
            max(0.0, min(coords[2], float(image_width))),
            max(0.0, min(coords[3], float(image_height))),
        )
        width = bounded[2] - bounded[0]
        height = bounded[3] - bounded[1]
        if width <= 5.0 or height <= 5.0:
            continue
        clamped.append(_replace_detection_box(region, bounded, segmentation=region.segmentation))
    return clamped


def _merge_text_regions(regions: list[DetectionBox]) -> list[DetectionBox]:
    pending = list(regions)
    merged: list[DetectionBox] = []
    while pending:
        candidate = pending.pop()
        candidate_coords = _detection_to_coords(candidate)
        index = 0
        while index < len(pending):
            other = pending[index]
            other_coords = _detection_to_coords(other)
            overlaps = (
                _calculate_iou(candidate_coords, other_coords) >= 0.5
                or _is_mostly_contained(candidate_coords, other_coords, threshold=0.3)
                or _is_mostly_contained(other_coords, candidate_coords, threshold=0.3)
            )
            if overlaps:
                candidate_coords = _merge_boxes(candidate_coords, other_coords)
                best_score = max(candidate.score or 0.0, other.score or 0.0)
                candidate = _replace_detection_box(candidate, candidate_coords, score=best_score, segmentation=None)
                pending.pop(index)
            else:
                index += 1
        merged.append(candidate)
    return merged


def _merge_slice_regions(
    regions: list[DetectionBox],
    *,
    image_height: int,
) -> list[DetectionBox]:
    y_distance_threshold = image_height * 0.1
    merged = list(regions)
    index = 0
    while index < len(merged):
        compare = index + 1
        while compare < len(merged):
            if _detection_merge_key(merged[index]) != _detection_merge_key(merged[compare]):
                compare += 1
                continue

            box1 = _detection_to_coords(merged[index])
            box2 = _detection_to_coords(merged[compare])
            area1 = _box_area_from_coords(box1)
            area2 = _box_area_from_coords(box2)
            iou = _calculate_iou(box1, box2)
            contained, contains_first = _contained_relation(box1, box2, threshold=0.85)

            if contained:
                if not contains_first:
                    merged[index] = _replace_detection_box(
                        merged[index],
                        box2,
                        score=max(merged[index].score or 0.0, merged[compare].score or 0.0),
                        segmentation=merged[compare].segmentation,
                    )
                else:
                    merged[index] = _replace_detection_box(
                        merged[index],
                        box1,
                        score=max(merged[index].score or 0.0, merged[compare].score or 0.0),
                        segmentation=merged[index].segmentation,
                    )
                merged.pop(compare)
                continue

            if iou >= 0.5:
                selected = box2 if area2 > area1 else box1
                selected_segmentation = merged[compare].segmentation if area2 > area1 else merged[index].segmentation
                merged[index] = _replace_detection_box(
                    merged[index],
                    selected,
                    score=max(merged[index].score or 0.0, merged[compare].score or 0.0),
                    segmentation=selected_segmentation,
                )
                merged.pop(compare)
                continue

            width1 = max(1.0, box1[2] - box1[0])
            height1 = max(1.0, box1[3] - box1[1])
            width2 = max(1.0, box2[2] - box2[0])
            height2 = max(1.0, box2[3] - box2[1])
            y_dist = min(abs(box1[1] - box2[3]), abs(box1[3] - box2[1]))
            local_y_threshold = min(y_distance_threshold, max(height1, height2) * 0.1)
            x_overlap = max(0.0, min(box1[2], box2[2]) - max(box1[0], box2[0]))
            x_overlap_ratio = x_overlap / min(width1, width2)
            size_ratio = min(area1, area2) / max(area1, area2)

            if (
                y_dist < local_y_threshold
                and x_overlap_ratio > 0.2
                and size_ratio > 0.3
                and abs(box1[0] - box2[0]) < 0.5 * max(width1, width2)
                and abs(box1[2] - box2[2]) < 0.5 * max(width1, width2)
            ):
                merged_box = _merge_boxes(box1, box2)
                merged_area = _box_area_from_coords(merged_box)
                if merged_area <= 3.0 * max(area1, area2):
                    merged[index] = _replace_detection_box(
                        merged[index],
                        merged_box,
                        score=max(merged[index].score or 0.0, merged[compare].score or 0.0),
                        segmentation=None,
                    )
                    merged.pop(compare)
                    continue

            compare += 1
        index += 1
    return merged


class ComicTextBubbleDetector(TransformersObjectDetector):
    _SLICE_HEIGHT_TO_WIDTH_RATIO_THRESHOLD = 3.5
    _SLICE_TARGET_RATIO = 3.0
    _SLICE_OVERLAP_HEIGHT_RATIO = 0.2
    _SLICE_MIN_HEIGHT_RATIO = 0.7

    def __init__(self, settings: Settings) -> None:
        super().__init__(
            detector_name="comic-text-bubble-detector",
            model_id=settings.comic_text_bubble_model_id,
            hf_token=settings.hf_token,
            default_role="text",
            role_for_label=_role_for_comic_bubble_label,
        )

    def _should_slice(self, image: Image.Image) -> bool:
        width, height = image.size
        return (height / max(1, width)) > self._SLICE_HEIGHT_TO_WIDTH_RATIO_THRESHOLD

    def _slice_params(self, image: Image.Image) -> tuple[int, int, int]:
        width, height = image.size
        slice_height = max(1, int(round(width * self._SLICE_TARGET_RATIO)))
        effective_slice_height = max(1, int(round(slice_height * (1.0 - self._SLICE_OVERLAP_HEIGHT_RATIO))))
        num_slices = max(1, int(math.ceil(height / effective_slice_height)))
        if num_slices > 1:
            last_slice_start = (num_slices - 1) * effective_slice_height
            last_slice_height = max(1, height - last_slice_start)
            if (last_slice_height / max(1, slice_height)) <= self._SLICE_MIN_HEIGHT_RATIO:
                num_slices -= 1
        return slice_height, effective_slice_height, max(1, num_slices)

    def _post_process(self, detections: list[DetectionBox], *, image: Image.Image) -> list[DetectionBox]:
        cleaned = _clamp_and_filter_regions(detections, image.width, image.height)
        cleaned = _merge_slice_regions(cleaned, image_height=image.height)
        text_regions = [region for region in cleaned if (region.role or "").lower() == "text"]
        non_text_regions = [region for region in cleaned if (region.role or "").lower() != "text"]
        return non_text_regions + _merge_text_regions(text_regions)

    def detect(self, image: Image.Image, confidence: float, iou: float) -> list[DetectionBox]:
        if not self._should_slice(image):
            return self._post_process(super().detect(image=image, confidence=confidence, iou=iou), image=image)

        slice_height, effective_slice_height, num_slices = self._slice_params(image)
        width, height = image.size
        all_detections: list[DetectionBox] = []
        for slice_number in range(num_slices):
            start_y = slice_number * effective_slice_height
            end_y = height if slice_number + 1 == num_slices else min(start_y + slice_height, height)
            crop_height = max(1, end_y - start_y)
            slice_image = image.crop((0, start_y, width, start_y + crop_height))
            detections = super().detect(image=slice_image, confidence=confidence, iou=iou)
            all_detections.extend(_shift_detection_box(region, y_offset=start_y) for region in detections)

        return self._post_process(all_detections, image=image)


class PPDocLayoutV3Detector(TransformersObjectDetector):
    def __init__(self, settings: Settings) -> None:
        super().__init__(
            detector_name="PP-DocLayoutV3",
            model_id=settings.pp_doclayoutv3_model_id,
            hf_token=settings.hf_token,
            default_role="layout",
        )


class ComicTextDetector(DetectorBackend):
    name = "comic-text-detector"

    def __init__(self, settings: Settings) -> None:
        self.model: ComicTextFullAdapter | None = None
        self.init_error: str | None = None
        try:
            block_weights_path = _resolve_weights_path(
                configured_path=settings.comic_text_detector_weights,
                hf_auto_download=settings.hf_auto_download,
                repo_id=settings.comic_text_detector_repo_id,
                filename=settings.comic_text_detector_filename,
                hf_token=settings.hf_token,
                detector_name=self.name,
            )
            unet_weights_path = _resolve_weights_path(
                configured_path=settings.comic_text_detector_unet_weights,
                hf_auto_download=settings.hf_auto_download,
                repo_id=settings.comic_text_detector_repo_id,
                filename=settings.comic_text_detector_unet_filename,
                hf_token=settings.hf_token,
                detector_name=f"{self.name} (unet)",
            )
            dbnet_weights_path = _resolve_weights_path(
                configured_path=settings.comic_text_detector_dbnet_weights,
                hf_auto_download=settings.hf_auto_download,
                repo_id=settings.comic_text_detector_repo_id,
                filename=settings.comic_text_detector_dbnet_filename,
                hf_token=settings.hf_token,
                detector_name=f"{self.name} (dbnet)",
            )
            self.model = ComicTextFullAdapter(
                block_weights_path=block_weights_path,
                unet_weights_path=unet_weights_path,
                dbnet_weights_path=dbnet_weights_path,
                block_imgsz=settings.comic_text_detector_imgsz,
                mask_merge_binary_thresh=settings.comic_text_detector_mask_merge_binary_thresh,
            )
        except Exception as exc:  # pragma: no cover - runtime dependency
            self.init_error = str(exc)
            logger.warning("%s unavailable: %s", self.name, exc)

    def detect(
        self,
        image: Image.Image,
        confidence: float,
        iou: float,
        *,
        block_imgsz: int | None = None,
        mask_merge_binary_thresh: int | None = None,
    ) -> list[DetectionBox]:
        if self.model is None:
            raise RuntimeError(f"{self.name} is unavailable: {self.init_error or 'unknown initialization error'}")
        return self.model.detect(
            image=image,
            confidence=confidence,
            iou=iou,
            block_imgsz=block_imgsz,
            mask_merge_binary_thresh=mask_merge_binary_thresh,
        )

    def build_text_mask_polygon_for_box(self, image: Image.Image, box: DetectionBox) -> DetectionPolygon | None:
        if self.model is None:
            return None
        try:
            return self.model.build_text_mask_polygon_for_box(image=image, box=box)
        except Exception as exc:  # pragma: no cover - runtime dependency
            logger.warning("%s local mask extraction failed: %s", self.name, exc)
            return None

    def build_segmentation_mask_for_image(self, image: Image.Image):
        if self.model is None:
            raise RuntimeError(f"{self.name} is unavailable: {self.init_error or 'unknown initialization error'}")
        return self.model.build_segmentation_mask_for_image(image=image)

    def extract_text_mask_detections_from_segmentation(
        self,
        *,
        binary_mask,
        text_blocks: list[DetectionBox],
    ) -> list[DetectionBox]:
        if self.model is None:
            raise RuntimeError(f"{self.name} is unavailable: {self.init_error or 'unknown initialization error'}")
        return self.model.extract_text_mask_detections_from_segmentation(
            binary_mask=binary_mask,
            text_blocks=text_blocks,
        )


class SpeechBubbleSegmentationDetector(UltralyticsDetector):
    def __init__(self, settings: Settings) -> None:
        super().__init__(
            detector_name="speech-bubble-segmentation",
            configured_path=settings.speech_bubble_segmentation_weights,
            hf_auto_download=settings.hf_auto_download,
            repo_id=settings.speech_bubble_segmentation_repo_id,
            filename=settings.speech_bubble_segmentation_filename,
            hf_token=settings.hf_token,
            default_role="bubble",
            default_label="speech_bubble",
            task="segment",
        )


def _infer_safetensors_family(state_dict: dict[str, object]) -> str:
    keys = list(state_dict.keys())
    if any("proto" in key for key in keys) and any(key.startswith("model.22.") for key in keys):
        return "yolov8_segment"
    if any(key.startswith("model.24.m.") or key.startswith("model.24.anchors") for key in keys):
        return "yolov5_legacy_detect"
    return "unknown"


def _load_yolov8_segment_from_state_dict(
    state_dict: dict[str, object],
    *,
    class_count: int,
    task: Literal["detect", "segment"],
    detector_name: str,
):
    try:
        import ultralytics
        from ultralytics import YOLO  # type: ignore
    except Exception as exc:
        raise RuntimeError("ultralytics is required for YOLO detector backends.") from exc

    base_yaml = Path(ultralytics.__file__).parent / "cfg" / "models" / "v8" / "yolov8-seg.yaml"
    if not base_yaml.exists():
        raise FileNotFoundError(f"Ultralytics YOLOv8 segmentation config not found: {base_yaml}")

    yaml_text = base_yaml.read_text(encoding="utf-8").replace("nc: 80", f"nc: {class_count}", 1)
    last_error: Exception | None = None
    for scale in ("n", "s", "m", "l", "x"):
        model_config_dir = tempfile.mkdtemp(prefix=f"{detector_name}-")
        yaml_path = Path(model_config_dir) / f"yolov8{scale}-seg.yaml"
        yaml_path.write_text(yaml_text, encoding="utf-8")
        candidate_model = YOLO(str(yaml_path), task=task)
        try:
            candidate_model.model.load_state_dict(state_dict, strict=True)
            return candidate_model
        except Exception as exc:
            last_error = exc

    raise RuntimeError(
        f"Failed to load YOLOv8 segmentation safetensors weights for {detector_name}."
    ) from last_error


def _load_yolov5_legacy_from_state_dict(
    state_dict: dict[str, object],
    *,
    class_count: int,
    weights_path: str,
    metadata: dict[str, str],
    task: Literal["detect", "segment"],
    detector_name: str,
):
    del task
    variant = _infer_yolov5_variant(weights_path, metadata)
    return load_legacy_yolov5_from_state_dict(
        state_dict,
        class_count=class_count,
        variant=variant,
        detector_name=detector_name,
    )


def _infer_yolov5_variant(weights_path: str, metadata: dict[str, str]) -> str:
    name = Path(weights_path).stem.lower()
    match = _YOLOV5_VARIANT_PATTERN.search(name)
    if match:
        return f"yolov5{match.group(1).lower()}"

    yaml_payload = metadata.get("yaml")
    if yaml_payload:
        try:
            yaml_config = json.loads(yaml_payload)
            scale = yaml_config.get("scale")
            if isinstance(scale, str) and scale.lower() in {"n", "s", "m", "l", "x"}:
                return f"yolov5{scale.lower()}"
        except json.JSONDecodeError:
            pass

    yaml_file = metadata.get("yaml_file", "").lower()
    for variant in ("yolov5n", "yolov5s", "yolov5m", "yolov5l", "yolov5x"):
        if variant in yaml_file:
            return variant
    return "yolov5s"


def _resolve_yolov5_base_yamls(ultralytics_root: Path, variant: str) -> list[Path]:
    candidates = [
        ultralytics_root / "cfg" / "models" / "v5" / f"{variant}.yaml",
        ultralytics_root / "cfg" / "models" / "v5" / "yolov5.yaml",
        ultralytics_root / "cfg" / "models" / "v5" / f"{variant}u.yaml",
    ]
    existing = [candidate for candidate in candidates if candidate.exists()]
    if existing:
        return existing
    raise FileNotFoundError(
        "Ultralytics YOLOv5 config not found. Checked: "
        + ", ".join(str(candidate) for candidate in candidates)
    )


def _class_count_from_safetensors_metadata(metadata: dict[str, str]) -> int:
    yaml_payload = metadata.get("yaml")
    if yaml_payload:
        try:
            yaml_config = json.loads(yaml_payload)
            nc = yaml_config.get("nc")
            if isinstance(nc, int) and nc > 0:
                return nc
        except json.JSONDecodeError:
            pass

    names_payload = metadata.get("names")
    if names_payload:
        try:
            names = json.loads(names_payload)
            if isinstance(names, dict) and names:
                return len(names)
        except json.JSONDecodeError:
            pass
    return 1


def _class_names_from_safetensors_metadata(metadata: dict[str, str]) -> dict[int, str] | None:
    names_payload = metadata.get("names")
    if not names_payload:
        return None
    try:
        names = json.loads(names_payload)
    except json.JSONDecodeError:
        return None
    if not isinstance(names, dict) or not names:
        return None
    return {int(k): str(v) for k, v in names.items()}


def _extract_segmentation_polygon(masks, index: int) -> DetectionPolygon | None:
    if masks is None:
        return None

    mask_polygons = getattr(masks, "xy", None)
    if mask_polygons is None or index >= len(mask_polygons):
        return None

    polygon: list[tuple[int, int]] = []
    for point in mask_polygons[index]:
        if len(point) < 2:
            continue
        polygon.append((int(round(float(point[0]))), int(round(float(point[1])))))
    if len(polygon) < 3:
        return None
    return smooth_bubble_polygon(tuple(polygon))
