from __future__ import annotations

import json
import logging
import re
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from app.pipeline.detection.base import DetectionBox, DetectionPolygon
from app.pipeline.postprocess.bubble_layout import smooth_bubble_polygon
from app.pipeline.detection.yolov5_legacy import (
    infer_legacy_yolov5_class_count,
    load_legacy_yolov5_from_state_dict,
)

logger = logging.getLogger(__name__)
_YOLOV5_VARIANT_PATTERN = re.compile(r"yolo[-_]?v?5([nsmlx])", re.IGNORECASE)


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


def refine_koharu_style_mask_to_text_blocks(
    *,
    binary_mask: np.ndarray,
    text_blocks: list[DetectionBox],
    expand_ratio: float = 0.08,
    min_padding: int = 2,
) -> np.ndarray:
    """Clip/refine a binary text mask to expanded text-block bounds.

    This mirrors Koharu's block-constrained behavior: close+dilate the mask,
    then hard-clip the result so growth cannot drift outside known text regions.
    """
    if binary_mask.ndim != 2:
        return binary_mask
    if not text_blocks:
        return np.zeros_like(binary_mask, dtype=np.uint8)

    height, width = binary_mask.shape
    bounds_mask = np.zeros_like(binary_mask, dtype=np.uint8)
    for box in text_blocks:
        box_width = max(1, box.x_max - box.x_min)
        box_height = max(1, box.y_max - box.y_min)
        pad_x = max(min_padding, int(round(box_width * expand_ratio)))
        pad_y = max(min_padding, int(round(box_height * expand_ratio)))
        x_min = max(0, box.x_min - pad_x)
        y_min = max(0, box.y_min - pad_y)
        x_max = min(width, box.x_max + pad_x)
        y_max = min(height, box.y_max + pad_y)
        if x_max <= x_min or y_max <= y_min:
            continue
        bounds_mask[y_min:y_max, x_min:x_max] = 255

    thresholded = cv2.threshold(binary_mask, 127, 255, cv2.THRESH_BINARY)[1]
    closed = cv2.morphologyEx(thresholded, cv2.MORPH_CLOSE, np.ones((3, 3), dtype=np.uint8))
    dilated = cv2.dilate(closed, np.ones((5, 5), dtype=np.uint8), iterations=1)
    return cv2.bitwise_and(dilated, bounds_mask)


class ComicTextFullAdapter:
    """Three-stream detector adapter for comic-text-detector integration.

    The adapter always runs the YOLO block stream and materializes text-mask/text-line
    geometry from image analysis within each block. UNet/DBNet files are resolved and
    loaded to ensure the full artifact set is available in deployment environments.
    """

    name = "comic-text-detector"

    def __init__(
        self,
        *,
        block_weights_path: str,
        unet_weights_path: str,
        dbnet_weights_path: str,
        block_imgsz: int = 1536,
        mask_merge_binary_thresh: int = 40,
    ) -> None:
        self.block_model = self._load_block_model(block_weights_path)
        self.unet_state_dict = self._load_aux_weights(unet_weights_path, "unet")
        self.dbnet_state_dict = self._load_aux_weights(dbnet_weights_path, "dbnet")
        self.block_imgsz = max(320, int(block_imgsz))
        self.mask_merge_binary_thresh = max(0, min(255, int(mask_merge_binary_thresh)))

    def _load_block_model(self, weights_path: str):
        try:
            from safetensors import safe_open  # type: ignore
            from safetensors.torch import load_file  # type: ignore
        except Exception as exc:  # pragma: no cover - runtime dependency
            raise RuntimeError("safetensors is required for comic-text-detector weights.") from exc

        with safe_open(weights_path, framework="pt") as reader:
            metadata = reader.metadata() or {}

        state_dict = load_file(weights_path)
        class_count = infer_legacy_yolov5_class_count(state_dict) or _class_count_from_safetensors_metadata(
            metadata
        )
        variant = _infer_yolov5_variant(weights_path, metadata)
        model = load_legacy_yolov5_from_state_dict(
            state_dict,
            class_count=class_count,
            variant=variant,
            detector_name=self.name,
        )
        class_names = _class_names_from_safetensors_metadata(metadata)
        if class_names and hasattr(model, "model"):
            model.model.names = class_names
        return model

    def _load_aux_weights(self, weights_path: str, head_name: str) -> dict[str, object]:
        suffix = Path(weights_path).suffix.lower()
        try:
            if suffix == ".safetensors":
                from safetensors.torch import load_file  # type: ignore

                return dict(load_file(weights_path))
            import torch

            payload = torch.load(weights_path, map_location="cpu")
            if isinstance(payload, dict):
                return payload
            raise RuntimeError(f"{head_name} weights payload must be a dict state.")
        except Exception as exc:  # pragma: no cover - runtime dependency
            raise RuntimeError(f"Failed to load {head_name} weights: {weights_path}") from exc

    def detect(
        self,
        image: Image.Image,
        confidence: float,
        iou: float,
        *,
        block_imgsz: int | None = None,
        mask_merge_binary_thresh: int | None = None,
    ) -> list[DetectionBox]:
        effective_imgsz = self.block_imgsz if block_imgsz is None else max(320, int(block_imgsz))
        effective_mask_merge_binary_thresh = (
            self.mask_merge_binary_thresh
            if mask_merge_binary_thresh is None
            else max(0, min(255, int(mask_merge_binary_thresh)))
        )
        results = self.block_model.predict(
            image,
            conf=confidence,
            iou=iou,
            imgsz=effective_imgsz,
            verbose=False,
        )
        rgb = np.array(image.convert("RGB"))
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        detections: list[DetectionBox] = []

        for result in results:
            boxes = getattr(result, "boxes", None)
            names = getattr(result, "names", None) or {}
            if boxes is None:
                continue
            for box in boxes:
                xyxy = box.xyxy[0].tolist()
                x_min = int(round(float(xyxy[0])))
                y_min = int(round(float(xyxy[1])))
                x_max = int(round(float(xyxy[2])))
                y_max = int(round(float(xyxy[3])))
                if x_max <= x_min or y_max <= y_min:
                    continue
                cls_id = int(box.cls[0].item()) if getattr(box, "cls", None) is not None else None
                label = names.get(cls_id, "text_block") if cls_id is not None else "text_block"
                score = float(box.conf[0].item()) if getattr(box, "conf", None) is not None else None

                block_box = DetectionBox(
                    x_min=x_min,
                    y_min=y_min,
                    x_max=x_max,
                    y_max=y_max,
                    backend=self.name,
                    role="text_block",
                    label=str(label),
                    score=score,
                )
                detections.append(block_box)

                roi_mask = self._extract_text_mask(
                    gray=gray,
                    block=block_box,
                    rgb=rgb,
                    mask_merge_binary_thresh=effective_mask_merge_binary_thresh,
                )
                mask_polygon = self._mask_to_polygon(roi_mask, offset=(x_min, y_min))
                if mask_polygon:
                    mask_bbox = self._polygon_bbox(mask_polygon)
                    detections.append(
                        DetectionBox(
                            x_min=mask_bbox[0],
                            y_min=mask_bbox[1],
                            x_max=mask_bbox[2],
                            y_max=mask_bbox[3],
                            backend=self.name,
                            role="text_mask",
                            label="text_mask",
                            score=score,
                            segmentation=mask_polygon,
                        )
                    )
                else:
                    detections.append(
                        DetectionBox(
                            x_min=x_min,
                            y_min=y_min,
                            x_max=x_max,
                            y_max=y_max,
                            backend=self.name,
                            role="text_mask",
                            label="text_mask",
                            score=score,
                        )
                    )

                detections.extend(self._extract_text_lines(roi_mask, offset=(x_min, y_min), score=score))
        return detections

    def build_text_mask_polygon_for_box(
        self,
        *,
        image: Image.Image,
        box: DetectionBox,
    ) -> DetectionPolygon | None:
        rgb = np.array(image.convert("RGB"))
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        return self._build_text_mask_polygon_with_window_refine(
            gray=gray,
            rgb=rgb,
            x_min=box.x_min,
            y_min=box.y_min,
            x_max=box.x_max,
            y_max=box.y_max,
        )

    def build_text_mask_polygon_for_gray(
        self,
        *,
        gray: np.ndarray,
        x_min: int,
        y_min: int,
        x_max: int,
        y_max: int,
    ) -> DetectionPolygon | None:
        if gray.ndim != 2:
            return None
        height, width = gray.shape
        clipped_x_min = max(0, min(x_min, width))
        clipped_y_min = max(0, min(y_min, height))
        clipped_x_max = max(0, min(x_max, width))
        clipped_y_max = max(0, min(y_max, height))
        if clipped_x_max <= clipped_x_min or clipped_y_max <= clipped_y_min:
            return None
        block = DetectionBox(
            x_min=clipped_x_min,
            y_min=clipped_y_min,
            x_max=clipped_x_max,
            y_max=clipped_y_max,
            backend=self.name,
            role="text",
        )
        mask = self._extract_text_mask(gray=gray, block=block)
        return self._mask_to_polygon(mask, offset=(clipped_x_min, clipped_y_min))

    def build_segmentation_mask_for_image(self, image: Image.Image) -> np.ndarray:
        """Segmentation-only full-page mask path for staged parity execution."""
        rgb = np.array(image.convert("RGB"))
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        adaptive = cv2.adaptiveThreshold(
            gray,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV,
            31,
            12,
        )
        otsu = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)[1]
        merged = cv2.bitwise_or(adaptive, otsu)
        merged = cv2.morphologyEx(merged, cv2.MORPH_OPEN, np.ones((2, 2), dtype=np.uint8))
        merged = cv2.morphologyEx(merged, cv2.MORPH_CLOSE, np.ones((3, 3), dtype=np.uint8))
        merged = cv2.dilate(merged, np.ones((3, 3), dtype=np.uint8), iterations=1)
        return merged

    def extract_text_mask_detections_from_segmentation(
        self,
        *,
        binary_mask: np.ndarray,
        text_blocks: list[DetectionBox],
    ) -> list[DetectionBox]:
        if binary_mask.ndim != 2:
            return []
        clipped = refine_koharu_style_mask_to_text_blocks(binary_mask=binary_mask, text_blocks=text_blocks)
        contours, _ = cv2.findContours(clipped, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        detections: list[DetectionBox] = []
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
            detections.append(
                DetectionBox(
                    x_min=int(x),
                    y_min=int(y),
                    x_max=int(x + w),
                    y_max=int(y + h),
                    backend=self.name,
                    role="text_mask",
                    label="text_mask",
                    segmentation=polygon,
                )
            )
        return detections

    def _build_text_mask_polygon_with_window_refine(
        self,
        *,
        gray: np.ndarray,
        rgb: np.ndarray,
        x_min: int,
        y_min: int,
        x_max: int,
        y_max: int,
    ) -> DetectionPolygon | None:
        image_height, image_width = gray.shape
        bx1 = max(0, min(x_min, image_width))
        by1 = max(0, min(y_min, image_height))
        bx2 = max(0, min(x_max, image_width))
        by2 = max(0, min(y_max, image_height))
        if bx2 <= bx1 or by2 <= by1:
            return None

        wx1, wy1, wx2, wy2 = self._enlarge_window_like_mit(
            x_min=bx1,
            y_min=by1,
            x_max=bx2,
            y_max=by2,
            image_width=image_width,
            image_height=image_height,
            ratio=2.5,
            aspect_ratio=1.0,
        )
        if wx2 <= wx1 or wy2 <= wy1:
            return None

        window_gray = gray[wy1:wy2, wx1:wx2]
        window_rgb = rgb[wy1:wy2, wx1:wx2]
        if window_gray.size == 0 or window_rgb.size == 0:
            return None

        local_bx1 = bx1 - wx1
        local_by1 = by1 - wy1
        local_bx2 = bx2 - wx1
        local_by2 = by2 - wy1
        local_roi = window_gray[local_by1:local_by2, local_bx1:local_bx2]
        if local_roi.size == 0:
            return None

        _, local_binary = cv2.threshold(local_roi, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
        local_binary = cv2.morphologyEx(local_binary, cv2.MORPH_OPEN, np.ones((2, 2), dtype=np.uint8))
        local_binary = cv2.morphologyEx(local_binary, cv2.MORPH_CLOSE, np.ones((3, 3), dtype=np.uint8))

        seed_mask = np.zeros_like(window_gray, dtype=np.uint8)
        seed_mask[local_by1:local_by2, local_bx1:local_bx2] = local_binary
        refined_window = self._refine_mask_with_color_candidates(
            roi_rgb=window_rgb,
            pred_mask=seed_mask,
        )
        refined_window = self._refine_mask_with_tilt_alignment(
            window_gray=window_gray,
            window_rgb=window_rgb,
            seed_mask=seed_mask,
            base_refined=refined_window,
        )

        # Keep only connected components that overlap the bbox seed.
        filtered = np.zeros_like(refined_window, dtype=np.uint8)
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(refined_window, 8, cv2.CV_16U)
        local_bbox_mask = np.zeros_like(refined_window, dtype=np.uint8)
        local_bbox_mask[local_by1:local_by2, local_bx1:local_bx2] = 255
        for label_index in range(1, num_labels):
            x, y, w, h, area = stats[label_index]
            if area < 8 or w <= 0 or h <= 0:
                continue
            x1 = int(x)
            y1 = int(y)
            x2 = int(x + w)
            y2 = int(y + h)
            component_local = (labels[y1:y2, x1:x2] == label_index).astype(np.uint8) * 255
            overlap = cv2.bitwise_and(component_local, local_bbox_mask[y1:y2, x1:x2])
            if int(overlap.sum()) <= 0:
                continue
            filtered[y1:y2, x1:x2] = cv2.bitwise_or(filtered[y1:y2, x1:x2], component_local)

        if int(filtered.sum()) <= 0:
            filtered = seed_mask
        return self._mask_to_polygon(filtered, offset=(wx1, wy1))

    def _refine_mask_with_tilt_alignment(
        self,
        *,
        window_gray: np.ndarray,
        window_rgb: np.ndarray,
        seed_mask: np.ndarray,
        base_refined: np.ndarray,
    ) -> np.ndarray:
        """Refine slanted text by deskewing around the seeded mask before color-XOR merge."""
        if window_gray.size == 0 or window_rgb.size == 0 or seed_mask.size == 0:
            return base_refined
        if int(seed_mask.sum()) <= 0:
            return base_refined

        tilt_deg = self._estimate_mask_tilt_degrees(seed_mask)
        if abs(tilt_deg) < 6.0:
            return base_refined

        center = (window_gray.shape[1] / 2.0, window_gray.shape[0] / 2.0)
        rotate_to_upright = cv2.getRotationMatrix2D(center, -tilt_deg, 1.0)
        rotate_back = cv2.getRotationMatrix2D(center, tilt_deg, 1.0)

        rotated_rgb = cv2.warpAffine(
            window_rgb,
            rotate_to_upright,
            (window_rgb.shape[1], window_rgb.shape[0]),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT,
        )
        rotated_seed = cv2.warpAffine(
            seed_mask,
            rotate_to_upright,
            (seed_mask.shape[1], seed_mask.shape[0]),
            flags=cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
        if int(rotated_seed.sum()) <= 0:
            return base_refined

        tilted_refined = self._refine_mask_with_color_candidates(
            roi_rgb=rotated_rgb,
            pred_mask=rotated_seed,
        )
        tilted_refined = cv2.warpAffine(
            tilted_refined,
            rotate_back,
            (seed_mask.shape[1], seed_mask.shape[0]),
            flags=cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
        tilted_refined = cv2.threshold(tilted_refined, 60, 255, cv2.THRESH_BINARY)[1]
        return cv2.bitwise_or(base_refined, tilted_refined)

    def _estimate_mask_tilt_degrees(self, mask: np.ndarray) -> float:
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return 0.0
        contour = max(contours, key=cv2.contourArea)
        if cv2.contourArea(contour) < 12.0:
            return 0.0
        rect = cv2.minAreaRect(contour)
        (w, h) = rect[1]
        if w <= 1.0 or h <= 1.0:
            return 0.0
        angle = float(rect[2])
        # OpenCV angle is in [-90, 0). Normalize to a signed tilt around horizontal baseline.
        if w < h:
            angle += 90.0
        if angle > 45.0:
            angle -= 90.0
        if angle < -45.0:
            angle += 90.0
        return angle

    def _expand_text_window(
        self,
        *,
        image_height: int,
        image_width: int,
        x_min: int,
        y_min: int,
        x_max: int,
        y_max: int,
        expand_r: int,
    ) -> tuple[int, int, int, int]:
        width = max(1, x_max - x_min)
        height = max(1, y_max - y_min)
        paddings = int(round((max(height, width) * 0.25 + min(height, width) * 0.75) / max(1, expand_r)))
        wx1 = max(0, x_min - paddings)
        wy1 = max(0, y_min - paddings)
        wx2 = min(image_width, x_max + paddings)
        wy2 = min(image_height, y_max + paddings)
        return wx1, wy1, wx2, wy2

    def _enlarge_window_like_mit(
        self,
        *,
        x_min: int,
        y_min: int,
        x_max: int,
        y_max: int,
        image_width: int,
        image_height: int,
        ratio: float,
        aspect_ratio: float,
    ) -> tuple[int, int, int, int]:
        """Match manga-image-translator ctd_utils.enlarge_window behavior."""
        if ratio <= 1.0:
            return self._expand_text_window(
                image_height=image_height,
                image_width=image_width,
                x_min=x_min,
                y_min=y_min,
                x_max=x_max,
                y_max=y_max,
                expand_r=16,
            )

        width = max(1, x_max - x_min)
        height = max(1, y_max - y_min)
        coeff = np.array([aspect_ratio, width + height * aspect_ratio, (1.0 - ratio) * width * height], dtype=float)
        roots = np.roots(coeff)
        roots = np.sort(np.real(roots[np.isreal(roots)]))
        if roots.size == 0:
            return self._expand_text_window(
                image_height=image_height,
                image_width=image_width,
                x_min=x_min,
                y_min=y_min,
                x_max=x_max,
                y_max=y_max,
                expand_r=16,
            )

        delta = int(round(float(roots[-1]) / 2.0))
        delta_w = int(delta * aspect_ratio)
        delta_w = min(x_min, max(0, image_width - x_max), delta_w)
        delta = min(y_min, max(0, image_height - y_max), delta)
        wx1 = max(0, x_min - delta_w)
        wy1 = max(0, y_min - delta)
        wx2 = min(image_width, x_max + delta_w)
        wy2 = min(image_height, y_max + delta)
        if wx2 <= wx1 or wy2 <= wy1:
            return self._expand_text_window(
                image_height=image_height,
                image_width=image_width,
                x_min=x_min,
                y_min=y_min,
                x_max=x_max,
                y_max=y_max,
                expand_r=16,
            )
        return wx1, wy1, wx2, wy2

    def _extract_text_mask(
        self,
        *,
        gray: np.ndarray,
        block: DetectionBox,
        rgb: np.ndarray | None = None,
        mask_merge_binary_thresh: int | None = None,
    ) -> np.ndarray:
        roi = gray[block.y_min : block.y_max, block.x_min : block.x_max]
        if roi.size == 0:
            return np.zeros((1, 1), dtype=np.uint8)
        # Keep a robust base mask from grayscale Otsu.
        _, base_binary = cv2.threshold(roi, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
        base_mask = cv2.morphologyEx(base_binary, cv2.MORPH_OPEN, np.ones((2, 2), dtype=np.uint8))
        base_mask = cv2.morphologyEx(base_mask, cv2.MORPH_CLOSE, np.ones((3, 3), dtype=np.uint8))
        if rgb is None:
            return base_mask
        roi_rgb = rgb[block.y_min : block.y_max, block.x_min : block.x_max]
        if roi_rgb.size == 0:
            return base_mask
        return self._refine_mask_with_color_candidates(
            roi_rgb=roi_rgb,
            pred_mask=base_mask,
            mask_merge_binary_thresh=mask_merge_binary_thresh,
        )

    def _refine_mask_with_color_candidates(
        self,
        *,
        roi_rgb: np.ndarray,
        pred_mask: np.ndarray,
        mask_merge_binary_thresh: int | None = None,
    ) -> np.ndarray:
        mask_list: list[tuple[np.ndarray, int]] = []

        # Mirror comic-text-detector's per-channel threshold + xor scoring strategy.
        gray = cv2.cvtColor(roi_rgb, cv2.COLOR_RGB2GRAY)
        channels = [roi_rgb[..., 0], roi_rgb[..., 1], roi_rgb[..., 2], gray]
        for channel in channels:
            _, threshed = cv2.threshold(channel, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
            mask_list.append(self._min_xor_thresh(threshed, pred_mask))

        # Add top grayscale peaks around predicted text pixels.
        eroded = cv2.erode(pred_mask, np.ones((3, 3), np.uint8), iterations=1)
        candidate_pixels = gray[np.where(eroded > 127)]
        if candidate_pixels.size > 0:
            hist, bin_edges = np.histogram(candidate_pixels, bins=255, range=(0, 255))
            top_indices = np.argsort(hist)[::-1][:3]
            for idx in top_indices:
                if hist[idx] <= 0:
                    continue
                center = int(round((bin_edges[idx] + bin_edges[idx + 1]) / 2))
                low = max(0, center - 30)
                high = min(255, center + 30)
                threshed = cv2.inRange(gray, low, high)
                mask_list.append(self._min_xor_thresh(threshed, pred_mask))

        if not mask_list:
            return pred_mask
        return self._merge_mask_list(
            mask_list=mask_list,
            pred_mask=pred_mask,
            mask_merge_binary_thresh=mask_merge_binary_thresh,
        )

    def _min_xor_thresh(self, threshed: np.ndarray, pred_mask: np.ndarray) -> tuple[np.ndarray, int]:
        neg_threshed = 255 - threshed
        xor_sum = int(cv2.bitwise_xor(threshed, pred_mask).sum())
        neg_xor_sum = int(cv2.bitwise_xor(neg_threshed, pred_mask).sum())
        if neg_xor_sum < xor_sum:
            return neg_threshed, neg_xor_sum
        return threshed, xor_sum

    def _merge_mask_list(
        self,
        *,
        mask_list: list[tuple[np.ndarray, int]],
        pred_mask: np.ndarray,
        mask_merge_binary_thresh: int | None = None,
    ) -> np.ndarray:
        threshold = (
            getattr(self, "mask_merge_binary_thresh", 40)
            if mask_merge_binary_thresh is None
            else max(0, min(255, int(mask_merge_binary_thresh)))
        )
        pred_binary = cv2.threshold(pred_mask, threshold, 255, cv2.THRESH_BINARY)[1]
        merged = np.zeros_like(pred_binary)
        for candidate_mask, _ in sorted(mask_list, key=lambda item: item[1]):
            num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(candidate_mask, 8, cv2.CV_16U)
            for label_index in range(1, num_labels):
                x, y, w, h, area = stats[label_index]
                if area < 3 or w <= 0 or h <= 0:
                    continue
                x1, y1, x2, y2 = int(x), int(y), int(x + w), int(y + h)
                local_labels = labels[y1:y2, x1:x2]
                label_coordinates = np.where(local_labels == label_index)
                if len(label_coordinates[0]) == 0:
                    continue
                component = np.zeros((h, w), dtype=np.uint8)
                component[label_coordinates] = 255
                merged_region = merged[y1:y2, x1:x2]
                proposal = cv2.bitwise_or(merged_region, component)
                current_xor = int(cv2.bitwise_xor(merged_region, pred_binary[y1:y2, x1:x2]).sum())
                proposal_xor = int(cv2.bitwise_xor(proposal, pred_binary[y1:y2, x1:x2]).sum())
                if proposal_xor < current_xor:
                    merged[y1:y2, x1:x2] = proposal

        merged = cv2.morphologyEx(merged, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        return cv2.dilate(merged, np.ones((2, 2), np.uint8), iterations=1)

    def _mask_to_polygon(
        self,
        mask: np.ndarray,
        *,
        offset: tuple[int, int],
    ) -> DetectionPolygon | None:
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return None
        merged_mask = np.zeros_like(mask)
        cv2.drawContours(merged_mask, contours, contourIdx=-1, color=255, thickness=cv2.FILLED)
        merged_mask = cv2.morphologyEx(merged_mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        merged_mask = cv2.dilate(merged_mask, np.ones((3, 3), np.uint8), iterations=1)
        refined_contours, _ = cv2.findContours(merged_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not refined_contours:
            return None
        best_contour = max(refined_contours, key=cv2.contourArea)
        epsilon = 0.018 * cv2.arcLength(best_contour, True)
        approx = cv2.approxPolyDP(best_contour, epsilon, True)
        contour_points = approx if len(approx) >= 3 else best_contour
        points: list[tuple[int, int]] = []
        offset_x, offset_y = offset
        for point in contour_points[:, 0, :]:
            points.append((int(point[0]) + offset_x, int(point[1]) + offset_y))
        if len(points) < 3:
            return None
        return smooth_bubble_polygon(tuple(points))

    def _polygon_bbox(self, polygon: DetectionPolygon) -> tuple[int, int, int, int]:
        xs = [point[0] for point in polygon]
        ys = [point[1] for point in polygon]
        return min(xs), min(ys), max(xs), max(ys)

    def _extract_text_lines(
        self,
        mask: np.ndarray,
        *,
        offset: tuple[int, int],
        score: float | None,
    ) -> list[DetectionBox]:
        components = cv2.connectedComponentsWithStats(mask, connectivity=8)
        if len(components) != 4:
            return []
        _, _, stats, _ = components
        offset_x, offset_y = offset
        line_boxes: list[DetectionBox] = []
        for idx in range(1, stats.shape[0]):
            x, y, w, h, area = stats[idx]
            if area < 30 or w < 2 or h < 4:
                continue
            line_boxes.append(
                DetectionBox(
                    x_min=int(x + offset_x),
                    y_min=int(y + offset_y),
                    x_max=int(x + w + offset_x),
                    y_max=int(y + h + offset_y),
                    backend=self.name,
                    role="text_line",
                    label="text_line",
                    score=score,
                )
            )
        return line_boxes
