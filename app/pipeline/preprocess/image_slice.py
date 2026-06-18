from io import BytesIO

from PIL import Image

from app.core.errors import SliceError
from app.pipeline.detection.base import DetectionBox, DetectionPolygon


def decode_image(image_bytes: bytes) -> Image.Image:
    try:
        image = Image.open(BytesIO(image_bytes))
        return image.convert("RGB")
    except Exception as exc:
        raise SliceError(stage="slice", message="Invalid image payload.", details={"error": str(exc)}) from exc


def normalize_boxes(boxes: list[DetectionBox], width: int, height: int) -> list[DetectionBox]:
    normalized: list[DetectionBox] = []
    for box in boxes:
        x_min = max(0, min(width, box.x_min))
        y_min = max(0, min(height, box.y_min))
        x_max = max(0, min(width, box.x_max))
        y_max = max(0, min(height, box.y_max))
        if x_max <= x_min or y_max <= y_min:
            continue
        normalized.append(
            DetectionBox(
                x_min=x_min,
                y_min=y_min,
                x_max=x_max,
                y_max=y_max,
                backend=box.backend,
                role=box.role,
                label=box.label,
                score=box.score,
                segmentation=_normalize_segmentation(box.segmentation, width=width, height=height),
            )
        )
    return normalized


def _normalize_segmentation(
    polygon: DetectionPolygon | None,
    *,
    width: int,
    height: int,
) -> DetectionPolygon | None:
    if not polygon:
        return None

    clipped = tuple(
        (
            max(0, min(width, int(x))),
            max(0, min(height, int(y))),
        )
        for x, y in polygon
    )
    if len(set(clipped)) < 3:
        return None
    return clipped


def crop_regions(image: Image.Image, boxes: list[DetectionBox], padding: int) -> list[tuple[DetectionBox, Image.Image]]:
    width, height = image.size
    normalized = normalize_boxes(boxes, width, height)
    crops: list[tuple[DetectionBox, Image.Image]] = []
    for box in normalized:
        left = max(0, box.x_min - padding)
        top = max(0, box.y_min - padding)
        right = min(width, box.x_max + padding)
        bottom = min(height, box.y_max + padding)
        crops.append((box, image.crop((left, top, right, bottom))))
    return crops
