from dataclasses import dataclass
from typing import Protocol

from PIL import Image

DetectionPolygon = tuple[tuple[int, int], ...]


@dataclass(frozen=True)
class DetectionBox:
    x_min: int
    y_min: int
    x_max: int
    y_max: int
    backend: str
    role: str = "text"
    label: str | None = None
    score: float | None = None
    segmentation: DetectionPolygon | None = None


class DetectorBackend(Protocol):
    name: str

    def detect(self, image: Image.Image, confidence: float, iou: float) -> list[DetectionBox]:
        ...
