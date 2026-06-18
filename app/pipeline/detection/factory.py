from app.core.config import Settings
from app.pipeline.detection.anime_text_yolo import AnimeTextYOLODetector
from app.pipeline.detection.base import DetectorBackend
from app.pipeline.detection.multi_backend import (
    ComicTextBubbleDetector,
    ComicTextDetector,
    PPDocLayoutV3Detector,
    SpeechBubbleSegmentationDetector,
    StubDetector,
)


def build_detectors(backends: list[str], settings: Settings) -> list[DetectorBackend]:
    detectors: list[DetectorBackend] = []
    for backend in backends:
        if backend == "anime-text-yolo":
            detectors.append(AnimeTextYOLODetector(settings))
        elif backend == "comic-text-bubble-detector":
            detectors.append(ComicTextBubbleDetector(settings))
        elif backend == "comic-text-detector":
            detectors.append(ComicTextDetector(settings))
        elif backend == "PP-DocLayoutV3":
            detectors.append(PPDocLayoutV3Detector(settings))
        elif backend == "speech-bubble-segmentation":
            detectors.append(SpeechBubbleSegmentationDetector(settings))
        else:
            detectors.append(StubDetector(backend))
    return detectors
