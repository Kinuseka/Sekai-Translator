from dataclasses import dataclass
from typing import Any


@dataclass
class PipelineError(Exception):
    stage: str
    message: str
    details: dict[str, Any] | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "stage": self.stage,
            "message": self.message,
            "details": self.details or {},
        }


class DetectionError(PipelineError):
    pass


class SliceError(PipelineError):
    pass


class OCRError(PipelineError):
    pass


class TranslationError(PipelineError):
    pass


class RenderError(PipelineError):
    pass


class InpaintError(PipelineError):
    pass


class StyleAnalysisError(PipelineError):
    pass


class StorageError(PipelineError):
    pass


class ValidationError(PipelineError):
    pass
