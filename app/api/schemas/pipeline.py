from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field


class BBox(BaseModel):
    x_min: int
    y_min: int
    x_max: int
    y_max: int


class Point(BaseModel):
    x: int
    y: int


class PipelineParams(BaseModel):
    confidence: float = Field(default=0.2, ge=0.0, le=1.0)
    iou: float = Field(default=0.5, ge=0.0, le=1.0)
    detector_confidence_overrides: dict[str, float] = Field(default_factory=dict)
    detector_iou_overrides: dict[str, float] = Field(default_factory=dict)
    crop_padding: int = Field(default=4, ge=0)
    openai_model: str | None = None
    openai_temperature: float = Field(default=0.2, ge=0.0, le=2.0)
    batch_size: int = Field(default=8, ge=1)
    openai_api_key: str | None = None
    openai_base_url: str | None = None
    openai_organization: str | None = None
    openai_project: str | None = None
    source_language: Literal["auto", "japanese", "chinese", "korean"] = "auto"
    destination_language: Literal["english", "spanish", "filipino"] = "english"
    multi_suggest: Literal[0, 2, 3, 4] = 0
    reading_order: Literal["auto", "rtl", "ltr"] = "auto"
    enable_inpaint: bool | None = None
    ctd_mask_mode: Literal["refine", "koharu_threshold_dilate"] = "koharu_threshold_dilate"
    ctd_block_imgsz: int | None = Field(default=None, ge=320)
    ctd_mask_merge_binary_thresh: int | None = Field(default=None, ge=0, le=255)
    inpaint_mask_padding: int | None = Field(default=None, ge=0)
    infer_text_style: bool | None = None
    font_analysis_mode: Literal["off", "heuristic", "model"] | None = None
    fill_background: bool | None = None
    anime_containment_skip_enabled: bool | None = None
    anime_containment_skip_threshold: float | None = Field(default=None, ge=0.0, le=1.0)
    parity_strict_mode: bool | None = None
    mask_contract_mode: Literal["legacy", "koharu_parity"] | None = None
    contour_contract_mode: Literal["best_effort", "required_when_mask_present"] | None = None


class TranslateRequest(BaseModel):
    profile: str = "fast_translate"
    detector_backends: list[str] | None = None
    detector_execution_mode: Literal["single", "mixed"] | None = None
    params: PipelineParams = Field(default_factory=PipelineParams)


class RegionTextStyle(BaseModel):
    background_color: tuple[int, int, int] | None = None
    text_color: tuple[int, int, int] | None = None
    stroke_color: tuple[int, int, int] | None = None
    stroke_width_px: float | None = None
    font_path: str | None = None
    font_size_px: float | None = None
    direction: Literal["horizontal", "vertical"] | None = None
    source: Literal["default", "heuristic", "model"] = "default"
    confidence: float | None = None


ComicTextType = Literal["bubble", "text_bubble", "text_free"]


class RegionResult(BaseModel):
    bbox: BBox
    text_mask_contour: list[Point] | None = None
    bubble_contour: list[Point] | None = None
    source_text: str
    translated_text: str
    translation_suggestions: list[str] | None = None
    backend: str
    text_type: ComicTextType | None = None
    style: RegionTextStyle | None = None


class GeometryRegion(BaseModel):
    bbox: BBox
    bubble_contour: list[Point] | None = None
    text_mask_contour: list[Point] | None = None
    backend: str
    role: str
    label: str | None = None
    text_type: ComicTextType | None = None
    score: float | None = None


class TokenUsage(BaseModel):
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None


class TranslatedImageOutput(BaseModel):
    mime_type: Literal["image/png"] = "image/png"
    base64_data: str
    width: int
    height: int


class TranslateResponse(BaseModel):
    request_id: str
    profile_used: str
    models_used: list[str]
    timings_ms: dict[str, float]
    regions: list[RegionResult]
    bubble_regions: list[GeometryRegion] = Field(default_factory=list)
    text_type_regions: list[GeometryRegion] = Field(default_factory=list)
    translated_image: TranslatedImageOutput
    token_usage: TokenUsage | None = None


class JobCreateRequest(TranslateRequest):
    pass


class JobResult(BaseModel):
    request: TranslateRequest
    response: TranslateResponse | None = None
    error: dict | None = None


class JobResponse(BaseModel):
    job_id: str
    status: str
    created_at: datetime
    updated_at: datetime
    result: JobResult | None = None


class RetryRequest(BaseModel):
    profile: str | None = None
    detector_backends: list[str] | None = None
    detector_execution_mode: Literal["single", "mixed"] | None = None
    params: PipelineParams | None = None
