import json
from queue import Queue
from threading import Thread
from typing import Any

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from fastapi.responses import StreamingResponse

from app.api.routes.deps import get_runner
from app.api.schemas.pipeline import PipelineParams, TranslateRequest, TranslateResponse
from app.pipeline.runner import PipelineRunner, serialize_error

router = APIRouter(prefix="/v1", tags=["translate"])


def parse_backends(raw: str | None) -> list[str] | None:
    if not raw:
        return None
    values = [item.strip() for item in raw.split(",")]
    parsed = [item for item in values if item]
    return parsed or None


def parse_optional(raw: str | None) -> str | None:
    if raw is None:
        return None
    value = raw.strip()
    return value or None


def parse_execution_mode(raw: str | None) -> str | None:
    if raw is None:
        return None
    value = raw.strip().lower()
    if value in {"single", "mixed"}:
        return value
    return None


def parse_source_language(raw: str | None) -> str:
    if raw is None:
        return "auto"
    value = raw.strip().lower()
    mapping = {
        "auto": "auto",
        "japanese": "japanese",
        "chinese": "chinese",
        "korean": "korean",
    }
    return mapping.get(value, "auto")


def parse_destination_language(raw: str | None) -> str:
    if raw is None:
        return "english"
    value = raw.strip().lower()
    mapping = {
        "english": "english",
        "spanish": "spanish",
        "filipino": "filipino",
    }
    return mapping.get(value, "english")


def parse_multi_suggest(raw: str | None) -> int:
    if raw is None:
        return 0
    value = raw.strip().lower()
    if value in {"off", "0"}:
        return 0
    if value in {"2", "3", "4"}:
        return int(value)
    return 0


def parse_reading_order(raw: str | None) -> str:
    if raw is None:
        return "auto"
    value = raw.strip().lower()
    mapping = {
        "auto": "auto",
        "rtl": "rtl",
        "ltr": "ltr",
        "right-to-left": "rtl",
        "left-to-right": "ltr",
    }
    return mapping.get(value, "auto")


def parse_bool_flag(raw: str | None, default: bool | None = None) -> bool | None:
    if raw is None:
        return default
    value = raw.strip().lower()
    if value in {"1", "true", "yes", "on"}:
        return True
    if value in {"0", "false", "no", "off"}:
        return False
    return default


def parse_ctd_mask_mode(raw: str | None) -> str:
    if raw is None:
        return "koharu_threshold_dilate"
    value = raw.strip().lower()
    if value in {"refine", "koharu_threshold_dilate"}:
        return value
    return "koharu_threshold_dilate"


def parse_font_analysis_mode(raw: str | None) -> str | None:
    if raw is None:
        return None
    value = raw.strip().lower()
    if value in {"off", "heuristic", "model"}:
        return value
    return None


def parse_mask_contract_mode(raw: str | None) -> str | None:
    if raw is None:
        return None
    value = raw.strip().lower()
    if value in {"legacy", "koharu_parity"}:
        return value
    return None


def parse_contour_contract_mode(raw: str | None) -> str | None:
    if raw is None:
        return None
    value = raw.strip().lower()
    if value in {"best_effort", "required_when_mask_present"}:
        return value
    return None


def parse_detector_threshold_overrides(raw: str | None) -> dict[str, float]:
    if raw is None:
        return {}
    value = raw.strip()
    if not value:
        return {}
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError:
        return {}
    if not isinstance(parsed, dict):
        return {}
    sanitized: dict[str, float] = {}
    for key, threshold in parsed.items():
        if not isinstance(key, str):
            continue
        try:
            normalized = float(threshold)
        except (TypeError, ValueError):
            continue
        if 0.0 <= normalized <= 1.0:
            sanitized[key] = normalized
    return sanitized


def build_translate_request(
    *,
    profile: str,
    detector_backends: str | None,
    detector_execution_mode: str | None,
    confidence: float,
    iou: float,
    detector_confidence_overrides: str | None,
    detector_iou_overrides: str | None,
    crop_padding: int,
    openai_model: str | None,
    openai_temperature: float,
    batch_size: int,
    openai_api_key: str | None,
    openai_base_url: str | None,
    openai_organization: str | None,
    openai_project: str | None,
    source_language: str,
    destination_language: str,
    multi_suggest: str,
    reading_order: str,
    enable_inpaint: str | None,
    ctd_mask_mode: str | None,
    ctd_block_imgsz: int | None,
    ctd_mask_merge_binary_thresh: int | None,
    inpaint_mask_padding: int | None,
    infer_text_style: str | None,
    font_analysis_mode: str | None,
    fill_background: str | None,
    anime_containment_skip_enabled: str | None,
    anime_containment_skip_threshold: float | None,
    parity_strict_mode: str | None,
    mask_contract_mode: str | None,
    contour_contract_mode: str | None,
) -> TranslateRequest:
    return TranslateRequest(
        profile=profile,
        detector_backends=parse_backends(detector_backends),
        detector_execution_mode=parse_execution_mode(detector_execution_mode),
        params=PipelineParams(
            confidence=confidence,
            iou=iou,
            detector_confidence_overrides=parse_detector_threshold_overrides(detector_confidence_overrides),
            detector_iou_overrides=parse_detector_threshold_overrides(detector_iou_overrides),
            crop_padding=crop_padding,
            openai_model=parse_optional(openai_model),
            openai_temperature=openai_temperature,
            batch_size=batch_size,
            openai_api_key=parse_optional(openai_api_key),
            openai_base_url=parse_optional(openai_base_url),
            openai_organization=parse_optional(openai_organization),
            openai_project=parse_optional(openai_project),
            source_language=parse_source_language(source_language),
            destination_language=parse_destination_language(destination_language),
            multi_suggest=parse_multi_suggest(multi_suggest),
            reading_order=parse_reading_order(reading_order),
            enable_inpaint=parse_bool_flag(enable_inpaint),
            ctd_mask_mode=parse_ctd_mask_mode(ctd_mask_mode),
            ctd_block_imgsz=ctd_block_imgsz,
            ctd_mask_merge_binary_thresh=ctd_mask_merge_binary_thresh,
            inpaint_mask_padding=inpaint_mask_padding,
            infer_text_style=parse_bool_flag(infer_text_style),
            font_analysis_mode=parse_font_analysis_mode(font_analysis_mode),
            fill_background=parse_bool_flag(fill_background),
            anime_containment_skip_enabled=parse_bool_flag(anime_containment_skip_enabled),
            anime_containment_skip_threshold=anime_containment_skip_threshold,
            parity_strict_mode=parse_bool_flag(parity_strict_mode),
            mask_contract_mode=parse_mask_contract_mode(mask_contract_mode),
            contour_contract_mode=parse_contour_contract_mode(contour_contract_mode),
        ),
    )


def _to_sse(event: str, payload: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(payload)}\n\n"


@router.post("/translate", response_model=TranslateResponse)
async def translate(
    file: UploadFile = File(...),
    profile: str = Form("fast_translate"),
    detector_backends: str | None = Form(None),
    detector_execution_mode: str | None = Form(None),
    confidence: float = Form(0.2),
    iou: float = Form(0.5),
    detector_confidence_overrides: str | None = Form(None),
    detector_iou_overrides: str | None = Form(None),
    crop_padding: int = Form(4),
    openai_model: str | None = Form(None),
    openai_temperature: float = Form(0.2),
    batch_size: int = Form(8),
    openai_api_key: str | None = Form(None),
    openai_base_url: str | None = Form(None),
    openai_organization: str | None = Form(None),
    openai_project: str | None = Form(None),
    source_language: str = Form("AUTO"),
    destination_language: str = Form("English"),
    multi_suggest: str = Form("Off"),
    reading_order: str = Form("Auto"),
    enable_inpaint: str | None = Form(None),
    ctd_mask_mode: str | None = Form(None),
    ctd_block_imgsz: int | None = Form(None),
    ctd_mask_merge_binary_thresh: int | None = Form(None),
    inpaint_mask_padding: int | None = Form(None),
    infer_text_style: str | None = Form(None),
    font_analysis_mode: str | None = Form(None),
    fill_background: str | None = Form(None),
    anime_containment_skip_enabled: str | None = Form(None),
    anime_containment_skip_threshold: float | None = Form(None),
    parity_strict_mode: str | None = Form(None),
    mask_contract_mode: str | None = Form(None),
    contour_contract_mode: str | None = Form(None),
    stream: str | None = Form(None),
    runner: PipelineRunner = Depends(get_runner),
) -> TranslateResponse | StreamingResponse:
    image_bytes = await file.read()
    payload = build_translate_request(
        profile=profile,
        detector_backends=detector_backends,
        detector_execution_mode=detector_execution_mode,
        confidence=confidence,
        iou=iou,
        detector_confidence_overrides=detector_confidence_overrides,
        detector_iou_overrides=detector_iou_overrides,
        crop_padding=crop_padding,
        openai_model=openai_model,
        openai_temperature=openai_temperature,
        batch_size=batch_size,
        openai_api_key=openai_api_key,
        openai_base_url=openai_base_url,
        openai_organization=openai_organization,
        openai_project=openai_project,
        source_language=source_language,
        destination_language=destination_language,
        multi_suggest=multi_suggest,
        reading_order=reading_order,
        enable_inpaint=enable_inpaint,
        ctd_mask_mode=ctd_mask_mode,
        ctd_block_imgsz=ctd_block_imgsz,
        ctd_mask_merge_binary_thresh=ctd_mask_merge_binary_thresh,
        inpaint_mask_padding=inpaint_mask_padding,
        infer_text_style=infer_text_style,
        font_analysis_mode=font_analysis_mode,
        fill_background=fill_background,
        anime_containment_skip_enabled=anime_containment_skip_enabled,
        anime_containment_skip_threshold=anime_containment_skip_threshold,
        parity_strict_mode=parity_strict_mode,
        mask_contract_mode=mask_contract_mode,
        contour_contract_mode=contour_contract_mode,
    )
    if parse_bool_flag(stream, default=False):
        events: Queue[tuple[str, dict[str, Any]]] = Queue()

        def on_progress(progress_event: dict[str, Any]) -> None:
            events.put(("progress", progress_event))

        def worker() -> None:
            try:
                result = runner.run(
                    image_bytes=image_bytes,
                    payload=payload,
                    progress_callback=on_progress,
                )
                events.put(("result", result.model_dump(mode="json")))
            except Exception as exc:  # pragma: no cover - exercised by API integration path
                events.put(("error", serialize_error(exc)))
            finally:
                events.put(("done", {"status": "complete"}))

        Thread(target=worker, daemon=True).start()

        def event_stream():
            while True:
                event_name, event_payload = events.get()
                if event_name == "done":
                    yield _to_sse("done", event_payload)
                    break
                yield _to_sse(event_name, event_payload)

        return StreamingResponse(
            event_stream(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "Connection": "keep-alive"},
        )

    try:
        return runner.run(image_bytes=image_bytes, payload=payload)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=serialize_error(exc)) from exc
