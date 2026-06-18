from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile

from app.api.routes.deps import get_job_store, get_runner
from app.api.routes.translate import (
    parse_backends,
    parse_bool_flag,
    parse_contour_contract_mode,
    parse_ctd_mask_mode,
    parse_detector_threshold_overrides,
    parse_destination_language,
    parse_execution_mode,
    parse_font_analysis_mode,
    parse_mask_contract_mode,
    parse_multi_suggest,
    parse_optional,
    parse_reading_order,
    parse_source_language,
)
from app.api.schemas.pipeline import JobResponse, PipelineParams, RetryRequest, TranslateRequest
from app.pipeline.runner import PipelineRunner, serialize_error
from app.storage.job_store import JobStore

router = APIRouter(prefix="/v1", tags=["jobs"])


@router.post("/jobs", response_model=JobResponse)
async def create_job(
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
    runner: PipelineRunner = Depends(get_runner),
    job_store: JobStore = Depends(get_job_store),
) -> JobResponse:
    image_bytes = await file.read()
    request_payload = TranslateRequest(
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
    job = job_store.create_job(request=request_payload, image_bytes=image_bytes)
    try:
        job_store.set_running(job.job_id)
        response = runner.run(image_bytes=image_bytes, payload=request_payload)
        job_store.set_complete(job.job_id, response=response)
    except Exception as exc:
        error_payload = serialize_error(exc)
        job_store.set_failed(job.job_id, error_payload)
        raise HTTPException(status_code=500, detail=error_payload) from exc
    record = job_store.get(job.job_id)
    if record is None:
        raise HTTPException(status_code=500, detail="Job vanished unexpectedly.")
    return job_store.to_job_response(record)


@router.get("/jobs/{job_id}", response_model=JobResponse)
def get_job(job_id: str, job_store: JobStore = Depends(get_job_store)) -> JobResponse:
    job = job_store.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found.")
    return job_store.to_job_response(job)


@router.post("/jobs/{job_id}/retry", response_model=JobResponse)
def retry_job(
    job_id: str,
    retry: RetryRequest,
    runner: PipelineRunner = Depends(get_runner),
    job_store: JobStore = Depends(get_job_store),
) -> JobResponse:
    original = job_store.get(job_id)
    if original is None:
        raise HTTPException(status_code=404, detail="Job not found.")

    merged_request = TranslateRequest(
        profile=retry.profile or original.request.profile,
        detector_backends=retry.detector_backends or original.request.detector_backends,
        detector_execution_mode=retry.detector_execution_mode or original.request.detector_execution_mode,
        params=retry.params or original.request.params,
    )
    retried = job_store.create_job(request=merged_request, image_bytes=original.image_bytes)
    try:
        job_store.set_running(retried.job_id)
        response = runner.run(image_bytes=original.image_bytes, payload=merged_request)
        job_store.set_complete(retried.job_id, response=response)
    except Exception as exc:
        error_payload = serialize_error(exc)
        job_store.set_failed(retried.job_id, error_payload)
        raise HTTPException(status_code=500, detail=error_payload) from exc
    record = job_store.get(retried.job_id)
    if record is None:
        raise HTTPException(status_code=500, detail="Retry job vanished unexpectedly.")
    return job_store.to_job_response(record)
