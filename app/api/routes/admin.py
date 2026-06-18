import platform

from fastapi import APIRouter, Depends

from app.api.routes.deps import get_settings
from app.core.config import Settings
from app.pipeline.profiles import SUPPORTED_BACKENDS, profile_payload

router = APIRouter(prefix="/v1/admin", tags=["admin"])


@router.get("/health")
def health(settings: Settings = Depends(get_settings)) -> dict:
    return {
        "status": "ok",
        "app": settings.app_name,
        "environment": settings.app_env,
        "os": platform.system(),
        "demo_mode": settings.demo_mode,
    }


@router.get("/config")
def config(settings: Settings = Depends(get_settings)) -> dict:
    return {
        "default_profile": settings.default_profile,
        "default_detector_backend": settings.default_detector_backend,
        "detector_confidence": settings.detector_confidence,
        "detector_iou": settings.detector_iou,
        "crop_padding": settings.crop_padding,
        "ocr_batch_size": settings.ocr_batch_size,
        "anime_text_yolo_weights": settings.anime_text_yolo_weights,
        "anime_text_yolo_repo_id": settings.anime_text_yolo_repo_id,
        "anime_text_yolo_filename": settings.anime_text_yolo_filename,
        "hf_auto_download": settings.hf_auto_download,
        "hf_token_configured": settings.hf_token is not None,
        "comic_text_bubble_model_id": settings.comic_text_bubble_model_id,
        "comic_text_detector_weights": settings.comic_text_detector_weights,
        "comic_text_detector_repo_id": settings.comic_text_detector_repo_id,
        "comic_text_detector_filename": settings.comic_text_detector_filename,
        "comic_text_detector_unet_weights": settings.comic_text_detector_unet_weights,
        "comic_text_detector_unet_filename": settings.comic_text_detector_unet_filename,
        "comic_text_detector_dbnet_weights": settings.comic_text_detector_dbnet_weights,
        "comic_text_detector_dbnet_filename": settings.comic_text_detector_dbnet_filename,
        "pp_doclayoutv3_model_id": settings.pp_doclayoutv3_model_id,
        "speech_bubble_segmentation_weights": settings.speech_bubble_segmentation_weights,
        "speech_bubble_segmentation_repo_id": settings.speech_bubble_segmentation_repo_id,
        "speech_bubble_segmentation_filename": settings.speech_bubble_segmentation_filename,
        "openai_model": settings.openai_model,
        "openai_base_url": settings.openai_base_url,
        "inpaint_enabled": settings.inpaint_enabled,
        "inpaint_backend": settings.inpaint_backend,
        "inpaint_mask_padding": settings.inpaint_mask_padding,
        "inpaint_lama_model_id": settings.inpaint_lama_model_id,
        "inpaint_lama_filename": settings.inpaint_lama_filename,
        "style_inference_enabled": settings.style_inference_enabled,
        "render_fill_background": settings.render_fill_background,
        "jobs_run_in_background": settings.jobs_run_in_background,
    }


@router.get("/models")
def models(settings: Settings = Depends(get_settings)) -> dict:
    return {
        "available_backends": sorted(SUPPORTED_BACKENDS),
        "active_default_backend": settings.default_detector_backend,
    }


@router.get("/profiles")
def profiles() -> dict:
    return {"profiles": profile_payload()}
