from functools import lru_cache
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="SEKAI_TRANSLATOR_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "Sekai Translator"
    app_env: Literal["dev", "test", "prod"] = "dev"
    app_host: str = "0.0.0.0"
    app_port: int = 8000
    log_level: str = "INFO"

    default_profile: str = "fast_translate"
    default_detector_backend: str = "anime-text-yolo"
    detector_confidence: float = Field(default=0.2, ge=0.0, le=1.0)
    detector_iou: float = Field(default=0.5, ge=0.0, le=1.0)
    crop_padding: int = Field(default=4, ge=0)
    ocr_batch_size: int = Field(default=8, ge=1)

    openai_api_key: str | None = None
    openai_base_url: str | None = None
    openai_organization: str | None = None
    openai_project: str | None = None
    openai_model: str = "gpt-4.1-mini"
    openai_temperature: float = Field(default=0.2, ge=0.0, le=2.0)

    hf_auto_download: bool = True
    hf_token: str | None = None

    anime_text_yolo_weights: str | None = None
    anime_text_yolo_repo_id: str = "mayocream/anime-text-yolo"
    anime_text_yolo_filename: str = "yolo12s_animetext.safetensors"
    anime_containment_skip_enabled: bool = True
    anime_containment_skip_threshold: float = Field(default=0.85, ge=0.0, le=1.0)

    comic_text_bubble_model_id: str = "ogkalu/comic-text-and-bubble-detector"

    comic_text_detector_weights: str | None = None
    comic_text_detector_repo_id: str = "mayocream/comic-text-detector"
    comic_text_detector_filename: str = "yolo-v5.safetensors"
    comic_text_detector_unet_weights: str | None = None
    comic_text_detector_unet_filename: str = "unet.safetensors"
    comic_text_detector_dbnet_weights: str | None = None
    comic_text_detector_dbnet_filename: str = "dbnet.safetensors"
    comic_text_detector_imgsz: int = Field(default=1536, ge=320)
    comic_text_detector_mask_merge_binary_thresh: int = Field(default=40, ge=0, le=255)

    pp_doclayoutv3_model_id: str = "PaddlePaddle/PP-DocLayoutV3_safetensors"

    speech_bubble_segmentation_weights: str | None = None
    speech_bubble_segmentation_repo_id: str = "mayocream/speech-bubble-segmentation"
    speech_bubble_segmentation_filename: str = "model.safetensors"

    inpaint_enabled: bool = False
    inpaint_backend: str = "lama-manga"
    inpaint_mask_padding: int = Field(default=2, ge=0)
    inpaint_lama_model_id: str = "mayocream/lama-manga"
    inpaint_lama_filename: str = "lama_large_512px.ckpt"
    inpaint_lama_model_path: str | None = None
    style_inference_enabled: bool = False
    font_analysis_mode: Literal["off", "heuristic", "model"] = "off"
    parity_strict_mode: bool = False
    mask_contract_mode: Literal["legacy", "koharu_parity"] = "legacy"
    contour_contract_mode: Literal["best_effort", "required_when_mask_present"] = "best_effort"
    render_fill_background: bool | None = None

    demo_mode: bool = True
    jobs_run_in_background: bool = False


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
