import json
import logging
import re
import tempfile
from pathlib import Path

from PIL import Image

from app.core.config import Settings
from app.pipeline.detection.base import DetectionBox, DetectorBackend

logger = logging.getLogger(__name__)

_VARIANT_PATTERN = re.compile(r"(yolo12[nsmlx])_animetext", re.IGNORECASE)


def variant_from_weights_filename(path: str | Path) -> str:
    match = _VARIANT_PATTERN.search(Path(path).stem)
    if not match:
        raise ValueError(
            f"Could not infer YOLO12 variant from weights filename '{Path(path).name}'. "
            "Expected names like 'yolo12s_animetext.safetensors'."
        )
    return match.group(1).lower()


def class_count_from_safetensors_metadata(metadata: dict[str, str]) -> int:
    yaml_payload = metadata.get("yaml")
    if yaml_payload:
        yaml_config = json.loads(yaml_payload)
        nc = yaml_config.get("nc")
        if isinstance(nc, int) and nc > 0:
            return nc

    names_payload = metadata.get("names")
    if names_payload:
        names = json.loads(names_payload)
        if isinstance(names, dict) and names:
            return len(names)

    return 1


def class_names_from_safetensors_metadata(metadata: dict[str, str]) -> dict[int, str] | None:
    names_payload = metadata.get("names")
    if not names_payload:
        return None

    names = json.loads(names_payload)
    if not isinstance(names, dict) or not names:
        return None

    return {int(key): str(value) for key, value in names.items()}


class AnimeTextYOLODetector(DetectorBackend):
    name = "anime-text-yolo"

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.model = None
        self.init_error: str | None = None
        self._model_config_dir: str | None = None
        try:
            self.model = self._load_model()
        except Exception as exc:  # pragma: no cover - best effort runtime dependency
            self.init_error = str(exc)
            logger.warning("YOLO model unavailable: %s", exc)

    def _load_model(self):
        weights_path = self._resolve_weights_path()
        weights_suffix = Path(weights_path).suffix.lower()
        if weights_suffix == ".safetensors":
            return self._load_safetensors_model(weights_path)
        return self._load_ultralytics_checkpoint(weights_path)

    def _resolve_weights_path(self) -> str:
        configured = self.settings.anime_text_yolo_weights
        if configured:
            candidate = Path(configured)
            if candidate.exists():
                return str(candidate)
            raise FileNotFoundError(f"Configured weights file not found: {candidate}")

        if not self.settings.hf_auto_download:
            raise RuntimeError(
                "anime-text-yolo weights are not configured. "
                "Set SEKAI_TRANSLATOR_ANIME_TEXT_YOLO_WEIGHTS to a local .safetensors/.pt file, "
                "or enable SEKAI_TRANSLATOR_HF_AUTO_DOWNLOAD=true to fetch "
                f"{self.settings.anime_text_yolo_filename} from {self.settings.anime_text_yolo_repo_id}."
            )
        return self._download_from_hf()

    def _load_ultralytics_checkpoint(self, weights_path: str):
        try:
            from ultralytics import YOLO  # type: ignore
        except Exception as exc:
            raise RuntimeError("ultralytics is required for anime-text-yolo detection.") from exc

        logger.info("Loading anime-text-yolo Ultralytics checkpoint: %s", weights_path)
        return YOLO(weights_path, task="detect")

    def _load_safetensors_model(self, weights_path: str):
        try:
            import ultralytics
            from safetensors import safe_open  # type: ignore
            from safetensors.torch import load_file  # type: ignore
            from ultralytics import YOLO  # type: ignore
        except Exception as exc:
            raise RuntimeError(
                "ultralytics and safetensors are required for anime-text-yolo safetensors loading."
            ) from exc

        with safe_open(weights_path, framework="pt") as reader:
            metadata = reader.metadata() or {}

        if metadata.get("format") not in {None, "ultralytics-yolo-state-dict"}:
            logger.warning(
                "Unexpected safetensors format '%s' for anime-text-yolo weights.",
                metadata.get("format"),
            )

        variant = variant_from_weights_filename(weights_path)
        class_count = class_count_from_safetensors_metadata(metadata)
        base_yaml = Path(ultralytics.__file__).parent / "cfg" / "models" / "12" / "yolo12.yaml"
        if not base_yaml.exists():
            raise FileNotFoundError(f"Ultralytics YOLO12 config not found: {base_yaml}")

        yaml_text = base_yaml.read_text(encoding="utf-8").replace("nc: 80", f"nc: {class_count}", 1)
        self._model_config_dir = tempfile.mkdtemp(prefix="anime-text-yolo-")
        yaml_path = Path(self._model_config_dir) / f"{variant}.yaml"
        yaml_path.write_text(yaml_text, encoding="utf-8")

        logger.info(
            "Loading anime-text-yolo safetensors state dict: %s (variant=%s, nc=%s)",
            weights_path,
            variant,
            class_count,
        )
        model = YOLO(str(yaml_path), task="detect")
        state_dict = load_file(weights_path)
        model.model.load_state_dict(state_dict, strict=True)

        class_names = class_names_from_safetensors_metadata(metadata)
        if class_names and hasattr(model, "model"):
            model.model.names = class_names

        return model

    def _download_from_hf(self) -> str:
        try:
            from huggingface_hub import hf_hub_download  # type: ignore
        except Exception as exc:
            raise RuntimeError("huggingface_hub is required for auto-download support.") from exc

        repo_id = self.settings.anime_text_yolo_repo_id
        filename = self.settings.anime_text_yolo_filename
        logger.info("Downloading anime-text-yolo weights from %s/%s", repo_id, filename)
        downloaded_path = hf_hub_download(
            repo_id=repo_id,
            filename=filename,
            token=self.settings.hf_token,
        )
        return str(downloaded_path)

    def detect(self, image: Image.Image, confidence: float, iou: float) -> list[DetectionBox]:
        if self.model is None:
            raise RuntimeError(f"anime-text-yolo is unavailable: {self.init_error or 'unknown initialization error'}")

        results = self.model.predict(image, conf=confidence, iou=iou, verbose=False)
        detections: list[DetectionBox] = []
        for result in results:
            boxes = getattr(result, "boxes", None)
            if boxes is None:
                continue
            for box in boxes:
                xyxy = box.xyxy[0].tolist()
                detections.append(
                    DetectionBox(
                        x_min=int(xyxy[0]),
                        y_min=int(xyxy[1]),
                        x_max=int(xyxy[2]),
                        y_max=int(xyxy[3]),
                        backend=self.name,
                        role="text",
                        label="text_block",
                        score=float(box.conf[0].item()) if getattr(box, "conf", None) is not None else None,
                    )
                )
        return detections
