from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from PIL import Image, ImageDraw, ImageFilter

from app.pipeline.detection.base import DetectionBox


class InpaintBackend(Protocol):
    name: str

    def inpaint(self, image: Image.Image, mask: Image.Image) -> Image.Image:
        ...


@dataclass(frozen=True)
class InpaintResult:
    image: Image.Image
    applied: bool
    backend: str
    reason: str | None = None


class LamaMangaInpaintBackend:
    name = "lama-manga"

    def __init__(
        self,
        model_id: str,
        model_path: str | None = None,
        *,
        model_filename: str = "lama_large_512px.ckpt",
        hf_auto_download: bool = True,
        hf_token: str | None = None,
    ) -> None:
        self.model_id = model_id
        self.model_path = model_path
        self.model_filename = model_filename
        self.hf_auto_download = hf_auto_download
        self.hf_token = hf_token

    def inpaint(self, image: Image.Image, mask: Image.Image) -> Image.Image:
        checkpoint = self._resolve_checkpoint_path()

        # Preferred path: dedicated LaMa runtimes, if installed.
        lama_result = self._try_lama_runtime(image, mask, checkpoint)
        if lama_result is not None:
            return lama_result

        # Fallback path keeps requests operational when runtime deps are missing.
        cv_result = self._try_opencv_inpaint(image, mask)
        if cv_result is not None:
            return cv_result

        raise RuntimeError(
            "lama-manga inference runtime is unavailable. Install a LaMa runtime "
            "(for example lama-cleaner or simple-lama-inpainting) or opencv-python."
        )

    def _resolve_checkpoint_path(self) -> str:
        if self.model_path:
            configured = Path(self.model_path)
            if configured.exists():
                return str(configured)
            raise FileNotFoundError(f"Configured lama-manga checkpoint not found: {configured}")

        if not self.hf_auto_download:
            raise RuntimeError(
                "lama-manga checkpoint is not configured. Set SEKAI_TRANSLATOR_INPAINT_LAMA_MODEL_PATH, "
                "or enable SEKAI_TRANSLATOR_HF_AUTO_DOWNLOAD=true to fetch the model from Hugging Face."
            )

        try:
            from huggingface_hub import hf_hub_download  # type: ignore
        except Exception as exc:
            raise RuntimeError("huggingface_hub is required for lama-manga auto-download support.") from exc

        downloaded = hf_hub_download(
            repo_id=self.model_id,
            filename=self.model_filename,
            token=self.hf_token,
        )
        return str(downloaded)

    def _try_lama_runtime(self, image: Image.Image, mask: Image.Image, checkpoint_path: str) -> Image.Image | None:
        # Runtime 1: simple-lama-inpainting (if installed in user env).
        try:
            from simple_lama_inpainting import SimpleLama  # type: ignore

            model = SimpleLama(model_path=checkpoint_path)
            return model(image.convert("RGB"), mask.convert("L"))
        except Exception:
            pass

        # Runtime 2: lama-cleaner style API (if installed in user env).
        try:
            from lama_cleaner.model_manager import ModelManager  # type: ignore
            from lama_cleaner.schema import Config  # type: ignore

            manager = ModelManager(name="lama", device="cpu", no_half=True, hf_access_token=None)
            cfg = Config(ldm_steps=1, hd_strategy="Original")
            image_np = self._to_numpy_rgb(image)
            mask_np = self._to_numpy_gray(mask)
            result_np = manager(image_np, mask_np, cfg)
            return self._from_numpy_rgb(result_np)
        except Exception:
            return None

    def _try_opencv_inpaint(self, image: Image.Image, mask: Image.Image) -> Image.Image | None:
        try:
            import cv2  # type: ignore
        except Exception:
            return None

        image_np = self._to_numpy_bgr(image)
        mask_np = self._to_numpy_gray(mask)
        inpainted = cv2.inpaint(image_np, mask_np, 3, cv2.INPAINT_TELEA)
        return self._from_numpy_bgr(inpainted)

    @staticmethod
    def _to_numpy_bgr(image: Image.Image):
        import numpy as np  # type: ignore

        rgb = np.array(image.convert("RGB"), dtype=np.uint8)
        return rgb[:, :, ::-1]

    @staticmethod
    def _to_numpy_rgb(image: Image.Image):
        import numpy as np  # type: ignore

        return np.array(image.convert("RGB"), dtype=np.uint8)

    @staticmethod
    def _to_numpy_gray(image: Image.Image):
        import numpy as np  # type: ignore

        return np.array(image.convert("L"), dtype=np.uint8)

    @staticmethod
    def _from_numpy_bgr(array) -> Image.Image:
        import numpy as np  # type: ignore

        bgr = np.asarray(array, dtype=np.uint8)
        rgb = bgr[:, :, ::-1]
        return Image.fromarray(rgb, mode="RGB")

    @staticmethod
    def _from_numpy_rgb(array) -> Image.Image:
        import numpy as np  # type: ignore

        rgb = np.asarray(array, dtype=np.uint8)
        return Image.fromarray(rgb, mode="RGB")


def _build_box_mask(image_size: tuple[int, int], boxes: list[DetectionBox], padding: int) -> Image.Image:
    width, height = image_size
    mask = Image.new("L", (width, height), 0)
    draw = ImageDraw.Draw(mask)
    for box in boxes:
        if box.segmentation and len(box.segmentation) >= 3:
            polygon = [
                (
                    max(0, min(width, x)),
                    max(0, min(height, y)),
                )
                for x, y in box.segmentation
            ]
            if len({point for point in polygon}) >= 3:
                draw.polygon(polygon, fill=255)
                continue

        x_min = max(0, min(width, box.x_min))
        y_min = max(0, min(height, box.y_min))
        x_max = max(0, min(width, box.x_max))
        y_max = max(0, min(height, box.y_max))
        if x_max <= x_min or y_max <= y_min:
            continue
        draw.rectangle((x_min, y_min, x_max, y_max), fill=255)
    if padding > 0:
        kernel_size = max(3, (padding * 2) + 1)
        if kernel_size % 2 == 0:
            kernel_size += 1
        mask = mask.filter(ImageFilter.MaxFilter(size=kernel_size))
    return mask


def inpaint_text_regions(
    image: Image.Image,
    boxes: list[DetectionBox],
    *,
    enabled: bool,
    backend_name: str = "lama-manga",
    model_id: str = "mayocream/lama-manga",
    model_path: str | None = None,
    model_filename: str = "lama_large_512px.ckpt",
    hf_auto_download: bool = True,
    hf_token: str | None = None,
    mask_padding: int = 2,
) -> InpaintResult:
    if not enabled:
        return InpaintResult(image=image, applied=False, backend=backend_name, reason="disabled")
    if not boxes:
        return InpaintResult(image=image, applied=False, backend=backend_name, reason="no-boxes")

    mask = _build_box_mask(image.size, boxes, padding=max(0, mask_padding))

    if backend_name != "lama-manga":
        return InpaintResult(
            image=image,
            applied=False,
            backend=backend_name,
            reason=f"unsupported backend '{backend_name}'",
        )

    backend = LamaMangaInpaintBackend(
        model_id=model_id,
        model_path=model_path,
        model_filename=model_filename,
        hf_auto_download=hf_auto_download,
        hf_token=hf_token,
    )
    try:
        inpainted = backend.inpaint(image, mask)
    except Exception as exc:
        return InpaintResult(image=image, applied=False, backend=backend.name, reason=str(exc))
    return InpaintResult(image=inpainted, applied=True, backend=backend.name, reason=None)
