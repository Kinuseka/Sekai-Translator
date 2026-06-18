import logging

from PIL import Image

logger = logging.getLogger(__name__)


class MangaOCREngine:
    def __init__(self) -> None:
        self.engine = None
        self.init_error: str | None = None
        try:
            from manga_ocr import MangaOcr  # type: ignore

            self.engine = MangaOcr()
        except Exception as exc:  # pragma: no cover - runtime optional dependency
            self.init_error = str(exc)
            logger.warning("manga-ocr unavailable: %s", exc)

    def recognize(self, crops: list[Image.Image]) -> list[str]:
        if not crops:
            return []

        if self.engine is None:
            raise RuntimeError(f"manga-ocr is unavailable: {self.init_error or 'unknown initialization error'}")

        texts: list[str] = []
        for crop in crops:
            text = self.engine(crop)
            texts.append(text.strip())
        return texts
