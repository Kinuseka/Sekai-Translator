from __future__ import annotations

from dataclasses import dataclass

from PIL import Image


@dataclass(frozen=True)
class StyleHint:
    background_color: tuple[int, int, int] | None = None
    text_color: tuple[int, int, int] | None = None
    stroke_color: tuple[int, int, int] | None = None
    stroke_width_px: float | None = None
    font_path: str | None = None
    font_size_px: float | None = None
    direction: str | None = None
    source: str = "default"
    confidence: float | None = None


def _avg_rgb(samples: list[tuple[int, int, int]]) -> tuple[int, int, int] | None:
    if not samples:
        return None
    r = sum(pixel[0] for pixel in samples) // len(samples)
    g = sum(pixel[1] for pixel in samples) // len(samples)
    b = sum(pixel[2] for pixel in samples) // len(samples)
    return (int(r), int(g), int(b))


def _sample_border_pixels(image: Image.Image) -> list[tuple[int, int, int]]:
    width, height = image.size
    if width <= 0 or height <= 0:
        return []

    pixels = image.load()
    border: list[tuple[int, int, int]] = []
    for x in range(width):
        border.append(pixels[x, 0])
        border.append(pixels[x, height - 1])
    for y in range(1, max(1, height - 1)):
        border.append(pixels[0, y])
        border.append(pixels[width - 1, y])
    return border


def _luminance(rgb: tuple[int, int, int]) -> float:
    r, g, b = rgb
    return 0.299 * r + 0.587 * g + 0.114 * b


def analyze_region_style(crop: Image.Image) -> StyleHint:
    rgb = crop.convert("RGB")
    background = _avg_rgb(_sample_border_pixels(rgb))
    if background is None:
        return StyleHint(source="default")
    text_color = (0, 0, 0) if _luminance(background) >= 140 else (255, 255, 255)
    return StyleHint(
        background_color=background,
        text_color=text_color,
        stroke_color=(255, 255, 255) if text_color == (0, 0, 0) else (0, 0, 0),
        stroke_width_px=1.0,
        font_size_px=max(10.0, min(crop.size) * 0.45),
        direction="vertical" if crop.height > (crop.width * 1.3) else "horizontal",
        source="heuristic",
        confidence=0.35,
    )


def analyze_region_style_model(crop: Image.Image) -> StyleHint:
    rgb = crop.convert("RGB")
    gray = crop.convert("L")
    threshold = max(16, min(239, int(sum(gray.getdata()) / max(1, len(gray.getdata())))))
    text_pixels: list[tuple[int, int, int]] = []
    background_pixels: list[tuple[int, int, int]] = []
    for pixel_gray, pixel_rgb in zip(gray.getdata(), rgb.getdata()):
        if pixel_gray <= threshold:
            text_pixels.append(pixel_rgb)
        else:
            background_pixels.append(pixel_rgb)
    text_color = _avg_rgb(text_pixels) or (0, 0, 0)
    background_color = _avg_rgb(background_pixels) or _avg_rgb(_sample_border_pixels(rgb))
    if background_color is None:
        background_color = (255, 255, 255)
    luminance_gap = abs(_luminance(background_color) - _luminance(text_color))
    confidence = max(0.4, min(0.9, luminance_gap / 255.0))
    return StyleHint(
        background_color=background_color,
        text_color=text_color,
        stroke_color=(255, 255, 255) if _luminance(text_color) < 140 else (0, 0, 0),
        stroke_width_px=1.5,
        font_size_px=max(10.0, min(crop.size) * 0.48),
        direction="vertical" if crop.height > (crop.width * 1.3) else "horizontal",
        source="model",
        confidence=round(confidence, 3),
    )


def analyze_region_styles(
    crops: list[Image.Image], *, enabled: bool | None = None, mode: str | None = None
) -> list[StyleHint | None]:
    resolved_mode = mode or ("heuristic" if enabled else "off")
    if resolved_mode == "off":
        return [None for _ in crops]
    hints: list[StyleHint | None] = []
    for crop in crops:
        try:
            if resolved_mode == "model":
                hints.append(analyze_region_style_model(crop))
            else:
                hints.append(analyze_region_style(crop))
        except Exception:
            hints.append(StyleHint(source="default"))
    return hints
