from __future__ import annotations

import base64
import re
from dataclasses import dataclass
from functools import lru_cache
from io import BytesIO
from pathlib import Path

from PIL import Image, ImageChops, ImageDraw, ImageFont

from app.pipeline.detection.base import DetectionBox, DetectionPolygon
from app.pipeline.postprocess.bubble_layout import (
    box_inset_rect,
    layout_rect_in_polygon,
    smooth_bubble_polygon,
)
from app.pipeline.postprocess.style_analysis import StyleHint

_FONT_CANDIDATES: tuple[str, ...] = (
    "C:/Windows/Fonts/arial.ttf",
    "C:/Windows/Fonts/segoeui.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    "/System/Library/Fonts/Supplemental/Arial.ttf",
)


@dataclass(frozen=True)
class RenderRegion:
    box: DetectionBox
    translated_text: str
    style: StyleHint | None = None
    layout_polygon: DetectionPolygon | None = None


_STYLE_PRIORITY: tuple[str, ...] = ("regular", "bold", "italic", "bolditalic")
_REGULAR_STYLE_ALIASES: frozenset[str] = frozenset({"roman", "book", "medium"})


def _font_root_dir() -> Path:
    return Path(__file__).resolve().parents[2] / "fonts"


def _parse_font_metadata(metadata_path: Path) -> list[Path]:
    text = metadata_path.read_text(encoding="utf-8")
    lines = [line.rstrip() for line in text.splitlines()]
    top_level_key: str | None = None
    entries: dict[str, str] = {}

    for line in lines:
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if not line.startswith((" ", "\t")):
            match = re.match(r"^([^:\s][^:]*):\s*$", stripped)
            if match:
                top_level_key = match.group(1)
            continue
        if top_level_key is None:
            continue
        match = re.match(r'^\s+([A-Za-z0-9 _-]+):\s*["\']?(.+?)["\']?\s*$', line)
        if not match:
            continue
        style = match.group(1).strip().lower()
        if style in _REGULAR_STYLE_ALIASES:
            style = "regular"
        filename = match.group(2).strip()
        entries[style] = filename

    ordered_files: list[str] = []
    used: set[str] = set()
    for style in _STYLE_PRIORITY:
        filename = entries.get(style)
        if filename and filename not in used:
            ordered_files.append(filename)
            used.add(filename)
    for filename in entries.values():
        if filename in used:
            continue
        ordered_files.append(filename)
        used.add(filename)

    discovered: list[Path] = []
    for filename in ordered_files:
        candidate = (metadata_path.parent / filename).resolve()
        if candidate.is_file():
            discovered.append(candidate)
    return discovered


@lru_cache(maxsize=1)
def _font_candidates() -> tuple[str, ...]:
    user_fonts: list[str] = []
    root = _font_root_dir()
    if root.is_dir():
        for metadata_path in sorted(root.rglob("metadata.yml")):
            try:
                parsed = _parse_font_metadata(metadata_path)
            except OSError:
                continue
            user_fonts.extend(str(path) for path in parsed)
    return tuple(user_fonts + list(_FONT_CANDIDATES))


def _load_font(size: int, font_path: str | None = None) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    if font_path:
        candidate = Path(font_path)
        if candidate.is_file():
            try:
                return ImageFont.truetype(str(candidate), size=size)
            except OSError:
                pass
    for candidate in _font_candidates():
        path = Path(candidate)
        if not path.is_file():
            continue
        try:
            return ImageFont.truetype(str(path), size=size)
        except OSError:
            continue
    return ImageFont.load_default()


def _usable_width(max_width: int, stroke_width: int) -> int:
    return max(1, max_width - (2 * max(0, stroke_width)))


def _wrap_chunk(
    chunk: str,
    font: ImageFont.ImageFont | ImageFont.FreeTypeFont,
    usable_width: int,
) -> list[str]:
    lines: list[str] = []
    current = ""
    for char in chunk:
        candidate = f"{current}{char}"
        if font.getlength(candidate) <= usable_width:
            current = candidate
            continue
        if current:
            lines.append(current)
        current = char
    if current:
        lines.append(current)
    return lines or [chunk]


def _wrap_text(
    text: str,
    font: ImageFont.ImageFont | ImageFont.FreeTypeFont,
    max_width: int,
    stroke_width: int = 0,
) -> list[str]:
    stripped = text.strip()
    if not stripped:
        return []

    usable_width = _usable_width(max_width, stroke_width)
    if " " not in stripped:
        return _wrap_chunk(stripped, font, usable_width)

    words = stripped.split()
    lines: list[str] = []
    current = ""
    for word in words:
        if font.getlength(word) > usable_width:
            if current:
                lines.append(current)
                current = ""
            lines.extend(_wrap_chunk(word, font, usable_width))
            continue
        candidate = word if not current else f"{current} {word}"
        if font.getlength(candidate) <= usable_width:
            current = candidate
        else:
            if current:
                lines.append(current)
            current = word
    if current:
        lines.append(current)
    return lines


def _line_height(font: ImageFont.ImageFont | ImageFont.FreeTypeFont, stroke_width: int = 0) -> int:
    bbox = font.getbbox("Ag")
    return max(1, (bbox[3] - bbox[1]) + (2 * max(0, stroke_width)))


def _line_width(
    font: ImageFont.ImageFont | ImageFont.FreeTypeFont,
    line: str,
    stroke_width: int = 0,
) -> float:
    return font.getlength(line) + (2 * max(0, stroke_width))


def _fit_text_lines(
    text: str,
    max_width: int,
    max_height: int,
    *,
    font_path: str | None = None,
    preferred_size: int | None = None,
    stroke_width: int = 0,
) -> tuple[ImageFont.ImageFont | ImageFont.FreeTypeFont, list[str]]:
    if max_width < 4 or max_height < 4:
        return ImageFont.load_default(), []

    low = 8
    high = max(8, min(max_width, max_height))
    if preferred_size is not None:
        high = max(low, min(high, preferred_size))
    best_font = _load_font(low, font_path=font_path)
    best_lines: list[str] = []

    while low <= high:
        size = (low + high) // 2
        font = _load_font(size, font_path=font_path)
        lines = _wrap_text(text, font, max_width, stroke_width=stroke_width)
        if not lines:
            high = size - 1
            continue
        total_height = _line_height(font, stroke_width=stroke_width) * len(lines)
        widest = max(_line_width(font, line, stroke_width=stroke_width) for line in lines)
        if widest <= max_width and total_height <= max_height:
            best_font = font
            best_lines = lines
            low = size + 1
        else:
            high = size - 1

    if best_lines:
        return best_font, best_lines
    fallback = _load_font(8, font_path=font_path)
    return fallback, _wrap_text(text, fallback, max_width, stroke_width=stroke_width)


def _clip_mask(
    size: tuple[int, int],
    *,
    polygon: DetectionPolygon | None,
    rect: tuple[int, int, int, int],
) -> Image.Image:
    mask = Image.new("L", size, 0)
    draw = ImageDraw.Draw(mask)
    if polygon is not None and len(polygon) >= 3:
        draw.polygon(list(polygon), fill=255)
    else:
        left, top, right, bottom = rect
        draw.rectangle((left, top, right, bottom), fill=255)
    return mask


def render_translated_image(
    image: Image.Image,
    regions: list[RenderRegion],
    *,
    background_color: tuple[int, int, int] = (255, 255, 255),
    text_color: tuple[int, int, int] = (0, 0, 0),
    inset: int = 2,
    fill_background: bool = False,
) -> Image.Image:
    del inset
    output = image.convert("RGBA")

    for region in regions:
        text = region.translated_text.strip()
        if not text:
            continue

        box = region.box
        polygon = smooth_bubble_polygon(region.layout_polygon)
        if polygon is not None and len(polygon) >= 3:
            left, top, right, bottom = layout_rect_in_polygon(box, polygon)
        else:
            left, top, right, bottom = box_inset_rect(box)
            polygon = None
        if right <= left or bottom <= top:
            continue

        style = region.style
        region_bg = style.background_color if style and style.background_color else background_color
        region_text = style.text_color if style and style.text_color else text_color
        region_font_path = style.font_path if style else None
        region_stroke = style.stroke_color if style and style.stroke_color else None
        region_stroke_width = (
            max(0, int(round(style.stroke_width_px)))
            if style and style.stroke_width_px is not None
            else 0
        )

        if fill_background:
            fill_draw = ImageDraw.Draw(output)
            if polygon is not None:
                fill_draw.polygon(list(polygon), fill=region_bg + (255,))
            else:
                fill_draw.rectangle((box.x_min, box.y_min, box.x_max, box.y_max), fill=region_bg + (255,))

        inner_width = right - left
        inner_height = bottom - top
        preferred_size = int(round(style.font_size_px)) if style and style.font_size_px is not None else None
        font, lines = _fit_text_lines(
            text,
            inner_width,
            inner_height,
            font_path=region_font_path,
            preferred_size=preferred_size,
            stroke_width=region_stroke_width,
        )
        if not lines:
            continue

        line_height = _line_height(font, stroke_width=region_stroke_width)
        block_height = line_height * len(lines)
        y = top + max(0, (inner_height - block_height) // 2)

        text_layer = Image.new("RGBA", output.size, (0, 0, 0, 0))
        text_draw = ImageDraw.Draw(text_layer)
        for line in lines:
            line_width = font.getlength(line)
            x = left + max(0, (inner_width - line_width) // 2)
            text_draw.text(
                (x, y),
                line,
                fill=region_text + (255,),
                font=font,
                stroke_width=region_stroke_width,
                stroke_fill=(region_stroke + (255,)) if region_stroke else None,
            )
            y += line_height

        clip = _clip_mask(output.size, polygon=polygon, rect=(left, top, right, bottom))
        red, green, blue, alpha = text_layer.split()
        text_layer = Image.merge("RGBA", (red, green, blue, ImageChops.multiply(alpha, clip)))
        output = Image.alpha_composite(output, text_layer)

    return output.convert("RGB")


def encode_image_png(image: Image.Image) -> tuple[str, str]:
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return "image/png", base64.b64encode(buffer.getvalue()).decode("ascii")
