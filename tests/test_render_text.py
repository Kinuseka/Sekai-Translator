import base64
from io import BytesIO
from pathlib import Path

from PIL import Image

from app.pipeline.detection.base import DetectionBox
from app.pipeline.postprocess import render_text
from app.pipeline.postprocess.render_text import RenderRegion, encode_image_png, render_translated_image
from app.pipeline.postprocess.style_analysis import StyleHint


def _box(x_min: int, y_min: int, x_max: int, y_max: int) -> DetectionBox:
    return DetectionBox(x_min=x_min, y_min=y_min, x_max=x_max, y_max=y_max, backend="test")


def test_render_translated_image_draws_text_in_region() -> None:
    image = Image.new("RGB", (120, 80), color=(200, 200, 200))
    regions = [RenderRegion(box=_box(10, 10, 110, 70), translated_text="Hello world")]

    rendered = render_translated_image(image, regions)

    assert rendered.size == (120, 80)
    region_pixels = [rendered.getpixel((x, y)) for x in range(12, 108) for y in range(12, 68)]
    assert any(pixel != (200, 200, 200) for pixel in region_pixels)


def test_render_translated_image_skips_background_fill_by_default() -> None:
    image = Image.new("RGB", (80, 80), color=(70, 80, 90))
    regions = [RenderRegion(box=_box(10, 10, 70, 70), translated_text="Hi")]

    rendered = render_translated_image(image, regions)

    assert rendered.getpixel((12, 12)) == (70, 80, 90)


def test_render_translated_image_can_enable_background_fill() -> None:
    image = Image.new("RGB", (80, 80), color=(70, 80, 90))
    regions = [RenderRegion(box=_box(10, 10, 70, 70), translated_text="Hi")]

    rendered = render_translated_image(image, regions, fill_background=True)

    assert rendered.getpixel((12, 12)) != (70, 80, 90)


def test_render_translated_image_applies_style_override() -> None:
    image = Image.new("RGB", (80, 80), color=(200, 200, 200))
    regions = [
        RenderRegion(
            box=_box(10, 10, 70, 70),
            translated_text="Hi",
            style=StyleHint(background_color=(10, 20, 30), text_color=(255, 0, 0), source="heuristic"),
        )
    ]

    rendered = render_translated_image(image, regions)

    assert rendered.getpixel((15, 15)) == (200, 200, 200)
    region_pixels = [rendered.getpixel((x, y)) for x in range(20, 60) for y in range(20, 60)]
    assert any(pixel[0] > 200 and pixel[1] < 50 and pixel[2] < 50 for pixel in region_pixels)


def test_render_fits_style_font_size_inside_box() -> None:
    image = Image.new("RGB", (80, 80), color=(200, 200, 200))
    regions = [
        RenderRegion(
            box=_box(10, 10, 50, 36),
            translated_text="This is a long English sentence that would overflow a small bubble",
            style=StyleHint(text_color=(255, 0, 0), font_size_px=48.0, source="model"),
        )
    ]

    rendered = render_translated_image(image, regions)

    assert rendered.getpixel((8, 20)) == (200, 200, 200)
    assert rendered.getpixel((52, 20)) == (200, 200, 200)
    assert rendered.getpixel((30, 8)) == (200, 200, 200)
    assert rendered.getpixel((30, 38)) == (200, 200, 200)
    inside = [rendered.getpixel((x, y)) for x in range(14, 46) for y in range(14, 32)]
    assert any(pixel[0] > 200 and pixel[1] < 80 and pixel[2] < 80 for pixel in inside)


def test_render_fill_and_text_stay_inside_bubble_polygon() -> None:
    image = Image.new("RGB", (80, 80), color=(0, 0, 0))
    diamond = ((40, 10), (70, 40), (40, 70), (10, 40))
    regions = [
        RenderRegion(
            box=_box(10, 10, 70, 70),
            translated_text="Hi",
            style=StyleHint(
                background_color=(255, 255, 255),
                text_color=(255, 0, 0),
                source="model",
            ),
            layout_polygon=diamond,
        )
    ]

    rendered = render_translated_image(image, regions, fill_background=True)

    assert rendered.getpixel((10, 10)) == (0, 0, 0)
    assert rendered.getpixel((69, 10)) == (0, 0, 0)
    assert rendered.getpixel((10, 69)) == (0, 0, 0)
    assert rendered.getpixel((69, 69)) == (0, 0, 0)
    center = rendered.getpixel((40, 40))
    assert center != (0, 0, 0)


def test_encode_image_png_returns_base64_payload() -> None:
    image = Image.new("RGB", (8, 8), color=(255, 0, 0))

    mime_type, base64_data = encode_image_png(image)

    assert mime_type == "image/png"
    decoded = base64.b64decode(base64_data)
    roundtrip = Image.open(BytesIO(decoded))
    assert roundtrip.size == (8, 8)


def test_parse_font_metadata_returns_style_priority_files(tmp_path: Path) -> None:
    fonts_dir = tmp_path / "WildWords"
    fonts_dir.mkdir()
    metadata = fonts_dir / "metadata.yml"
    metadata.write_text(
        "\n".join(
            (
                "WildWords:",
                '  Italic: "CC Wild Words Italic.ttf"',
                '  Regular: "CC Wild Words Roman.ttf"',
                '  BoldItalic: "CC Wild Words Bold Italic.ttf"',
            )
        ),
        encoding="utf-8",
    )
    regular = fonts_dir / "CC Wild Words Roman.ttf"
    italic = fonts_dir / "CC Wild Words Italic.ttf"
    bold_italic = fonts_dir / "CC Wild Words Bold Italic.ttf"
    regular.write_bytes(b"")
    italic.write_bytes(b"")
    bold_italic.write_bytes(b"")

    parsed = render_text._parse_font_metadata(metadata)

    assert parsed == [regular.resolve(), italic.resolve(), bold_italic.resolve()]


def test_parse_font_metadata_remaps_roman_book_medium_to_regular(tmp_path: Path) -> None:
    fonts_dir = tmp_path / "AliasFont"
    fonts_dir.mkdir()
    metadata = fonts_dir / "metadata.yml"
    metadata.write_text(
        "\n".join(
            (
                "AliasFont:",
                '  Roman: "Alias-Roman.ttf"',
                '  Book: "Alias-Book.ttf"',
                '  Medium: "Alias-Medium.ttf"',
                '  Italic: "Alias-Italic.ttf"',
            )
        ),
        encoding="utf-8",
    )
    roman = fonts_dir / "Alias-Roman.ttf"
    book = fonts_dir / "Alias-Book.ttf"
    medium = fonts_dir / "Alias-Medium.ttf"
    italic = fonts_dir / "Alias-Italic.ttf"
    roman.write_bytes(b"")
    book.write_bytes(b"")
    medium.write_bytes(b"")
    italic.write_bytes(b"")

    parsed = render_text._parse_font_metadata(metadata)

    assert parsed == [medium.resolve(), italic.resolve()]


def test_font_candidates_discovers_user_font_metadata(tmp_path: Path, monkeypatch) -> None:
    app_fonts = tmp_path / "fonts" / "MyFont"
    app_fonts.mkdir(parents=True)
    metadata = app_fonts / "metadata.yml"
    metadata.write_text(
        "\n".join(
            (
                "MyFont:",
                '  Regular: "MyFont-Regular.ttf"',
            )
        ),
        encoding="utf-8",
    )
    font_file = app_fonts / "MyFont-Regular.ttf"
    font_file.write_bytes(b"")

    render_text._font_candidates.cache_clear()
    monkeypatch.setattr(render_text, "_font_root_dir", lambda: tmp_path / "fonts")
    candidates = render_text._font_candidates()
    render_text._font_candidates.cache_clear()

    assert str(font_file.resolve()) in candidates
