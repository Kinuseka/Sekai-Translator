from PIL import Image, ImageDraw

from app.pipeline.postprocess.style_analysis import analyze_region_styles


def test_style_analysis_returns_none_when_disabled() -> None:
    crop = Image.new("RGB", (24, 24), color=(255, 255, 255))
    styles = analyze_region_styles([crop], enabled=False)
    assert styles == [None]


def test_style_analysis_uses_heuristic_for_enabled_mode() -> None:
    crop = Image.new("RGB", (32, 32), color=(240, 240, 240))
    draw = ImageDraw.Draw(crop)
    draw.rectangle((8, 8, 23, 23), fill=(20, 20, 20))

    styles = analyze_region_styles([crop], enabled=True)
    style = styles[0]

    assert style is not None
    assert style.source == "heuristic"
    assert style.background_color is not None
    assert style.text_color == (0, 0, 0)


def test_style_analysis_model_mode_uses_model_source() -> None:
    crop = Image.new("RGB", (24, 48), color=(230, 230, 230))
    draw = ImageDraw.Draw(crop)
    draw.rectangle((6, 8, 18, 40), fill=(25, 25, 25))

    styles = analyze_region_styles([crop], mode="model")
    style = styles[0]

    assert style is not None
    assert style.source == "model"
    assert style.background_color is not None
    assert style.text_color is not None
    assert style.direction in {"horizontal", "vertical"}
