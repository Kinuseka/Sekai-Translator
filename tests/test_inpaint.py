from PIL import Image

from app.pipeline.detection.base import DetectionBox
from app.pipeline.postprocess.inpaint import LamaMangaInpaintBackend, _build_box_mask, inpaint_text_regions


def _box() -> DetectionBox:
    return DetectionBox(x_min=2, y_min=2, x_max=14, y_max=14, backend="test")


def test_inpaint_text_regions_disabled_returns_original() -> None:
    image = Image.new("RGB", (20, 20), color=(120, 120, 120))
    result = inpaint_text_regions(image, [_box()], enabled=False)

    assert result.applied is False
    assert result.reason == "disabled"
    assert result.image is image


def test_inpaint_text_regions_unsupported_backend_returns_original() -> None:
    image = Image.new("RGB", (20, 20), color=(120, 120, 120))
    result = inpaint_text_regions(image, [_box()], enabled=True, backend_name="unknown-backend")

    assert result.applied is False
    assert "unsupported backend" in (result.reason or "")
    assert result.image is image


def test_inpaint_text_regions_uses_lama_backend_when_available(monkeypatch) -> None:
    image = Image.new("RGB", (20, 20), color=(120, 120, 120))
    expected = Image.new("RGB", (20, 20), color=(1, 2, 3))

    def fake_inpaint(self, _image, _mask):  # type: ignore[no-untyped-def]
        return expected

    monkeypatch.setattr(LamaMangaInpaintBackend, "inpaint", fake_inpaint)
    result = inpaint_text_regions(image, [_box()], enabled=True)

    assert result.applied is True
    assert result.reason is None
    assert result.backend == "lama-manga"
    assert result.image is expected


def test_build_box_mask_uses_polygon_when_available() -> None:
    box = DetectionBox(
        x_min=2,
        y_min=2,
        x_max=8,
        y_max=8,
        backend="speech-bubble-segmentation",
        role="bubble",
        segmentation=((1, 1), (1, 8), (8, 1)),
    )
    mask = _build_box_mask((10, 10), [box], padding=0)

    # Point inside the triangle but outside rectangle corner coverage checks polygon draw.
    assert mask.getpixel((2, 2)) == 255
    # Bottom-right corner should remain empty for triangular mask.
    assert mask.getpixel((8, 8)) == 0


def test_build_box_mask_falls_back_to_rectangle_without_segmentation() -> None:
    box = DetectionBox(x_min=2, y_min=2, x_max=8, y_max=8, backend="comic-text-bubble-detector", role="bubble")
    mask = _build_box_mask((10, 10), [box], padding=0)
    assert mask.getpixel((8, 8)) == 255
