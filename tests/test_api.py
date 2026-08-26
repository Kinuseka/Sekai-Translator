import base64
from html.parser import HTMLParser
from io import BytesIO
from uuid import uuid4

from fastapi.testclient import TestClient
from PIL import Image

from app.api.schemas.pipeline import BBox, RegionResult, TranslatedImageOutput, TranslateResponse
from app.main import create_app


class _GuiDefaultsParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.current_select: str | None = None
        self.selected_options: dict[str, str] = {}
        self.detector_override_inputs: list[dict[str, str | None]] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attributes = dict(attrs)
        if tag == "select":
            self.current_select = attributes.get("name")
        elif tag == "option" and self.current_select and "selected" in attributes:
            value = attributes.get("value")
            if value is not None:
                self.selected_options[self.current_select] = value
        elif tag == "input":
            classes = (attributes.get("class") or "").split()
            if {"backend-confidence-override", "backend-iou-override"}.intersection(classes):
                self.detector_override_inputs.append(attributes)

    def handle_endtag(self, tag: str) -> None:
        if tag == "select":
            self.current_select = None


def make_test_image_bytes() -> bytes:
    image = Image.new("RGB", (64, 64), color=(255, 255, 255))
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def test_gui_uses_accuracy_first_defaults() -> None:
    client = TestClient(create_app())

    response = client.get("/gui")

    assert response.status_code == 200
    parser = _GuiDefaultsParser()
    parser.feed(response.text)
    assert parser.selected_options["profile"] == "koharu_full_parity"
    assert parser.selected_options["reading_order"] == "RTL"
    assert len(parser.detector_override_inputs) == 10
    assert all("value" not in attributes for attributes in parser.detector_override_inputs)


def mock_translate_response(profile: str) -> TranslateResponse:
    return TranslateResponse(
        request_id=str(uuid4()),
        profile_used=profile,
        models_used=["anime-text-yolo"],
        timings_ms={
            "decode": 1.0,
            "detection": 2.0,
            "slice": 1.0,
            "ocr": 3.0,
            "translation": 4.0,
            "render": 1.5,
        },
        regions=[
            RegionResult(
                bbox=BBox(x_min=0, y_min=0, x_max=64, y_max=64),
                source_text="こんにちは",
                translated_text="Hello",
                backend="anime-text-yolo",
            )
        ],
        translated_image=TranslatedImageOutput(
            mime_type="image/png",
            base64_data=base64.b64encode(make_test_image_bytes()).decode("ascii"),
            width=64,
            height=64,
        ),
    )


def test_translate_endpoint() -> None:
    app = create_app()
    captured: dict[str, object] = {}

    def fake_run(image_bytes, payload):  # type: ignore[no-untyped-def]
        captured["execution_mode"] = payload.detector_execution_mode
        captured["ctd_mask_mode"] = payload.params.ctd_mask_mode
        captured["ctd_block_imgsz"] = payload.params.ctd_block_imgsz
        captured["ctd_mask_merge_binary_thresh"] = payload.params.ctd_mask_merge_binary_thresh
        captured["enable_inpaint"] = payload.params.enable_inpaint
        captured["infer_text_style"] = payload.params.infer_text_style
        captured["font_analysis_mode"] = payload.params.font_analysis_mode
        captured["fill_background"] = payload.params.fill_background
        captured["detector_confidence_overrides"] = payload.params.detector_confidence_overrides
        captured["detector_iou_overrides"] = payload.params.detector_iou_overrides
        captured["anime_containment_skip_enabled"] = payload.params.anime_containment_skip_enabled
        captured["anime_containment_skip_threshold"] = payload.params.anime_containment_skip_threshold
        captured["parity_strict_mode"] = payload.params.parity_strict_mode
        captured["mask_contract_mode"] = payload.params.mask_contract_mode
        captured["contour_contract_mode"] = payload.params.contour_contract_mode
        return mock_translate_response(payload.profile)

    app.state.pipeline_runner.run = fake_run  # type: ignore[assignment]
    client = TestClient(app)
    image_bytes = make_test_image_bytes()

    response = client.post(
        "/v1/translate",
        files={"file": ("sample.png", image_bytes, "image/png")},
        data={
            "profile": "fast_translate",
            "detector_execution_mode": "mixed",
            "enable_inpaint": "on",
            "ctd_mask_mode": "koharu_threshold_dilate",
            "ctd_block_imgsz": "1792",
            "ctd_mask_merge_binary_thresh": "52",
            "infer_text_style": "off",
            "font_analysis_mode": "model",
            "fill_background": "on",
            "detector_confidence_overrides": '{"anime-text-yolo": 0.35, "comic-text-detector": 0.45}',
            "detector_iou_overrides": '{"anime-text-yolo": 0.6}',
            "anime_containment_skip_enabled": "off",
            "anime_containment_skip_threshold": "0.9",
            "parity_strict_mode": "on",
            "mask_contract_mode": "koharu_parity",
            "contour_contract_mode": "required_when_mask_present",
        },
    )
    assert response.status_code == 200
    assert captured["execution_mode"] == "mixed"
    assert captured["ctd_mask_mode"] == "koharu_threshold_dilate"
    assert captured["ctd_block_imgsz"] == 1792
    assert captured["ctd_mask_merge_binary_thresh"] == 52
    assert captured["enable_inpaint"] is True
    assert captured["infer_text_style"] is False
    assert captured["font_analysis_mode"] == "model"
    assert captured["fill_background"] is True
    assert captured["detector_confidence_overrides"] == {"anime-text-yolo": 0.35, "comic-text-detector": 0.45}
    assert captured["detector_iou_overrides"] == {"anime-text-yolo": 0.6}
    assert captured["anime_containment_skip_enabled"] is False
    assert captured["anime_containment_skip_threshold"] == 0.9
    assert captured["parity_strict_mode"] is True
    assert captured["mask_contract_mode"] == "koharu_parity"
    assert captured["contour_contract_mode"] == "required_when_mask_present"
    payload = response.json()
    assert payload["profile_used"] == "fast_translate"
    assert "models_used" in payload
    assert "regions" in payload
    assert "translated_image" in payload
    assert payload["translated_image"]["mime_type"] == "image/png"
    assert payload["translated_image"]["width"] == 64


def test_job_lifecycle_and_history() -> None:
    app = create_app()
    captured: dict[str, object] = {}

    def fake_run(image_bytes, payload):  # type: ignore[no-untyped-def]
        captured["execution_mode"] = payload.detector_execution_mode
        captured["ctd_mask_mode"] = payload.params.ctd_mask_mode
        captured["ctd_block_imgsz"] = payload.params.ctd_block_imgsz
        captured["ctd_mask_merge_binary_thresh"] = payload.params.ctd_mask_merge_binary_thresh
        captured["inpaint_padding"] = payload.params.inpaint_mask_padding
        captured["detector_confidence_overrides"] = payload.params.detector_confidence_overrides
        captured["detector_iou_overrides"] = payload.params.detector_iou_overrides
        captured["anime_containment_skip_enabled"] = payload.params.anime_containment_skip_enabled
        captured["anime_containment_skip_threshold"] = payload.params.anime_containment_skip_threshold
        return mock_translate_response(payload.profile)

    app.state.pipeline_runner.run = fake_run  # type: ignore[assignment]
    client = TestClient(app)
    image_bytes = make_test_image_bytes()

    create_response = client.post(
        "/v1/jobs",
        files={"file": ("sample.png", image_bytes, "image/png")},
        data={
            "profile": "fast_translate",
            "detector_execution_mode": "single",
            "ctd_mask_mode": "koharu_threshold_dilate",
            "ctd_block_imgsz": "1600",
            "ctd_mask_merge_binary_thresh": "33",
            "inpaint_mask_padding": "5",
            "detector_confidence_overrides": '{"speech-bubble-segmentation": 0.3}',
            "detector_iou_overrides": '{"speech-bubble-segmentation": 0.4}',
            "anime_containment_skip_enabled": "on",
            "anime_containment_skip_threshold": "0.8",
        },
    )
    assert create_response.status_code == 200
    assert captured["execution_mode"] == "single"
    assert captured["ctd_mask_mode"] == "koharu_threshold_dilate"
    assert captured["ctd_block_imgsz"] == 1600
    assert captured["ctd_mask_merge_binary_thresh"] == 33
    assert captured["inpaint_padding"] == 5
    assert captured["detector_confidence_overrides"] == {"speech-bubble-segmentation": 0.3}
    assert captured["detector_iou_overrides"] == {"speech-bubble-segmentation": 0.4}
    assert captured["anime_containment_skip_enabled"] is True
    assert captured["anime_containment_skip_threshold"] == 0.8
    job_id = create_response.json()["job_id"]

    status_response = client.get(f"/v1/jobs/{job_id}")
    assert status_response.status_code == 200
    job_payload = status_response.json()
    assert job_payload["result"]["response"]["translated_image"]["mime_type"] == "image/png"

    history_response = client.get("/v1/history")
    assert history_response.status_code == 200
    assert any(item["job_id"] == job_id for item in history_response.json())


def test_translate_endpoint_streams_progress_and_result() -> None:
    app = create_app()
    captured: dict[str, object] = {}

    def fake_run(image_bytes, payload, progress_callback=None):  # type: ignore[no-untyped-def]
        captured["ctd_mask_mode"] = payload.params.ctd_mask_mode
        if progress_callback is not None:
            progress_callback(
                {
                    "type": "stage",
                    "stage": "decode",
                    "status": "completed",
                    "timing_ms": 1.0,
                    "timings_ms": {"decode": 1.0},
                }
            )
            progress_callback(
                {
                    "type": "stage",
                    "stage": "detection",
                    "status": "completed",
                    "timing_ms": 2.0,
                    "timings_ms": {"decode": 1.0, "detection": 2.0},
                }
            )
        return mock_translate_response(payload.profile)

    app.state.pipeline_runner.run = fake_run  # type: ignore[assignment]
    client = TestClient(app)
    image_bytes = make_test_image_bytes()

    with client.stream(
        "POST",
        "/v1/translate",
        files={"file": ("sample.png", image_bytes, "image/png")},
        data={"profile": "fast_translate", "stream": "true"},
    ) as response:
        assert response.status_code == 200
        assert response.headers["content-type"].startswith("text/event-stream")
        body = response.read().decode("utf-8")

    assert "event: progress" in body
    assert '"stage": "decode"' in body
    assert "event: result" in body
    assert '"profile_used": "fast_translate"' in body
    assert "event: done" in body
    assert captured["ctd_mask_mode"] == "koharu_threshold_dilate"
