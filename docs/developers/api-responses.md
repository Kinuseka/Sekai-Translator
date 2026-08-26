# API Response Reference

Success and error payload shapes for `/v1/translate` and job endpoints. Form fields are parsed in `app/api/routes/translate.py`. Schema: `app/api/schemas/pipeline.py`.

## Request defaults

| Field | API omit default | GUI first-load |
|-------|------------------|----------------|
| `profile` | `fast_translate` | `koharu_full_parity` |
| `detector_backends` | profile defaults | profile defaults (checkboxes synced from the profile) |
| `detector_execution_mode` | profile mode | profile default (`mixed` for Koharu) |
| `reading_order` | `auto` | `RTL` |
| `source_language` | `auto` | `AUTO` |
| `destination_language` | `english` | English |
| `ctd_mask_mode` | `koharu_threshold_dilate` | `koharu_threshold_dilate` |
| `enable_inpaint` | server (`false`) | omit (server default) |
| `font_analysis_mode` | server (`off`), except `koharu_full_parity` resolves to `model` | omit |

Empty GUI per-backend confidence/IoU fields are not sent; the runner uses canonical backend defaults.

## Success: `TranslateResponse`

```json
{
  "request_id": "...",
  "profile_used": "koharu_full_parity",
  "models_used": ["comic-text-bubble-detector", "comic-text-detector", "speech-bubble-segmentation"],
  "timings_ms": {
    "decode": 1.0,
    "detection": 2.0,
    "slice": 1.0,
    "ocr": 3.0,
    "translation": 4.0,
    "style_analysis": 1.0,
    "render": 1.5
  },
  "regions": [
    {
      "bbox": { "x_min": 0, "y_min": 0, "x_max": 64, "y_max": 64 },
      "text_mask_contour": [{ "x": 0, "y": 0 }],
      "bubble_contour": [{ "x": 0, "y": 0 }],
      "source_text": "こんにちは",
      "translated_text": "Hello",
      "translation_suggestions": null,
      "backend": "comic-text-bubble-detector",
      "text_type": "text_bubble",
      "style": {
        "background_color": [245, 245, 245],
        "text_color": [0, 0, 0],
        "stroke_color": [255, 255, 255],
        "stroke_width_px": 1.5,
        "font_path": null,
        "font_size_px": 22.0,
        "direction": "horizontal",
        "source": "model",
        "confidence": 0.6
      }
    }
  ],
  "bubble_regions": [],
  "text_type_regions": [],
  "translated_image": {
    "mime_type": "image/png",
    "base64_data": "...",
    "width": 64,
    "height": 64
  },
  "token_usage": null
}
```

Notes:

- `timings_ms.inpaint` is present only when `enable_inpaint` resolved to true.
- `style.font_size_px` is a preferred maximum. Render fits text to the bubble; see [Render and Bubble Layout](./render-and-bubble-layout.md).
- `bubble_contour` is the polygon used for layout when present. `text_mask_contour` is inpaint/API overlay geometry.
- `translated_image` is the composited PNG the GUI shows as **Translated Output**.

## Error: `PipelineError`

HTTP 400:

```json
{
  "stage": "detection",
  "message": "Detection produced no OCR regions.",
  "details": {}
}
```

Jobs store the same object on `result.error`.

## Related

- [Pipeline Process](./pipeline-process.md)
- [Profiles and Detector Execution Modes](./profiles-and-detector-execution-modes.md)
- [Inpainting and Style Inference](./inpainting-and-style-inference.md)
