# Pipeline Process

Maps the runtime flow from request intake to translated PNG. Profile merge rules: [Profiles and Detector Execution Modes](./profiles-and-detector-execution-modes.md). Visual stages: [Inpainting and Style Inference](./inpainting-and-style-inference.md) and [Render and Bubble Layout](./render-and-bubble-layout.md). Payload shapes: [API Response Reference](./api-responses.md).

## 1) Runtime Entry Points

The app initializes shared services once at startup (`create_app()`):

- `Settings` from environment and `.env`
- One `PipelineRunner` instance
- One in-memory `JobStore`

Request paths that execute the pipeline:

- `POST /v1/translate`: immediate translation response
- `POST /v1/jobs`: creates a job record, runs the same pipeline, stores result
- `POST /v1/jobs/{job_id}/retry`: re-runs using the original image with merged retry overrides

Support paths:

- `GET /v1/jobs/{job_id}`: one job status/result
- `GET /v1/history`: recent jobs from the in-memory store
- `GET /v1/admin/profiles`: profile registry payload
- `GET /v1/admin/models`: supported detector backends
- `GET /gui`: form that posts to `/v1/translate`

## 2) Request Parsing -> Pipeline Payload

`/v1/translate` and `/v1/jobs` build a `TranslateRequest` from multipart form input.

Normalization before the runner:

- `detector_backends`: comma-separated string -> list (or `None`)
- `detector_execution_mode`: `single` or `mixed`, else `None`
- `source_language`: `auto|japanese|chinese|korean` (default `auto`)
- `destination_language`: `english|spanish|filipino` (default `english`)
- `multi_suggest`: `0|2|3|4` (default `0`)
- `reading_order`: `auto|rtl|ltr` (default `auto`; GUI sends `RTL`)
- `enable_inpaint` / `infer_text_style` / `fill_background` / `parity_strict_mode`: optional `on|off`
- `font_analysis_mode`, `mask_contract_mode`, `contour_contract_mode`: optional strings
- `ctd_mask_mode`: `refine` or `koharu_threshold_dilate` (GUI default is Koharu-style)

Payload fields: `profile`, optional backend/mode overrides, `params`.

API omit-profile default is `fast_translate`. The GUI submits `koharu_full_parity`.

## 3) Profile Resolution and Detector Selection

Inside `PipelineRunner.run()`:

1. `resolve_profile(profile_name, detector_backends, detector_execution_mode)`
2. Validate profile and backends
3. Resolve final backend list + execution mode
4. Instantiate detectors via `build_detectors(backends, settings)`

Current registry:

- `fast_translate`: `["anime-text-yolo"]`, `single`
- `bubble_aware`: anime + comic-text-bubble, `mixed`
- `inpaint_ready`: anime + comic-text-detector, `mixed`
- `layout_aware`: anime + PP-DocLayoutV3, `mixed`
- `full_layered`: all five backends, `mixed`
- `koharu_hybrid` / `koharu_full_parity`: bubble text + CTD + speech-bubble-seg, `mixed` staged

Validation:

- unknown profile or backend -> `ValidationError(stage="profile")`
- empty backend list rejected
- `single` mode requires exactly one backend
- incompatible-pair validation exists; `INCOMPATIBLE_PAIRS` is currently empty

`koharu_full_parity` also resolves (unless the request overrides): `parity_strict_mode=true`, `mask_contract_mode=koharu_parity`, `contour_contract_mode=required_when_mask_present`, `font_analysis_mode=model`.

## 4) End-to-End Pipeline Stages

```
decode -> detection -> slice -> OCR -> translation -> style inference -> inpaint (optional) -> render
```

| Stage | Timing key | Notes |
|-------|------------|--------|
| decode | `decode` | PIL RGB load |
| detection | `detection` | Profile backends, OCR boxes, bubble/mask/layout context |
| slice | `slice` | Crops with `crop_padding` (default 4) |
| OCR | `ocr` | `manga-ocr` per crop |
| translation | `translation` | One batched OpenAI JSON call |
| style inference | `style_analysis` | Colors + preferred font-size cap |
| inpaint | `inpaint` | Only when `enable_inpaint` is true |
| render | `render` | Fit text inside bubble polygon, PNG encode |

### Stage A: Decode

`decode_image(image_bytes)` opens with PIL and converts to RGB. Failure raises `SliceError(stage="slice", message="Invalid image payload.")`.

### Stage B: Detection

#### B1. Detector execution

- `single`: run the one backend; OCR from `text` / `text_line` boxes; keep bubble/mask context.
- `mixed`: run selected backends, then role-split (see profiles guide).
- Koharu staged path (`koharu_hybrid`, `koharu_full_parity`, strict parity, or Koharu mask contract): comic-bubble text first, anime only if that finds nothing, then CTD masks clipped to text blocks, then speech-bubble segmentation.

Detector exceptions become `DetectionError(stage="detection", message="Detector '<name>' failed.")`.

#### B2. Mixed-mode roles

| Role | Use |
|------|-----|
| `text` | OCR candidates |
| CTD `text_block` | OCR fallback |
| `bubble`, `layout`, `text_mask`, `text_line` | grouping, order, inpaint, render layout |

OCR source priority:

- normal mixed: anime text -> comic-bubble text -> other text / CTD blocks
- Koharu: comic-bubble text -> anime text -> other text / CTD blocks

Masks, bubbles, and layout boxes are never promoted to OCR merely because text detection failed. If no valid OCR region remains, the runner raises `DetectionError`; it does **not** OCR the full page (there is no full-image fallback box).

After OCR boxes are chosen:

- group text by overlapping bubbles
- sort by panels when layout regions exist
- optionally tighten boxes to overlapping `text_line` detections

#### B3. Reading order

`resolve_reading_order(reading_order, source_language)`:

- explicit `rtl` or `ltr` if requested
- `auto` -> `rtl` only for source `japanese|chinese|korean`; otherwise `ltr`

The GUI therefore defaults to explicit RTL while source language stays `AUTO`.

`sort_boxes_reading_order` is row-major: cluster by vertical overlap, rows top-to-bottom, then RTL or LTR within each row.

### Stage C: Slice (Crop)

`crop_regions(image, boxes, padding)` clamps boxes to the image, drops degenerates, and crops with padding. Output is ordered `(DetectionBox, cropped_image)` pairs.

### Stage D: OCR

`MangaOCREngine.recognize(crop_images)` runs `manga_ocr` per crop and strips text. Failures: `OCRError(stage="ocr")`. In Koharu strict mode, an empty crop list is also an OCR error.

### Stage E: Translation

One batched `OpenAITranslationClient.translate(...)` for all OCR strings. Request params can override API key / base URL / model.

1. Try OpenAI Responses API
2. Fall back to Chat Completions

Parser requires valid JSON, every index exactly once, count match, and exactly N suggestions when `multi_suggest > 0`. Failures: `TranslationError(stage="translation")`. Token usage is copied when the provider returns it.

### Stage F: Style Inference

Runs after translation. Resolution: request `font_analysis_mode`, else legacy `infer_text_style`, else `model` for `koharu_full_parity`, else server `SEKAI_TRANSLATOR_FONT_ANALYSIS_MODE` (default `off`).

Hints include colors, stroke, optional `font_path`, and `font_size_px` (a **preferred maximum** for render, not a hard size). See the inpaint/style guide.

### Stage G: Inpaint (Optional)

Request `enable_inpaint` / `inpaint_mask_padding`, else server defaults (enabled default is `false`). Builds a mask from text-mask polygons (Koharu contract: text masks only), then LaMa with OpenCV Telea fallback. `timings_ms.inpaint` is emitted only when inpaint is enabled.

Koharu strict mode fail-fasts if inpaint is enabled and does not apply. Leave it off unless LaMa is available.

### Stage H: Render

The runner attaches the best overlapping `bubble_contour` as `RenderRegion.layout_polygon`. Render then:

1. Smooths the polygon
2. Computes an inscribed layout rect (8% inset fallback if no polygon)
3. Height-fits font size using `style.font_size_px` as a cap
4. Fills the bubble polygon (or OCR box) when `fill_background` is on / auto-on because inpaint did not apply
5. Composites glyphs through a polygon/rect clip

PNG is returned as `translated_image`. Failures: `RenderError(stage="render")`. Details: [Render and Bubble Layout](./render-and-bubble-layout.md).

## 5) Response Assembly

`TranslateResponse` includes `request_id`, `profile_used`, `models_used`, `timings_ms`, `regions[]` (bbox, source/translated text, suggestions, backend, optional `style`, `bubble_contour`, `text_mask_contour`), `bubble_regions`, `text_type_regions`, `translated_image`, optional `token_usage`.

## 6) Detector Backend Implementations

`build_detectors`:

- `anime-text-yolo`: Ultralytics `.pt` or HF `.safetensors` state dict
- `comic-text-bubble-detector`: transformers detector; labels map to bubble vs text
- `comic-text-detector`: YOLO blocks plus classical CV masks/lines (Koharu clip/refine)
- `PP-DocLayoutV3`: transformers detector, `layout` role
- `speech-bubble-segmentation`: Ultralytics segment polygons (`bubble` role)
- unknown name -> `StubDetector` (raises at runtime)

Polygons from speech-bubble-seg and CTD masks are close + `approxPolyDP` cleaned before they reach overlay, inpaint, and render.

## 7) Jobs vs Translate

`/v1/translate` runs the pipeline and returns `TranslateResponse`.

`/v1/jobs`:

1. create `pending` job with request + image bytes
2. set `running`
3. same `PipelineRunner.run`
4. `completed` with response or `failed` with serialized error
5. return `JobResponse`

Retry loads the stored image, merges overrides, and creates a new job. Execution is synchronous in the request thread. Storage is in-memory (lost on process restart).

## 8) Errors

`PipelineError` payload: `stage`, `message`, `details`. Uncaught `PipelineError` -> HTTP 400. Typical stages: `profile`, `detection`, `ocr`, `translation`, `inpaint`, `render`.

Koharu fail-fast examples: no OCR text, missing required text/bubble masks, inpaint enabled but not applied.

## 9) Debug Checklist

1. `profile_used` / `models_used`
2. `timings_ms` outliers (`inpaint` only if enabled)
3. GUI overlay: OCR box vs `bubble_contour` vs `text_mask_contour`
4. Reading order: rows top-to-bottom, RTL/LTR within row
5. `source_text` then translation contract (`multi_suggest`, languages)
6. `regions[].style.font_size_px` is a cap; leaks mean missing polygon or fit/clip regression
7. Original glyphs showing through: inpaint off or fallback; auto fill uses the bubble polygon

## 10) GUI first-load defaults

- Profile: `koharu_full_parity`
- Reading order: explicit `RTL`
- Source `AUTO`, destination English
- CTD mask mode: `koharu_threshold_dilate`
- Inpaint / fill / parity toggles omitted (server or profile resolution)
- Per-backend confidence/IoU blank

## Code

- orchestration: `app/pipeline/runner.py`
- profile resolution: `app/pipeline/profiles.py`
- detectors: `app/pipeline/detection/factory.py`
- reading order: `app/pipeline/preprocess/reading_order.py`
- render: `app/pipeline/postprocess/render_text.py`, `app/pipeline/postprocess/bubble_layout.py`
- errors: `app/core/errors.py`
- GUI default: `app/gui/routes.py` (`DEFAULT_GUI_PROFILE`)
