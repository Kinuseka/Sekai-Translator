# Inpainting and Style Inference

This guide covers the optional post-translation visual stages added to improve translated output quality.

## Where They Sit in the Pipeline

After OCR and translation complete, the runner executes:

1. **style inference** (optional) — analyze each OCR crop
2. **inpainting** (optional) — remove original text from the full page canvas
3. **render** — draw translated text onto the (possibly inpainted) image

```
translation -> style inference -> inpaint -> render -> PNG response
```

## Style Inference

### Purpose

Guess per-region colors so rendered translation text better matches the original bubble/panel look instead of always using white background + black text.

### Controls

| Layer | Field | Values |
|-------|-------|--------|
| API/GUI request | `font_analysis_mode` | `off`, `heuristic`, `model`, or omit |
| Legacy API/GUI request | `infer_text_style` | `on` -> heuristic, `off` -> disabled, or omit |
| Server default | `SEKAI_TRANSLATOR_FONT_ANALYSIS_MODE` | `off` (default), `heuristic`, or `model` |

Resolution order in `PipelineRunner`:

1. request `font_analysis_mode`
2. legacy request `infer_text_style`
3. `model` for the `koharu_full_parity` profile
4. server `SEKAI_TRANSLATOR_FONT_ANALYSIS_MODE`

`SEKAI_TRANSLATOR_STYLE_INFERENCE_ENABLED` remains a compatibility setting but is not consulted by the current runner.

### Algorithms (current)

Implemented in `app/pipeline/postprocess/style_analysis.py`:

`heuristic` mode:

1. convert crop to RGB
2. sample pixels along the crop border (top, bottom, left, right edges)
3. average border pixels -> `background_color`
4. choose `text_color`:
   - black `(0,0,0)` when background luminance >= 140
   - white `(255,255,255)` otherwise
5. emit `source="heuristic"`, `confidence=0.35`

`model` mode currently uses pixel luminance thresholding to separate likely text and background colors. It emits `source="model"`, but it is not backed by a trained font/style model.

When disabled, each region gets `style=None` in the response. When enabled but a single crop fails, that region falls back to `source="default"`.

### API output

Each `regions[]` entry may include:

```json
"style": {
  "background_color": [245, 245, 245],
  "text_color": [0, 0, 0],
  "font_path": null,
  "source": "heuristic",
  "confidence": 0.35
}
```

`font_path` is reserved for future trained model-based style inference. `font_size_px` is a preferred maximum for render; it is not a hard typesetting size.

### Render interaction

`render_translated_image()` uses style hints per region:

- `background_color` for the fill polygon (bubble contour when present) or the OCR box
- `text_color` for drawn glyphs
- `font_path` when choosing a font (falls back to discovered user fonts / OS fonts)
- `font_size_px` as an upper bound for height-aware fit-to-bubble layout
- `stroke_width_px` / `stroke_color` in wrap and fit metrics so outlines stay inside the layout rect

Layout uses the inscribed rectangle of the smoothed bubble contour (fallback: OCR box with an 8% inset). Glyphs are composited through a polygon or rect clip so they cannot leak outside the bubble. Details: [Render and Bubble Layout](./render-and-bubble-layout.md).

## Inpainting

### Purpose

Remove original source text from the page before drawing translations, so translated text sits on a cleaned background instead of a white rectangle painted over Japanese/Chinese text.

### Controls

| Layer | Field | Notes |
|-------|-------|-------|
| API/GUI request | `enable_inpaint` | `on`, `off`, or omit |
| API/GUI request | `inpaint_mask_padding` | extra pixels around each box mask |
| Server default | `SEKAI_TRANSLATOR_INPAINT_ENABLED` | default `false` |
| Server default | `SEKAI_TRANSLATOR_INPAINT_MASK_PADDING` | default `2` |
| Server default | `SEKAI_TRANSLATOR_INPAINT_BACKEND` | default `lama-manga` |
| Server default | `SEKAI_TRANSLATOR_INPAINT_LAMA_MODEL_ID` | model identifier |
| Server default | `SEKAI_TRANSLATOR_INPAINT_LAMA_MODEL_PATH` | optional local weights path |

Resolution order mirrors style inference: request override first, then server default.

### Algorithm (current)

Implemented in `app/pipeline/postprocess/inpaint.py`:

1. if disabled -> return original image (`applied=false`, `reason="disabled"`)
2. if no boxes -> return original image (`reason="no-boxes"`)
3. build a single-channel mask (`L`) sized to the full image
4. paint available segmentation polygons, falling back to padded rectangles
5. call `LamaMangaInpaintBackend.inpaint(image, mask)`
6. try a compatible LaMa runtime, then OpenCV Telea inpainting
7. on success -> return inpainted image (`applied=true`)
8. on failure/unsupported backend -> return original image (`applied=false`, `reason=...`)

### Runtime fallback

The backend attempts these implementations in order:

1. `simple-lama-inpainting`, when installed
2. `lama-cleaner`, when installed
3. OpenCV Telea inpainting

If all implementations fail, the runner continues with the original image and records `applied=false` plus the failure reason. The GUI leaves inpainting on the server default because LaMa availability and CTD mask quality vary by environment.

### Render interaction

Background fill is controlled by request/server settings and falls back to inpaint-aware auto behavior:

| Layer | Field | Notes |
|-------|-------|-------|
| API/GUI request | `fill_background` | `on`, `off`, or omit |
| Server default | `SEKAI_TRANSLATOR_RENDER_FILL_BACKGROUND` | `true`, `false`, or omit |
| Auto fallback | — | when both are omitted, fill when inpaint did not apply |

```python
fill_background = (
    payload.params.fill_background
    if payload.params.fill_background is not None
    else settings.render_fill_background
    if settings.render_fill_background is not None
    else not inpaint_result.applied
)
rendered_image = render_translated_image(
    inpaint_result.image,
    render_regions,
    fill_background=fill_background,
)
```

- explicit `fill_background=on` -> paint `background_color` (from style hint or default white) over the bubble polygon when available, otherwise the OCR box, before text
- explicit `fill_background=off` -> draw translated text directly on the canvas
- auto (defaults omitted) -> fill when inpaint failed/disabled; skip fill when inpaint succeeded

Inpainting stays opt-in. `koharu_full_parity` enables strict mode, which fail-fasts if inpaint is requested and LaMa (or a fallback) does not apply. The GUI therefore leaves inpainting on the server default.

### Timing

`timings_ms.inpaint` is recorded only when `enable_inpaint` resolves to `true`, even if the backend falls back.

## Relationship to `inpaint_ready` Profile

These are separate concepts:

| Concept | What it controls |
|---------|------------------|
| `inpaint_ready` profile | detector backends (`anime-text-yolo` + `comic-text-detector`) and `mixed` execution mode |
| `enable_inpaint` param | whether the inpaint stage runs after translation |

Use `inpaint_ready` when you want mask-oriented text detection. Use `enable_inpaint` when you want the post-translation cleanup stage.

## GUI Exposure

The GUI Core Parameters section includes:

- **Enable inpainting** toggle
- **Inpaint mask padding** (optional integer)
- **Infer text style** toggle
- **Font analysis mode** selector
- **Fill background boxes** toggle (on/off/server default)

The GUI default profile is `koharu_full_parity`. Inpainting remains opt-in because Koharu strict mode fail-fasts if LaMa is missing. Style analysis is enabled for that profile (`font_analysis_mode=model`) so colors are inferred; render still fits `font_size_px` to the bubble instead of using it as a hard size.

The stage visualizer shows `inpaint` between `translation` and `render` when inpainting is enabled for the request.

## Related Docs

- [Pipeline Process](./pipeline-process.md)
- [Render and Bubble Layout](./render-and-bubble-layout.md)
- [API Response Reference](./api-responses.md)

## Code Locations

- orchestration: `app/pipeline/runner.py`
- inpaint module: `app/pipeline/postprocess/inpaint.py`
- style module: `app/pipeline/postprocess/style_analysis.py`
- render integration: `app/pipeline/postprocess/render_text.py`, `app/pipeline/postprocess/bubble_layout.py`
- API schema: `app/api/schemas/pipeline.py` (`enable_inpaint`, `inpaint_mask_padding`, `infer_text_style`, `fill_background`, `RegionTextStyle`)
- form parsing: `app/api/routes/translate.py`, `app/api/routes/jobs.py`
- server settings: `app/core/config.py`
