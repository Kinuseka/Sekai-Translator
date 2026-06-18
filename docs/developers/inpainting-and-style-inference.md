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
| API/GUI request | `infer_text_style` | `on`, `off`, or omit |
| Server default | `SEKAI_TRANSLATOR_STYLE_INFERENCE_ENABLED` | `true` / `false` (default `false`) |

Resolution order in `PipelineRunner`:

```python
style_enabled = payload.params.infer_text_style or settings.style_inference_enabled
```

If the request omits the flag (`None`), the server setting is used.

### Algorithm (current)

Implemented in `app/pipeline/postprocess/style_analysis.py`:

1. convert crop to RGB
2. sample pixels along the crop border (top, bottom, left, right edges)
3. average border pixels -> `background_color`
4. choose `text_color`:
   - black `(0,0,0)` when background luminance >= 140
   - white `(255,255,255)` otherwise
5. emit `source="heuristic"`, `confidence=0.35`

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

`font_path` is reserved for future model-based style inference (`source="model"`). Today only heuristic inference is implemented.

### Render interaction

`render_translated_image()` uses style hints per region:

- `background_color` for the fill rectangle (when background fill is active)
- `text_color` for drawn glyphs
- `font_path` when choosing a font (falls back to discovered user fonts / OS fonts)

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
4. for each detection box, paint a white rectangle on the mask (with `mask_padding`)
5. call `LamaMangaInpaintBackend.inpaint(image, mask)`
6. on success -> return inpainted image (`applied=true`)
7. on failure/unsupported backend -> return original image (`applied=false`, `reason=...`)

### Current runtime limitation

`LamaMangaInpaintBackend` is an integration stub. It raises at call time with:

> lama-manga backend is unavailable in this runtime. Install/integrate a lama-manga provider first.

The runner catches this and **does not fail the pipeline**. It continues with the original image. That means:

- you can enable inpaint in API/GUI today to exercise the stage wiring and timing
- visual output will still use render-time background fill until a real backend is integrated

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

- explicit `fill_background=on` -> paint `background_color` (from style hint or default white) over each box before text
- explicit `fill_background=off` -> draw translated text directly on the canvas
- auto (defaults omitted) -> fill when inpaint failed/disabled; skip fill when inpaint succeeded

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
- **Fill background boxes** toggle (on/off/server default)

The stage visualizer shows `inpaint` between `translation` and `render` when inpainting is enabled for the request.

## Code Locations

- orchestration: `app/pipeline/runner.py`
- inpaint module: `app/pipeline/postprocess/inpaint.py`
- style module: `app/pipeline/postprocess/style_analysis.py`
- render integration: `app/pipeline/postprocess/render_text.py`
- API schema: `app/api/schemas/pipeline.py` (`enable_inpaint`, `inpaint_mask_padding`, `infer_text_style`, `fill_background`, `RegionTextStyle`)
- form parsing: `app/api/routes/translate.py`, `app/api/routes/jobs.py`
- server settings: `app/core/config.py`
