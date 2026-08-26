# Render and Bubble Layout

How translated text is sized and placed so it stays inside speech bubbles. This is the last pipeline stage after style inference and optional inpaint. See [Inpainting and Style Inference](./inpainting-and-style-inference.md) for colors and fill/inpaint controls.

## Contract

| Input | Role |
|-------|------|
| OCR `bbox` | Fallback layout rectangle |
| `bubble_contour` | Preferred layout polygon (smoothed speech-bubble mask) |
| `style.font_size_px` | Preferred **maximum** size, not a hard typesetting size |
| `style` colors / stroke / `font_path` | Look of the glyphs and optional fill |
| `fill_background` | Fill the bubble polygon (else the OCR box) before drawing text |

Render never OCRs or translates. It only typesets the already-translated strings.

## Layout box

Implemented in `app/pipeline/postprocess/bubble_layout.py`:

1. Smooth the bubble polygon (`MORPH_CLOSE`, then `approxPolyDP` at ~1.8% arc length). Tiny polygons (min edge < 8px) are left as-is. Convex hull is not used, so speech tails stay out of the text area.
2. Intersect the OCR box with the polygon bounds.
3. Shrink until the rectangle (corners and edge midpoints) is inside the polygon. Base inset is 8% of the short side (minimum 2px).
4. If there is no usable polygon, inset the OCR box by the same 8% rule.

The runner attaches `_select_best_bubble_contour(...)` as `RenderRegion.layout_polygon` before calling `render_translated_image()`. The same contour is returned on each `regions[]` entry as `bubble_contour`.

## Font fit

Implemented in `app/pipeline/postprocess/render_text.py`:

1. Binary-search font size from 8px up to `min(layout_width, layout_height, style.font_size_px or layout cap)`.
2. Wrap on spaces; character-break CJK and any word that still exceeds the usable width.
3. Count stroke on both wrap width (`getlength + 2 * stroke`) and line height so outlines stay inside the box.
4. Center the wrapped block in the layout rectangle.
5. Draw on a transparent layer and composite through a polygon (or rect) clip so glyphs cannot leak even at the 8px floor.

`koharu_full_parity` still runs `font_analysis_mode=model`, which emits a crop-based `font_size_px`. That value is a cap only. Height-aware fit always runs.

## Fill and clip

- `fill_background=on` (or auto when inpaint did not apply): fill the **smoothed bubble polygon** when present, otherwise the OCR AABB.
- Text is always clipped to the polygon or the layout rect.
- Inpaint stays opt-in. Enabling it under Koharu strict mode fail-fasts if LaMa (or a fallback) does not apply.

## Contour cleanup at detection

The same close + `approxPolyDP` cleanup runs when polygons are produced:

- `speech-bubble-segmentation` via `_extract_segmentation_polygon`
- CTD masks via `ComicTextFullAdapter._mask_to_polygon` (5×5 close, ~1.8% epsilon)

That improves overlay contours, inpaint masks, and the render layout polygon together.

## Tests

- `tests/test_bubble_layout.py` — inscribed rect stays inside a diamond; smoothing reduces vertices without expanding the original bbox
- `tests/test_render_text.py` — oversized `font_size_px` still stays inside the box; fill/text stay inside a diamond bubble, not AABB corners

## Code

- layout helper: `app/pipeline/postprocess/bubble_layout.py`
- typesetting: `app/pipeline/postprocess/render_text.py`
- contour attach: `app/pipeline/runner.py` (`_select_best_bubble_contour`, `RenderRegion.layout_polygon`)
- detection smoothing: `app/pipeline/detection/multi_backend.py`, `app/pipeline/detection/comic_text_full.py`
