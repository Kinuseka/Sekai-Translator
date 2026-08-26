# Profiles and Detector Execution Modes

This guide explains how profile selection and detector execution mode affect region detection in the current pipeline.

## What a Profile Is

A profile is a preset that defines:

- default detector backends (`detector_backends`)
- default detector merge behavior (`detector_execution_mode`)

At runtime, the pipeline resolves these in this order:

1. take profile defaults
2. apply request overrides (if provided)
3. validate the final backend list and execution mode

## Current Profiles

- `fast_translate`: `["anime-text-yolo"]`, mode `single`
- `bubble_aware`: `["anime-text-yolo", "comic-text-bubble-detector"]`, mode `mixed`
- `inpaint_ready`: `["anime-text-yolo", "comic-text-detector"]`, mode `mixed`
- `layout_aware`: `["anime-text-yolo", "PP-DocLayoutV3"]`, mode `mixed`
- `full_layered`: all five detector backends, mode `mixed`
- `koharu_hybrid`: bubble text + CTD masks + bubble segmentation, mode `mixed` with staged execution
- `koharu_full_parity`: the Koharu staged stack with strict mask/contour contracts

The GUI selects `koharu_full_parity` by default for staged bubble/text-mask alignment and translation quality. `full_layered` remains the five-detector coverage profile. The API request default remains `fast_translate` when no profile is supplied.

## Validation Rules During Profile Resolution

The pipeline rejects invalid combinations before detection starts:

- unknown profile -> validation error
- unknown backend name -> validation error
- empty backend list -> validation error
- `single` mode with not exactly one backend -> validation error

Note: incompatible-pair validation exists in code, but no backend pairs are currently marked incompatible.

## Detector Execution Mode

Execution mode controls how detector outputs are combined before OCR.

### `single` mode

Behavior:

- detectors are executed and returned boxes are concatenated
- no role-aware cross-backend filtering step is applied

Current rule:

- `single` mode must use exactly one backend

When to use:

- simplest and most predictable behavior
- fast runs with one trusted text detector

### `mixed` mode

Behavior:

1. run all selected detectors
2. split detections by role:
   - `text` -> text candidates
   - CTD `text_block` -> OCR fallback candidates
   - `bubble`, `layout`, `text_mask`, and `text_line` -> geometry, ordering, and inpaint context
3. select the OCR source by priority:
   - normal mixed profiles: anime text -> comic bubble text -> other text/CTD blocks
   - Koharu profiles: comic bubble text -> anime text -> other text/CTD blocks
4. apply anime containment dedupe when anime is the primary source
5. group text by bubbles and order it by panels when those context regions are available

Important details:

- bubble and layout detections provide ordering/context; they do not filter OCR text by overlap
- bubble contours are also passed to render as layout polygons so translated text is fitted and clipped inside the bubble
- if anime is selected but finds no text, valid comic-bubble or CTD text blocks are used as fallbacks
- masks, bubbles, and layout boxes are never promoted to OCR text merely because text detection failed
- if no valid OCR region remains, the runner raises `DetectionError`; it does not OCR the full page

When to use:

- combining specialized detectors (text + bubble/layout)
- improving recall and reading order with structural context

### Koharu staged mode

`koharu_hybrid`, `koharu_full_parity`, strict parity mode, or a Koharu mask contract activates a staged path:

1. detect bubble-aware text
2. use anime text only when the first stage finds no text
3. build CTD text masks around the selected text blocks
4. collect speech-bubble segmentation

`koharu_full_parity` additionally enables fail-fast behavior and stricter mask/contour requirements. The GUI uses this profile by default; `full_layered` remains available when five-detector coverage matters more than staged Koharu contracts.

## Quick Selection Guide

- choose `fast_translate` when you want simple one-backend detection
- choose `bubble_aware` when speech-bubble context matters
- choose `layout_aware` when panel/layout context helps ordering
- choose `inpaint_ready` when preparing text regions for inpainting-oriented workflows
- choose `full_layered` for the best practical general-purpose five-detector coverage
- choose `koharu_hybrid` when staged bubble/text-mask alignment matters more than panel ordering
- choose `koharu_full_parity` for the GUI default: staged Koharu detection with strict mask/contour contracts and bubble-aware render layout

Note: `inpaint_ready` only controls detector selection. Actual inpainting is controlled by the request/server `enable_inpaint` option. See [Inpainting and Style Inference](./inpainting-and-style-inference.md).

## Reading Order and Detector Thresholds

- `reading_order=auto` resolves to RTL only when the source language is explicitly Japanese, Chinese, or Korean; otherwise it resolves to LTR.
- The GUI therefore defaults to explicit RTL while leaving source language on `AUTO`.
- Each backend has a canonical confidence/IoU default in `app/pipeline/runner.py`.
- GUI per-model override fields start blank. Fill them only when deliberately tuning a specific backend.

## Related Docs

- [Pipeline Process](./pipeline-process.md)
- [Render and Bubble Layout](./render-and-bubble-layout.md)
- [Inpainting and Style Inference](./inpainting-and-style-inference.md)
- [API Response Reference](./api-responses.md)

## Where This Happens in Code

- profile resolution: `app/pipeline/profiles.py`
- detector creation: `app/pipeline/detection/factory.py`
- execution/merge logic: `app/pipeline/runner.py`
- bubble layout / render fit: `app/pipeline/postprocess/bubble_layout.py`, `app/pipeline/postprocess/render_text.py`
