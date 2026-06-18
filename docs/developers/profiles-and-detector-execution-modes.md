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
   - `bubble` or `layout` -> context candidates
3. keep text boxes that align with context candidates (IoU/containment checks)
4. run final NMS/containment dedupe

Important details:

- if no text boxes exist, pipeline falls back to deduping all boxes
- if context filtering removes all text, pipeline reverts to original text boxes

When to use:

- combining specialized detectors (text + bubble/layout)
- reducing noisy text boxes by using structural context

## Quick Selection Guide

- choose `fast_translate` when you want simple one-backend detection
- choose `bubble_aware` when speech-bubble context matters
- choose `layout_aware` when panel/layout context helps ordering and filtering
- choose `inpaint_ready` when preparing text regions for inpainting-oriented workflows

Note: `inpaint_ready` only controls detector selection. Actual inpainting is controlled by the request/server `enable_inpaint` option. See [Inpainting and Style Inference](./inpainting-and-style-inference.md).

## Related Docs

- [Pipeline Process](../developer/pipeline-process.md) — full end-to-end flow
- [Inpainting and Style Inference](./inpainting-and-style-inference.md)

## Where This Happens in Code

- profile resolution: `app/pipeline/profiles.py`
- detector creation: `app/pipeline/detection/factory.py`
- execution/merge logic: `app/pipeline/runner.py`
