# Sekai Translator

Modular FastAPI REST API for manga text extraction and translation with a built-in GUI for configurable testing.

## Implemented Architecture
- FastAPI API + FastAPI-served GUI
- Profile-based and mixed detector selection
- Pipeline stages:
  - Detection (profile-selected text, bubble, mask, and layout backends)
  - Image slicing
  - OCR (`manga-ocr`)
  - Translation (single batched OpenAI call with strict JSON contract)
  - Render (fit translated text inside the bubble polygon, clip overflow)
- Workflow endpoints:
  - `/v1/translate`
  - `/v1/jobs`
  - `/v1/jobs/{job_id}`
  - `/v1/jobs/{job_id}/retry`
  - `/v1/history`
  - `/v1/admin/health`
  - `/v1/admin/config`
  - `/v1/admin/models`
  - `/v1/admin/profiles`

## Handoffs (Mandatory Policy)
- Index file: `docs/handoffs/Handoffs.md`
- Rule: handoff docs must be updated on every code change (minor and major).
- Per-feature logs: `docs/handoffs/handoff-<feature>.md`

## Requirements
- Python 3.11

## Windows Setup
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements-windows.txt
copy .env.example .env
uvicorn app.main:app --reload
```

## Ubuntu Setup
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-ubuntu.txt
cp .env.example .env
uvicorn app.main:app --reload
```

## GUI
- Open [http://localhost:8000/gui](http://localhost:8000/gui)
- The GUI starts with `koharu_full_parity` for staged bubble/text-mask detection and translation quality.
- Reading order starts at explicit RTL for manga while source language remains `AUTO`.
- Per-model confidence/IoU overrides start blank and use the canonical backend defaults unless changed.
- Inpainting stays opt-in (leave it off unless LaMa is available). `koharu_full_parity` turns on model style analysis and strict mask/contour contracts by profile resolution; render still fits `font_size_px` to the bubble.
- Upload an image, adjust the profile or detector backends if needed, and run translation.
- Source language can be set to `AUTO`, `Japanese`, `Chinese`, or `Korean`.
- Destination language can be set to `English` (default), `Spanish`, or `Filipino`.
- After a successful run, the GUI shows a **Translated Output** preview from `translated_image` in the API response.

The form/API fallback profile remains `fast_translate` when a request omits `profile`; the GUI explicitly submits `koharu_full_parity`. `full_layered` remains available for five-detector coverage.

## Detection Behavior
- Normal mixed profiles prefer anime text, then comic-bubble text, then other text or CTD `text_block` fallbacks.
- Koharu profiles prefer comic-bubble text before anime and use staged mask/bubble processing.
- Bubble and layout detections improve grouping and reading order; they are not OCR text candidates. Bubble contours are also used at render time so translated text stays inside the bubble.
- If detection produces no valid OCR regions, the request returns a structured detection error instead of OCRing the entire page.
- `reading_order=auto` is RTL only for an explicitly selected Japanese, Chinese, or Korean source; otherwise it is LTR.

## OpenAI-Compatible API Support
You can use OpenAI or OpenAI-compatible providers by configuring `.env`:

```env
SEKAI_TRANSLATOR_OPENAI_API_KEY=your_api_key
SEKAI_TRANSLATOR_OPENAI_BASE_URL=
SEKAI_TRANSLATOR_OPENAI_ORGANIZATION=
SEKAI_TRANSLATOR_OPENAI_PROJECT=
```

- Leave `SEKAI_TRANSLATOR_OPENAI_BASE_URL` empty for default OpenAI API.
- Set `SEKAI_TRANSLATOR_OPENAI_BASE_URL` for custom compatible providers.
- The client tries Responses API first, then falls back to Chat Completions for compatibility.

## Anime Text YOLO from Hugging Face
This project supports the `mayocream/anime-text-yolo` repository directly.

Important: that repository ships raw `.safetensors` PyTorch state dictionaries, not Ultralytics `.pt` checkpoints. The detector builds the matching YOLO12 architecture, sets `nc=1` for the `text_block` class, then loads the state dict from the safetensors file.

Default behavior:
- If `SEKAI_TRANSLATOR_ANIME_TEXT_YOLO_WEIGHTS` points to a local file, that file is used.
- Otherwise, when `SEKAI_TRANSLATOR_HF_AUTO_DOWNLOAD=true` (default), the app downloads weight files from Hugging Face for all configured detector backends that use file-based weights.
- Local `.pt` checkpoints can still be loaded directly with Ultralytics when provided.

Recommended defaults:
```env
SEKAI_TRANSLATOR_HF_AUTO_DOWNLOAD=true
SEKAI_TRANSLATOR_ANIME_TEXT_YOLO_REPO_ID=mayocream/anime-text-yolo
SEKAI_TRANSLATOR_ANIME_TEXT_YOLO_FILENAME=yolo12s_animetext.safetensors
```

Optional (for private/rate-limited Hugging Face access):
```env
SEKAI_TRANSLATOR_HF_TOKEN=hf_...
```

## Inpainting (lama-manga)
Inpainting is wired to the `mayocream/lama-manga` checkpoint path and uses `lama_large_512px.ckpt` by default.

```env
SEKAI_TRANSLATOR_INPAINT_ENABLED=false
SEKAI_TRANSLATOR_INPAINT_BACKEND=lama-manga
SEKAI_TRANSLATOR_INPAINT_LAMA_MODEL_ID=mayocream/lama-manga
SEKAI_TRANSLATOR_INPAINT_LAMA_FILENAME=lama_large_512px.ckpt
SEKAI_TRANSLATOR_INPAINT_LAMA_MODEL_PATH=
```

- If no local checkpoint path is set, the app auto-downloads from Hugging Face when `SEKAI_TRANSLATOR_HF_AUTO_DOWNLOAD=true`.
- Runtime attempts a LaMa-compatible engine first; when unavailable, it gracefully falls back to OpenCV inpainting, then to the original image if needed.

## Cross-platform Notes
- Base requirements are shared in `requirements.txt`.
- OS-specific install notes are split into:
  - `requirements-windows.txt`
  - `requirements-ubuntu.txt`
- CI validates Ubuntu + Windows.

## Documentation
Developer guides live under [`docs/developers/`](docs/developers/README.md):

- [Pipeline Process](docs/developers/pipeline-process.md)
- [Profiles and Detector Execution Modes](docs/developers/profiles-and-detector-execution-modes.md)
- [Inpainting and Style Inference](docs/developers/inpainting-and-style-inference.md)
- [Render and Bubble Layout](docs/developers/render-and-bubble-layout.md)
- [API Response Reference](docs/developers/api-responses.md)

## Testing
```bash
pytest
```
