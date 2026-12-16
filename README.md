# emote-cutout

Standalone real-life transparent-background animated emote cutout tool for Linux, macOS, and Windows (GPU or CPU).

Takes a video clip (`.mp4`, `.mov`, `.mkv`, `.webm`), a pre-extracted frames directory, or a `.py` clip config, runs BiRefNet foreground matting via `rembg` + ONNX Runtime fused with custom-trained assistive ONNX models (`hoop_seg`, `dancer_parse`, `hand_refine`, `rtmpose_m`), heals/decontaminates edges, and exports:

- Full 8-bit alpha lossless animated **WebP** (`512`, `112`, `56`, `28` by default)
- 1-bit alpha ordered-Bayer-dithered **GIF** with automatic Twitch `< 1 MB` palette & frame-stride optimization on `<= 112px` sizes
- Full-resolution RGBA **PNG frame sequence** (`<stem>-frames/frame-01.png`..)
- Dark + Light + Checkerboard **QA contact sheet** (`<stem>-preview.png`)

## Prerequisites

- **Python 3.10+**
- **FFmpeg & FFprobe** on `PATH`:
  - Ubuntu/Debian: `sudo apt install ffmpeg`
  - macOS: `brew install ffmpeg`
  - Windows: `winget install Gyan.FFmpeg`

## Installation

### From Wheel or Source (pip / uv)

CPU (Linux, macOS, Windows):
```bash
pip install emote_cutout-0.3.0-py3-none-any.whl
```

With NVIDIA CUDA GPU acceleration (Linux / Windows):
```bash
pip install "emote-cutout[gpu]"
```

From source directory:
```bash
pip install -e .          # CPU (or CoreML/DirectML depending on onnxruntime package)
pip install -e ".[gpu]"   # NVIDIA CUDA
```

### Portable Archive (`emote-cutout-portable-v0.3.0.zip`)

Unzip and run — the bootstrapper creates `.venv` automatically (using `uv` if available, else `venv`):

- **Linux / macOS**:
  ```bash
  ./run.sh input.mp4 --start 12.5 --duration 6.0 --step 2 --out ./out --name dance
  ```
- **Windows (Command Prompt)**:
  ```bat
  run.bat input.mp4 --start 12.5 --duration 6.0 --step 2 --out .\out --name dance
  ```
- **Windows (PowerShell)**:
  ```powershell
  .\run.ps1 input.mp4 --start 12.5 --duration 6.0 --step 2 --out .\out --name dance
  ```
  Set `EMOTE_CUTOUT_GPU=1` before the first run to install `onnxruntime-gpu`.

### Single-File Zipapp (`emote-cutout.pyz`)

Requires runtime dependencies installed in your active Python environment:
```bash
python3 emote-cutout.pyz --help
```

## Usage

### 1. Direct Video Mode (Auto-Framing)

By default (when `--view` is omitted), `emote-cutout` computes the foreground bounding box across the clip's alpha mattes (with `--pad 0.08` margin) and centers a square view smoothly on the subject:

```bash
emote-cutout input.mp4 --start 12.5 --duration 6.0 --step 2 --out ./out --name dance
```

Specify exact frame count and playback timing:
```bash
emote-cutout input.mp4 --start 5.0 --frames 120 --step 2 --fps 15 --out ./out --name wave
```

### 2. Explicit Square Framing

```bash
emote-cutout input.mp4 --start 10.0 --duration 4.0 --view 900 --x0 510 --y0 180 --drift 24 --out ./out --name spin
```
When `--view` is given without `--y0`, `y0` defaults to `frame_height - view` (with pure `alpha = 0` transparent padding anywhere the view extends outside the source frame).

### 3. Pre-Extracted Frames / Cached Mattes

```bash
emote-cutout --frames-dir ./frames --out ./out --name dance
emote-cutout --frames-dir ./frames --mattes-dir ./mattes --out ./out --name dance
```

### 4. Python Clip Config Mode (`.py`)

```bash
emote-cutout clip_config.py
```

Supported config variables:
`VIDEO`, `CLIP_START`, `FRAME_STEP`, `NF`, `FRAME_MS`, `VIEW`, `VIEW_X0`, `VIEW_Y0`, `VIEW_DRIFT`, `OUT_DIR`, `OUT_STEM`, `MATTE_MODEL`, `MATTE_CROP`, `FRAME_ZOOM`, `HEADS`, `OUTLINE_MODE`, `MATTING_MODEL`, `MATTING_ONNX`, `DECONTAM_METHOD`, `BORDER_COLOR`, `BORDER_WIDTH`, `BORDER_INSET`.

Example `clip_config.py`:
```python
VIDEO = "sample_clip.mp4"
CLIP_START = 12.5
FRAME_STEP = 2
NF = 120
FRAME_MS = 80
VIEW = 1080
VIEW_X0 = 420
VIEW_Y0 = 0
VIEW_DRIFT = 0.0
OUT_DIR = "./out"
OUT_STEM = "dance-emote"
MATTE_MODEL = "birefnet-general"
```

### 5. Trained Assistive ONNX Models (`--assist auto` by default)

By default (`--assist auto`), `emote-cutout` downloads and SHA-256-verifies `emote-cutout-models-v2.tar.gz` into your OS cache (`~/.cache/emote-cutout/models/v2` on Linux/macOS, `%LOCALAPPDATA%\emote-cutout\models\v2` on Windows, or `$EMOTE_CUTOUT_MODELS_DIR`):

- `rtmpose_m.onnx`: 17-keypoint body pose tracker (`192x256` SimCC, CPU)
- `hoop_seg.onnx`: 12-channel temporal hoop segmenter (`hoop-seg-v8-bloom`, `960x544`) with transient 1–2 frame wall-flash filtering
- `dancer_parse.onnx`: 18-channel temporal hoop-ignoring subject parser (`dancer-parse-v13`, `960x544`) with torso-collapse silhouette recovery & empty-room hallucination guard
- `hand_refine.onnx`: 14-channel native `256x256` wrist/hand refiner (`hand-refine-v5`)

Options:
- `--assist {auto,on,off}` (`--no-assist` is an alias for `--assist off`): `auto` falls back to stock BiRefNet with a warning if offline without cached models; `on` requires the trained models.
- `--cutout-mode {full,dancer-only}`: `full` (default) preserves subject + hoop arcs and refines fingers while preserving gripped hoops; `dancer-only` removes off-body hoop arcs and erases gripped hoop stubs in wrist boxes.
- `--models-dir <dir>`: Override the assistive models cache directory.
- `--models-archive <path>`: Offline import and SHA-256 verification from a local `emote-cutout-models-v2.tar.gz` (or legacy `v1`).

### 6. Dark-Background Outline Glow & Hair-Shoulder Cutout / Border (`--outline`)

Backlit rooms and LED backdrops often leave bright background pockets trapped between draping hair and shoulders plus glowing halos on dark chat backgrounds (`#18181b`). `emote-cutout` solves this with a model-forward Stage-2 matting refiner (**ViTMatte ONNX**) and multi-level foreground recovery (`pymatting.estimate_foreground_ml`):

- `--outline cutout` *(default; aliases `--bright-outline`, `--no-outline`, `--no-bright-outline`)*: Runs adaptive-trimap **ViTMatte** refinement at native subject resolution to cut out trapped hair-to-shoulder bright background pockets, then applies chroma-guarded PyMatting multi-level foreground recovery + perceptual rim calming (`--outline-fade 1.0`) + off-body hoop edge decontamination.
- `--outline border`: Runs the same model-forward matting refinement first, then renders a size-aware 2×-supersampled SDF outline border with a smooth cosine outer fade by default across all output sizes (`512`, `112`, `56`, `28`).
  - `--border-color #ffffff`: Border color (default `#ffffff`; accepts `#RGB`, `#RRGGBB`, `R,G,B`, or presets `white`, `offwhite`, `black`, `dark`, `twitch-dark`, `discord-dark`, `charcoal`).
  - `--border-width 5.0`: Border thickness in px at 512px reference size (scales with a readable floor at 56/28px).
  - `--border-fade 0.7`: Smooth cosine outer fade softness in `[0.0..1.0]` (`0.0` = crisp sticker border, `0.7` = smooth fade default, `1.0` = soft glow).
  - `--border-opacity 0.90`: Peak border opacity in `[0.0..1.0]`.
  - `--border-inset 0.0`: Optional inward rim overlap in px at 512px reference size (e.g. `1.5` with `--border-fade 0` for a crisp opaque sticker border).
- `--outline off`: Legacy pipeline without Stage-2 ViTMatte refinement or border.
- `--matting-model {auto,vitmatte-stream-ft,vitmatte-small-d646,vitmatte-small,vitmatte-base,fallback,off}`: Select the Stage-2 trimap-guided ONNX refiner (default: `auto`, auto-downloading and SHA-256-verifying our stream fine-tuned `vitmatte-small-stream-ft.onnx` from the release, or using cached `vitmatte_s_d646.onnx` / `vitmatte-small-composition-1k.onnx`, with built-in offline bright-outline fallback).
- `--matting-onnx <path>`: Local offline ONNX file for Stage-2 ViTMatte refinement (e.g. fine-tuned `vitmatte-small-stream-ft.onnx`).
- `--edge-matte {auto,on,off}` / `--edge-matte-onnx <path>`: Stage-3 temporal + lighting-matched `EdgeMatteNet` ONNX (`(α, ΔF)` dual-head motion-blur & backlit de-spill refiner with face/eye, solid-core & hoop protection; default `auto`, auto-downloading `edge_matte.onnx` from the release and falling back cleanly to PyMatting ML decontamination if offline).
- `--hoop-onnx`, `--dancer-onnx`, `--hand-onnx`: Override individual assistive ONNX checkpoints (and `--models-archive` verifies both `v1` and `v2` trained bundles).
- `--decontam-method {ml,local,off}`: Foreground color solver (`ml` = chroma-guarded PyMatting multi-level default, `local` = fast local unmix, `off` = disabled).

### 7. Useful Options

- `--device auto|cuda|coreml|dml|cpu`: Select ONNX Runtime execution provider (default: `auto`)
- `--model birefnet-general` / `--matte-onnx /path/to/model.onnx`: Choose Stage-1 matte model (`birefnet-general`, `birefnet-matting`, `birefnet-hr-matting`, `ben3`, `bria-rmbg`, etc.) or offline ONNX file
- `--erase-overlay x0,y0,x1,y1`: Heal static corner watermark/text boxes overlapped by the subject (repeatable)
- `--min-speck-area 350`: Prune tiny disconnected background specks while keeping border-split props (`0` disables)
- `--no-decontaminate`: Disable semi-transparent edge background color unmixing
- `--no-small-zoom`: Disable smooth periodic Gaussian subject-tracking zoom for `<= 56px` / `<= 28px` emotes
- `--sizes 512 112 56 28`: Customize output emote sizes
- `--max-gif-bytes 1000000` / `--no-twitch`: Control Twitch `< 1 MB` GIF optimization
- `--no-webp`, `--no-gif`, `--no-png-frames`, `--no-preview`: Toggle individual output formats
- `--work-dir ./cache`: Custom stamp-cached directory for extracted frames and raw mattes (`--force` bypasses cache)

## Running Tests

```bash
pytest -v
# or
python -m unittest discover -s tests -v
```
