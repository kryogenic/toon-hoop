# emote-cutout

Standalone real-life transparent-background animated emote cutout tool for Linux, macOS, and Windows (GPU or CPU).

Takes a video clip (`.mp4`, `.mov`, `.mkv`, `.webm`), a pre-extracted frames directory, or a `.py` clip config, runs BiRefNet foreground matting via `rembg` + ONNX Runtime, heals/decontaminates edges, and exports:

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
pip install emote_cutout-0.1.0-py3-none-any.whl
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

### Portable Archive (`emote-cutout-portable-v0.1.0.zip`)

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
`VIDEO`, `CLIP_START`, `FRAME_STEP`, `NF`, `FRAME_MS`, `VIEW`, `VIEW_X0`, `VIEW_Y0`, `VIEW_DRIFT`, `OUT_DIR`, `OUT_STEM`, `MATTE_MODEL`, `MATTE_CROP`, `FRAME_ZOOM`, `HEADS`.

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

### 5. Useful Options

- `--device auto|cuda|coreml|dml|cpu`: Select ONNX Runtime execution provider (default: `auto`)
- `--model birefnet-general` / `--matte-onnx /path/to/model.onnx`: Choose `rembg` model or offline ONNX file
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
