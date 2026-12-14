#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [ -f "$SCRIPT_DIR/pyproject.toml" ]; then
  ROOT_DIR="$SCRIPT_DIR"
else
  ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
fi

if ! command -v ffmpeg >/dev/null 2>&1 || ! command -v ffprobe >/dev/null 2>&1; then
  echo "Warning: ffmpeg and/or ffprobe not found on PATH." >&2
  echo "Install FFmpeg (e.g. 'sudo apt install ffmpeg' or 'brew install ffmpeg') before processing videos or GIFs." >&2
fi

VENV_DIR="$ROOT_DIR/.venv"
STAMP_FILE="$VENV_DIR/.emote-cutout-installed"
EXTRAS=""
if [ "${EMOTE_CUTOUT_GPU:-0}" = "1" ]; then
  EXTRAS="[gpu]"
fi

if [ ! -f "$STAMP_FILE" ]; then
  echo "Setting up virtual environment in $VENV_DIR..." >&2
  if command -v uv >/dev/null 2>&1; then
    uv venv "$VENV_DIR"
    uv pip install --python "$VENV_DIR/bin/python" -e "$ROOT_DIR$EXTRAS"
  else
    PYTHON_BIN="${PYTHON:-python3}"
    if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
      echo "Error: python3 not found. Install Python 3.10+ first." >&2
      exit 1
    fi
    "$PYTHON_BIN" -m venv "$VENV_DIR"
    "$VENV_DIR/bin/python" -m pip install --upgrade pip
    "$VENV_DIR/bin/pip" install -e "$ROOT_DIR$EXTRAS"
  fi
  touch "$STAMP_FILE"
fi

exec "$VENV_DIR/bin/emote-cutout" "$@"
