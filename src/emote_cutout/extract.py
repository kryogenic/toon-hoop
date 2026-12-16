"""Frame extraction (ffmpeg/ffprobe), directory discovery, and BiRefNet matting."""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
from typing import Any, Callable

import cv2
import numpy as np
from PIL import Image

_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}


def _natural_key(path: Path) -> list[Any]:
    parts = re.split(r"(\d+)", path.name)
    return [int(p) if p.isdigit() else p.lower() for p in parts]


def list_sorted_images(directory: Path) -> list[Path]:
    """Return sorted image files inside a directory using natural numeric order."""
    if not directory.is_dir():
        raise FileNotFoundError(f"Directory not found: {directory}")
    files = [
        p for p in directory.iterdir()
        if p.is_file() and p.suffix.lower() in _IMAGE_EXTS
    ]
    files.sort(key=_natural_key)
    return files


def require_binary(name: str) -> str:
    """Locate an external CLI binary (ffmpeg/ffprobe) or raise a clear error."""
    found = shutil.which(name)
    if found is None:
        raise RuntimeError(
            f"Required binary {name!r} was not found in PATH. "
            f"Please install FFmpeg and ensure {name} is on PATH."
        )
    return found


def video_info(path: Path) -> tuple[int, int, float, float | None]:
    """Return (width, height, fps, duration_seconds_or_None) for a video via ffprobe."""
    ffprobe = require_binary("ffprobe")
    if not path.is_file():
        raise FileNotFoundError(f"Video not found: {path}")

    cmd = [
        ffprobe,
        "-v", "error",
        "-select_streams", "v:0",
        "-show_entries", "stream=width,height,r_frame_rate,duration:format=duration",
        "-of", "json",
        str(path),
    ]
    raw = subprocess.check_output(cmd, text=True)
    data = json.loads(raw)
    streams = data.get("streams") or []
    if not streams:
        raise RuntimeError(f"No video stream found in {path}")
    st = streams[0]
    w = int(st["width"])
    h = int(st["height"])
    rate_str = st.get("r_frame_rate", "30/1")
    if "/" in rate_str:
        num, den = rate_str.split("/", 1)
        fps = float(num) / max(float(den), 1e-6)
    else:
        fps = float(rate_str)

    dur_val = st.get("duration") or (data.get("format") or {}).get("duration")
    dur = float(dur_val) if dur_val is not None else None
    return w, h, fps, dur


def frame_filter(
    step: int,
    zoom: tuple[int, int, int, int] | None = None,
    size: tuple[int, int] | None = None,
) -> str:
    """Build ffmpeg -vf expression selecting every step-th frame with optional crop/scale."""
    vf = rf"select=not(mod(n\,{int(step)}))"
    if zoom is not None:
        x, y, w, h = (int(v) for v in zoom)
        if size is None:
            raise ValueError("size is required when frame_zoom is set")
        vf += f",crop={w}:{h}:{x}:{y},scale={size[0]}:{size[1]}:flags=lanczos"
    return vf


def _stamp_matches(directory: Path, key: Any, pattern: str, min_count: int | None = None) -> bool:
    stamp = directory / "stamp.json"
    if not stamp.is_file():
        return False
    try:
        saved = json.loads(stamp.read_text(encoding="utf-8"))
    except Exception:
        return False
    if saved != json.loads(json.dumps(key)):
        return False
    count = len(list(directory.glob(pattern)))
    if min_count is not None:
        return count >= min_count
    return count > 0


def _reset_stage_dir(directory: Path, patterns: tuple[str, ...]) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for pat in patterns + ("stamp.json",):
        for p in directory.glob(pat):
            p.unlink()


def extract_video_frames(
    video: Path,
    work_dir: Path,
    start: float = 0.0,
    step: int = 1,
    frames: int | None = None,
    duration: float | None = None,
    frame_zoom: tuple[int, int, int, int] | None = None,
    force: bool = False,
) -> tuple[list[Path], float]:
    """Extract PNG frames from video into <work_dir>/frames with stamp caching.

    Returns (frame_paths, source_fps).
    """
    fw, fh, src_fps, vid_dur = video_info(video)
    target_frames = frames
    if target_frames is None and duration is not None:
        target_frames = max(1, int(round(duration * src_fps / max(step, 1))))

    stat = video.stat()
    key = {
        "video": video.name,
        "size": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
        "start": float(start),
        "step": int(step),
        "frames": target_frames,
        "duration": float(duration) if duration is not None and target_frames is None else None,
        "frame_zoom": list(frame_zoom) if frame_zoom is not None else None,
    }

    frames_dir = work_dir / "frames"
    if not force and _stamp_matches(frames_dir, key, "f*.png", min_count=target_frames):
        existing = sorted(frames_dir.glob("f*.png"), key=_natural_key)
        if target_frames is not None:
            existing = existing[:target_frames]
        return existing, src_fps

    ffmpeg = require_binary("ffmpeg")
    _reset_stage_dir(frames_dir, ("f*.png",))

    cmd = [
        ffmpeg,
        "-v", "error",
        "-y",
        "-ss", str(start),
        "-i", str(video),
        "-an",
        "-vf", frame_filter(step, frame_zoom, (fw, fh) if frame_zoom else None),
        "-fps_mode", "passthrough",
    ]
    if target_frames is not None:
        cmd += ["-frames:v", str(target_frames)]
    elif duration is not None:
        cmd += ["-t", str(duration)]
    elif vid_dur is not None and start >= vid_dur:
        raise ValueError(f"--start {start}s exceeds video duration {vid_dur:.2f}s")

    cmd.append(str(frames_dir / "f%04d.png"))
    subprocess.check_call(cmd)

    extracted = sorted(frames_dir.glob("f*.png"), key=_natural_key)
    if target_frames is not None and len(extracted) != target_frames:
        raise RuntimeError(
            f"ffmpeg extracted {len(extracted)} frames, expected {target_frames} "
            f"(start={start}s, step={step}). Does the video reach that far?"
        )
    if not extracted:
        raise RuntimeError(f"ffmpeg extracted 0 frames from {video}")

    (frames_dir / "stamp.json").write_text(json.dumps(key), encoding="utf-8")
    print(f"frames: extracted {len(extracted)} from {video.name}", flush=True)
    return extracted, src_fps


def ensure_writable_cupy_cache() -> None:
    """Prevent cupy import from failing when $HOME is read-only inside rembg/pymatting."""
    if os.environ.get("CUPY_CACHE_DIR"):
        return
    cupy_home = Path.home() / ".cupy"
    try:
        cupy_home.mkdir(parents=True, exist_ok=True)
        probe = cupy_home / ".write_test"
        probe.write_text("", encoding="utf-8")
        probe.unlink(missing_ok=True)
    except OSError:
        fallback = Path(tempfile.gettempdir()) / "emote-cutout-cupy"
        fallback.mkdir(parents=True, exist_ok=True)
        os.environ["CUPY_CACHE_DIR"] = str(fallback)


def select_ort_providers(device: str, available: list[str] | tuple[str, ...]) -> list[str]:
    """Select ONNX Runtime execution providers in priority order with CPU fallback."""
    avail_set = set(available)
    dev = device.lower().strip()
    order_map = {
        "auto": [
            "CUDAExecutionProvider",
            "CoreMLExecutionProvider",
            "DmlExecutionProvider",
            "CPUExecutionProvider",
        ],
        "cuda": ["CUDAExecutionProvider", "CPUExecutionProvider"],
        "coreml": ["CoreMLExecutionProvider", "CPUExecutionProvider"],
        "dml": ["DmlExecutionProvider", "CPUExecutionProvider"],
        "cpu": ["CPUExecutionProvider"],
    }
    if dev not in order_map:
        raise ValueError(f"Unsupported --device {device!r}; expected auto, cuda, coreml, dml, or cpu")

    chosen = [p for p in order_map[dev] if p in avail_set]
    if "CPUExecutionProvider" not in chosen and "CPUExecutionProvider" in avail_set:
        chosen.append("CPUExecutionProvider")
    if not chosen:
        chosen = list(available) or ["CPUExecutionProvider"]
    return chosen


class BiRefNetMattingOnnxSession:
    """Pure ONNX Runtime session for BiRefNet-matting / BiRefNet-HR-matting continuous alpha models."""

    def __init__(self, onnx_path: Path, providers: list[str], input_size: int = 1024) -> None:
        import onnxruntime as ort

        self.onnx_path = Path(onnx_path)
        self.input_size = int(input_size)
        self.inner_session = ort.InferenceSession(str(self.onnx_path), providers=providers)
        self._in_name = self.inner_session.get_inputs()[0].name
        self._mean = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
        self._std = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)

    def predict(self, img: Image.Image, *args: Any, **kwargs: Any) -> list[Image.Image]:
        rgb = img.convert("RGB")
        resized = rgb.resize((self.input_size, self.input_size), Image.Resampling.BILINEAR)
        arr = np.asarray(resized, dtype=np.float32) * (1.0 / 255.0)
        x = (arr.transpose(2, 0, 1)[None] - self._mean) / self._std
        out = self.inner_session.run(None, {self._in_name: np.ascontiguousarray(x, dtype=np.float32)})[0]
        pred = np.squeeze(out).astype(np.float32)
        if pred.ndim == 3:
            pred = pred[0]
        # Apply sigmoid when output consists of raw logits outside [0, 1]
        if float(pred.min()) < -0.05 or float(pred.max()) > 1.05:
            pred = 1.0 / (1.0 + np.exp(-np.clip(pred, -40.0, 40.0)))
        pred = np.clip(pred, 0.0, 1.0)
        mask = Image.fromarray(np.clip(np.rint(pred * 255.0), 0, 255).astype(np.uint8), mode="L")
        if mask.size != img.size:
            mask = mask.resize(img.size, Image.Resampling.LANCZOS)
        return [mask]


def create_matte_session(
    model_name: str = "birefnet-general",
    device: str = "auto",
    matte_onnx: Path | None = None,
) -> Any:
    """Create a rembg/ONNX Runtime matting session with cross-platform GPU/CPU selection."""
    ensure_writable_cupy_cache()
    import onnxruntime as ort

    if device.lower().strip() != "cpu" and hasattr(ort, "preload_dlls"):
        try:
            ort.preload_dlls()
        except Exception:
            pass

    providers = select_ort_providers(device, ort.get_available_providers())

    norm_name = model_name.lower().strip()
    if norm_name in ("birefnet-matting", "birefnet-hr-matting"):
        input_size = 2048 if norm_name == "birefnet-hr-matting" else 1024
        if matte_onnx is not None:
            onnx_path = Path(matte_onnx).expanduser().resolve()
            if not onnx_path.is_file():
                raise FileNotFoundError(f"Custom matte ONNX model not found: {onnx_path}")
        elif norm_name == "birefnet-matting":
            from emote_cutout.models import resolve_matting_model

            resolved = resolve_matting_model("birefnet-matting", required=True)
            assert resolved is not None
            onnx_path = resolved
        else:
            raise ValueError(
                "birefnet-hr-matting requires --matte-onnx <path> pointing to an exported 2048x2048 "
                "ZhengPeng7/BiRefNet_HR-matting ONNX file."
            )
        return BiRefNetMattingOnnxSession(onnx_path=onnx_path, providers=providers, input_size=input_size)

    if matte_onnx is not None:
        onnx_path = Path(matte_onnx).expanduser().resolve()
        if not onnx_path.is_file():
            raise FileNotFoundError(f"Custom matte ONNX model not found: {onnx_path}")

        from rembg.sessions import sessions_class
        from rembg.sessions.birefnet_general import BiRefNetSessionGeneral

        base_cls = BiRefNetSessionGeneral
        for cls in sessions_class:
            if getattr(cls, "name", lambda: None)() == model_name:
                base_cls = cls
                break

        class LocalOnnxSession(base_cls):  # type: ignore[valid-type, misc]
            @classmethod
            def download_models(cls, *args: Any, **kwargs: Any) -> str:
                return str(onnx_path)

        return LocalOnnxSession(model_name, ort.SessionOptions(), providers=providers)

    from rembg import new_session

    return new_session(model_name, providers=providers)


def generate_mattes(
    frame_paths: list[Path],
    work_dir: Path,
    model: str = "birefnet-general",
    device: str = "auto",
    matte_onnx: Path | None = None,
    matte_crop: tuple[float, float, int] | None = None,
    force: bool = False,
    session_factory: Callable[[], Any] | None = None,
) -> list[Path]:
    """Generate or reuse cached grayscale foreground alpha mattes (<work_dir>/pm/m000.png..)."""
    nf = len(frame_paths)
    if nf == 0:
        raise ValueError("No frames supplied for matting")

    frame_sig = []
    for p in frame_paths:
        st = p.stat()
        frame_sig.append([p.name, st.st_size, st.st_mtime_ns])

    onnx_sig = None
    if matte_onnx is not None:
        resolved_onnx = Path(matte_onnx).expanduser().resolve()
        st = resolved_onnx.stat()
        onnx_sig = [str(resolved_onnx), st.st_size, st.st_mtime_ns]

    key = {
        "nf": nf,
        "frames": frame_sig,
        "model": model,
        "matte_crop": list(matte_crop) if matte_crop is not None else None,
        "matte_onnx": onnx_sig,
    }

    pm_dir = work_dir / "pm"
    if not force and _stamp_matches(pm_dir, key, "m*.png", min_count=nf):
        existing = sorted(pm_dir.glob("m*.png"), key=_natural_key)[:nf]
        return existing

    ensure_writable_cupy_cache()
    from rembg import remove

    _reset_stage_dir(pm_dir, ("m*.png",))

    sess = session_factory() if session_factory is not None else create_matte_session(
        model_name=model,
        device=device,
        matte_onnx=matte_onnx,
    )
    inner = getattr(sess, "inner_session", None)
    if inner is not None and hasattr(inner, "get_providers"):
        active = inner.get_providers()[0]
        print(f"matte device: {active}", flush=True)

    out_paths: list[Path] = []
    for k, fp in enumerate(frame_paths):
        bgr = cv2.imread(str(fp), cv2.IMREAD_COLOR)
        if bgr is None:
            raise FileNotFoundError(f"Failed to read frame image: {fp}")
        fh, fw = bgr.shape[:2]
        rgb = bgr[..., ::-1]

        if isinstance(sess, BiRefNetMattingOnnxSession):
            def _predict_mask(pil_rgb: Image.Image) -> np.ndarray:
                return np.array(sess.predict(pil_rgb)[0])
        else:
            def _predict_mask(pil_rgb: Image.Image) -> np.ndarray:
                return np.array(remove(pil_rgb, session=sess, only_mask=True))

        if matte_crop is not None:
            c0, drift, cw = matte_crop
            cw_clamped = max(1, min(int(cw), fw))
            x0 = int(np.clip(round(c0 + drift * k / max(nf, 1)), 0, fw - cw_clamped))
            crop_rgb = np.ascontiguousarray(rgb[:, x0:x0 + cw_clamped])
            mask = _predict_mask(Image.fromarray(crop_rgb))
            if mask.ndim == 3:
                mask = mask[..., 0]
            full = np.zeros((fh, fw), dtype=np.uint8)
            full[:, x0:x0 + cw_clamped] = mask
        else:
            mask = _predict_mask(Image.fromarray(np.ascontiguousarray(rgb)))
            if mask.ndim == 3:
                mask = mask[..., 0]
            full = mask.astype(np.uint8, copy=False)

        out_path = pm_dir / f"m{k:03d}.png"
        cv2.imwrite(str(out_path), full)
        out_paths.append(out_path)
        print(f"matte {k + 1}/{nf}", flush=True)

    (pm_dir / "stamp.json").write_text(json.dumps(key), encoding="utf-8")
    return out_paths
