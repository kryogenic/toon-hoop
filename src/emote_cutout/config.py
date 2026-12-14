"""Configuration dataclass, CLI option parsing, and .py clip config loader."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import runpy
from typing import Any


def parse_overlay_box(spec: str) -> tuple[int, int, int, int]:
    """Parse an 'x0,y0,x1,y1' overlay rectangle specification."""
    parts = [p.strip() for p in spec.split(",")]
    if len(parts) != 4:
        raise ValueError(f"Expected x0,y0,x1,y1 for --erase-overlay, got {spec!r}")
    x0, y0, x1, y1 = (int(p) for p in parts)
    if x1 <= x0 or y1 <= y0:
        raise ValueError(f"Overlay box must satisfy x1 > x0 and y1 > y0, got {spec!r}")
    return x0, y0, x1, y1


def parse_sizes(raw: list[str] | tuple[int, ...]) -> tuple[int, ...]:
    """Parse --sizes tokens supporting space- or comma-separated positive integers."""
    values: list[int] = []
    for item in raw:
        if isinstance(item, int):
            values.append(item)
            continue
        for tok in str(item).split(","):
            tok = tok.strip()
            if tok:
                values.append(int(tok))
    if not values:
        raise ValueError("At least one output size is required")
    for sz in values:
        if sz < 8 or sz > 4096:
            raise ValueError(f"Output size must be in [8, 4096], got {sz}")
    # Deduplicate preserving order
    seen: set[int] = set()
    ordered: list[int] = []
    for sz in values:
        if sz not in seen:
            seen.add(sz)
            ordered.append(sz)
    return tuple(ordered)


@dataclass
class CutoutConfig:
    """Complete configuration for a standalone emote cutout run."""

    video: Path | None = None
    frames_dir: Path | None = None
    mattes_dir: Path | None = None
    config_path: Path | None = None

    start: float = 0.0
    duration: float | None = None
    step: int = 1
    frames: int | None = None
    frame_ms: int | None = None
    fps: float | None = None
    frame_zoom: tuple[int, int, int, int] | None = None

    out_dir: Path = Path("out")
    name: str | None = None
    work_dir: Path | None = None
    force: bool = False

    view: int | None = None
    view_x0: float | None = None
    view_y0: float | None = None
    view_drift: float = 0.0
    pad: float = 0.08
    small_zoom: bool = True
    heads: dict[int, tuple[float, float, float]] | None = None

    model: str = "birefnet-general"
    matte_onnx: Path | None = None
    matte_crop: tuple[float, float, int] | None = None
    device: str = "auto"

    assist: str = "auto"
    cutout_mode: str = "full"
    models_dir: Path | None = None
    models_archive: Path | None = None

    min_speck_area: int = 350
    erase_overlays: tuple[tuple[int, int, int, int], ...] = field(default_factory=tuple)
    decontaminate: bool = True
    alpha_low: float = 4.0
    alpha_high: float = 248.0

    sizes: tuple[int, ...] = (512, 112, 56, 28)
    webp: bool = True
    gif: bool = True
    twitch: bool = True
    max_gif_bytes: int = 1_000_000
    png_frames: bool = True
    preview: bool = True
    workers: int = 0

    def resolved_stem(self) -> str:
        """Determine output filename stem."""
        if self.name:
            return self.name
        if self.config_path is not None:
            return self.config_path.stem
        if self.video is not None:
            return self.video.stem
        if self.frames_dir is not None:
            return self.frames_dir.resolve().name or "emote"
        return "emote"

    def resolved_work_dir(self) -> Path:
        """Determine cache/work directory."""
        if self.work_dir is not None:
            return self.work_dir
        return self.out_dir / ".work" / self.resolved_stem()


def _resolve_optional_path(raw: Any, base_dir: Path) -> Path | None:
    if raw is None:
        return None
    p = Path(str(raw)).expanduser()
    if not p.is_absolute():
        candidate = base_dir / p
        if candidate.exists():
            return candidate
    return p


def load_clip_config(path: Path) -> dict[str, Any]:
    """Load a Python clip config file (.py) and normalize known fields."""
    cfg_path = Path(path).expanduser().resolve()
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Clip config not found: {cfg_path}")
    raw = runpy.run_path(str(cfg_path))
    base_dir = cfg_path.parent

    out: dict[str, Any] = {"config_path": cfg_path}
    if "VIDEO" in raw and raw["VIDEO"] is not None:
        out["video"] = _resolve_optional_path(raw["VIDEO"], base_dir)
    if "CLIP_START" in raw and raw["CLIP_START"] is not None:
        out["start"] = float(raw["CLIP_START"])
    if "FRAME_STEP" in raw and raw["FRAME_STEP"] is not None:
        out["step"] = int(raw["FRAME_STEP"])
    if "NF" in raw and raw["NF"] is not None:
        out["frames"] = int(raw["NF"])
    if "FRAME_MS" in raw and raw["FRAME_MS"] is not None:
        out["frame_ms"] = int(raw["FRAME_MS"])
    if "FRAME_ZOOM" in raw and raw["FRAME_ZOOM"] is not None:
        fz = raw["FRAME_ZOOM"]
        out["frame_zoom"] = tuple(int(v) for v in fz)
    if "VIEW" in raw and raw["VIEW"] is not None:
        out["view"] = int(raw["VIEW"])
    if "VIEW_X0" in raw and raw["VIEW_X0"] is not None:
        out["view_x0"] = float(raw["VIEW_X0"])
    if "VIEW_Y0" in raw and raw["VIEW_Y0"] is not None:
        out["view_y0"] = float(raw["VIEW_Y0"])
    if "VIEW_DRIFT" in raw and raw["VIEW_DRIFT"] is not None:
        out["view_drift"] = float(raw["VIEW_DRIFT"])
    if "OUT_DIR" in raw and raw["OUT_DIR"] is not None:
        out["out_dir"] = Path(str(raw["OUT_DIR"])).expanduser()
    if "OUT_STEM" in raw and raw["OUT_STEM"] is not None:
        out["name"] = str(raw["OUT_STEM"])
    if "MATTE_MODEL" in raw and raw["MATTE_MODEL"] is not None:
        out["model"] = str(raw["MATTE_MODEL"])
    if "MATTE_CROP" in raw and raw["MATTE_CROP"] is not None:
        mc = raw["MATTE_CROP"]
        out["matte_crop"] = (float(mc[0]), float(mc[1]), int(mc[2]))
    if "HEADS" in raw and raw["HEADS"] is not None:
        heads_raw = raw["HEADS"]
        out["heads"] = {
            int(k): (float(v[0]), float(v[1]), float(v[2]))
            for k, v in heads_raw.items()
        }
    return out
