"""Command-line interface for emote-cutout."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Sequence

from emote_cutout import __version__
from emote_cutout.config import (
    CutoutConfig,
    load_clip_config,
    parse_border_color,
    parse_overlay_box,
    parse_sizes,
)
from emote_cutout.cutout import run_pipeline


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser."""
    p = argparse.ArgumentParser(
        prog="emote-cutout",
        description=(
            "Standalone real-life transparent-background animated emote cutout tool. "
            "Outputs full-alpha animated WebP, Twitch <1MB transparent GIF, RGBA PNG frames, and QA sheet."
        ),
    )
    p.add_argument(
        "input",
        nargs="?",
        help="Input video file (.mp4/.mov/.mkv/.webm) or Python clip config (.py).",
    )
    p.add_argument("--config", type=Path, default=None, help="Explicit Python clip config (.py).")
    p.add_argument("--frames-dir", type=Path, default=None, help="Pre-extracted frames directory.")
    p.add_argument("--mattes-dir", type=Path, default=None, help="Pre-computed grayscale alpha mattes directory.")

    p.add_argument("--start", type=float, default=None, help="Clip start time in seconds (default: 0.0).")
    p.add_argument("--duration", type=float, default=None, help="Clip duration in seconds.")
    p.add_argument("--step", type=int, default=None, help="Extract every Nth source frame (default: 1).")
    p.add_argument("--frames", type=int, default=None, help="Exact number of frames to extract/render.")
    p.add_argument("--frame-ms", type=int, default=None, help="Output frame duration in milliseconds.")
    p.add_argument("--fps", type=float, default=None, help="Output playback FPS (alternative to --frame-ms).")

    p.add_argument("-o", "--out", type=Path, default=None, help="Output directory (default: ./out).")
    p.add_argument("-n", "--name", type=str, default=None, help="Output filename stem.")
    p.add_argument("--work-dir", type=Path, default=None, help="Cache directory for frames & mattes (default: <out>/.work/<stem>).")
    p.add_argument("--force", action="store_true", help="Ignore stamp cache and regenerate frames/mattes.")

    p.add_argument("--view", type=int, default=None, help="Explicit square crop size in source pixels (auto-framed when omitted).")
    p.add_argument("--x0", type=float, default=None, help="Left X coordinate of view box in source pixels.")
    p.add_argument("--y0", type=float, default=None, help="Top Y coordinate of view box (default with --view: frame_h - view).")
    p.add_argument("--drift", type=float, default=None, help="Horizontal linear view drift across the clip in pixels.")
    p.add_argument("--pad", type=float, default=0.08, help="Subject margin ratio for auto-framing (default: 0.08).")
    p.add_argument(
        "--small-zoom",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Apply smooth subject-tracking zoom on <=56px/<=28px emotes (default: enabled).",
    )

    p.add_argument(
        "--model",
        type=str,
        default=None,
        help="Stage-1 matte model name (default: birefnet-general; also supports birefnet-matting, birefnet-hr-matting, ben3, bria-rmbg).",
    )
    p.add_argument("--matte-onnx", type=Path, default=None, help="Path to local ONNX model file for offline Stage-1 matting.")
    p.add_argument(
        "--device",
        choices=("auto", "cuda", "coreml", "dml", "cpu"),
        default="auto",
        help="ONNX Runtime execution provider preference (default: auto).",
    )
    p.add_argument(
        "--assist",
        choices=("auto", "on", "off"),
        default="auto",
        help="Use trained ONNX assistive models (RTMPose, HoopSeg, DancerParse, HandRefiner) (default: auto).",
    )
    p.add_argument(
        "--no-assist",
        action="store_const",
        const="off",
        dest="assist",
        help="Disable trained assistive ONNX models (alias for --assist off).",
    )
    p.add_argument(
        "--cutout-mode",
        choices=("full", "dancer-only"),
        default="full",
        help="Cutout target: 'full' (subject + hoop) or 'dancer-only' (erase hoop) (default: full).",
    )
    p.add_argument(
        "--models-dir",
        type=Path,
        default=None,
        help="Directory for cached assistive ONNX models (default: OS user cache or $EMOTE_CUTOUT_MODELS_DIR).",
    )
    p.add_argument(
        "--models-archive",
        type=Path,
        default=None,
        help="Offline .tar.gz bundle of assistive ONNX models to verify and extract into --models-dir.",
    )
    p.add_argument(
        "--hoop-onnx",
        type=Path,
        default=None,
        help="Override hoop_seg.onnx with a custom/retrained ONNX model file.",
    )
    p.add_argument(
        "--dancer-onnx",
        type=Path,
        default=None,
        help="Override dancer_parse.onnx with a custom/retrained ONNX model file.",
    )
    p.add_argument(
        "--hand-onnx",
        type=Path,
        default=None,
        help="Override hand_refine.onnx with a custom/retrained ONNX model file.",
    )

    p.add_argument(
        "--min-speck-area",
        type=int,
        default=350,
        help="Minimum connected-component pixel area to keep (0 disables speck removal; default: 350).",
    )
    p.add_argument(
        "--erase-overlay",
        action="append",
        default=[],
        metavar="x0,y0,x1,y1",
        help="Heal a static corner watermark/text box (repeatable).",
    )
    p.add_argument(
        "--decontaminate",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Decontaminate exterior background color on edges (default: enabled).",
    )
    p.add_argument(
        "--decontam-method",
        choices=("ml", "local", "off"),
        default=None,
        help="Foreground color decontamination solver: 'ml' (PyMatting multi-level, default), 'local' (fast edge unmix), or 'off'.",
    )
    p.add_argument(
        "--outline",
        "--bright-outline",
        dest="outline",
        choices=("cutout", "border", "off"),
        default=None,
        help=(
            "Bright background outline & hair-to-shoulder pocket handling: "
            "'cutout' (default: ViTMatte/EdgeMatte refinement + ML decontamination + rim fade), "
            "'border' (clean cutout + smooth fading outer border), or 'off' (legacy v0.2 pipeline)."
        ),
    )
    p.add_argument(
        "--no-outline",
        "--no-bright-outline",
        action="store_const",
        const="off",
        dest="outline",
        help="Disable bright-outline refinement and border (alias for --outline off).",
    )
    p.add_argument(
        "--outline-fade",
        "--bright-outline-fade",
        dest="outline_fade",
        type=float,
        default=None,
        help="Strength of perceptual rim calming & bright-edge fade (0.0..2.0; default: 1.0).",
    )
    p.add_argument(
        "--matting-model",
        "--refine-model",
        dest="matting_model",
        choices=("auto", "vitmatte-stream-ft", "vitmatte-small-d646", "vitmatte-small", "vitmatte-base", "fallback", "off"),
        default=None,
        help=(
            "Stage-2 trimap-guided alpha matting refiner: 'auto' (default: prefers cached fine-tuned stream DCM -> "
            "vitmatte-small-d646 -> vitmatte-small, with offline fallback), 'vitmatte-stream-ft', "
            "'vitmatte-small-d646', 'vitmatte-small', 'vitmatte-base', 'fallback', or 'off'."
        ),
    )
    p.add_argument(
        "--matting-onnx",
        "--refine-onnx",
        dest="matting_onnx",
        type=Path,
        default=None,
        help="Path to local offline ONNX model file for Stage-2 ViTMatte refinement.",
    )
    p.add_argument(
        "--edge-matte",
        choices=("auto", "on", "off"),
        default="auto",
        help="Stage-3 temporal + lighting-matched EdgeMatteNet refiner ('auto' uses cached edge_matte.onnx when present and falls back to ML decontamination; default: auto).",
    )
    p.add_argument(
        "--edge-matte-onnx",
        type=Path,
        default=None,
        help="Path to temporal + lighting-matched EdgeMatteNet ONNX (joint alpha + neural foreground de-spill).",
    )
    p.add_argument(
        "--border-color",
        type=str,
        default=None,
        help="Outline border color for --outline border (default: #ffffff; supports hex #RRGGBB, R,G,B, or white/black/dark).",
    )
    p.add_argument(
        "--border-width",
        type=float,
        default=None,
        help="Outline border thickness in pixels at 512px reference size (default: 5.0; scales cleanly per output size).",
    )
    p.add_argument(
        "--border-fade",
        type=float,
        default=None,
        help="Border fade softness in [0.0..1.0] (0.0=crisp sticker border, 0.7=smooth outer fade [default], 1.0=soft glow).",
    )
    p.add_argument(
        "--border-opacity",
        type=float,
        default=None,
        help="Peak border opacity in [0.0..1.0] for --outline border (default: 0.90).",
    )
    p.add_argument(
        "--border-inset",
        type=float,
        default=None,
        help="Inward rim overlap in pixels at 512px reference size (default: 0.0 for faded border; e.g. 1.5 for crisp sticker border).",
    )

    p.add_argument(
        "--sizes",
        nargs="+",
        default=None,
        help="Output square emote sizes (default: 512 112 56 28).",
    )
    p.add_argument("--webp", action=argparse.BooleanOptionalAction, default=True, help="Export animated WebP (default: enabled).")
    p.add_argument("--gif", action=argparse.BooleanOptionalAction, default=True, help="Export transparent GIF (default: enabled).")
    p.add_argument(
        "--twitch",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Optimize <=112px GIFs under --max-gif-bytes (default: enabled).",
    )
    p.add_argument("--max-gif-bytes", type=int, default=1_000_000, help="Twitch GIF byte limit (default: 1000000).")
    p.add_argument("--png-frames", action=argparse.BooleanOptionalAction, default=True, help="Export RGBA PNG frame sequence (default: enabled).")
    p.add_argument("--preview", action=argparse.BooleanOptionalAction, default=True, help="Export QA preview contact sheet (default: enabled).")
    p.add_argument("--workers", type=int, default=0, help="CPU worker count for frame cleanup/resize (0 = auto).")
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    return p


def config_from_args(args: argparse.Namespace) -> CutoutConfig:
    """Resolve CutoutConfig from parsed CLI arguments and optional .py clip config."""
    cfg_kwargs: dict[str, object] = {}

    cfg_file = args.config
    positional_video: Path | None = None
    if args.input:
        in_path = Path(args.input).expanduser()
        if in_path.suffix.lower() == ".py":
            if cfg_file is not None:
                raise ValueError("Specify either a .py positional input or --config, not both")
            cfg_file = in_path
        else:
            positional_video = in_path

    if cfg_file is not None:
        cfg_kwargs.update(load_clip_config(cfg_file))

    if positional_video is not None:
        cfg_kwargs["video"] = positional_video
    if args.frames_dir is not None:
        cfg_kwargs["frames_dir"] = args.frames_dir.expanduser()
    if args.mattes_dir is not None:
        cfg_kwargs["mattes_dir"] = args.mattes_dir.expanduser()

    if args.start is not None:
        cfg_kwargs["start"] = args.start
    if args.duration is not None:
        cfg_kwargs["duration"] = args.duration
    if args.step is not None:
        cfg_kwargs["step"] = args.step
    if args.frames is not None:
        cfg_kwargs["frames"] = args.frames
    if args.frame_ms is not None:
        cfg_kwargs["frame_ms"] = args.frame_ms
    if args.fps is not None:
        cfg_kwargs["fps"] = args.fps

    if args.out is not None:
        cfg_kwargs["out_dir"] = args.out.expanduser()
    if args.name is not None:
        cfg_kwargs["name"] = args.name
    if args.work_dir is not None:
        cfg_kwargs["work_dir"] = args.work_dir.expanduser()
    if args.force:
        cfg_kwargs["force"] = True

    if args.view is not None:
        cfg_kwargs["view"] = args.view
    if args.x0 is not None:
        cfg_kwargs["view_x0"] = args.x0
    if args.y0 is not None:
        cfg_kwargs["view_y0"] = args.y0
    if args.drift is not None:
        cfg_kwargs["view_drift"] = args.drift
    cfg_kwargs["pad"] = args.pad
    cfg_kwargs["small_zoom"] = args.small_zoom

    if args.model is not None:
        cfg_kwargs["model"] = args.model
    if args.matte_onnx is not None:
        cfg_kwargs["matte_onnx"] = args.matte_onnx.expanduser()
    cfg_kwargs["device"] = args.device
    cfg_kwargs["assist"] = args.assist
    cfg_kwargs["cutout_mode"] = args.cutout_mode
    if args.models_dir is not None:
        cfg_kwargs["models_dir"] = args.models_dir.expanduser()
    if args.models_archive is not None:
        cfg_kwargs["models_archive"] = args.models_archive.expanduser()
    if args.hoop_onnx is not None:
        cfg_kwargs["hoop_onnx"] = args.hoop_onnx.expanduser()
    if args.dancer_onnx is not None:
        cfg_kwargs["dancer_onnx"] = args.dancer_onnx.expanduser()
    if args.hand_onnx is not None:
        cfg_kwargs["hand_onnx"] = args.hand_onnx.expanduser()

    cfg_kwargs["min_speck_area"] = args.min_speck_area
    cfg_kwargs["erase_overlays"] = tuple(parse_overlay_box(s) for s in args.erase_overlay)
    cfg_kwargs["decontaminate"] = args.decontaminate
    if args.outline is not None:
        cfg_kwargs["outline"] = args.outline
    if args.outline_fade is not None:
        if args.outline_fade < 0.0 or args.outline_fade > 2.0:
            raise ValueError(f"--outline-fade must be in [0.0, 2.0], got {args.outline_fade}")
        cfg_kwargs["outline_fade"] = float(args.outline_fade)
    if args.matting_model is not None:
        cfg_kwargs["matting_model"] = args.matting_model
    if args.matting_onnx is not None:
        cfg_kwargs["matting_onnx"] = args.matting_onnx.expanduser()
    cfg_kwargs["edge_matte"] = args.edge_matte
    if args.edge_matte_onnx is not None:
        cfg_kwargs["edge_matte_onnx"] = args.edge_matte_onnx.expanduser()
    if args.decontam_method is not None:
        cfg_kwargs["decontam_method"] = args.decontam_method
        if args.decontam_method == "off":
            cfg_kwargs["decontaminate"] = False
    elif not args.decontaminate:
        cfg_kwargs["decontam_method"] = "off"
    if args.border_color is not None:
        cfg_kwargs["border_color"] = parse_border_color(args.border_color)
    if args.border_width is not None:
        if args.border_width < 0.0:
            raise ValueError(f"--border-width must be >= 0, got {args.border_width}")
        cfg_kwargs["border_width"] = float(args.border_width)
    if args.border_fade is not None:
        if args.border_fade < 0.0 or args.border_fade > 1.0:
            raise ValueError(f"--border-fade must be in [0.0, 1.0], got {args.border_fade}")
        cfg_kwargs["border_fade"] = float(args.border_fade)
    if args.border_opacity is not None:
        if args.border_opacity < 0.0 or args.border_opacity > 1.0:
            raise ValueError(f"--border-opacity must be in [0.0, 1.0], got {args.border_opacity}")
        cfg_kwargs["border_opacity"] = float(args.border_opacity)
    if args.border_inset is not None:
        if args.border_inset < 0.0:
            raise ValueError(f"--border-inset must be >= 0, got {args.border_inset}")
        cfg_kwargs["border_inset"] = float(args.border_inset)

    if args.sizes is not None:
        cfg_kwargs["sizes"] = parse_sizes(args.sizes)
    cfg_kwargs["webp"] = args.webp
    cfg_kwargs["gif"] = args.gif
    cfg_kwargs["twitch"] = args.twitch
    cfg_kwargs["max_gif_bytes"] = args.max_gif_bytes
    cfg_kwargs["png_frames"] = args.png_frames
    cfg_kwargs["preview"] = args.preview
    cfg_kwargs["workers"] = args.workers

    cfg = CutoutConfig(**cfg_kwargs)  # type: ignore[arg-type]
    if cfg.video is None and cfg.frames_dir is None:
        raise ValueError("Provide a video file, a .py clip config, or --frames-dir")
    return cfg


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point."""
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    try:
        cfg = config_from_args(args)
        run_pipeline(cfg)
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
