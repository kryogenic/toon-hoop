"""Animated WebP, Twitch <1MB ordered-Bayer GIF, RGBA PNG frames, and QA contact sheet export."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
from tempfile import NamedTemporaryFile

import cv2
import numpy as np
from PIL import Image

from emote_cutout.extract import require_binary

PHOTO_MIN_COLOURS = 64
GIF_MAX_COLOURS = 255
DARK_BG = (24, 24, 27)
LIGHT_BG = (239, 239, 241)


def output_stem_for_size(stem: str, size: int, sizes: tuple[int, ...]) -> str:
    """Return '<stem>' for the primary size (512 or sizes[0] if 512 absent), else '<stem>-<size>'."""
    primary = 512 if 512 in sizes else sizes[0]
    return stem if size == primary else f"{stem}-{size}"


def write_png_frames(pil_frames: list[Image.Image], frames_dir: Path, workers: int = 4) -> None:
    """Write full-resolution RGBA PNG sequence frame-01.png .. into frames_dir."""
    frames_dir.mkdir(parents=True, exist_ok=True)
    # Remove stale numbered frames if re-running with fewer frames
    for stale in frames_dir.glob("frame-*.png"):
        stale.unlink()

    def _save(pair: tuple[int, Image.Image]) -> None:
        idx, im = pair
        im.save(frames_dir / f"frame-{idx + 1:02d}.png")

    if workers <= 1 or len(pil_frames) <= 4:
        for pair in enumerate(pil_frames):
            _save(pair)
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            list(pool.map(_save, enumerate(pil_frames)))
    print(f"wrote {len(pil_frames)} PNG frames in {frames_dir}", flush=True)


def write_webp(pil_frames: list[Image.Image], out: Path, frame_ms: int) -> int:
    """Write lossless full-8-bit-alpha animated WebP."""
    save_kwargs: dict[str, object] = {
        "lossless": True,
        "quality": 100,
        "method": 4,
    }
    if len(pil_frames) > 1:
        save_kwargs.update(
            {
                "save_all": True,
                "append_images": pil_frames[1:],
                "duration": int(frame_ms),
                "loop": 0,
            }
        )
    pil_frames[0].save(out, **save_kwargs)
    sz = out.stat().st_size
    print(f"wrote {out.name} {pil_frames[0].width}x{pil_frames[0].height} {len(pil_frames)} frames {sz:,} bytes", flush=True)
    return sz


def prepare_gif_frames(rgba_list: list[np.ndarray], denoise_small: bool = False) -> list[np.ndarray]:
    """Apply clean 1-bit alpha threshold (alpha >= 128) on decontaminated RGB."""
    out: list[np.ndarray] = []
    for f in rgba_list:
        keep = f[..., 3] >= 128
        rgb = f[..., :3]
        if denoise_small and max(f.shape[:2]) <= 112:
            rgb = cv2.bilateralFilter(rgb, d=5, sigmaColor=11, sigmaSpace=5)
        rgba = np.zeros_like(f)
        rgba[..., :3] = np.where(keep[..., None], rgb, 0)
        rgba[..., 3] = np.where(keep, 255, 0)
        out.append(rgba)
    return out


def encode_ffmpeg_gif(
    frames: list[np.ndarray],
    out: Path,
    colours: int,
    duration_ms: int,
    dither: str = "bayer:bayer_scale=4",
    per_frame_palette: bool = False,
) -> int:
    """Encode RGBA frames to transparent GIF via FFmpeg palettegen/paletteuse."""
    ffmpeg = require_binary("ffmpeg")
    ms = max(20, int(round(duration_ms / 10.0)) * 10)
    h, w = frames[0].shape[:2]
    fps = 1000.0 / ms
    max_colors = min(256, max(2, colours + 1))

    if per_frame_palette:
        vf = (
            f"split[s0][s1];"
            f"[s0]palettegen=max_colors={max_colors}:reserve_transparent=1:stats_mode=single[p];"
            f"[s1][p]paletteuse=new=1:dither={dither}:alpha_threshold=128"
        )
    else:
        vf = (
            f"split[s0][s1];"
            f"[s0]palettegen=max_colors={max_colors}:reserve_transparent=1:stats_mode=full[p];"
            f"[s1][p]paletteuse=dither={dither}:alpha_threshold=128"
        )

    raw = b"".join(np.ascontiguousarray(f, np.uint8).tobytes() for f in frames)
    subprocess.run(
        [
            ffmpeg,
            "-v", "error",
            "-y",
            "-f", "rawvideo",
            "-pix_fmt", "rgba",
            "-s", f"{w}x{h}",
            "-framerate", f"{fps:.6f}",
            "-i", "-",
            "-lavfi", vf,
            "-gifflags", "+transdiff",
            "-loop", "0",
            str(out),
        ],
        input=raw,
        check=True,
    )
    with Image.open(out) as gif:
        n_frames = getattr(gif, "n_frames", 1)
        if n_frames != len(frames):
            raise RuntimeError(f"{out.name}: wrote {n_frames} frames, expected {len(frames)}")
    return out.stat().st_size


def _max_colours_under(
    encode_fn,
    tmp: Path,
    max_bytes: int,
    min_c: int,
    max_c: int,
) -> tuple[int, int, bytes] | None:
    sz_max = encode_fn(max_c, tmp)
    if sz_max <= max_bytes:
        return max_c, sz_max, tmp.read_bytes()
    if max_c <= min_c:
        return None
    sz_min = encode_fn(min_c, tmp)
    if sz_min > max_bytes:
        return None
    best = (min_c, sz_min, tmp.read_bytes())
    lo, hi = min_c + 1, max_c - 1
    while lo <= hi:
        mid = (lo + hi) // 2
        got = encode_fn(mid, tmp)
        if got <= max_bytes:
            if mid > best[0] or (mid == best[0] and got > best[1]):
                best = (mid, got, tmp.read_bytes())
            lo = mid + 1
        else:
            hi = mid - 1
    return best


def write_cutout_gif(
    rgba_frames: list[np.ndarray],
    out: Path,
    frame_ms: int,
    twitch_limit: bool,
    max_gif_bytes: int = 1_000_000,
) -> int:
    """Write transparent GIF, optimizing palette & frame-stride under max_gif_bytes when twitch_limit is True."""
    h, w = rgba_frames[0].shape[:2]
    nf = len(rgba_frames)
    if not twitch_limit:
        clean = prepare_gif_frames(rgba_frames, denoise_small=False)
        sz = encode_ffmpeg_gif(
            clean,
            out,
            GIF_MAX_COLOURS,
            frame_ms,
            dither="bayer:bayer_scale=3",
            per_frame_palette=True,
        )
        print(f"wrote {out.name} {w}x{h} {nf} frames per-frame-255c {sz:,} bytes", flush=True)
        return sz

    clean_raw = prepare_gif_frames(rgba_frames, denoise_small=False)
    clean_dn = prepare_gif_frames(rgba_frames, denoise_small=True)

    with NamedTemporaryFile(suffix=".gif", dir=out.parent, delete=False) as tf:
        tmp = Path(tf.name)
    try:
        for label, seq, dith in (
            ("raw+bayer4", clean_raw, "bayer:bayer_scale=4"),
            ("denoise+bayer5", clean_dn, "bayer:bayer_scale=5"),
            ("denoise+none", clean_dn, "none"),
        ):
            res = _max_colours_under(
                lambda c, p: encode_ffmpeg_gif(seq, p, c, frame_ms, dither=dith, per_frame_palette=False),
                tmp,
                max_gif_bytes,
                min_c=PHOTO_MIN_COLOURS,
                max_c=GIF_MAX_COLOURS,
            )
            if res is not None:
                c_got, sz_got, payload = res
                if c_got >= 96 or nf <= 2:
                    out.write_bytes(payload)
                    print(
                        f"wrote {out.name} {w}x{h} {nf}/{nf} frames ({frame_ms}ms) "
                        f"{c_got}c [{label}] {sz_got:,} bytes",
                        flush=True,
                    )
                    return sz_got

        for step in (2, 3, 4, 5, 6, 8, 10, 12):
            sub_raw = clean_raw[::step]
            sub_dn = clean_dn[::step]
            if len(sub_dn) == 0:
                continue
            dur_ms = max(20, int(round(frame_ms * step / 10.0)) * 10)
            sz_pf = encode_ffmpeg_gif(
                sub_dn,
                tmp,
                GIF_MAX_COLOURS,
                dur_ms,
                dither="bayer:bayer_scale=4",
                per_frame_palette=True,
            )
            if sz_pf <= max_gif_bytes:
                out.write_bytes(tmp.read_bytes())
                print(
                    f"wrote {out.name} {w}x{h} {len(sub_dn)}/{nf} frames (step {step}, {dur_ms}ms) "
                    f"per-frame-255c {sz_pf:,} bytes",
                    flush=True,
                )
                return sz_pf

            for label, seq, dith in (
                ("raw+bayer4", sub_raw, "bayer:bayer_scale=4"),
                ("denoise+bayer5", sub_dn, "bayer:bayer_scale=5"),
                ("denoise+none", sub_dn, "none"),
            ):
                res = _max_colours_under(
                    lambda c, p: encode_ffmpeg_gif(seq, p, c, dur_ms, dither=dith, per_frame_palette=False),
                    tmp,
                    max_gif_bytes,
                    min_c=16 if step >= 6 else PHOTO_MIN_COLOURS,
                    max_c=GIF_MAX_COLOURS,
                )
                if res is not None:
                    c_got, sz_got, payload = res
                    out.write_bytes(payload)
                    print(
                        f"wrote {out.name} {w}x{h} {len(seq)}/{nf} frames (step {step}, {dur_ms}ms) "
                        f"{c_got}c [{label}] {sz_got:,} bytes",
                        flush=True,
                    )
                    return sz_got

        raise RuntimeError(f"Could not fit {out.name} under {max_gif_bytes} bytes")
    finally:
        tmp.unlink(missing_ok=True)


def on_solid_bg(im: Image.Image, bg: tuple[int, int, int], scale: int = 1) -> Image.Image:
    """Composite RGBA image onto a solid RGB background with optional nearest-neighbor upscaling."""
    base = Image.new("RGBA", im.size, tuple(bg) + (255,))
    base.alpha_composite(im)
    if scale != 1:
        base = base.resize((im.width * scale, im.height * scale), Image.Resampling.NEAREST)
    return base.convert("RGB")


def on_checker_bg(im: Image.Image, cell: int = 16) -> Image.Image:
    """Composite RGBA image onto a dark checkerboard background for alpha inspection."""
    w, h = im.size
    yy = (np.arange(h)[:, None] // cell) % 2
    xx = (np.arange(w)[None, :] // cell) % 2
    chk = np.where((yy ^ xx)[..., None] == 0, np.array([62, 62, 68], np.uint8), np.array([96, 96, 104], np.uint8))
    chk_rgba = np.dstack([chk, np.full((h, w), 255, np.uint8)])
    base = Image.fromarray(chk_rgba, "RGBA")
    base.alpha_composite(im)
    return base.convert("RGB")


def build_preview_sheet(
    sets_pil: dict[int, list[Image.Image]],
    sizes: tuple[int, ...],
    out: Path,
) -> int:
    """Write Dark + Light + Checkerboard QA contact sheet across representative frames and sizes."""
    primary_sz = max(sizes)
    nf = len(sets_pil[primary_sz])
    rep = [int(round(i * (nf - 1) / 9)) for i in range(min(10, nf))] if nf > 1 else [0]
    pad = 8
    tile_big = min(280, primary_sz)

    def make_row(tiles: list[Image.Image], bg: tuple[int, int, int]) -> Image.Image:
        rw = sum(t.width + pad for t in tiles) + pad
        rh = tiles[0].height + 2 * pad
        canvas = Image.new("RGB", (rw, rh), bg)
        x = pad
        for t in tiles:
            canvas.paste(t, (x, pad))
            x += t.width + pad
        return canvas

    strips: list[Image.Image] = []
    dark_big, light_big, chk_big = [], [], []
    for k in rep:
        im_scaled = sets_pil[primary_sz][k]
        if im_scaled.width != tile_big:
            im_scaled = im_scaled.resize((tile_big, tile_big), Image.Resampling.LANCZOS)
        d_im = np.array(on_solid_bg(im_scaled, DARK_BG))
        l_im = np.array(on_solid_bg(im_scaled, LIGHT_BG))
        c_im = np.array(on_checker_bg(im_scaled, cell=14))
        cv2.putText(d_im, f"k={k} (f{k + 1})", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (230, 230, 140), 1, cv2.LINE_AA)
        cv2.putText(l_im, f"k={k} (f{k + 1})", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (40, 40, 120), 1, cv2.LINE_AA)
        cv2.putText(c_im, f"k={k} alpha", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (245, 245, 245), 1, cv2.LINE_AA)
        dark_big.append(Image.fromarray(d_im))
        light_big.append(Image.fromarray(l_im))
        chk_big.append(Image.fromarray(c_im))

    strips.append(make_row(dark_big, DARK_BG))
    strips.append(make_row(light_big, LIGHT_BG))
    strips.append(make_row(chk_big, (44, 44, 50)))

    picks = [int(round(i * (nf - 1) / 19)) for i in range(min(20, nf))] if nf > 1 else [0]
    for sz in sorted((s for s in sizes if s < primary_sz), reverse=True):
        scale = max(1, int(round(112.0 / sz))) if sz <= 112 else 1
        strips.append(make_row([on_solid_bg(sets_pil[sz][k], DARK_BG, scale) for k in picks], DARK_BG))
        strips.append(make_row([on_solid_bg(sets_pil[sz][k], LIGHT_BG, scale) for k in picks], LIGHT_BG))

    total_w = max(s.width for s in strips)
    total_h = sum(s.height for s in strips)
    sheet = Image.new("RGB", (total_w, total_h), DARK_BG)
    y = 0
    for s in strips:
        sheet.paste(s, (0, y))
        y += s.height
    sheet.save(out)
    sz_bytes = out.stat().st_size
    print(f"wrote {out.name} {sheet.width}x{sheet.height} {sz_bytes:,} bytes", flush=True)
    return sz_bytes
