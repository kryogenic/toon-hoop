"""Cutout matte cleanup, overlay healing, edge color decontamination, and multi-size rendering."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import dataclass
import multiprocessing
import os
from pathlib import Path
import time
from typing import Any, Callable
import zipfile

import cv2
import numpy as np
from PIL import Image
from scipy import ndimage as ndi

from emote_cutout.assist import (
    AssistArtifacts,
    fuse_assisted_alpha,
    run_assist_pipeline,
)
from emote_cutout.config import CutoutConfig
from emote_cutout.export import (
    build_preview_sheet,
    output_stem_for_size,
    write_cutout_gif,
    write_png_frames,
    write_webp,
)
from emote_cutout.extract import (
    extract_video_frames,
    generate_mattes,
    list_sorted_images,
)
from emote_cutout.framing import FramingPlan, build_framing_plan
from emote_cutout.models import resolve_models


@dataclass(frozen=True)
class CutoutResult:
    """Summary of rendered outputs from run_pipeline()."""

    out_dir: Path
    work_dir: Path
    stem: str
    nf: int
    frame_ms: int
    framing: FramingPlan
    webp_paths: tuple[Path, ...]
    gif_paths: tuple[Path, ...]
    png_frames_dir: Path | None
    preview_path: Path | None
    assist_used: bool = False


def normalize_alpha(
    matte_u8: np.ndarray,
    alpha_low: float = 4.0,
    alpha_high: float = 248.0,
) -> np.ndarray:
    """Normalize BiRefNet matte tail/plateau [alpha_low..alpha_high] -> [0.0..1.0]."""
    denom = max(float(alpha_high) - float(alpha_low), 1.0)
    return np.clip((matte_u8.astype(np.float32) - float(alpha_low)) / denom, 0.0, 1.0)


def remove_specks(alpha_f: np.ndarray, min_speck_area: int = 350) -> np.ndarray:
    """Drop tiny disconnected background specks while keeping the main subject and border-split props."""
    if min_speck_area <= 0:
        return alpha_f
    fg_bin = (alpha_f > 0.01).astype(np.uint8)
    n_cc, lab_cc, st_cc, _ = cv2.connectedComponentsWithStats(fg_bin)
    if n_cc <= 2:
        return alpha_f
    big = 1 + int(np.argmax(st_cc[1:, cv2.CC_STAT_AREA]))
    drop_ids = [
        c
        for c in range(1, n_cc)
        if c != big and int(st_cc[c, cv2.CC_STAT_AREA]) < min_speck_area
    ]
    if not drop_ids:
        return alpha_f
    out = alpha_f.copy()
    out[np.isin(lab_cc, drop_ids)] = 0.0
    return out


def heal_overlay_box(rgb_u8: np.ndarray, matte_u8: np.ndarray, box: tuple[int, int, int, int]) -> None:
    """In-place heal of static corner overlay/watermark box when foreground crosses behind it."""
    fh, fw = matte_u8.shape[:2]
    wx0 = max(0, min(fw, int(box[0])))
    wy0 = max(0, min(fh, int(box[1])))
    wx1 = max(0, min(fw, int(box[2])))
    wy1 = max(0, min(fh, int(box[3])))
    if wx1 <= wx0 or wy1 <= wy0:
        return

    patch_m = matte_u8[wy0:wy1, wx0:wx1]
    if int(patch_m.max()) == 0:
        return

    patch_rgb = rgb_u8[wy0:wy1, wx0:wx1]
    r = patch_rgb[..., 0].astype(np.int16)
    g = patch_rgb[..., 1].astype(np.int16)
    b = patch_rgb[..., 2].astype(np.int16)

    is_warm_or_skin = ((g >= 85) & (g >= b + 20)) | ((r >= 70) & (r >= b + 10) & (r >= g - 15))
    is_text = (~is_warm_or_skin) & ((b >= g - 2) | (np.maximum(np.maximum(r, g), b) < 75))
    is_text = cv2.dilate(is_text.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))) > 0

    valid_fg = (patch_m >= 110) & (~is_text)
    if int(valid_fg.sum()) < 25:
        matte_u8[wy0:wy1, wx0:wx1] = 0
        return

    m_closed = cv2.morphologyEx(patch_m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
    m_smooth = cv2.morphologyEx(m_closed, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))
    out_m = np.where(is_text, m_smooth, patch_m)
    near_text = cv2.dilate(is_text.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    out_m = np.where(near_text, cv2.GaussianBlur(out_m, (0, 0), 0.9), out_m)

    _, idx = ndi.distance_transform_edt(~valid_fg, return_distances=True, return_indices=True)
    out_rgb = patch_rgb.astype(np.float32).copy()
    target = is_text & (out_m > 0)
    out_rgb[target] = out_rgb[idx[0], idx[1]][target]
    w_valid = valid_fg.astype(np.float32)
    num = cv2.GaussianBlur(out_rgb * w_valid[..., None], (0, 0), 2.2)
    den = cv2.GaussianBlur(w_valid, (0, 0), 2.2)[..., None]
    sm = np.where(den > 1e-4, num / np.maximum(den, 1e-4), out_rgb)
    out_rgb[target] = sm[target]

    rgb_u8[wy0:wy1, wx0:wx1] = np.clip(np.round(out_rgb), 0, 255).astype(np.uint8)
    matte_u8[wy0:wy1, wx0:wx1] = np.clip(np.round(out_m), 0, 255).astype(np.uint8)


def decontaminate_edges(rgb_f32: np.ndarray, alpha_f: np.ndarray) -> np.ndarray:
    """Remove exterior background color bleed on semi-transparent foreground edges (0 < alpha < 0.96)."""
    fh, FW = alpha_f.shape[:2]
    ys, xs = np.nonzero(alpha_f > 0.0)
    out = rgb_f32.copy()
    if len(ys) == 0:
        return out

    by0 = max(0, int(ys.min()) - 24)
    by1 = min(fh, int(ys.max()) + 25)
    bx0 = max(0, int(xs.min()) - 24)
    bx1 = min(FW, int(xs.max()) + 25)

    a_box = alpha_f[by0:by1, bx0:bx1]
    rgb_box = out[by0:by1, bx0:bx1]
    semi = (a_box > 0.0) & (a_box < 0.96)
    if not semi.any():
        return out

    solid = a_box >= 0.92
    if not solid.any():
        solid = a_box >= 0.50
    if not solid.any():
        return out

    sw = solid.astype(np.float32)
    sw_blur = cv2.GaussianBlur(sw, (0, 0), 1.2)[..., None] + 1e-5
    rgb_solid_sm = cv2.GaussianBlur(rgb_box * sw[..., None], (0, 0), 1.2) / sw_blur
    _, idx = ndi.distance_transform_edt(~solid, return_distances=True, return_indices=True)
    c_ref = rgb_solid_sm[idx[0], idx[1]]

    bg_mask = (a_box == 0.0).astype(np.float32)
    bg_w = cv2.GaussianBlur(bg_mask, (0, 0), 6.0)[..., None]
    bg_rgb = cv2.GaussianBlur(rgb_box * bg_mask[..., None], (0, 0), 6.0)
    has_bg = bg_w[..., 0] > 1e-3

    a_s = a_box[semi][..., None]
    obs_s = rgb_box[semi]
    ref_s = c_ref[semi]
    bg_s = np.where(
        has_bg[semi][..., None],
        bg_rgb[semi] / np.maximum(bg_w[semi], 1e-3),
        obs_s,
    )

    unmixed = (obs_s - (1.0 - a_s) * bg_s) / np.maximum(a_s, 0.22)
    unmixed = np.clip(unmixed, np.minimum(ref_s, obs_s) - 10.0, np.maximum(ref_s, obs_s) + 22.0)
    unmixed = np.clip(unmixed, ref_s - 24.0, ref_s + 24.0)

    t_ref = np.clip((0.38 - a_s) / 0.38, 0.0, 1.0)
    clean_fg = (1.0 - t_ref) * unmixed + t_ref * ref_s
    w_apply = np.clip((0.96 - a_s) / 0.21, 0.0, 1.0)
    rgb_box[semi] = np.clip((1.0 - w_apply) * obs_s + w_apply * clean_fg, 0.0, 255.0)
    return out


def render_premultiplied_sizes(
    rgb_clean: np.ndarray,
    alpha_f: np.ndarray,
    plan: FramingPlan,
    k: int,
    sizes: tuple[int, ...],
) -> dict[int, np.ndarray]:
    """Premultiply float32 RGBA, frame with alpha=0 padding, and INTER_AREA downsample per size."""
    fh, fw = alpha_f.shape[:2]
    pre = np.empty((fh, fw, 4), dtype=np.float32)
    pre[..., :3] = rgb_clean * alpha_f[..., None]
    pre[..., 3] = alpha_f * 255.0

    vx0, vy0 = plan.view_origin(k)
    rendered: dict[int, np.ndarray] = {}
    for px in sizes:
        zx0, zy0, v_sub = plan.zoom_window_for_size(k, px)
        vs = max(px, int(round(v_sub)))
        s_crop = float(vs) / max(float(v_sub), 1.0)
        ox = vx0 + zx0
        oy = vy0 + zy0
        mat = np.float32([[s_crop, 0.0, -ox * s_crop], [0.0, s_crop, -oy * s_crop]])
        view_pre = cv2.warpAffine(
            pre,
            mat,
            (vs, vs),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0.0, 0.0, 0.0, 0.0),
        )
        small_pre = cv2.resize(view_pre, (px, px), interpolation=cv2.INTER_AREA)
        a_out = np.clip(np.round(small_pre[..., 3]), 0.0, 255.0).astype(np.uint8)
        a_norm = small_pre[..., 3:4] / 255.0
        rgb_out = np.where(a_norm > 1e-4, small_pre[..., :3] / np.maximum(a_norm, 1e-4), 0.0)
        rgb_u8 = np.clip(np.round(rgb_out), 0.0, 255.0).astype(np.uint8)
        rgb_u8[a_out == 0] = 0
        rendered[px] = np.dstack([rgb_u8, a_out])
    return rendered


def _scan_matte_geometry(
    matte_paths: list[Path],
    alpha_low: float,
    alpha_high: float,
    min_speck_area: int,
    assist_artifacts: AssistArtifacts | None = None,
    cutout_mode: str = "full",
) -> tuple[int, int, list[tuple[int, int, int, int] | None], list[float | None]]:
    """Measure frame size, cleaned foreground bboxes, and horizontal centroids across mattes."""
    bboxes: list[tuple[int, int, int, int] | None] = []
    centroids_x: list[float | None] = []
    fw, fh = 0, 0

    for k, mp in enumerate(matte_paths):
        m = cv2.imread(str(mp), cv2.IMREAD_GRAYSCALE)
        if m is None:
            raise FileNotFoundError(f"Failed to read matte image: {mp}")
        fh, fw = m.shape[:2]
        alpha_f = remove_specks(normalize_alpha(m, alpha_low, alpha_high), min_speck_area=min_speck_area)
        if assist_artifacts is not None:
            d_lab = cv2.imread(str(assist_artifacts.dancer_paths[k]), cv2.IMREAD_GRAYSCALE)
            s_u8 = cv2.imread(str(assist_artifacts.seg_paths[k]), cv2.IMREAD_GRAYSCALE)
            if d_lab is not None:
                if cutout_mode == "dancer-only":
                    alpha_f = np.maximum(alpha_f, (d_lab > 0).astype(np.float32))
                    if s_u8 is not None:
                        d_keep = cv2.dilate((d_lab > 0).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
                        alpha_f = np.where((s_u8 > 127) & (~d_keep), 0.0, alpha_f)
                else:
                    alpha_f = np.maximum(alpha_f, (d_lab > 0).astype(np.float32))
                    if s_u8 is not None:
                        alpha_f = np.maximum(alpha_f, (s_u8 > 127).astype(np.float32))
        ys, xs = np.nonzero(alpha_f > 0.05)
        if len(ys) == 0:
            bboxes.append(None)
            centroids_x.append(None)
            continue
        bboxes.append((int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1))
        col_weights = alpha_f.sum(axis=0, dtype=np.float64)
        total_w = float(col_weights.sum())
        if total_w > 1e-3:
            cx = float((col_weights * np.arange(fw, dtype=np.float64)).sum() / total_w)
            centroids_x.append(cx)
        else:
            centroids_x.append(0.5 * (int(xs.min()) + int(xs.max())))

    return fw, fh, bboxes, centroids_x


@dataclass(frozen=True)
class _FrameJob:
    k: int
    frame_path: Path
    matte_path: Path
    plan: FramingPlan
    sizes: tuple[int, ...]
    alpha_low: float
    alpha_high: float
    min_speck_area: int
    erase_overlays: tuple[tuple[int, int, int, int], ...]
    decontaminate: bool
    clean_bg_path: Path | None = None
    seg_path: Path | None = None
    prob_path: Path | None = None
    dancer_path: Path | None = None
    hand_boxes: tuple[tuple[int, int, int, np.ndarray], ...] = ()
    cutout_mode: str = "full"


def _process_frame_job(job: _FrameJob) -> tuple[int, dict[int, bytes]]:
    bgr = cv2.imread(str(job.frame_path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"Failed to read frame image: {job.frame_path}")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    m = cv2.imread(str(job.matte_path), cv2.IMREAD_GRAYSCALE)
    if m is None:
        raise FileNotFoundError(f"Failed to read matte image: {job.matte_path}")
    if m.shape[:2] != rgb.shape[:2]:
        m = cv2.resize(m, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_LINEAR)

    for box in job.erase_overlays:
        heal_overlay_box(rgb, m, box)

    alpha_f = normalize_alpha(m, job.alpha_low, job.alpha_high)
    alpha_f = remove_specks(alpha_f, min_speck_area=job.min_speck_area)

    if (
        job.clean_bg_path is not None
        and job.seg_path is not None
        and job.dancer_path is not None
    ):
        bg_bgr = cv2.imread(str(job.clean_bg_path), cv2.IMREAD_COLOR)
        seg_u8 = cv2.imread(str(job.seg_path), cv2.IMREAD_GRAYSCALE)
        dancer_lab = cv2.imread(str(job.dancer_path), cv2.IMREAD_GRAYSCALE)
        prob_u8 = cv2.imread(str(job.prob_path), cv2.IMREAD_GRAYSCALE) if job.prob_path is not None else None
        if bg_bgr is not None and seg_u8 is not None and dancer_lab is not None:
            clean_bg = cv2.cvtColor(bg_bgr, cv2.COLOR_BGR2RGB)
            alpha_f = fuse_assisted_alpha(
                rgb_u8=rgb,
                a_pm=alpha_f,
                clean_bg_u8=clean_bg,
                seg_u8=seg_u8,
                dancer_lab=dancer_lab,
                hoop_prob_u8=prob_u8,
                hand_boxes=job.hand_boxes,
                cutout_mode=job.cutout_mode,
            )

    rgb_f32 = rgb.astype(np.float32)
    if job.decontaminate:
        rgb_f32 = decontaminate_edges(rgb_f32, alpha_f)

    rendered = render_premultiplied_sizes(rgb_f32, alpha_f, job.plan, job.k, job.sizes)
    return job.k, {px: arr.tobytes() for px, arr in rendered.items()}


def _running_inside_zipapp() -> bool:
    try:
        mod_file = Path(__file__).resolve()
        for parent in mod_file.parents:
            if parent.is_file() and zipfile.is_zipfile(parent):
                return True
    except Exception:
        pass
    return False


def run_pipeline(
    cfg: CutoutConfig,
    session_factory: Callable[[], Any] | None = None,
) -> CutoutResult:
    """Execute the full standalone emote-cutout pipeline."""
    t0 = time.time()
    stem = cfg.resolved_stem()
    work_dir = cfg.resolved_work_dir()
    out_dir = cfg.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)

    src_fps: float | None = None
    if cfg.frames_dir is not None:
        frame_paths = list_sorted_images(cfg.frames_dir)
        if cfg.frames is not None:
            frame_paths = frame_paths[:cfg.frames]
        if not frame_paths:
            raise FileNotFoundError(f"No frame images found in {cfg.frames_dir}")
    elif cfg.video is not None:
        frame_paths, src_fps = extract_video_frames(
            video=cfg.video,
            work_dir=work_dir,
            start=cfg.start,
            step=cfg.step,
            frames=cfg.frames,
            duration=cfg.duration,
            frame_zoom=cfg.frame_zoom,
            force=cfg.force,
        )
    else:
        raise ValueError("Provide a video/config input or --frames-dir")

    nf = len(frame_paths)
    if cfg.frame_ms is not None:
        frame_ms = max(10, int(cfg.frame_ms))
    elif cfg.fps is not None:
        frame_ms = max(10, int(round(1000.0 / float(cfg.fps))))
    elif src_fps is not None and src_fps > 0:
        frame_ms = max(20, int(round(1000.0 * max(cfg.step, 1) / src_fps)))
    else:
        frame_ms = 80

    if cfg.mattes_dir is not None:
        matte_paths = list_sorted_images(cfg.mattes_dir)
        if len(matte_paths) < nf:
            raise RuntimeError(
                f"--mattes-dir has {len(matte_paths)} mattes, fewer than {nf} frames"
            )
        matte_paths = matte_paths[:nf]
    else:
        matte_paths = generate_mattes(
            frame_paths=frame_paths,
            work_dir=work_dir,
            model=cfg.model,
            device=cfg.device,
            matte_onnx=cfg.matte_onnx,
            matte_crop=cfg.matte_crop,
            force=cfg.force,
            session_factory=session_factory,
        )

    assist_artifacts: AssistArtifacts | None = None
    model_paths = resolve_models(
        assist=cfg.assist,
        models_dir=cfg.models_dir,
        models_archive=cfg.models_archive,
    )
    if model_paths is not None:
        assist_artifacts = run_assist_pipeline(
            frame_paths=frame_paths,
            matte_paths=matte_paths,
            model_paths=model_paths,
            work_dir=work_dir,
            heads=cfg.heads,
            device=cfg.device,
            force=cfg.force,
        )

    fw, fh, bboxes, centroids_x = _scan_matte_geometry(
        matte_paths=matte_paths,
        alpha_low=cfg.alpha_low,
        alpha_high=cfg.alpha_high,
        min_speck_area=cfg.min_speck_area,
        assist_artifacts=assist_artifacts,
        cutout_mode=cfg.cutout_mode,
    )
    plan = build_framing_plan(
        frame_w=fw,
        frame_h=fh,
        nf=nf,
        bboxes=bboxes,
        centroids_x=centroids_x,
        view=cfg.view,
        view_x0=cfg.view_x0,
        view_y0=cfg.view_y0,
        view_drift=cfg.view_drift,
        pad=cfg.pad,
        small_zoom=cfg.small_zoom,
        heads=cfg.heads,
    )
    print(
        f"framing: view={plan.view} origin=({plan.view_x0:.1f}, {plan.view_y0:.1f}) "
        f"drift={plan.view_drift:.1f} nf={nf} frame_ms={frame_ms}",
        flush=True,
    )

    sizes = cfg.sizes
    workers = cfg.workers if cfg.workers > 0 else min(8, os.cpu_count() or 1)
    jobs = [
        _FrameJob(
            k=k,
            frame_path=frame_paths[k],
            matte_path=matte_paths[k],
            plan=plan,
            sizes=sizes,
            alpha_low=cfg.alpha_low,
            alpha_high=cfg.alpha_high,
            min_speck_area=cfg.min_speck_area,
            erase_overlays=cfg.erase_overlays,
            decontaminate=cfg.decontaminate,
            clean_bg_path=assist_artifacts.clean_bg_path if assist_artifacts is not None else None,
            seg_path=assist_artifacts.seg_paths[k] if assist_artifacts is not None else None,
            prob_path=assist_artifacts.prob_paths[k] if assist_artifacts is not None else None,
            dancer_path=assist_artifacts.dancer_paths[k] if assist_artifacts is not None else None,
            hand_boxes=assist_artifacts.hand_boxes.get(k, ()) if assist_artifacts is not None else (),
            cutout_mode=cfg.cutout_mode,
        )
        for k in range(nf)
    ]

    sets_np: dict[int, list[np.ndarray]] = {s: [None] * nf for s in sizes}  # type: ignore[list-item]
    sets_pil: dict[int, list[Image.Image]] = {s: [None] * nf for s in sizes}  # type: ignore[list-item]

    def _consume(results_iter: Any) -> None:
        for k, rendered in results_iter:
            for s in sizes:
                arr = np.frombuffer(rendered[s], dtype=np.uint8).reshape(s, s, 4).copy()
                sets_np[s][k] = arr
                sets_pil[s][k] = Image.fromarray(arr, "RGBA")

    if workers <= 1 or nf <= 2:
        _consume(map(_process_frame_job, jobs))
    elif nf <= 24 or _running_inside_zipapp():
        with ThreadPoolExecutor(max_workers=workers) as pool:
            _consume(pool.map(_process_frame_job, jobs))
    else:
        try:
            ctx = multiprocessing.get_context("spawn")
            with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as pool:
                _consume(pool.map(_process_frame_job, jobs, chunksize=4))
        except Exception:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                _consume(pool.map(_process_frame_job, jobs))

    print(f"cutout rendered {nf} frames across sizes {sizes} in {time.time() - t0:.2f}s", flush=True)

    png_frames_dir: Path | None = None
    if cfg.png_frames:
        png_frames_dir = out_dir / f"{stem}-frames"
        max_sz = max(sizes)
        write_png_frames(sets_pil[max_sz], png_frames_dir, workers=workers)

    webp_paths: list[Path] = []
    gif_paths: list[Path] = []
    for s in sizes:
        size_stem = output_stem_for_size(stem, s, sizes)
        if cfg.webp:
            wp = out_dir / f"{size_stem}.webp"
            write_webp(sets_pil[s], wp, frame_ms=frame_ms)
            webp_paths.append(wp)
        if cfg.gif:
            gp = out_dir / f"{size_stem}.gif"
            write_cutout_gif(
                sets_np[s],
                gp,
                frame_ms=frame_ms,
                twitch_limit=(cfg.twitch and s <= 112),
                max_gif_bytes=cfg.max_gif_bytes,
            )
            gif_paths.append(gp)

    preview_path: Path | None = None
    if cfg.preview:
        preview_path = out_dir / f"{stem}-preview.png"
        build_preview_sheet(sets_pil, sizes, preview_path)

    print(f"completed all exports in {time.time() - t0:.2f}s", flush=True)
    return CutoutResult(
        out_dir=out_dir,
        work_dir=work_dir,
        stem=stem,
        nf=nf,
        frame_ms=frame_ms,
        framing=plan,
        webp_paths=tuple(webp_paths),
        gif_paths=tuple(gif_paths),
        png_frames_dir=png_frames_dir,
        preview_path=preview_path,
        assist_used=assist_artifacts is not None,
    )
