"""Cutout matte cleanup, overlay healing, edge color decontamination, and multi-size rendering."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import dataclass
import math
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
    ensure_writable_cupy_cache,
    extract_video_frames,
    generate_mattes,
    list_sorted_images,
)
from emote_cutout.framing import FramingPlan, build_framing_plan
from emote_cutout.matting import run_edge_matte_stage, run_matte_refinement_stage
from emote_cutout.models import resolve_edge_matte_model, resolve_matting_model, resolve_models
from emote_cutout.refine import apply_bright_outline_fade, fade_bright_outline_fallback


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
    matting_refined: bool = False
    outline: str = "cutout"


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


def remove_floating_artifacts(
    alpha_f: np.ndarray,
    min_speck_area: int = 350,
    seg_u8: np.ndarray | None = None,
    dancer_lab: np.ndarray | None = None,
    cutout_mode: str = "full",
) -> np.ndarray:
    """Post-processing pass removing disconnected background artifacts & faint specks outside the body outline.

    Operates at low visibility (alpha > 0.03) after all refinement/fade stages and before border
    compositing so floating wall blobs and faint haze islands cannot survive or get wrapped in a border.
    Preserves genuine off-body hoops (seg_u8 > 127) and border-split limbs/hands (dancer_lab > 0).
    """
    fh, fw = alpha_f.shape[:2]
    has_assist = dancer_lab is not None and dancer_lab.shape[:2] == (fh, fw)
    has_hoop = cutout_mode == "full" and seg_u8 is not None and seg_u8.shape[:2] == (fh, fw)

    out = alpha_f
    if has_assist:
        dan_mask = dancer_lab > 0
        hoop_mask = (seg_u8 > 127) if has_hoop else np.zeros((fh, fw), dtype=bool)
        subj_union = dan_mask | hoop_mask
        n_subj = int(subj_union.sum())
        if n_subj >= 200:
            ys_u, xs_u = np.nonzero(subj_union)
            subj_h = max(1, int(ys_u.max()) - int(ys_u.min()) + 1)
            r_env = int(np.clip(round(0.08 * subj_h), 28, 72))
            k_env = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_env + 1, 2 * r_env + 1))
            env = cv2.GaussianBlur(cv2.dilate(subj_union.astype(np.uint8), k_env).astype(np.float32), (0, 0), 3.0)
            out = np.where(env < 0.02, 0.0, out * np.clip(env, 0.0, 1.0)).astype(np.float32)
        elif int((out >= 0.80).sum()) < 15000:
            # Assist models see no dancer/hoop and there is no substantial solid foreground -> drop room noise
            return np.zeros_like(alpha_f)

    fg_bin = (out > 0.03).astype(np.uint8)
    n_cc, lab_cc, st_cc, _ = cv2.connectedComponentsWithStats(fg_bin)
    if n_cc <= 1:
        return out

    areas = st_cc[1:, cv2.CC_STAT_AREA]
    big = 1 + int(np.argmax(areas))
    main_area = int(st_cc[big, cv2.CC_STAT_AREA])

    drop_ids: list[int] = []
    for c in range(1, n_cc):
        comp = lab_cc == c
        # Drop pure low-alpha ghost haze (e.g., empty/off-frame wall residue with no solid pixels),
        # even if it is the largest component in the frame.
        comp_a = out[comp]
        if float(comp_a.max()) < 0.45 or float(np.percentile(comp_a, 95)) < 0.18:
            drop_ids.append(c)
            continue
        ar = int(st_cc[c, cv2.CC_STAT_AREA])
        x = int(st_cc[c, cv2.CC_STAT_LEFT])
        y = int(st_cc[c, cv2.CC_STAT_TOP])
        w = int(st_cc[c, cv2.CC_STAT_WIDTH])
        h = int(st_cc[c, cv2.CC_STAT_HEIGHT])
        touches_border = (x <= 1) or (y <= 1) or (x + w >= fw - 1) or (y + h >= fh - 1)

        if has_assist:
            ov_hoop = int((comp & (seg_u8 > 127)).sum()) if has_hoop else 0
            ov_dan = int((comp & (dancer_lab > 0)).sum())
            if c == big:
                # Even the largest component must overlap DancerParse or HoopSeg when assist is active;
                # also drop tiny isolated non-border hallucinations (< 8000px) on empty/off-camera frames.
                if (ov_dan + ov_hoop) < max(50, int(0.05 * ar)):
                    drop_ids.append(c)
                elif (not touches_border) and ar < 8000 and ov_hoop < 220 and int(dan_mask.sum()) < 12000:
                    drop_ids.append(c)
                continue
            min_hoop_ar = max(120, min_speck_area // 2) if not touches_border else max(60, min_speck_area // 4)
            is_hoop = has_hoop and (
                ov_hoop >= 220 or (ar >= min_hoop_ar and ov_hoop >= 0.20 * ar)
            )
            is_dancer_part = (
                (ar >= max(min_speck_area, 400) and ov_dan >= 0.35 * ar and (touches_border or main_area >= 20000))
                or (touches_border and ar >= max(80, min_speck_area // 3) and ov_dan >= 0.25 * ar)
            )
            if not (is_hoop or is_dancer_part):
                drop_ids.append(c)
        else:
            if c == big:
                continue
            if min_speck_area > 0 and ar < min_speck_area:
                drop_ids.append(c)
            elif (not touches_border) and ar < int(round(0.008 * main_area)):
                drop_ids.append(c)

    if not drop_ids:
        return out
    out = out.copy()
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


def decontaminate_foreground_ml(
    rgb_f32: np.ndarray,
    alpha_f: np.ndarray,
    backlit_trim: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Recover clean foreground RGB via PyMatting multi-level solver with backlit rim unmixing.

    Unlike single-pass local decontamination (which ignores alpha >= 0.96 and samples its
    reference from potentially light-wrapped alpha >= 0.92 edges), this solver identifies
    bright-background optical light-wrap on the outer 2-4px rim and solves the global
    compositing equation I = a*F + (1-a)*B from the eroded interior core outward.
    """
    fh, fw = alpha_f.shape[:2]
    ys, xs = np.nonzero(alpha_f > 0.0)
    out_rgb = rgb_f32.copy()
    out_alpha = alpha_f.copy()
    if len(ys) == 0:
        return out_rgb, out_alpha

    by0 = max(0, int(ys.min()) - 24)
    by1 = min(fh, int(ys.max()) + 25)
    bx0 = max(0, int(xs.min()) - 24)
    bx1 = min(fw, int(xs.max()) + 25)
    bh, bw = by1 - by0, bx1 - bx0
    if bh < 4 or bw < 4:
        return decontaminate_edges(rgb_f32, alpha_f), out_alpha

    a_box = out_alpha[by0:by1, bx0:bx1]
    rgb_box = out_rgb[by0:by1, bx0:bx1]

    # Deep interior core guaranteed to lie inward of optical light-wrap / 4:2:0 chroma bleed
    k_core = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))
    deep_core = cv2.erode((a_box >= 0.95).astype(np.uint8), k_core) > 0
    if not deep_core.any():
        deep_core = cv2.erode((a_box >= 0.80).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    if not deep_core.any():
        return decontaminate_edges(rgb_f32, alpha_f), out_alpha

    bg_mask = a_box <= 0.02
    if not bg_mask.any():
        return decontaminate_edges(rgb_f32, alpha_f), out_alpha

    # Estimate local exterior background color & deep interior foreground color
    _, bg_idx = ndi.distance_transform_edt(~bg_mask, return_distances=True, return_indices=True)
    bg_local = cv2.GaussianBlur(rgb_box[bg_idx[0], bg_idx[1]], (0, 0), 3.0)

    _, fg_idx = ndi.distance_transform_edt(~deep_core, return_distances=True, return_indices=True)
    fg_local = cv2.GaussianBlur(rgb_box[fg_idx[0], fg_idx[1]], (0, 0), 1.5)

    luma_w = np.array([0.299, 0.587, 0.114], dtype=np.float32)
    def _pbright(arr: np.ndarray) -> np.ndarray:
        return np.maximum(np.tensordot(arr, luma_w, axes=([-1], [0])), 0.80 * np.max(arr, axis=-1))

    bg_luma = _pbright(bg_local)
    fg_luma = _pbright(fg_local)
    obs_luma = _pbright(rgb_box)

    d_bg = np.linalg.norm(rgb_box - bg_local, axis=-1)
    d_fg = np.linalg.norm(rgb_box - fg_local, axis=-1)

    # Identify outer backlit rim pixels (within ~6px of boundary where bright/neon BG wraps into FG)
    rim = (a_box > 0.0) & (~deep_core)
    is_bright_bg = bg_luma > (fg_luma + 14.0)
    luma_excess = np.clip((obs_luma - (fg_luma + 8.0)) / 30.0, 0.0, 1.0)
    bg_pull = np.clip((d_fg - d_bg + 22.0) / 48.0, 0.0, 1.0)
    backlit_w = np.where(rim & is_bright_bg, np.maximum(luma_excess, bg_pull), 0.0).astype(np.float32)

    # Build solver confidence alpha: lower alpha on backlit rim so ML solver unmixes optical light-wrap
    alpha_solve = a_box.copy()
    rim_high = rim & (backlit_w > 0.05) & (alpha_solve > 0.55)
    if rim_high.any():
        alpha_solve[rim_high] = np.minimum(
            alpha_solve[rim_high],
            0.92 - 0.36 * backlit_w[rim_high],
        )

    try:
        ensure_writable_cupy_cache()
        from pymatting.foreground.estimate_foreground_ml import estimate_foreground_ml

        fg_est_01 = estimate_foreground_ml(
            np.ascontiguousarray(rgb_box * (1.0 / 255.0), dtype=np.float64),
            np.ascontiguousarray(np.clip(alpha_solve, 0.0, 1.0), dtype=np.float64),
            regularization=1e-4,
            n_small_iterations=10,
            n_big_iterations=2,
        )
        fg_est = np.clip(fg_est_01.astype(np.float32) * 255.0, 0.0, 255.0)
        # Chroma-inversion guard: prevent green/cyan spill unmixing from flipping into synthetic magenta/red spikes
        lo_bound = np.minimum(rgb_box, fg_local) - 18.0
        hi_bound = np.maximum(rgb_box, fg_local) + 18.0
        fg_est = np.clip(fg_est, lo_bound, hi_bound)
    except Exception:
        return decontaminate_edges(rgb_f32, alpha_f), out_alpha

    # Apply solved clean foreground across semi-transparent transition + backlit rim band
    w_semi = np.clip((0.98 - a_box) / 0.16, 0.0, 1.0)
    w_apply = np.where(rim, np.maximum(w_semi, backlit_w), 0.0).astype(np.float32)

    # Extra guard: on strongly backlit outer rim pixels where ML solver still keeps bright/neon BG wrap,
    # pull cleanly toward the deep interior foreground color.
    if backlit_trim:
        still_bright = rim & is_bright_bg & (backlit_w > 0.25)
        if still_bright.any():
            est_luma = _pbright(fg_est)
            excess_est = np.clip((est_luma - (fg_luma + 10.0)) / 32.0, 0.0, 1.0)
            est_d_bg = np.linalg.norm(fg_est - bg_local, axis=-1)
            est_d_fg = np.linalg.norm(fg_est - fg_local, axis=-1)
            chroma_est = np.clip((est_d_fg - est_d_bg + 18.0) / 45.0, 0.0, 1.0)
            t_pull = np.where(still_bright, 0.85 * backlit_w * np.maximum(excess_est, 0.75 * chroma_est), 0.0).astype(np.float32)
            fg_est = (1.0 - t_pull[..., None]) * fg_est + t_pull[..., None] * fg_local

        # Trim faint floating backlit haze (alpha < 0.08) outside dark silhouettes
        faint_haze = (a_box > 0.0) & (a_box < 0.08) & is_bright_bg & (backlit_w > 0.25)
        if faint_haze.any():
            a_box[faint_haze] *= np.clip((a_box[faint_haze] - 0.02) / 0.06, 0.0, 1.0)

    rgb_box[:] = np.clip(
        (1.0 - w_apply[..., None]) * rgb_box + w_apply[..., None] * fg_est,
        0.0,
        255.0,
    )
    return out_rgb, out_alpha


def decontaminate_hoop_edges(
    rgb_f32: np.ndarray,
    alpha_f: np.ndarray,
    seg_u8: np.ndarray,
    dancer_lab: np.ndarray | None = None,
) -> np.ndarray:
    """Replace outer off-body hoop rim RGB with nearest hoop centerline color to kill wall-bounce bleed."""
    hoop_corridor = seg_u8 > 127
    if dancer_lab is not None:
        body_keep = cv2.dilate((dancer_lab > 0).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))) > 0
        hoop_corridor = hoop_corridor & (~body_keep)
    if not hoop_corridor.any():
        return rgb_f32

    rim = hoop_corridor & (alpha_f > 0.02) & (alpha_f < 0.92)
    if not rim.any():
        return rgb_f32

    # High-confidence hoop centerline core (inner ridge of the off-body hoop tube)
    dt = cv2.distanceTransform((hoop_corridor & (alpha_f >= 0.45)).astype(np.uint8), cv2.DIST_L2, 3)
    dt_max = cv2.dilate(dt, np.ones((7, 7), np.uint8))
    core = hoop_corridor & (alpha_f >= 0.80) & (dt >= 0.50 * np.maximum(dt_max, 1.5))
    if not core.any():
        core = hoop_corridor & (alpha_f >= 0.70)
    if not core.any():
        return rgb_f32

    ys, xs = np.nonzero(hoop_corridor)
    fh, fw = alpha_f.shape[:2]
    y0, y1 = max(0, int(ys.min()) - 8), min(fh, int(ys.max()) + 9)
    x0, x1 = max(0, int(xs.min()) - 8), min(fw, int(xs.max()) + 9)

    out = rgb_f32.copy()
    rgb_b = out[y0:y1, x0:x1]
    a_b = alpha_f[y0:y1, x0:x1]
    core_b = core[y0:y1, x0:x1]
    rim_b = rim[y0:y1, x0:x1]

    cw = core_b.astype(np.float32)
    c_sm = cv2.GaussianBlur(rgb_b * cw[..., None], (0, 0), 1.2) / (cv2.GaussianBlur(cw, (0, 0), 1.2)[..., None] + 1e-5)
    dist, idx = ndi.distance_transform_edt(~core_b, return_distances=True, return_indices=True)
    near_core = rim_b & (dist <= 16.0)
    if not near_core.any():
        return out

    ref_rgb = c_sm[idx[0], idx[1]][near_core]
    a_s = a_b[near_core][..., None]
    w_pull = np.clip((0.92 - a_s) / 0.55, 0.0, 1.0)
    rgb_b[near_core] = np.clip((1.0 - w_pull) * rgb_b[near_core] + w_pull * ref_rgb, 0.0, 255.0)
    return out


def apply_outline_border(
    rgba_u8: np.ndarray,
    border_color: tuple[int, int, int] = (255, 255, 255),
    border_width_512: float = 5.0,
    border_inset_512: float = 0.0,
    border_fade: float = 0.7,
    border_opacity: float = 0.90,
) -> np.ndarray:
    """Render a 2x-supersampled SDF outline border (crisp when border_fade=0, smooth cosine fade when >0)."""
    px = int(rgba_u8.shape[0])
    op = float(np.clip(border_opacity, 0.0, 1.0))
    fade = float(np.clip(border_fade, 0.0, 1.0))
    if border_width_512 <= 0.0 or op <= 0.0 or int(rgba_u8[..., 3].max()) < 16:
        return rgba_u8

    scale = float(px) / 512.0
    # Gentle power-law scaling keeps borders readable on 112/56/28px emotes
    w_px = max(1.2, float(border_width_512) * (scale ** 0.78)) if px >= 28 else max(0.85, float(border_width_512) * scale)
    if px <= 32 or border_inset_512 <= 0.0:
        inset_px = 0.0
    else:
        inset_px = min(w_px * 0.45, float(border_inset_512) * scale)

    ss = 2
    s_px = px * ss
    a_in = rgba_u8[..., 3].astype(np.float32) * (1.0 / 255.0)
    pre_in = np.empty((px, px, 4), dtype=np.float32)
    pre_in[..., :3] = rgba_u8[..., :3].astype(np.float32) * a_in[..., None]
    pre_in[..., 3] = a_in

    pre_ss = cv2.resize(pre_in, (s_px, s_px), interpolation=cv2.INTER_LINEAR)
    a_ss = np.clip(pre_ss[..., 3], 0.0, 1.0)
    rgb_ss = np.where(a_ss[..., None] > 1e-4, pre_ss[..., :3] / np.maximum(a_ss[..., None], 1e-4), 0.0)
    rgb_ss = np.clip(rgb_ss, 0.0, 255.0)

    inside = a_ss >= 0.50
    if not inside.any():
        return rgba_u8

    dist_out = ndi.distance_transform_edt(~inside).astype(np.float32)
    dist_in = ndi.distance_transform_edt(inside).astype(np.float32)
    sdf = np.where(inside, -(dist_in - 0.5), dist_out - 0.5)

    w_ss = w_px * float(ss)
    inset_ss = inset_px * float(ss)
    aa = 1.2

    if fade <= 1e-4:
        b_profile = np.clip(0.5 + (w_ss - sdf) / aa, 0.0, 1.0)
    else:
        # Preserve a readable inner plateau on small (<=56px) emotes while smoothly fading the outer band
        min_plateau = 0.85 * float(ss) if px <= 32 else (0.55 * float(ss) if px <= 64 else 0.0)
        plateau = max(min_plateau, (1.0 - fade) * w_ss)
        outer_w = max(w_ss, plateau + aa)
        span = max(outer_w - plateau, aa)
        t = np.clip((sdf - plateau) / span, 0.0, 1.0)
        b_profile = (0.5 * (1.0 + np.cos(math.pi * t))).astype(np.float32)
    border_a = np.clip(b_profile * op, 0.0, 1.0).astype(np.float32)

    if inset_ss > 0.0:
        a_inner = np.clip(0.5 + (-inset_ss - sdf) / aa, 0.0, 1.0)
        a_subj = a_ss * a_inner
    else:
        a_subj = a_ss

    b_rgb = np.array(border_color, dtype=np.float32).reshape(1, 1, 3)
    inv_subj = 1.0 - a_subj
    out_pre_ss = np.empty((s_px, s_px, 4), dtype=np.float32)
    out_pre_ss[..., :3] = rgb_ss * a_subj[..., None] + b_rgb * (border_a * inv_subj)[..., None]
    out_pre_ss[..., 3] = np.clip(a_subj + border_a * inv_subj, 0.0, 1.0) * 255.0

    out_pre = cv2.resize(out_pre_ss, (px, px), interpolation=cv2.INTER_AREA)
    a_out = np.clip(np.round(out_pre[..., 3]), 0.0, 255.0).astype(np.uint8)
    a_norm = out_pre[..., 3:4] / 255.0
    rgb_out = np.where(a_norm > 1e-4, out_pre[..., :3] / np.maximum(a_norm, 1e-4), 0.0)
    rgb_u8 = np.clip(np.round(rgb_out), 0.0, 255.0).astype(np.uint8)
    rgb_u8[a_out == 0] = 0
    return np.dstack([rgb_u8, a_out])


def render_premultiplied_sizes(
    rgb_clean: np.ndarray,
    alpha_f: np.ndarray,
    plan: FramingPlan,
    k: int,
    sizes: tuple[int, ...],
    outline: str = "cutout",
    border_color: tuple[int, int, int] = (255, 255, 255),
    border_width: float = 5.0,
    border_inset: float = 0.0,
    border_fade: float = 0.7,
    border_opacity: float = 0.90,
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
        rgba_px = np.dstack([rgb_u8, a_out])
        if outline == "border":
            rgba_px = apply_outline_border(
                rgba_px,
                border_color=border_color,
                border_width_512=border_width,
                border_inset_512=border_inset,
                border_fade=border_fade,
                border_opacity=border_opacity,
            )
        rendered[px] = rgba_px
    return rendered


def _scan_matte_geometry(
    matte_paths: list[Path],
    alpha_low: float,
    alpha_high: float,
    min_speck_area: int,
    assist_artifacts: AssistArtifacts | None = None,
    cutout_mode: str = "full",
    filter_assist: AssistArtifacts | None = None,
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
        d_lab_f: np.ndarray | None = None
        s_u8_f: np.ndarray | None = None
        if assist_artifacts is not None:
            d_lab_f = cv2.imread(str(assist_artifacts.dancer_paths[k]), cv2.IMREAD_GRAYSCALE)
            s_u8_f = cv2.imread(str(assist_artifacts.seg_paths[k]), cv2.IMREAD_GRAYSCALE)
            if d_lab_f is not None:
                if cutout_mode == "dancer-only":
                    alpha_f = np.maximum(alpha_f, (d_lab_f > 0).astype(np.float32))
                    if s_u8_f is not None:
                        d_keep = cv2.dilate((d_lab_f > 0).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
                        alpha_f = np.where((s_u8_f > 127) & (~d_keep), 0.0, alpha_f)
                else:
                    alpha_f = np.maximum(alpha_f, (d_lab_f > 0).astype(np.float32))
                    if s_u8_f is not None:
                        alpha_f = np.maximum(alpha_f, (s_u8_f > 127).astype(np.float32))
        elif filter_assist is not None:
            d_lab_f = cv2.imread(str(filter_assist.dancer_paths[k]), cv2.IMREAD_GRAYSCALE)
            s_u8_f = cv2.imread(str(filter_assist.seg_paths[k]), cv2.IMREAD_GRAYSCALE)
        alpha_f = remove_floating_artifacts(
            alpha_f,
            min_speck_area=max(min_speck_area, 350) if filter_assist is not None else min_speck_area,
            seg_u8=s_u8_f,
            dancer_lab=d_lab_f,
            cutout_mode=cutout_mode,
        )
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
    decontam_method: str = "ml"
    outline: str = "cutout"
    outline_fade: float = 1.0
    matting_model: str = "auto"
    border_color: tuple[int, int, int] = (255, 255, 255)
    border_width: float = 5.0
    border_fade: float = 0.7
    border_opacity: float = 0.90
    border_inset: float = 0.0
    refined_matte_path: Path | None = None
    despilled_rgb_path: Path | None = None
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

    if job.refined_matte_path is not None:
        rm = cv2.imread(str(job.refined_matte_path), cv2.IMREAD_GRAYSCALE)
        if rm is None:
            raise FileNotFoundError(f"Failed to read refined matte image: {job.refined_matte_path}")
        if rm.shape[:2] != rgb.shape[:2]:
            rm = cv2.resize(rm, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_LINEAR)
        for box in job.erase_overlays:
            heal_overlay_box(rgb, rm, box)
        alpha_f = np.clip(rm.astype(np.float32) * (1.0 / 255.0), 0.0, 1.0)
    else:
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

    orig_rgb_f32 = rgb.astype(np.float32)
    rgb_f32 = orig_rgb_f32.copy()
    seg_u8_h = cv2.imread(str(job.seg_path), cv2.IMREAD_GRAYSCALE) if job.seg_path is not None else None
    d_lab_h = cv2.imread(str(job.dancer_path), cv2.IMREAD_GRAYSCALE) if job.dancer_path is not None else None

    if job.outline != "off" and job.refined_matte_path is None and job.matting_model.lower().strip() != "off":
        alpha_f = fade_bright_outline_fallback(
            rgb_f32=rgb_f32,
            alpha_f=alpha_f,
            strength=job.outline_fade,
            dancer_lab=d_lab_h,
            seg_u8=seg_u8_h,
            cutout_mode=job.cutout_mode,
        )

    if job.despilled_rgb_path is not None:
        fg_bgr = cv2.imread(str(job.despilled_rgb_path), cv2.IMREAD_COLOR)
        if fg_bgr is not None:
            rgb_f32 = cv2.cvtColor(fg_bgr, cv2.COLOR_BGR2RGB).astype(np.float32)
    else:
        eff_method = "off" if not job.decontaminate else (
            "local" if job.outline == "off" and job.decontam_method == "ml" else job.decontam_method
        )
        if eff_method == "ml":
            rgb_f32, alpha_f = decontaminate_foreground_ml(
                rgb_f32,
                alpha_f,
                backlit_trim=(job.outline == "cutout"),
            )
        elif eff_method == "local":
            rgb_f32 = decontaminate_edges(rgb_f32, alpha_f)

    if job.outline in ("cutout", "border") and job.outline_fade > 0.0:
        fade_strength = job.outline_fade * (0.75 if job.despilled_rgb_path is not None else 1.0)
        rgb_f32, alpha_f = apply_bright_outline_fade(
            rgb_f32=rgb_f32,
            alpha_f=alpha_f,
            strength=fade_strength,
            seg_u8=seg_u8_h,
            cutout_mode=job.cutout_mode,
            dancer_lab=d_lab_h,
            orig_rgb_f32=orig_rgb_f32,
        )

    if (
        job.decontaminate
        and job.decontam_method != "off"
        and job.cutout_mode == "full"
        and seg_u8_h is not None
    ):
        rgb_f32 = decontaminate_hoop_edges(rgb_f32, alpha_f, seg_u8_h, d_lab_h)

    # Post-processing pass: remove disconnected background artifacts & faint specks outside the body outline
    alpha_f = remove_floating_artifacts(
        alpha_f,
        min_speck_area=job.min_speck_area,
        seg_u8=seg_u8_h,
        dancer_lab=d_lab_h,
        cutout_mode=job.cutout_mode,
    )

    rendered = render_premultiplied_sizes(
        rgb_f32,
        alpha_f,
        job.plan,
        job.k,
        job.sizes,
        outline=job.outline,
        border_color=job.border_color,
        border_width=job.border_width,
        border_inset=job.border_inset,
        border_fade=job.border_fade,
        border_opacity=job.border_opacity,
    )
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
    matting_session_factory: Callable[[], Any] | None = None,
    edge_matte_session_factory: Callable[[], Any] | None = None,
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
        model_paths = dict(model_paths)
        for key_name, override_path in (
            ("hoop_seg.onnx", cfg.hoop_onnx),
            ("dancer_parse.onnx", cfg.dancer_onnx),
            ("hand_refine.onnx", cfg.hand_onnx),
        ):
            if override_path is not None:
                resolved_ov = Path(override_path).expanduser().resolve()
                if not resolved_ov.is_file():
                    raise FileNotFoundError(f"Custom {key_name} model not found: {resolved_ov}")
                model_paths[key_name] = resolved_ov
        assist_artifacts = run_assist_pipeline(
            frame_paths=frame_paths,
            matte_paths=matte_paths,
            model_paths=model_paths,
            work_dir=work_dir,
            heads=cfg.heads,
            device=cfg.device,
            force=cfg.force,
        )

    outline_mode = cfg.outline.lower().strip()
    if outline_mode not in ("cutout", "border", "off"):
        raise ValueError(f"Unsupported --outline {cfg.outline!r}; expected cutout, border, or off")

    refined_matte_paths: list[Path] | None = None
    if outline_mode != "off" and (
        matting_session_factory is not None
        or cfg.matting_onnx is not None
        or cfg.matting_model.lower().strip() not in ("", "off", "none")
    ):
        if matting_session_factory is not None:
            matting_onnx_path: Path | None = cfg.matting_onnx or Path("mock-vitmatte.onnx")
        else:
            matting_onnx_path = resolve_matting_model(
                model_name=cfg.matting_model,
                models_dir=cfg.models_dir,
                onnx_override=cfg.matting_onnx,
                required=(cfg.matting_onnx is not None),
            )
        if matting_onnx_path is not None:
            refined_matte_paths = run_matte_refinement_stage(
                frame_paths=frame_paths,
                matte_paths=matte_paths,
                matting_onnx=matting_onnx_path,
                work_dir=work_dir,
                alpha_low=cfg.alpha_low,
                alpha_high=cfg.alpha_high,
                min_speck_area=cfg.min_speck_area,
                erase_overlays=cfg.erase_overlays,
                assist_artifacts=assist_artifacts,
                cutout_mode=cfg.cutout_mode,
                device=cfg.device,
                force=cfg.force,
                session_factory=matting_session_factory,
            )

    despilled_rgb_paths: list[Path] | None = None
    if outline_mode != "off" and (
        cfg.edge_matte_onnx is not None
        or edge_matte_session_factory is not None
        or cfg.edge_matte.lower().strip() in ("auto", "on")
    ):
        if edge_matte_session_factory is not None:
            em_onnx: Path | None = cfg.edge_matte_onnx or Path("mock-edge-matte.onnx")
        else:
            em_onnx = resolve_edge_matte_model(
                mode=cfg.edge_matte,
                models_dir=cfg.models_dir,
                onnx_override=cfg.edge_matte_onnx,
            )
        if em_onnx is not None:
            base_for_em = refined_matte_paths if refined_matte_paths is not None else matte_paths
            refined_matte_paths, despilled_rgb_paths = run_edge_matte_stage(
                frame_paths=frame_paths,
                init_matte_paths=base_for_em,
                edge_matte_onnx=em_onnx,
                work_dir=work_dir,
                assist_artifacts=assist_artifacts,
                cutout_mode=cfg.cutout_mode,
                min_speck_area=cfg.min_speck_area,
                device=cfg.device,
                force=cfg.force,
                session_factory=edge_matte_session_factory,
            )

    geom_mattes = refined_matte_paths if refined_matte_paths is not None else matte_paths
    geom_assist = None if refined_matte_paths is not None else assist_artifacts
    fw, fh, bboxes, centroids_x = _scan_matte_geometry(
        matte_paths=geom_mattes,
        alpha_low=0.0 if refined_matte_paths is not None else cfg.alpha_low,
        alpha_high=255.0 if refined_matte_paths is not None else cfg.alpha_high,
        min_speck_area=0 if refined_matte_paths is not None else cfg.min_speck_area,
        assist_artifacts=geom_assist,
        cutout_mode=cfg.cutout_mode,
        filter_assist=assist_artifacts if refined_matte_paths is not None else None,
    )
    extra_pad = (cfg.border_width / 512.0 + 0.025) if outline_mode == "border" else 0.0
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
        extra_pad_ratio=extra_pad,
    )
    print(
        f"framing: view={plan.view} origin=({plan.view_x0:.1f}, {plan.view_y0:.1f}) "
        f"drift={plan.view_drift:.1f} nf={nf} frame_ms={frame_ms} outline={outline_mode}",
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
            decontam_method=cfg.decontam_method,
            outline=outline_mode,
            outline_fade=cfg.outline_fade,
            matting_model=cfg.matting_model,
            border_color=cfg.border_color,
            border_width=cfg.border_width,
            border_fade=cfg.border_fade,
            border_opacity=cfg.border_opacity,
            border_inset=cfg.border_inset,
            refined_matte_path=refined_matte_paths[k] if refined_matte_paths is not None else None,
            despilled_rgb_path=despilled_rgb_paths[k] if despilled_rgb_paths is not None else None,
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
        matting_refined=refined_matte_paths is not None,
        outline=outline_mode,
    )
