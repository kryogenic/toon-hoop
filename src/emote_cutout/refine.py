"""Bright-background outline refinement (ViTMatte-S ONNX, offline fallback, rim calming, and fading border)."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from scipy import ndimage as ndi

from emote_cutout.extract import select_ort_providers
from emote_cutout.models import sha256_file

VITMATTE_DIVISIBILITY = 32
VITMATTE_DEFAULT_MAX_SIDE = 768
_LUMA_W = np.array([0.299, 0.587, 0.114], dtype=np.float32)


def _luma(rgb_f32: np.ndarray) -> np.ndarray:
    """Perceptual brightness capturing white as well as saturated blue/cyan/green neon backdrops."""
    rec601 = (
        rgb_f32[..., 0] * _LUMA_W[0]
        + rgb_f32[..., 1] * _LUMA_W[1]
        + rgb_f32[..., 2] * _LUMA_W[2]
    )
    val = np.max(rgb_f32, axis=-1)
    return np.maximum(rec601, 0.78 * val)


def _connected_to_seed(cand_bool: np.ndarray, seed_bool: np.ndarray) -> np.ndarray:
    """Return only connected components of cand_bool that intersect seed_bool."""
    if not cand_bool.any() or not seed_bool.any():
        return np.zeros_like(cand_bool, dtype=bool)
    n_cc, lab = cv2.connectedComponents(cand_bool.astype(np.uint8), connectivity=8)
    if n_cc <= 1:
        return np.zeros_like(cand_bool, dtype=bool)
    hit_labels = np.unique(lab[seed_bool & (lab > 0)])
    if hit_labels.size == 0:
        return np.zeros_like(cand_bool, dtype=bool)
    return np.isin(lab, hit_labels)


def _disk(radius: int) -> np.ndarray:
    r = max(1, int(radius))
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def _frame_sig_list(paths: list[Path]) -> list[list[Any]]:
    out = []
    for p in paths:
        st = p.stat()
        out.append([p.name, st.st_size, st.st_mtime_ns])
    return out


def _stamp_ok(stamp_path: Path, key: Any, check_files: list[Path]) -> bool:
    if not stamp_path.is_file():
        return False
    try:
        saved = json.loads(stamp_path.read_text(encoding="utf-8"))
    except Exception:
        return False
    if saved != json.loads(json.dumps(key)):
        return False
    return all(p.is_file() for p in check_files)


def _write_stamp(stamp_path: Path, key: Any) -> None:
    stamp_path.parent.mkdir(parents=True, exist_ok=True)
    stamp_path.write_text(json.dumps(key), encoding="utf-8")


def _estimate_local_exterior_bg(
    rgb_f32: np.ndarray,
    fg_loose: np.ndarray,
    scale: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Estimate per-frame local exterior background RGB, luminance, and validity mask."""
    r_pad = max(2, int(round(4.0 * scale)))
    ext_mask = (cv2.dilate(fg_loose.astype(np.uint8), _disk(r_pad)) == 0).astype(np.float32)
    if not (ext_mask > 0.5).any():
        ext_mask = (~fg_loose).astype(np.float32)
    sig = max(5.0, 20.0 * scale)
    w = cv2.GaussianBlur(ext_mask, (0, 0), sig)
    rgb_num = cv2.GaussianBlur(rgb_f32 * ext_mask[..., None], (0, 0), sig)
    has_ext = w > 1e-3
    ext_rgb = np.where(has_ext[..., None], rgb_num / np.maximum(w[..., None], 1e-3), rgb_f32)
    ext_luma = _luma(ext_rgb)
    return ext_rgb, ext_luma, has_ext


def _estimate_local_interior_luma(
    rgb_f32: np.ndarray,
    fg_mask: np.ndarray,
    scale: float,
    dist_ext: np.ndarray | None = None,
) -> np.ndarray:
    """Estimate local interior foreground luminance away from the silhouette rim and bg-matching pockets."""
    luma = _luma(rgb_f32)
    r_in = max(3, int(round(14.0 * scale)))
    inner = cv2.erode(fg_mask.astype(np.uint8), _disk(r_in)) > 0
    if not inner.any():
        inner = fg_mask
    if dist_ext is not None:
        clean_inner = inner & (dist_ext >= 42.0)
        if clean_inner.any():
            inner = clean_inner
    if not inner.any():
        return luma
    iw = inner.astype(np.float32)
    sig = max(6.0, 22.0 * scale)
    den = cv2.GaussianBlur(iw, (0, 0), sig)
    num = cv2.GaussianBlur(luma * iw, (0, 0), sig)
    fallback = float(np.median(luma[inner]))
    return np.where(den > 1e-3, num / np.maximum(den, 1e-3), fallback)


def build_hair_bright_trimap(
    rgb_u8: np.ndarray,
    alpha_f: np.ndarray,
    dancer_lab: np.ndarray | None = None,
    seg_u8: np.ndarray | None = None,
    cutout_mode: str = "full",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build a float32 ViTMatte trimap ({0.0, 0.5, 1.0}) widened on hair-to-shoulder & bright-background pockets.

    Returns (trimap_f32, unknown_bool, protected_fg_bool).
    """
    fh, fw = alpha_f.shape[:2]
    fg_mask = alpha_f >= 0.50
    fg_loose = alpha_f > 0.05
    if not fg_mask.any():
        empty_f = np.zeros((fh, fw), dtype=np.float32)
        empty_b = np.zeros((fh, fw), dtype=bool)
        return empty_f, empty_b, empty_b

    ys, xs = np.nonzero(fg_mask)
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    subj_sz = max(1, max(x1 - x0, y1 - y0))
    scale = float(np.clip(subj_sz / 900.0, 0.25, 1.5))

    rgb_f32 = rgb_u8.astype(np.float32)
    luma = _luma(rgb_f32)

    # 1. Base contour band around silhouette
    r_out = max(3, int(round(12.0 * scale)))
    r_in = max(2, int(round(10.0 * scale)))
    dil = cv2.dilate(fg_loose.astype(np.uint8), _disk(r_out)) > 0
    ero = cv2.erode(fg_mask.astype(np.uint8), _disk(r_in)) > 0
    unknown = dil & (~ero)

    # 2. Per-frame exterior background & interior luminance references
    ext_rgb, ext_luma, has_ext = _estimate_local_exterior_bg(rgb_f32, fg_loose, scale)
    dist_ext = np.linalg.norm(rgb_f32 - ext_rgb, axis=-1)
    max_ext = np.max(np.abs(rgb_f32 - ext_rgb), axis=-1)
    inner_luma = _estimate_local_interior_luma(rgb_f32, fg_mask, scale, dist_ext=dist_ext)

    # 3. Hair-to-shoulder region (dancer_parse class 3 dilated to shoulders, or upper 52% of silhouette)
    upper_zone = np.zeros((fh, fw), dtype=bool)
    y_upper_end = min(fh, y0 + max(1, int(round(0.52 * (y1 - y0)))))
    upper_zone[y0:y_upper_end, x0:x1] = True
    hair_zone = np.zeros((fh, fw), dtype=bool)
    if dancer_lab is not None and dancer_lab.shape[:2] == (fh, fw) and (dancer_lab == 3).any():
        hair_raw = (dancer_lab == 3).astype(np.uint8)
        r_hair = max(6, int(round(36.0 * scale)))
        hair_zone = cv2.dilate(hair_raw, _disk(r_hair)) > 0
        upper_zone |= hair_zone

    # 4. Promote trapped bright background pockets connected to the outer contour into unknown
    dist_in = cv2.distanceTransform(fg_mask.astype(np.uint8), cv2.DIST_L2, 5)
    max_in_upper = max(14.0, 44.0 * scale)
    max_in_body = max(8.0, 22.0 * scale)

    bg_is_brighter = ext_luma > (inner_luma + 10.0)
    px_is_bright = (luma > (inner_luma + 12.0)) | (luma > 110.0)
    near_ext_color = (dist_ext < 60.0) | (max_ext < 38.0)

    cand_upper = (
        fg_mask
        & upper_zone
        & (dist_in <= max_in_upper)
        & has_ext
        & (ext_luma > 48.0)
        & (
            (px_is_bright & near_ext_color)
            | (bg_is_brighter & (dist_ext < 68.0) & (luma > inner_luma + 10.0))
        )
    )
    cand_body = (
        fg_mask
        & (dist_in <= max_in_body)
        & has_ext
        & (ext_luma > 55.0)
        & bg_is_brighter
        & px_is_bright
        & near_ext_color
    )
    # Require candidate pockets to connect to the outer silhouette band (never carve isolated interior highlights)
    pockets = _connected_to_seed(cand_upper | cand_body, unknown)
    if pockets.any():
        r_pkt = max(2, int(round(5.0 * scale)))
        pockets_grown = (cv2.dilate(pockets.astype(np.uint8), _disk(r_pkt)) > 0) & dil
        unknown |= pockets_grown

    # Widen slightly around hair contour so fine strands get full ViTMatte coverage
    if hair_zone.any():
        r_hin = max(3, int(round(16.0 * scale)))
        hair_edge = hair_zone & fg_mask & (dist_in <= r_hin)
        unknown |= hair_edge

    # 5. Protect deep foreground core (excluding connected bright pockets) and recovered LED hoops
    deep_core = fg_mask & (dist_in >= max(26.0, 72.0 * scale)) & (~pockets)
    protected_fg = deep_core.copy()

    # Protect face/torso non-hair core when dancer_parse is available (keeps eyes/skin intact)
    if dancer_lab is not None and dancer_lab.shape[:2] == (fh, fw):
        non_hair = ((dancer_lab > 0) & (dancer_lab != 3) & fg_mask).astype(np.uint8)
        r_nh = max(3, int(round(10.0 * scale)))
        nh_core = cv2.erode(non_hair, _disk(r_nh)) > 0
        protected_fg |= nh_core & (~pockets)

    # Protect LED hoop arcs in full mode so ViTMatte never erodes thin bright hoops
    if cutout_mode == "full" and seg_u8 is not None and seg_u8.shape[:2] == (fh, fw):
        hoop_keep = (seg_u8 > 127) & (alpha_f >= 0.40)
        if hoop_keep.any():
            r_hp = max(2, int(round(4.0 * scale)))
            protected_fg |= cv2.dilate(hoop_keep.astype(np.uint8), _disk(r_hp)) > 0

    unknown = unknown & (~protected_fg)

    trimap = np.zeros((fh, fw), dtype=np.float32)
    trimap[fg_mask] = 1.0
    trimap[unknown] = 0.5
    trimap[protected_fg] = 1.0
    return trimap, unknown, protected_fg


def _create_ort_session(onnx_path: Path, device: str) -> Any:
    import onnxruntime as ort

    if device.lower().strip() != "cpu" and hasattr(ort, "preload_dlls"):
        try:
            ort.preload_dlls()
        except Exception:
            pass
    providers = select_ort_providers(device, ort.get_available_providers())
    return ort.InferenceSession(str(onnx_path), providers=providers)


def pack_vitmatte_input(rgb_u8: np.ndarray, trimap_f32: np.ndarray) -> tuple[np.ndarray, int, int]:
    """Pack RGB uint8 (H,W,3) and trimap float32 (H,W) into padded (1,4,Hp,Wp) tensor for ViTMatte ONNX."""
    h, w = rgb_u8.shape[:2]
    pad_h = (-h) % VITMATTE_DIVISIBILITY
    pad_w = (-w) % VITMATTE_DIVISIBILITY
    hp, wp = h + pad_h, w + pad_w

    x = np.zeros((1, 4, hp, wp), dtype=np.float32)
    rgb_norm = rgb_u8.astype(np.float32) * (2.0 / 255.0) - 1.0
    x[0, 0:3, :h, :w] = rgb_norm.transpose(2, 0, 1)
    x[0, 3, :h, :w] = np.clip(trimap_f32, 0.0, 1.0)
    return x, h, w


def refine_alpha_with_vitmatte_session(
    sess: Any,
    rgb_u8: np.ndarray,
    alpha_f: np.ndarray,
    dancer_lab: np.ndarray | None = None,
    seg_u8: np.ndarray | None = None,
    cutout_mode: str = "full",
    max_side: int = VITMATTE_DEFAULT_MAX_SIDE,
) -> np.ndarray:
    """Run a loaded ViTMatte ONNX session on the cropped unknown ROI and blend refined alpha cleanly."""
    fh, fw = alpha_f.shape[:2]
    trimap, unknown, protected_fg = build_hair_bright_trimap(
        rgb_u8=rgb_u8,
        alpha_f=alpha_f,
        dancer_lab=dancer_lab,
        seg_u8=seg_u8,
        cutout_mode=cutout_mode,
    )
    if not unknown.any():
        return alpha_f

    ys, xs = np.nonzero(unknown)
    uy0, uy1 = int(ys.min()), int(ys.max()) + 1
    ux0, ux1 = int(xs.min()), int(xs.max()) + 1
    pad = max(24, int(round(0.08 * max(ux1 - ux0, uy1 - uy0))))
    cy0 = max(0, uy0 - pad)
    cy1 = min(fh, uy1 + pad)
    cx0 = max(0, ux0 - pad)
    cx1 = min(fw, ux1 + pad)

    crop_rgb = rgb_u8[cy0:cy1, cx0:cx1]
    crop_tri = trimap[cy0:cy1, cx0:cx1]
    ch, cw = crop_rgb.shape[:2]

    longest = max(ch, cw)
    if max_side > 0 and longest > max_side:
        s = float(max_side) / float(longest)
        rw = max(32, int(round(cw * s)))
        rh = max(32, int(round(ch * s)))
        in_rgb = cv2.resize(crop_rgb, (rw, rh), interpolation=cv2.INTER_AREA)
        in_tri = cv2.resize(crop_tri, (rw, rh), interpolation=cv2.INTER_NEAREST)
    else:
        in_rgb = crop_rgb
        in_tri = crop_tri

    tensor, ih, iw = pack_vitmatte_input(in_rgb, in_tri)
    in_name = sess.get_inputs()[0].name
    pred = sess.run(None, {in_name: np.ascontiguousarray(tensor, dtype=np.float32)})[0]
    pred_alpha = np.clip(pred[0, 0, :ih, :iw], 0.0, 1.0).astype(np.float32)

    if (ih, iw) != (ch, cw):
        pred_crop = cv2.resize(pred_alpha, (cw, ch), interpolation=cv2.INTER_LINEAR)
    else:
        pred_crop = pred_alpha

    pred_full = alpha_f.copy()
    pred_full[cy0:cy1, cx0:cx1] = pred_crop

    # Smooth transition strictly inside unknown region (never overwrite protected foreground or deep interior)
    w_unk = cv2.GaussianBlur(unknown.astype(np.float32), (0, 0), 1.2)
    w_unk = np.where(unknown, np.maximum(w_unk, 0.85), w_unk * 0.5)
    w_unk[protected_fg] = 0.0
    out = alpha_f * (1.0 - w_unk) + pred_full * w_unk
    out = np.where(out < 0.015, 0.0, out)
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def run_vitmatte_stage(
    frame_paths: list[Path],
    matte_paths: list[Path],
    vitmatte_onnx: Path,
    work_dir: Path,
    alpha_low: float = 4.0,
    alpha_high: float = 248.0,
    min_speck_area: int = 350,
    erase_overlays: tuple[tuple[int, int, int, int], ...] = (),
    assist_artifacts: Any | None = None,
    cutout_mode: str = "full",
    device: str = "auto",
    force: bool = False,
    max_side: int = VITMATTE_DEFAULT_MAX_SIDE,
) -> list[Path]:
    """Run stamp-cached ViTMatte-S ONNX alpha refinement -> <work_dir>/refine/r000.png.."""
    from emote_cutout.assist import fuse_assisted_alpha
    from emote_cutout.cutout import heal_overlay_box, normalize_alpha, remove_specks

    nf = len(frame_paths)
    refine_dir = work_dir / "refine"
    out_paths = [refine_dir / f"r{k:03d}.png" for k in range(nf)]
    stamp_path = refine_dir / "refine_stamp.json"
    key = {
        "frames": _frame_sig_list(frame_paths),
        "mattes": _frame_sig_list(matte_paths),
        "vitmatte_sha256": sha256_file(vitmatte_onnx),
        "alpha_low": float(alpha_low),
        "alpha_high": float(alpha_high),
        "min_speck_area": int(min_speck_area),
        "erase_overlays": [list(b) for b in erase_overlays],
        "has_assist": assist_artifacts is not None,
        "cutout_mode": str(cutout_mode),
        "max_side": int(max_side),
    }
    if not force and _stamp_ok(stamp_path, key, out_paths):
        return out_paths

    sess = _create_ort_session(vitmatte_onnx, device)
    provider = sess.get_providers()[0]
    print(f"bright-outline refine (ViTMatte-S, {provider}): {nf} frames", flush=True)

    clean_bg_rgb: np.ndarray | None = None
    if assist_artifacts is not None:
        bg_bgr = cv2.imread(str(assist_artifacts.clean_bg_path), cv2.IMREAD_COLOR)
        if bg_bgr is not None:
            clean_bg_rgb = cv2.cvtColor(bg_bgr, cv2.COLOR_BGR2RGB)

    refine_dir.mkdir(parents=True, exist_ok=True)
    for k in range(nf):
        bgr = cv2.imread(str(frame_paths[k]), cv2.IMREAD_COLOR)
        m = cv2.imread(str(matte_paths[k]), cv2.IMREAD_GRAYSCALE)
        if bgr is None or m is None:
            raise FileNotFoundError(f"Failed to read frame/matte for ViTMatte at index {k}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        if m.shape[:2] != rgb.shape[:2]:
            m = cv2.resize(m, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_LINEAR)
        for box in erase_overlays:
            heal_overlay_box(rgb, m, box)

        alpha_f = remove_specks(normalize_alpha(m, alpha_low, alpha_high), min_speck_area=min_speck_area)
        dancer_lab: np.ndarray | None = None
        seg_u8: np.ndarray | None = None
        if assist_artifacts is not None and clean_bg_rgb is not None:
            seg_u8 = cv2.imread(str(assist_artifacts.seg_paths[k]), cv2.IMREAD_GRAYSCALE)
            dancer_lab = cv2.imread(str(assist_artifacts.dancer_paths[k]), cv2.IMREAD_GRAYSCALE)
            prob_u8 = cv2.imread(str(assist_artifacts.prob_paths[k]), cv2.IMREAD_GRAYSCALE)
            if seg_u8 is not None and dancer_lab is not None:
                alpha_f = fuse_assisted_alpha(
                    rgb_u8=rgb,
                    a_pm=alpha_f,
                    clean_bg_u8=clean_bg_rgb,
                    seg_u8=seg_u8,
                    dancer_lab=dancer_lab,
                    hoop_prob_u8=prob_u8,
                    hand_boxes=assist_artifacts.hand_boxes.get(k, ()),
                    cutout_mode=cutout_mode,
                )

        refined = refine_alpha_with_vitmatte_session(
            sess=sess,
            rgb_u8=rgb,
            alpha_f=alpha_f,
            dancer_lab=dancer_lab,
            seg_u8=seg_u8,
            cutout_mode=cutout_mode,
            max_side=max_side,
        )
        cv2.imwrite(str(out_paths[k]), np.clip(np.rint(refined * 255.0), 0, 255).astype(np.uint8))
        if (k + 1) % 50 == 0 or (k + 1) == nf:
            print(f"refine {k + 1}/{nf}", flush=True)

    _write_stamp(stamp_path, key)
    return out_paths


def fade_bright_outline_fallback(
    rgb_f32: np.ndarray,
    alpha_f: np.ndarray,
    strength: float = 1.0,
    dancer_lab: np.ndarray | None = None,
    seg_u8: np.ndarray | None = None,
    cutout_mode: str = "full",
) -> np.ndarray:
    """Offline fallback: smoothly carve/fade bright exterior-matching pockets and fringes near the silhouette."""
    if strength <= 0.0:
        return alpha_f
    fh, fw = alpha_f.shape[:2]
    fg_mask = alpha_f >= 0.35
    fg_loose = alpha_f > 0.04
    if not fg_mask.any():
        return alpha_f

    ys, xs = np.nonzero(fg_mask)
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    subj_sz = max(1, max(x1 - x0, y1 - y0))
    scale = float(np.clip(subj_sz / 900.0, 0.25, 1.5))

    luma = _luma(rgb_f32)
    ext_rgb, ext_luma, has_ext = _estimate_local_exterior_bg(rgb_f32, fg_loose, scale)
    dist_in = cv2.distanceTransform(fg_mask.astype(np.uint8), cv2.DIST_L2, 5)
    dist_ext = np.linalg.norm(rgb_f32 - ext_rgb, axis=-1)
    inner_luma = _estimate_local_interior_luma(rgb_f32, fg_mask, scale, dist_ext=dist_ext)

    upper_zone = np.zeros((fh, fw), dtype=bool)
    upper_zone[y0 : min(fh, y0 + max(1, int(round(0.55 * (y1 - y0))))), x0:x1] = True
    if dancer_lab is not None and dancer_lab.shape[:2] == (fh, fw) and (dancer_lab == 3).any():
        upper_zone |= cv2.dilate((dancer_lab == 3).astype(np.uint8), _disk(max(6, int(round(32.0 * scale))))) > 0

    max_band = np.where(upper_zone, max(10.0, 32.0 * scale), max(4.0, 12.0 * scale))
    plateau_band = 0.55 * max_band
    w_edge = np.clip((max_band - dist_in) / np.maximum(max_band - plateau_band, 1.0), 0.0, 1.0)
    # Match confidence to local exterior background color
    w_sim = np.clip((58.0 - dist_ext) / 36.0, 0.0, 1.0)
    # Require pixel & exterior background to be notably brighter than local interior foreground
    w_bright = np.clip((luma - (inner_luma + 14.0)) / 36.0, 0.0, 1.0) * np.clip(
        (ext_luma - (inner_luma + 10.0)) / 32.0, 0.0, 1.0
    )

    suppression = np.where(has_ext, w_edge * w_sim * w_bright, 0.0).astype(np.float32)

    # Protect LED hoops in full mode
    if cutout_mode == "full" and seg_u8 is not None and seg_u8.shape[:2] == (fh, fw):
        hoop_keep = cv2.dilate((seg_u8 > 127).astype(np.uint8), _disk(max(2, int(round(4.0 * scale))))) > 0
        suppression[hoop_keep] = 0.0

    # Protect non-hair face/body interior core
    if dancer_lab is not None and dancer_lab.shape[:2] == (fh, fw):
        nh_core = cv2.erode(((dancer_lab > 0) & (dancer_lab != 3)).astype(np.uint8), _disk(max(3, int(round(10.0 * scale))))) > 0
        suppression[nh_core] = 0.0

    suppression = cv2.GaussianBlur(suppression, (0, 0), 1.0)
    fade_mult = np.clip(1.0 - np.clip(float(strength), 0.0, 2.0) * suppression, 0.0, 1.0)
    out = alpha_f * fade_mult
    out = np.where(out < 0.015, 0.0, out)
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def apply_bright_outline_fade(
    rgb_f32: np.ndarray,
    alpha_f: np.ndarray,
    strength: float = 1.0,
    seg_u8: np.ndarray | None = None,
    cutout_mode: str = "full",
    dancer_lab: np.ndarray | None = None,
    orig_rgb_f32: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Calm bright-background rim spill (including high-alpha 0.85..1.0 fringes) and apply smooth edge fade."""
    if strength <= 0.0:
        return rgb_f32, alpha_f
    fh, fw = alpha_f.shape[:2]
    ys_all, xs_all = np.nonzero(alpha_f > 0.02)
    if len(ys_all) == 0:
        return rgb_f32, alpha_f

    by0 = max(0, int(ys_all.min()) - 28)
    by1 = min(fh, int(ys_all.max()) + 29)
    bx0 = max(0, int(xs_all.min()) - 28)
    bx1 = min(fw, int(xs_all.max()) + 29)

    a_box = alpha_f[by0:by1, bx0:bx1]
    rgb_box = rgb_f32[by0:by1, bx0:bx1]
    ext_src_box = orig_rgb_f32[by0:by1, bx0:bx1] if orig_rgb_f32 is not None else rgb_box
    fg_loose = a_box > 0.02
    solid = a_box >= 0.85
    if not solid.any():
        return rgb_f32, alpha_f

    ys_s, xs_s = np.nonzero(solid)
    subj_sz = max(1, max(int(xs_s.max()) - int(xs_s.min()) + 1, int(ys_s.max()) - int(ys_s.min()) + 1))
    scale = float(np.clip(subj_sz / 900.0, 0.25, 1.5))

    dist_in = cv2.distanceTransform(solid.astype(np.uint8), cv2.DIST_L2, 5)
    # Tight outer rim (3.5..6px) prevents reaching into 3/4-profile eyes, shoulders, or armpit skin
    # while still covering 100% of semi-transparent wispy hair strands (a < 0.85 has dist_in == 0).
    rim_r = max(3.5, 5.5 * scale)
    interior = dist_in >= rim_r
    if not interior.any():
        return rgb_f32, alpha_f

    luma = _luma(rgb_box)
    ext_rgb, ext_luma, has_ext = _estimate_local_exterior_bg(ext_src_box, fg_loose, scale)
    dist_ext = np.linalg.norm(rgb_box - ext_rgb, axis=-1)

    # Exclude bright exterior-matching rim/pocket pixels from the interior reference so halos cannot self-reference
    clean_interior = interior & (dist_ext >= 42.0)
    if not clean_interior.any():
        clean_interior = interior

    # Local brightest safe interior reference (calm_rim style) + nearest clean interior foreground color
    ref_dil_r = max(6, int(round(10.0 * scale)))
    ref_luma_max = cv2.dilate(np.where(clean_interior, luma, 0.0).astype(np.float32), _disk(ref_dil_r))

    iw = clean_interior.astype(np.float32)
    iw_blur = cv2.GaussianBlur(iw, (0, 0), 1.4)[..., None] + 1e-5
    rgb_int_sm = cv2.GaussianBlur(rgb_box * iw[..., None], (0, 0), 1.4) / iw_blur
    _, idx = ndi.distance_transform_edt(~clean_interior, return_distances=True, return_indices=True)
    ref_rgb = rgb_int_sm[idx[0], idx[1]]
    ref_luma_near = _luma(ref_rgb)

    dist_ref = np.linalg.norm(rgb_box - ref_rgb, axis=-1)

    headroom = 6.0
    rim = fg_loose & (~interior) & (ref_luma_max > 0.0) & has_ext
    if cutout_mode == "full" and seg_u8 is not None and seg_u8.shape[:2] == (fh, fw):
        seg_box = seg_u8[by0:by1, bx0:bx1]
        hoop_keep = cv2.dilate((seg_box > 127).astype(np.uint8), _disk(max(2, int(round(4.0 * scale))))) > 0
        rim = rim & (~hoop_keep)

    # Never erode or darken solid interior facial/body skin (dancer_lab == 4) away from the very 2px outer edge
    if dancer_lab is not None and dancer_lab.shape[:2] == (fh, fw):
        skin_box = dancer_lab[by0:by1, bx0:bx1] == 4
        solid_skin_protect = skin_box & (dist_in >= 2.2) & (a_box >= 0.90)
        rim = rim & (~solid_skin_protect)

    if not rim.any():
        return rgb_f32, alpha_f

    # Hot rim pixels brighter than adjacent clean interior foreground, leaning toward bright exterior bg
    ref_cap = np.minimum(ref_luma_max, ref_luma_near + 20.0)
    excess = np.maximum(0.0, luma - (ref_cap + headroom))
    ext_pb = np.maximum(ext_luma, 0.80 * np.max(ext_rgb, axis=-1))
    ref_pb = np.maximum(ref_luma_near, 0.80 * np.max(ref_rgb, axis=-1))
    ext_brighter = np.clip((ext_pb - ref_pb) / 22.0, 0.0, 1.0)

    # Linear projection along (ref_rgb -> ext_rgb) catches 50/50 semi-blended wisps & light-wrap fringes
    d_vec = ext_rgb - ref_rgb
    d_norm2 = np.sum(d_vec * d_vec, axis=-1) + 1e-4
    proj_bg = np.clip(np.sum((rgb_box - ref_rgb) * d_vec, axis=-1) / d_norm2, 0.0, 1.0)
    # Require the pixel to actually lie close to the ref->ext segment (avoid touching unrelated hues like skin)
    perp_err = np.linalg.norm((rgb_box - ref_rgb) - proj_bg[..., None] * d_vec, axis=-1)
    on_segment = np.clip(1.0 - (perp_err - 24.0) / 42.0, 0.0, 1.0)
    proj_lean = np.clip((proj_bg - 0.18) / 0.55, 0.0, 1.0) * on_segment

    bg_lean = np.maximum(
        np.clip((dist_ref - dist_ext + 24.0) / 52.0, 0.0, 1.0),
        proj_lean,
    )
    # Require genuine exterior-color leaning (bg_lean) so warm skin near dark clothes/hair is NEVER darkened!
    hot_w = np.where(rim, np.clip(excess / 26.0, 0.0, 1.0) * ext_brighter * bg_lean, 0.0)
    # Also catch saturated cool-channel spill (bright blue/cyan/green glow on dark hair) near exterior
    cool_excess = np.maximum(rgb_box[..., 1], rgb_box[..., 2]) - np.maximum(ref_rgb[..., 1], ref_rgb[..., 2])
    ext_is_cool = np.clip((np.maximum(ext_rgb[..., 1], ext_rgb[..., 2]) - ext_rgb[..., 0] + 10.0) / 35.0, 0.0, 1.0)
    cool_spill = np.where(rim, np.clip((cool_excess - 12.0) / 34.0, 0.0, 1.0) * ext_brighter * ext_is_cool * on_segment, 0.0)
    chroma_spill = np.where(rim, np.clip((dist_ref - 20.0) / 44.0, 0.0, 1.0) * bg_lean * ext_brighter, 0.0)
    spill_w = np.clip(
        np.maximum(hot_w, np.maximum(0.92 * chroma_spill, 0.90 * cool_spill)) * float(strength),
        0.0,
        1.0,
    )

    if not (spill_w > 1e-3).any():
        return rgb_f32, alpha_f

    out_rgb = rgb_f32.copy()
    out_alpha = alpha_f.copy()

    target_luma = np.minimum(luma, ref_cap + headroom)
    calm_scale = np.where(luma > 1e-3, target_luma / np.maximum(luma, 1e-3), 1.0)
    calmed_rgb = rgb_box * calm_scale[..., None]
    mix_ref = np.clip(0.92 * spill_w, 0.0, 0.96)[..., None]
    blended_rgb = (1.0 - mix_ref) * calmed_rgb + mix_ref * ref_rgb
    new_rgb_box = np.where(rim[..., None], np.clip(blended_rgb, 0.0, 255.0), rgb_box)

    edge_pos = np.clip((rim_r - dist_in) / max(rim_r, 1.0), 0.0, 1.0) ** 1.5
    alpha_fade = np.clip(0.75 * spill_w * bg_lean * (0.20 + 0.80 * edge_pos), 0.0, 0.88)
    new_a_box = np.where(rim, a_box * (1.0 - alpha_fade), a_box)
    new_a_box = np.where(new_a_box < 0.015, 0.0, new_a_box)

    out_rgb[by0:by1, bx0:bx1] = new_rgb_box
    out_alpha[by0:by1, bx0:bx1] = np.clip(new_a_box, 0.0, 1.0)
    return out_rgb, out_alpha.astype(np.float32)


def apply_fading_border(
    rgb_f32: np.ndarray,
    alpha_f: np.ndarray,
    view_size: int | float,
    width_px: float = 3.0,
    fade: float = 0.7,
    color: tuple[int, int, int] = (245, 245, 245),
    opacity: float = 0.85,
) -> tuple[np.ndarray, np.ndarray]:
    """Composite a smooth distance-faded outer border behind the cleaned cutout silhouette.

    width_px is specified in 512px-emote pixels and scaled proportionally to view_size.
    """
    if width_px <= 0.0 or opacity <= 0.0 or not (alpha_f > 0.05).any():
        return rgb_f32, alpha_f

    width_src = max(1.0, float(width_px) * max(float(view_size), 1.0) / 512.0)
    fade_clamped = float(np.clip(fade, 0.0, 1.0))
    op_clamped = float(np.clip(opacity, 0.0, 1.0))

    # Measure Euclidean distance outside the foreground envelope
    outside = (alpha_f < 0.35).astype(np.uint8)
    if not outside.any():
        return rgb_f32, alpha_f
    dist_out = cv2.distanceTransform(outside, cv2.DIST_L2, 5)

    plateau = (1.0 - fade_clamped) * width_src
    if fade_clamped <= 1e-4:
        # Crisp border with 1px smooth anti-aliasing ramp at outer edge
        aa = max(0.75, 0.5 * float(view_size) / 512.0)
        profile = np.clip((width_src - dist_out) / aa, 0.0, 1.0)
    else:
        span = max(width_src - plateau, 1e-4)
        t = np.clip((dist_out - plateau) / span, 0.0, 1.0)
        profile = (0.5 * (1.0 + np.cos(math.pi * t))).astype(np.float32)

    border_a = np.clip(profile * op_clamped, 0.0, 1.0).astype(np.float32)
    border_rgb = np.array(color, dtype=np.float32).reshape(1, 1, 3)

    # Porter-Duff source-over: foreground OVER fading border
    inv_fg = 1.0 - alpha_f
    out_a = np.clip(alpha_f + border_a * inv_fg, 0.0, 1.0).astype(np.float32)
    pre_rgb = rgb_f32 * alpha_f[..., None] + border_rgb * (border_a * inv_fg)[..., None]
    out_rgb = np.where(out_a[..., None] > 1e-5, pre_rgb / np.maximum(out_a[..., None], 1e-5), 0.0)
    return np.clip(out_rgb, 0.0, 255.0).astype(np.float32), out_a
