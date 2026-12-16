"""Stage-2 model-forward alpha matting refinement (adaptive trimap + ViTMatte ONNX)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np
from scipy import ndimage as ndi

from emote_cutout.assist import (
    AssistArtifacts,
    L_EAR,
    L_EYE,
    L_SHOULDER,
    NOSE,
    R_EAR,
    R_EYE,
    R_SHOULDER,
    fuse_assisted_alpha,
)
from emote_cutout.extract import select_ort_providers
from emote_cutout.models import sha256_file

VITMATTE_SIZE_DIVISOR = 32
VITMATTE_DEFAULT_MAX_SIDE = 1024


def _ellipse_kernel(radius: int) -> np.ndarray:
    k = max(3, int(radius) * 2 + 1)
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))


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


def build_adaptive_trimap(
    rgb_u8: np.ndarray,
    alpha_f: np.ndarray,
    dancer_lab: np.ndarray | None = None,
    pose_kp: np.ndarray | None = None,
    clean_bg_u8: np.ndarray | None = None,
) -> np.ndarray:
    """Build a 3-value trimap {0=BG, 128=unknown, 255=FG} with hair-to-shoulder pocket expansion.

    Standard morphological trimaps often leave large bright background pockets trapped between
    draping hair and the shoulder labeled as definite foreground (255), forcing matting models
    to keep them. This builder keeps deep interior subject pixels definite (255) while promoting
    outer upper-silhouette / hair-shoulder pixels that resemble the exterior background (or
    static clean background plate) to unknown (128) so ViTMatte adjudicates them at native res.
    """
    fh, fw = alpha_f.shape[:2]
    fg_bin = alpha_f >= 0.50
    ys, xs = np.nonzero(fg_bin)
    if len(ys) == 0:
        return np.zeros((fh, fw), dtype=np.uint8)

    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    bh = max(32, y1 - y0)

    r_erode = int(np.clip(round(0.012 * bh), 4, 14))
    r_dilate = int(np.clip(round(0.018 * bh), 6, 20))

    # Work inside a padded subject bounding box so EDT runs ~5-10x faster on 1080p/4K frames
    pad = r_dilate + 24
    by0 = max(0, y0 - pad)
    by1 = min(fh, y1 + pad)
    bx0 = max(0, x0 - pad)
    bx1 = min(fw, x1 + pad)
    ch, cw = by1 - by0, bx1 - bx0

    a_box = alpha_f[by0:by1, bx0:bx1]
    rgb_box = rgb_u8[by0:by1, bx0:bx1]

    solid_mask = (a_box >= 0.90).astype(np.uint8)
    any_fg = (a_box > 0.05).astype(np.uint8)

    fg_sure = cv2.erode(solid_mask, _ellipse_kernel(r_erode)) > 0
    bg_sure = cv2.dilate(any_fg, _ellipse_kernel(r_dilate)) == 0

    tri_box = np.full((ch, cw), 128, dtype=np.uint8)
    tri_box[bg_sure] = 0
    tri_box[fg_sure] = 255

    out_trimap = np.zeros((fh, fw), dtype=np.uint8)
    if not fg_sure.any() or not bg_sure.any():
        out_trimap[by0:by1, bx0:bx1] = tri_box
        return out_trimap

    # Upper-body / hair-to-shoulder search zone (where hair drapes over shoulders)
    upper_y1_abs = min(fh, y0 + int(round(0.58 * bh)))
    if pose_kp is not None and pose_kp.shape[0] >= 7:
        sh_confs = [float(pose_kp[L_SHOULDER, 2]), float(pose_kp[R_SHOULDER, 2])]
        sh_ys = [
            float(pose_kp[idx, 1])
            for idx, conf in ((L_SHOULDER, sh_confs[0]), (R_SHOULDER, sh_confs[1]))
            if conf >= 0.30
        ]
        if sh_ys:
            sh_y = sum(sh_ys) / len(sh_ys)
            upper_y1_abs = min(fh, max(upper_y1_abs, int(round(sh_y + 0.18 * bh))))

    upper_zone = np.zeros((ch, cw), dtype=bool)
    upper_zone[max(0, y0 - r_dilate - by0) : max(0, min(ch, upper_y1_abs - by0)), :] = True

    # Outer shell within pocket reach of exterior background (covers hair-to-shoulder enclosed wedges)
    r_pocket = int(np.clip(round(0.15 * bh), 32, 120))
    dt_from_bg = ndi.distance_transform_edt(any_fg > 0)
    outer_shell = (dt_from_bg <= float(r_pocket)) & fg_sure

    # Also include dilated hair region when DancerParse labels are available (class 3 = hair)
    hair_pocket_zone = upper_zone & outer_shell
    hair_core_mask = np.zeros((ch, cw), dtype=bool)
    if dancer_lab is not None:
        hair_mask = (dancer_lab[by0:by1, bx0:bx1] == 3).astype(np.uint8)
        if hair_mask.any():
            hair_near_mask = cv2.dilate(hair_mask, _ellipse_kernel(max(10, r_pocket // 2))) > 0
            hair_pocket_zone = (hair_pocket_zone | (hair_near_mask & fg_sure)) & upper_zone
            # Protect deep dark hair core away from outer rim so dark hair never turns semi-transparent
            hair_core_mask = (cv2.erode(hair_mask, _ellipse_kernel(max(6, r_erode))) > 0) & fg_sure

    # Protect inner face region (eyes/nose/mouth) so facial skin never gets destabilized
    face_protect = np.zeros((ch, cw), dtype=bool)
    if pose_kp is not None and pose_kp.shape[0] >= 7:
        face_pts = [
            pose_kp[i, :2]
            for i in (NOSE, L_EYE, R_EYE)
            if float(pose_kp[i, 2]) >= 0.30
        ]
        if face_pts:
            fc = np.mean(np.stack(face_pts, axis=0), axis=0)
            face_r = max(12.0, 0.055 * bh)
            if float(pose_kp[L_EAR, 2]) >= 0.30 and float(pose_kp[R_EAR, 2]) >= 0.30:
                ear_dist = float(np.hypot(*(pose_kp[L_EAR, :2] - pose_kp[R_EAR, :2])))
                face_r = float(np.clip(0.32 * ear_dist, 12.0, 0.10 * bh))
            cv2.circle(
                face_protect.view(np.uint8),
                (int(round(float(fc[0]) - bx0)), int(round(float(fc[1]) - by0))),
                int(round(face_r)),
                1,
                -1,
            )

    cand = hair_pocket_zone & (~face_protect)
    if not cand.any():
        out_trimap[by0:by1, bx0:bx1] = tri_box
        return out_trimap

    # Sample local exterior background color from the clean ring outside the silhouette
    bg_ring = (cv2.dilate(any_fg, _ellipse_kernel(r_dilate + 18)) > 0) & (a_box <= 0.02)
    if not bg_ring.any():
        bg_ring = bg_sure

    rgb_f = rgb_box.astype(np.float32)
    _, bg_idx = ndi.distance_transform_edt(~bg_ring, return_distances=True, return_indices=True)
    bg_local = rgb_f[bg_idx[0], bg_idx[1]]
    bg_local = cv2.GaussianBlur(bg_local, (0, 0), 3.0)
    d_bg = np.linalg.norm(rgb_f - bg_local, axis=-1)

    # Sample deep interior foreground reference color, excluding pixels that closely match exterior BG
    # so wide trapped background pockets cannot self-reference as foreground.
    deep_fg = cv2.erode(fg_sure.astype(np.uint8), _ellipse_kernel(max(6, r_erode // 2))) > 0
    deep_fg_clean = deep_fg & (d_bg > 45.0)
    if not deep_fg_clean.any():
        deep_fg_clean = fg_sure & (d_bg > 45.0)
    if not deep_fg_clean.any():
        deep_fg_clean = deep_fg if deep_fg.any() else fg_sure
    _, fg_idx = ndi.distance_transform_edt(~deep_fg_clean, return_distances=True, return_indices=True)
    fg_local = rgb_f[fg_idx[0], fg_idx[1]]

    d_fg = np.linalg.norm(rgb_f - fg_local, axis=-1)

    # Perceptual brightness capturing both white and saturated blue/cyan/green neon backdrops
    def _pbright(arr: np.ndarray) -> np.ndarray:
        luma = arr[..., 0] * 0.299 + arr[..., 1] * 0.587 + arr[..., 2] * 0.114
        return np.maximum(luma, 0.80 * np.max(arr, axis=-1))

    px_br = _pbright(rgb_f)
    bg_br = _pbright(bg_local)
    fg_br = _pbright(fg_local)

    # Only promote genuinely BRIGHT background pockets (never dark hair interior matching a dim wall!)
    is_bright_pocket = (bg_br > fg_br + 12.0) & (px_br > fg_br + 12.0) & (px_br > 75.0)
    promote = cand & is_bright_pocket & (d_bg < 58.0) & (d_bg < 0.92 * d_fg + 6.0)
    strong_bg_match = cand & is_bright_pocket & (d_bg < 32.0) & (d_bg < 0.75 * d_fg)

    if clean_bg_u8 is not None and clean_bg_u8.shape[:2] == (fh, fw):
        bg_plate_box = clean_bg_u8[by0:by1, bx0:bx1].astype(np.float32)
        plate_br = _pbright(bg_plate_box)
        d_clean = np.linalg.norm(rgb_f - bg_plate_box, axis=-1)
        clean_bright = (plate_br > fg_br + 12.0) & (px_br > fg_br + 12.0) & (px_br > 75.0)
        clean_hit = cand & clean_bright & (d_clean < 36.0) & (d_clean < 0.95 * d_fg + 8.0)
        promote |= clean_hit
        strong_bg_match |= clean_hit
        # Also open trapped arm-to-torso / limb background wedges anywhere on the body where
        # DancerParseNet says background (0) AND pixels closely match the static clean background plate.
        if dancer_lab is not None:
            dan_bg = (dancer_lab[by0:by1, bx0:bx1] == 0) & fg_sure & (~face_protect)
            limb_gap_hit = dan_bg & (d_clean < 34.0) & (d_clean < 0.85 * d_fg + 6.0)
            promote |= limb_gap_hit
            strong_bg_match |= limb_gap_hit

    if promote.any():
        # Only keep bright pocket components connected to the outer transition band (or unmistakable strong bright BG matches)
        unk_touch = cv2.dilate((tri_box == 128).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        n_cc, cc_lab, _stats, _ = cv2.connectedComponentsWithStats(promote.astype(np.uint8))
        filtered = np.zeros((ch, cw), dtype=np.uint8)
        for ci in range(1, n_cc):
            comp = cc_lab == ci
            touches_edge = bool((comp & unk_touch).any())
            strong_match = bool((comp & strong_bg_match).any())
            if touches_edge or strong_match:
                filtered[comp] = 1
        if filtered.any():
            promote_dil = cv2.dilate(filtered, _ellipse_kernel(3)) > 0
            hair_core_protect = hair_core_mask & (~strong_bg_match)
            tri_box[promote_dil & fg_sure & (~face_protect) & (~hair_core_protect)] = 128

    out_trimap[by0:by1, bx0:bx1] = tri_box
    return out_trimap


def prepare_vitmatte_input(
    rgb_crop_u8: np.ndarray,
    trimap_crop_u8: np.ndarray,
    size_divisor: int = VITMATTE_SIZE_DIVISOR,
) -> tuple[np.ndarray, int, int]:
    """Build (1, 4, H_pad, W_pad) float32 tensor matching VitMatteImageProcessor.

    RGB channels are rescaled to [0, 1] and normalized with mean=0.5, std=0.5 ([-1, 1]).
    Trimap channel 3 is rescaled to [0, 1]. Bottom/right are zero-padded to multiples of 32.
    """
    h, w = rgb_crop_u8.shape[:2]
    pad_h = (size_divisor - (h % size_divisor)) % size_divisor
    pad_w = (size_divisor - (w % size_divisor)) % size_divisor
    hp, wp = h + pad_h, w + pad_w

    x = np.zeros((1, 4, hp, wp), dtype=np.float32)
    rgb_norm = rgb_crop_u8.astype(np.float32) * (2.0 / 255.0) - 1.0
    x[0, 0:3, :h, :w] = rgb_norm.transpose(2, 0, 1)
    x[0, 3, :h, :w] = trimap_crop_u8.astype(np.float32) * (1.0 / 255.0)
    return x, h, w


class ViTMatteOnnxSession:
    """Pure ONNX Runtime inference wrapper for ViTMatte-Small / ViTMatte-Base."""

    def __init__(self, onnx_path: Path, device: str = "auto") -> None:
        import onnxruntime as ort

        if device.lower().strip() != "cpu" and hasattr(ort, "preload_dlls"):
            try:
                ort.preload_dlls()
            except Exception:
                pass
        providers = select_ort_providers(device, ort.get_available_providers())
        self.onnx_path = Path(onnx_path)
        self.inner_session = ort.InferenceSession(str(self.onnx_path), providers=providers)
        self._in_name = self.inner_session.get_inputs()[0].name
        self.provider = self.inner_session.get_providers()[0]

    def predict_alpha_tensor(self, pixel_values: np.ndarray) -> np.ndarray:
        out = self.inner_session.run(None, {self._in_name: np.ascontiguousarray(pixel_values, dtype=np.float32)})[0]
        arr = np.squeeze(out).astype(np.float32)
        if arr.ndim == 3:
            arr = arr[0]
        return np.clip(arr, 0.0, 1.0)


def refine_alpha_with_vitmatte(
    rgb_u8: np.ndarray,
    trimap_u8: np.ndarray,
    session: Any,
    max_side: int = VITMATTE_DEFAULT_MAX_SIDE,
    crop_pad: int = 32,
) -> np.ndarray:
    """Run ViTMatte on a tight subject crop and return refined full-frame float32 alpha in [0, 1]."""
    fh, fw = trimap_u8.shape[:2]
    fg_or_unk = trimap_u8 > 0
    if not fg_or_unk.any():
        return np.zeros((fh, fw), dtype=np.float32)

    unk = trimap_u8 == 128
    if not unk.any():
        return (trimap_u8 == 255).astype(np.float32)

    ys, xs = np.nonzero(fg_or_unk)
    cy0 = max(0, int(ys.min()) - crop_pad)
    cy1 = min(fh, int(ys.max()) + 1 + crop_pad)
    cx0 = max(0, int(xs.min()) - crop_pad)
    cx1 = min(fw, int(xs.max()) + 1 + crop_pad)

    crop_rgb = rgb_u8[cy0:cy1, cx0:cx1]
    crop_tri = trimap_u8[cy0:cy1, cx0:cx1]
    ch, cw = crop_tri.shape[:2]

    scale = 1.0
    if max(ch, cw) > max_side:
        scale = float(max_side) / float(max(ch, cw))
        rw = max(32, int(round(cw * scale)))
        rh = max(32, int(round(ch * scale)))
        in_rgb = cv2.resize(crop_rgb, (rw, rh), interpolation=cv2.INTER_AREA)
        in_tri = cv2.resize(crop_tri, (rw, rh), interpolation=cv2.INTER_NEAREST)
    else:
        in_rgb = crop_rgb
        in_tri = crop_tri

    pixel_values, ih, iw = prepare_vitmatte_input(in_rgb, in_tri)
    pred_pad = session.predict_alpha_tensor(pixel_values)
    pred = pred_pad[:ih, :iw]

    if scale < 1.0:
        pred = cv2.resize(pred, (cw, ch), interpolation=cv2.INTER_LINEAR)

    pred = np.clip(pred, 0.0, 1.0).astype(np.float32)
    out = np.zeros((fh, fw), dtype=np.float32)
    out[trimap_u8 == 255] = 1.0
    crop_unk = crop_tri == 128
    out_slice = out[cy0:cy1, cx0:cx1]
    out_slice[crop_unk] = pred[crop_unk]
    return out


def run_matte_refinement_stage(
    frame_paths: list[Path],
    matte_paths: list[Path],
    matting_onnx: Path,
    work_dir: Path,
    alpha_low: float = 4.0,
    alpha_high: float = 248.0,
    min_speck_area: int = 350,
    erase_overlays: tuple[tuple[int, int, int, int], ...] = (),
    assist_artifacts: AssistArtifacts | None = None,
    cutout_mode: str = "full",
    device: str = "auto",
    force: bool = False,
    max_side: int = VITMATTE_DEFAULT_MAX_SIDE,
    session_factory: Callable[[], Any] | None = None,
) -> list[Path]:
    """Run stamp-cached Stage-2 ViTMatte alpha refinement across all clip frames."""
    from emote_cutout.cutout import heal_overlay_box, normalize_alpha, remove_specks

    nf = len(frame_paths)
    ref_dir = work_dir / "matte_refine"
    out_paths = [ref_dir / f"r{k:03d}.png" for k in range(nf)]
    stamp_path = ref_dir / "stamp.json"

    key: dict[str, Any] = {
        "frames": _frame_sig_list(frame_paths),
        "mattes": _frame_sig_list(matte_paths),
        "matting_sha256": sha256_file(matting_onnx) if matting_onnx.is_file() else str(matting_onnx),
        "alpha_low": float(alpha_low),
        "alpha_high": float(alpha_high),
        "min_speck_area": int(min_speck_area),
        "erase_overlays": [list(b) for b in erase_overlays],
        "cutout_mode": str(cutout_mode),
        "max_side": int(max_side),
        "assist_used": assist_artifacts is not None,
    }
    if assist_artifacts is not None:
        key["dancers"] = _frame_sig_list(list(assist_artifacts.dancer_paths))
        key["segs"] = _frame_sig_list(list(assist_artifacts.seg_paths))

    if not force and _stamp_ok(stamp_path, key, out_paths):
        return out_paths

    sess = session_factory() if session_factory is not None else ViTMatteOnnxSession(matting_onnx, device=device)
    provider = getattr(sess, "provider", "custom")
    print(f"matte refine ({provider}, {matting_onnx.name}): {nf} frames", flush=True)

    pose_arr: np.ndarray | None = None
    clean_bg_rgb: np.ndarray | None = None
    if assist_artifacts is not None:
        pose_file = assist_artifacts.assist_dir / "pose.npy"
        if pose_file.is_file():
            pose_arr = np.load(pose_file)
        bg_bgr = cv2.imread(str(assist_artifacts.clean_bg_path), cv2.IMREAD_COLOR)
        if bg_bgr is not None:
            clean_bg_rgb = cv2.cvtColor(bg_bgr, cv2.COLOR_BGR2RGB)

    ref_dir.mkdir(parents=True, exist_ok=True)
    for k in range(nf):
        bgr = cv2.imread(str(frame_paths[k]), cv2.IMREAD_COLOR)
        if bgr is None:
            raise FileNotFoundError(f"Failed to read frame: {frame_paths[k]}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        m = cv2.imread(str(matte_paths[k]), cv2.IMREAD_GRAYSCALE)
        if m is None:
            raise FileNotFoundError(f"Failed to read matte: {matte_paths[k]}")
        if m.shape[:2] != rgb.shape[:2]:
            m = cv2.resize(m, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_LINEAR)

        for box in erase_overlays:
            heal_overlay_box(rgb, m, box)

        alpha_f = remove_specks(normalize_alpha(m, alpha_low, alpha_high), min_speck_area=min_speck_area)

        dancer_lab: np.ndarray | None = None
        hoop_keep_alpha: np.ndarray | None = None
        if assist_artifacts is not None:
            seg_u8 = cv2.imread(str(assist_artifacts.seg_paths[k]), cv2.IMREAD_GRAYSCALE)
            dancer_lab = cv2.imread(str(assist_artifacts.dancer_paths[k]), cv2.IMREAD_GRAYSCALE)
            prob_u8 = (
                cv2.imread(str(assist_artifacts.prob_paths[k]), cv2.IMREAD_GRAYSCALE)
                if k < len(assist_artifacts.prob_paths)
                else None
            )
            if clean_bg_rgb is not None and seg_u8 is not None and dancer_lab is not None:
                fused = fuse_assisted_alpha(
                    rgb_u8=rgb,
                    a_pm=alpha_f,
                    clean_bg_u8=clean_bg_rgb,
                    seg_u8=seg_u8,
                    dancer_lab=dancer_lab,
                    hoop_prob_u8=prob_u8,
                    hand_boxes=assist_artifacts.hand_boxes.get(k, ()),
                    cutout_mode=cutout_mode,
                )
                if cutout_mode == "full":
                    hoop_mask = seg_u8 > 127
                    if hoop_mask.any():
                        hoop_keep_alpha = np.where(hoop_mask, fused, 0.0).astype(np.float32)
                    dancer_keep = cv2.dilate((dancer_lab > 0).astype(np.uint8), _ellipse_kernel(5)) > 0
                    offbody_mask = hoop_mask & (~dancer_keep)
                    if offbody_mask.any():
                        alpha_f = np.where(offbody_mask, 0.0, fused).astype(np.float32)
                    else:
                        alpha_f = fused
                else:
                    alpha_f = fused

        kp_k = pose_arr[k] if pose_arr is not None and k < len(pose_arr) else None
        trimap = build_adaptive_trimap(
            rgb_u8=rgb,
            alpha_f=alpha_f,
            dancer_lab=dancer_lab,
            pose_kp=kp_k,
            clean_bg_u8=clean_bg_rgb,
        )
        refined = refine_alpha_with_vitmatte(rgb, trimap, sess, max_side=max_side)
        refined = remove_specks(refined, min_speck_area=min_speck_area)

        if hoop_keep_alpha is not None:
            refined = np.maximum(refined, hoop_keep_alpha)

        out_u8 = np.clip(np.rint(refined * 255.0), 0, 255).astype(np.uint8)
        cv2.imwrite(str(out_paths[k]), out_u8)
        if (k + 1) % 25 == 0 or (k + 1) == nf:
            print(f"matte refine {k + 1}/{nf}", flush=True)

    stamp_path.write_text(json.dumps(key), encoding="utf-8")
    return out_paths


# ------------------------------------------------------------------ Stage-3 Temporal EdgeMatteNet (alpha + FG de-spill)
EDGE_MATTE_IN_CH = 14
EDGE_MATTE_DIVISOR = 16
EDGE_MATTE_DEFAULT_MAX_SIDE = 768


def match_background_lighting(
    curr_rgb_u8: np.ndarray,
    clean_bg_u8: np.ndarray,
    alpha_prior: np.ndarray,
) -> np.ndarray:
    """Fit a smooth quarter-res per-channel gain field so clean_bg matches cycling room LED light."""
    fh, fw = curr_rgb_u8.shape[:2]
    qw, qh = max(32, fw // 4), max(32, fh // 4)
    c_q = cv2.resize(curr_rgb_u8, (qw, qh), interpolation=cv2.INTER_AREA).astype(np.float32)
    b_q = cv2.resize(clean_bg_u8, (qw, qh), interpolation=cv2.INTER_AREA).astype(np.float32)
    a_q = cv2.resize(alpha_prior.astype(np.float32), (qw, qh), interpolation=cv2.INTER_AREA)

    bg_w = (a_q < 0.05).astype(np.float32)
    if float(bg_w.mean()) < 0.05:
        return clean_bg_u8.copy()

    offset = 18.0
    sig = max(12.0, min(32.0, 0.06 * max(qw, qh)))
    num = cv2.GaussianBlur((c_q + offset) * bg_w[..., None], (0, 0), sig)
    den = cv2.GaussianBlur((b_q + offset) * bg_w[..., None], (0, 0), sig)
    w_sm = cv2.GaussianBlur(bg_w, (0, 0), sig)[..., None]

    gain_q = np.where(w_sm > 1e-3, num / np.maximum(den, 1e-3), 1.0)
    gain_q = np.clip(gain_q, 0.40, 2.60).astype(np.float32)
    gain_full = cv2.resize(gain_q, (fw, fh), interpolation=cv2.INTER_LINEAR)

    matched = (clean_bg_u8.astype(np.float32) + offset) * gain_full - offset
    return np.clip(np.round(matched), 0, 255).astype(np.uint8)


def pack_edge_matte_input(
    curr_rgb: np.ndarray,
    prev_rgb: np.ndarray,
    next_rgb: np.ndarray,
    matched_bg_rgb: np.ndarray,
    init_alpha: np.ndarray,
    size_divisor: int = EDGE_MATTE_DIVISOR,
) -> tuple[np.ndarray, int, int]:
    """Pack (1, 14, H_pad, W_pad) float32 tensor padded to multiples of 16 for EdgeMatteNet."""
    h, w = init_alpha.shape[:2]
    pad_h = (size_divisor - (h % size_divisor)) % size_divisor
    pad_w = (size_divisor - (w % size_divisor)) % size_divisor
    hp, wp = h + pad_h, w + pad_w

    c = curr_rgb.astype(np.float32)
    p = prev_rgb.astype(np.float32)
    n = next_rgb.astype(np.float32)
    b = matched_bg_rgb.astype(np.float32)

    x = np.zeros((1, EDGE_MATTE_IN_CH, hp, wp), dtype=np.float32)
    x[0, 0:3, :h, :w] = (c * (2.0 / 255.0) - 1.0).transpose(2, 0, 1)
    x[0, 3:6, :h, :w] = ((c - p) * (1.0 / 255.0)).transpose(2, 0, 1)
    x[0, 6:9, :h, :w] = ((c - n) * (1.0 / 255.0)).transpose(2, 0, 1)
    x[0, 9:12, :h, :w] = (b * (2.0 / 255.0) - 1.0).transpose(2, 0, 1)
    x[0, 12, :h, :w] = np.max(np.abs(c - b), axis=-1) * (1.0 / 255.0)
    x[0, 13, :h, :w] = np.clip(init_alpha.astype(np.float32), 0.0, 1.0)
    return x, h, w


class EdgeMatteOnnxSession:
    """Pure ONNX Runtime wrapper for temporal + lighting-matched EdgeMatteNet."""

    def __init__(self, onnx_path: Path, device: str = "auto") -> None:
        import onnxruntime as ort

        if device.lower().strip() != "cpu" and hasattr(ort, "preload_dlls"):
            try:
                ort.preload_dlls()
            except Exception:
                pass
        providers = select_ort_providers(device, ort.get_available_providers())
        self.onnx_path = Path(onnx_path)
        self.inner_session = ort.InferenceSession(str(self.onnx_path), providers=providers)
        self._in_name = self.inner_session.get_inputs()[0].name
        self.provider = self.inner_session.get_providers()[0]

    def predict_alpha_fg(self, x_14ch: np.ndarray) -> np.ndarray:
        out = self.inner_session.run(None, {self._in_name: np.ascontiguousarray(x_14ch, dtype=np.float32)})[0]
        return np.clip(out[0].astype(np.float32), 0.0, 1.0)


def refine_with_edge_matte(
    curr_rgb: np.ndarray,
    prev_rgb: np.ndarray,
    next_rgb: np.ndarray,
    matched_bg_rgb: np.ndarray,
    init_alpha: np.ndarray,
    session: Any,
    max_side: int = EDGE_MATTE_DEFAULT_MAX_SIDE,
    crop_pad: int = 48,
    pose_kp: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Run EdgeMatteNet on a tight subject crop and return (refined_alpha_f32, despilled_rgb_f32)."""
    fh, fw = init_alpha.shape[:2]
    fg_any = init_alpha > 0.02
    if not fg_any.any():
        return np.zeros((fh, fw), dtype=np.float32), curr_rgb.astype(np.float32)

    ys, xs = np.nonzero(fg_any)
    cy0 = max(0, int(ys.min()) - crop_pad)
    cy1 = min(fh, int(ys.max()) + 1 + crop_pad)
    cx0 = max(0, int(xs.min()) - crop_pad)
    cx1 = min(fw, int(xs.max()) + 1 + crop_pad)

    c_crop = curr_rgb[cy0:cy1, cx0:cx1]
    p_crop = prev_rgb[cy0:cy1, cx0:cx1]
    n_crop = next_rgb[cy0:cy1, cx0:cx1]
    b_crop = matched_bg_rgb[cy0:cy1, cx0:cx1]
    a_crop = init_alpha[cy0:cy1, cx0:cx1]
    ch, cw = a_crop.shape[:2]

    scale = 1.0
    if max(ch, cw) > max_side:
        scale = float(max_side) / float(max(ch, cw))
        rw = max(EDGE_MATTE_DIVISOR, int(round(cw * scale)))
        rh = max(EDGE_MATTE_DIVISOR, int(round(ch * scale)))
        c_in = cv2.resize(c_crop, (rw, rh), interpolation=cv2.INTER_AREA)
        p_in = cv2.resize(p_crop, (rw, rh), interpolation=cv2.INTER_AREA)
        n_in = cv2.resize(n_crop, (rw, rh), interpolation=cv2.INTER_AREA)
        b_in = cv2.resize(b_crop, (rw, rh), interpolation=cv2.INTER_AREA)
        a_in = cv2.resize(a_crop, (rw, rh), interpolation=cv2.INTER_LINEAR)
    else:
        c_in, p_in, n_in, b_in, a_in = c_crop, p_crop, n_crop, b_crop, a_crop

    x_14, ih, iw = pack_edge_matte_input(c_in, p_in, n_in, b_in, a_in)
    pred = session.predict_alpha_fg(x_14)[:, :ih, :iw]  # (4, ih, iw)
    pred_a = pred[0]
    pred_fg = pred[1:4].transpose(1, 2, 0) * 255.0

    if scale < 1.0:
        pred_a = cv2.resize(pred_a, (cw, ch), interpolation=cv2.INTER_LINEAR)
        pred_fg = cv2.resize(pred_fg, (cw, ch), interpolation=cv2.INTER_LINEAR)

    pred_a = np.clip(pred_a, 0.0, 1.0).astype(np.float32)
    pred_fg = np.clip(pred_fg, 0.0, 255.0).astype(np.float32)

    # Gate BOTH alpha AND neural foreground de-spill strictly to the outer boundary + semi-transparent band
    # so EdgeMatteNet never eats holes through solid lit shoulders, faces, or dark hair interior,
    # and never hallucinates alpha/RGB out in far exterior background!
    k_int_a = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))
    solid_core_a = cv2.erode((a_crop >= 0.94).astype(np.uint8), k_int_a).astype(np.float32)
    solid_core_a_sm = cv2.GaussianBlur(solid_core_a, (0, 0), 2.5)
    near_fg = cv2.dilate((a_crop > 0.02).astype(np.uint8), k_int_a).astype(np.float32)
    near_fg_sm = cv2.GaussianBlur(near_fg, (0, 0), 2.5)
    alpha_gate = np.clip((1.0 - solid_core_a_sm) * near_fg_sm, 0.0, 1.0)

    # Protect facial features (eyes/nose) from both alpha and RGB alteration (e.g. 3/4-profile eyes near cheek edge)
    face_protect = np.zeros((ch, cw), dtype=np.float32)
    if pose_kp is not None and pose_kp.shape[0] >= 5:
        face_pts = [
            pose_kp[idx, :2]
            for idx in (NOSE, L_EYE, R_EYE)
            if float(pose_kp[idx, 2]) >= 0.30
        ]
        if face_pts:
            bh_est = max(64.0, float(ch - 2 * crop_pad))
            fc = np.mean(np.stack(face_pts, axis=0), axis=0)
            face_r = max(16.0, 0.065 * bh_est)
            if float(pose_kp[L_EAR, 2]) >= 0.30 and float(pose_kp[R_EAR, 2]) >= 0.30:
                ear_dist = float(np.hypot(*(pose_kp[L_EAR, :2] - pose_kp[R_EAR, :2])))
                face_r = float(np.clip(0.38 * ear_dist, 16.0, 0.12 * bh_est))
            cv2.circle(
                face_protect,
                (int(round(float(fc[0]) - cx0)), int(round(float(fc[1]) - cy0))),
                int(round(face_r)),
                1.0,
                -1,
            )
            # Only protect pixels that are already solid foreground inside the face circle
            face_protect = cv2.GaussianBlur(face_protect * (a_crop >= 0.85).astype(np.float32), (0, 0), 2.0)

    alpha_gate = np.clip(alpha_gate * (1.0 - face_protect), 0.0, 1.0)
    gated_a = np.clip((1.0 - alpha_gate) * a_crop + alpha_gate * pred_a, 0.0, 1.0)

    # Keep RGB de-spill strictly within the ~5px outer foreground rim AND never overwrite exterior (a==0) pixels
    k_int = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    deep_int = cv2.erode((gated_a >= 0.96).astype(np.uint8), k_int).astype(np.float32)
    deep_int_sm = cv2.GaussianBlur(deep_int, (0, 0), 1.5)
    fg_presence = np.clip(gated_a / 0.04, 0.0, 1.0)
    rim_gate = np.clip((1.0 - deep_int_sm) * fg_presence * (1.0 - face_protect), 0.0, 1.0)[..., None]

    out_alpha = np.zeros((fh, fw), dtype=np.float32)
    out_alpha[cy0:cy1, cx0:cx1] = gated_a

    out_rgb = curr_rgb.astype(np.float32).copy()
    out_rgb[cy0:cy1, cx0:cx1] = np.clip(
        (1.0 - rim_gate) * c_crop.astype(np.float32) + rim_gate * pred_fg,
        0.0,
        255.0,
    )
    return out_alpha, out_rgb


def run_edge_matte_stage(
    frame_paths: list[Path],
    init_matte_paths: list[Path],
    edge_matte_onnx: Path,
    work_dir: Path,
    clean_bg_path: Path | None = None,
    assist_artifacts: AssistArtifacts | None = None,
    cutout_mode: str = "full",
    min_speck_area: int = 350,
    device: str = "auto",
    force: bool = False,
    max_side: int = EDGE_MATTE_DEFAULT_MAX_SIDE,
    session_factory: Callable[[], Any] | None = None,
) -> tuple[list[Path], list[Path]]:
    """Run stamp-cached Stage-3 temporal EdgeMatteNet -> (alpha_paths, despilled_rgb_paths)."""
    from emote_cutout.assist import compute_clean_background
    from emote_cutout.cutout import remove_specks

    nf = len(frame_paths)
    em_dir = work_dir / "edge_matte"
    alpha_paths = [em_dir / f"a{k:03d}.png" for k in range(nf)]
    fg_paths = [em_dir / f"f{k:03d}.png" for k in range(nf)]
    stamp_path = em_dir / "stamp.json"

    key: dict[str, Any] = {
        "v": 2,
        "frames": _frame_sig_list(frame_paths),
        "init_mattes": _frame_sig_list(init_matte_paths),
        "edge_matte_sha256": sha256_file(edge_matte_onnx) if edge_matte_onnx.is_file() else str(edge_matte_onnx),
        "cutout_mode": str(cutout_mode),
        "min_speck_area": int(min_speck_area),
        "max_side": int(max_side),
    }
    if not force and _stamp_ok(stamp_path, key, alpha_paths + fg_paths):
        return alpha_paths, fg_paths

    if clean_bg_path is None:
        if assist_artifacts is not None:
            clean_bg_path = assist_artifacts.clean_bg_path
        else:
            clean_bg_path = compute_clean_background(frame_paths, init_matte_paths, em_dir, force=force)
    bg_bgr = cv2.imread(str(clean_bg_path), cv2.IMREAD_COLOR)
    if bg_bgr is None:
        raise FileNotFoundError(f"Failed to read clean background plate: {clean_bg_path}")
    clean_bg_rgb = cv2.cvtColor(bg_bgr, cv2.COLOR_BGR2RGB)

    sess = session_factory() if session_factory is not None else EdgeMatteOnnxSession(edge_matte_onnx, device=device)
    provider = getattr(sess, "provider", "custom")
    print(f"edge matte ({provider}, {edge_matte_onnx.name}): {nf} frames", flush=True)

    pose_arr: np.ndarray | None = None
    if assist_artifacts is not None:
        pose_file = assist_artifacts.assist_dir / "pose.npy"
        if pose_file.is_file():
            pose_arr = np.load(pose_file)

    em_dir.mkdir(parents=True, exist_ok=True)
    rgb_cache: dict[int, np.ndarray] = {}

    def _get_rgb(idx: int, cur: int) -> np.ndarray:
        if idx not in rgb_cache:
            bgr = cv2.imread(str(frame_paths[idx]), cv2.IMREAD_COLOR)
            if bgr is None:
                raise FileNotFoundError(frame_paths[idx])
            rgb_cache[idx] = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            for old in [i for i in rgb_cache if abs(i - cur) > 3]:
                del rgb_cache[old]
        return rgb_cache[idx]

    for k in range(nf):
        curr = _get_rgb(k, k)
        prev = _get_rgb(max(0, k - 1), k)
        nxt = _get_rgb(min(nf - 1, k + 1), k)

        m = cv2.imread(str(init_matte_paths[k]), cv2.IMREAD_GRAYSCALE)
        if m is None:
            raise FileNotFoundError(init_matte_paths[k])
        if m.shape[:2] != curr.shape[:2]:
            m = cv2.resize(m, (curr.shape[1], curr.shape[0]), interpolation=cv2.INTER_LINEAR)
        a_init = np.clip(m.astype(np.float32) * (1.0 / 255.0), 0.0, 1.0)

        hoop_keep_alpha: np.ndarray | None = None
        hoop_mask_full: np.ndarray | None = None
        if assist_artifacts is not None and cutout_mode == "full":
            seg_u8 = cv2.imread(str(assist_artifacts.seg_paths[k]), cv2.IMREAD_GRAYSCALE)
            d_lab = cv2.imread(str(assist_artifacts.dancer_paths[k]), cv2.IMREAD_GRAYSCALE)
            if seg_u8 is not None and d_lab is not None:
                hoop_mask_full = seg_u8 > 127
                if hoop_mask_full.any():
                    hoop_keep_alpha = np.where(hoop_mask_full, a_init, 0.0).astype(np.float32)
                d_keep = cv2.dilate((d_lab > 0).astype(np.uint8), _ellipse_kernel(5)) > 0
                offbody_mask = hoop_mask_full & (~d_keep)
                if offbody_mask.any():
                    a_init = np.where(offbody_mask, 0.0, a_init).astype(np.float32)

        matched_bg = match_background_lighting(curr, clean_bg_rgb, a_init)
        kp_k = pose_arr[k] if pose_arr is not None and k < len(pose_arr) else None
        a_ref, fg_ref = refine_with_edge_matte(
            curr, prev, nxt, matched_bg, a_init, sess, max_side=max_side, pose_kp=kp_k
        )
        a_ref = remove_specks(a_ref, min_speck_area=min_speck_area)

        if hoop_keep_alpha is not None and hoop_mask_full is not None:
            hoop_dom = (hoop_keep_alpha > a_ref) | hoop_mask_full
            a_ref = np.maximum(a_ref, hoop_keep_alpha)
            fg_ref = np.where(hoop_dom[..., None], curr.astype(np.float32), fg_ref)

        cv2.imwrite(str(alpha_paths[k]), np.clip(np.rint(a_ref * 255.0), 0, 255).astype(np.uint8))
        cv2.imwrite(str(fg_paths[k]), cv2.cvtColor(np.clip(np.rint(fg_ref), 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR))
        if (k + 1) % 25 == 0 or (k + 1) == nf:
            print(f"edge matte {k + 1}/{nf}", flush=True)

    stamp_path.write_text(json.dumps(key), encoding="utf-8")
    return alpha_paths, fg_paths
