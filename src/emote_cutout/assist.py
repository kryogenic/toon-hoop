"""Pure-ONNX assistive inference (RTMPose-m, HoopSegNet, DancerParseNet, HandRefinerNet) and v0.2 alpha fusion."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any
import warnings

import cv2
import numpy as np

from emote_cutout.extract import select_ort_providers
from emote_cutout.models import sha256_file

# RTMPose-m constants (COCO 17 keypoints)
POSE_IN_W = 192
POSE_IN_H = 256
NOSE, L_EYE, R_EYE, L_EAR, R_EAR, L_SHOULDER, R_SHOULDER, L_ELBOW, R_ELBOW, L_WRIST, R_WRIST, L_HIP, R_HIP = range(13)

# Half-res model geometry for HoopSegNet & DancerParseNet
HALF_W = 960
HALF_H = 544

# HandRefinerNet constants
HAND_SIZE = 256
HAND_IN_CH = 14


@dataclass(frozen=True)
class AssistArtifacts:
    """Paths to cached per-frame assistive predictions and static background plate."""

    assist_dir: Path
    clean_bg_path: Path
    seg_paths: tuple[Path, ...]
    prob_paths: tuple[Path, ...]
    dancer_paths: tuple[Path, ...]
    hand_boxes: dict[int, tuple[tuple[int, int, int, np.ndarray], ...]]


def _frame_sig_list(paths: list[Path]) -> list[list[Any]]:
    out = []
    for p in paths:
        st = p.stat()
        out.append([p.name, st.st_size, st.st_mtime_ns])
    return out


def _stamp_ok(stamp_path: Path, key: Any, check_files: list[Path] | None = None) -> bool:
    if not stamp_path.is_file():
        return False
    try:
        saved = json.loads(stamp_path.read_text(encoding="utf-8"))
    except Exception:
        return False
    if saved != json.loads(json.dumps(key)):
        return False
    if check_files is not None:
        return all(p.is_file() for p in check_files)
    return True


def _write_stamp(stamp_path: Path, key: Any) -> None:
    stamp_path.parent.mkdir(parents=True, exist_ok=True)
    stamp_path.write_text(json.dumps(key), encoding="utf-8")


# ------------------------------------------------------------------ RTMPose-m (ONNX, CPU)
def prepare_pose_input(bgr: np.ndarray, box: tuple[float, float, float, float]) -> tuple[np.ndarray, np.ndarray]:
    """Prepare normalized (1, 3, 256, 192) RTMPose-m input and affine matrix."""
    x0, y0, x1, y1 = box
    cx, cy = (x0 + x1) * 0.5, (y0 + y1) * 0.5
    w, h = (x1 - x0) * 1.25, (y1 - y0) * 1.25
    if w > h * POSE_IN_W / POSE_IN_H:
        h = w * POSE_IN_H / POSE_IN_W
    else:
        w = h * POSE_IN_W / POSE_IN_H
    w = max(w, 1.0)
    h = max(h, 1.0)
    mat = np.float32(
        [
            [POSE_IN_W / w, 0.0, POSE_IN_W * 0.5 - cx * POSE_IN_W / w],
            [0.0, POSE_IN_H / h, POSE_IN_H * 0.5 - cy * POSE_IN_H / h],
        ]
    )
    img = cv2.warpAffine(bgr, mat, (POSE_IN_W, POSE_IN_H), flags=cv2.INTER_LINEAR)[..., ::-1].astype(np.float32)
    img = (img - np.float32([123.675, 116.28, 103.53])) / np.float32([58.395, 57.12, 57.375])
    return img.transpose(2, 0, 1)[None], mat


def _pose_box_of(
    kp: np.ndarray,
    score: np.ndarray,
    shape: tuple[int, ...],
    grow: float = 0.25,
    floor: float = 0.3,
) -> tuple[float, float, float, float]:
    good = kp[score > floor] if (score > floor).sum() >= 4 else kp
    x0, y0 = float(good[:, 0].min()), float(good[:, 1].min())
    x1, y1 = float(good[:, 0].max()), float(good[:, 1].max())
    gx, gy = grow * (x1 - x0), grow * (y1 - y0)
    return (
        max(0.0, x0 - gx),
        max(0.0, y0 - gy),
        min(float(shape[1] - 1), x1 + gx),
        min(float(shape[0] - 1), y1 + gy),
    )


def run_pose_stage(
    frame_paths: list[Path],
    pose_onnx: Path,
    assist_dir: Path,
    force: bool = False,
) -> np.ndarray:
    """Run batch-1 CPU RTMPose-m tracking across frames -> (nf, 17, 3) float32 cached as pose.npy."""
    nf = len(frame_paths)
    pose_path = assist_dir / "pose.npy"
    stamp_path = assist_dir / "pose_stamp.json"
    key = {
        "frames": _frame_sig_list(frame_paths),
        "pose_sha256": sha256_file(pose_onnx),
    }
    if not force and _stamp_ok(stamp_path, key, [pose_path]):
        arr = np.load(pose_path)
        if arr.shape[0] >= nf:
            return arr[:nf]

    import onnxruntime as ort

    sess = ort.InferenceSession(str(pose_onnx), providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name

    def _infer_one(bgr: np.ndarray, box: tuple[float, float, float, float]) -> tuple[np.ndarray, np.ndarray]:
        inp, mat = prepare_pose_input(bgr, box)
        sx, sy = sess.run(None, {in_name: inp})
        px = sx[0].argmax(1) / 2.0
        py = sy[0].argmax(1) / 2.0
        sc = np.minimum(sx[0].max(1), sy[0].max(1))
        kp = np.c_[(px - mat[0, 2]) / mat[0, 0], (py - mat[1, 2]) / mat[1, 1]]
        return kp, sc

    out = []
    box: tuple[float, float, float, float] | None = None
    for k, fp in enumerate(frame_paths):
        bgr = cv2.imread(str(fp), cv2.IMREAD_COLOR)
        if bgr is None:
            raise FileNotFoundError(f"Failed to read frame: {fp}")
        if box is None:
            kp0, sc0 = _infer_one(bgr, (0.0, 0.0, float(bgr.shape[1] - 1), float(bgr.shape[0] - 1)))
            box = _pose_box_of(kp0, sc0, bgr.shape)
        kp, sc = _infer_one(bgr, box)
        kp, sc = _infer_one(bgr, _pose_box_of(kp, sc, bgr.shape))
        box = _pose_box_of(kp, sc, bgr.shape)
        out.append(np.c_[kp, sc].astype(np.float32))
        if (k + 1) % 50 == 0 or (k + 1) == nf:
            print(f"pose {k + 1}/{nf}", flush=True)

    arr = np.stack(out, axis=0).astype(np.float32)
    assist_dir.mkdir(parents=True, exist_ok=True)
    np.save(pose_path, arr)
    _write_stamp(stamp_path, key)
    return arr


def estimate_head_from_pose(
    kp: np.ndarray | None,
    head_hint: tuple[float, float, float] | None = None,
) -> tuple[float, float, float] | None:
    """Estimate (hx, hy, hr) in full-res pixels from HEADS hint or RTMPose keypoints."""
    if head_hint is not None:
        return float(head_hint[0]), float(head_hint[1]), float(head_hint[2])
    if kp is None or kp.shape[0] < 7:
        return None
    if (kp[[L_EAR, R_EAR], 2] >= 0.30).any() and (kp[[L_SHOULDER, R_SHOULDER], 2] >= 0.30).any():
        ears = kp[[L_EAR, R_EAR]][kp[[L_EAR, R_EAR], 2] >= 0.30, :2].mean(0)
        shs = kp[[L_SHOULDER, R_SHOULDER]][kp[[L_SHOULDER, R_SHOULDER], 2] >= 0.30, :2].mean(0)
        neck = float(np.hypot(*(ears - shs)))
        c = ears + 0.15 * (ears - shs)
        return float(c[0]), float(c[1]), float(np.clip(1.05 * neck, 75.0, 185.0))
    if kp[NOSE, 2] >= 0.30 and (kp[[L_SHOULDER, R_SHOULDER], 2] >= 0.30).any():
        shs = kp[[L_SHOULDER, R_SHOULDER]][kp[[L_SHOULDER, R_SHOULDER], 2] >= 0.30, :2].mean(0)
        neck = float(np.hypot(*(kp[NOSE, :2] - shs)))
        return float(kp[NOSE, 0]), float(kp[NOSE, 1]), float(np.clip(0.95 * neck, 75.0, 185.0))
    if (kp[[L_SHOULDER, R_SHOULDER], 2] >= 0.30).all():
        shs = kp[[L_SHOULDER, R_SHOULDER], :2].mean(0)
        sh_w = float(np.hypot(*(kp[L_SHOULDER, :2] - kp[R_SHOULDER, :2])))
        hr = float(np.clip(0.55 * sh_w, 60.0, 185.0))
        return float(shs[0]), float(shs[1] - 0.85 * hr), hr
    return None


def fill_hand_pose_gaps(
    pose_track: np.ndarray,
    head_r: float | np.ndarray | list[float],
    max_gap: int = 3,
    max_travel: float = 1.5,
    wrist_thr: float = 0.35,
    elbow_thr: float = 0.25,
) -> np.ndarray:
    """Linearly bridge short wrist/elbow pose dropouts when travel stays within max_travel head radii."""
    out = np.array(pose_track, dtype=np.float32, copy=True)
    n = len(out)
    hr_arr = np.broadcast_to(np.asarray(head_r, dtype=np.float32), (n,))

    def _gate_conf(thr: float) -> np.float32:
        c = np.float32(thr)
        while float(c) < float(thr):
            c = np.nextafter(c, np.float32(1.0), dtype=np.float32)
        return c

    wrist_conf, elbow_conf = _gate_conf(wrist_thr), _gate_conf(elbow_thr)
    for ei, wi in ((L_ELBOW, L_WRIST), (R_ELBOW, R_WRIST)):
        ok = (out[:, wi, 2] >= wrist_thr) & (out[:, ei, 2] >= elbow_thr)
        k = 0
        while k < n:
            if ok[k]:
                k += 1
                continue
            j = k
            while j < n and not ok[j]:
                j += 1
            a, b = k - 1, j
            if a >= 0 and b < n and (j - k) <= max_gap:
                lim = float(max_travel) * max(1.0, 0.5 * float(hr_arr[a] + hr_arr[b]))
                if float(np.hypot(*(out[b, wi, :2] - out[a, wi, :2]))) <= lim:
                    for f in range(k, j):
                        t = (f - a) / float(b - a)
                        if out[f, wi, 2] < wrist_thr:
                            out[f, wi, :2] = (1.0 - t) * out[a, wi, :2] + t * out[b, wi, :2]
                            out[f, wi, 2] = wrist_conf
                        if out[f, ei, 2] < elbow_thr:
                            out[f, ei, :2] = (1.0 - t) * out[a, ei, :2] + t * out[b, ei, :2]
                            out[f, ei, 2] = elbow_conf
            k = j
    return out


# ------------------------------------------------------------------ HoopSegNet (12-ch, 960x544)
def solid_core(matte_u8: np.ndarray, mode: str = "k65") -> np.ndarray:
    """Opened body core without thin hoop arcs (accepts 0/1 or 0/255 masks)."""
    thr = 127 if int(matte_u8.max()) > 1 else 0
    m = (matte_u8 > thr).astype(np.uint8)
    if mode == "k65":
        return cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (65, 65))).astype(np.uint8)
    if mode == "k33":
        opened = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (33, 33)))
        return (cv2.dilate(opened, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))) & m).astype(np.uint8)
    raise ValueError(f"Unsupported core_mode {mode!r}")


def compute_bgdiff_frame(curr_rgb: np.ndarray, bg_rgb: np.ndarray) -> np.ndarray:
    """Max-channel absolute deviation from static clip median background (uint8)."""
    diff = np.abs(curr_rgb.astype(np.int16) - bg_rgb.astype(np.int16)).max(axis=-1)
    return np.clip(diff, 0, 255).astype(np.uint8)


def pack_hoop_tensor(
    curr_rgb: np.ndarray,
    prev_rgb: np.ndarray,
    next_rgb: np.ndarray,
    med9_u8: np.ndarray,
    core_u8: np.ndarray,
    bgdiff_u8: np.ndarray | None = None,
) -> np.ndarray:
    """Assemble (11 or 12, 544, 960) float32 tensor for HoopSegNet."""
    c = curr_rgb.astype(np.float32) * (1.0 / 255.0)
    p = prev_rgb.astype(np.float32) * (1.0 / 255.0)
    n = next_rgb.astype(np.float32) * (1.0 / 255.0)
    parts = [
        c.transpose(2, 0, 1),
        (c - p).transpose(2, 0, 1),
        (c - n).transpose(2, 0, 1),
        (med9_u8.astype(np.float32) * (1.0 / 255.0))[None],
        (core_u8 > 0).astype(np.float32)[None],
    ]
    if bgdiff_u8 is not None:
        parts.append((bgdiff_u8.astype(np.float32) * (1.0 / 255.0))[None])
    return np.concatenate(parts, axis=0).astype(np.float32)


def _create_ort_session(onnx_path: Path, device: str) -> Any:
    import onnxruntime as ort

    if device.lower().strip() != "cpu" and hasattr(ort, "preload_dlls"):
        try:
            ort.preload_dlls()
        except Exception:
            pass
    providers = select_ort_providers(device, ort.get_available_providers())
    return ort.InferenceSession(str(onnx_path), providers=providers)


def run_hoop_seg_stage(
    frame_paths: list[Path],
    matte_paths: list[Path],
    hoop_onnx: Path,
    assist_dir: Path,
    device: str = "auto",
    force: bool = False,
) -> tuple[list[Path], list[Path]]:
    """Run HoopSegNet -> cached segXXX.png (full-res {0,255}) and probXXX.png (960x544 uint8)."""
    nf = len(frame_paths)
    seg_paths = [assist_dir / f"seg{k:03d}.png" for k in range(nf)]
    prob_paths = [assist_dir / f"prob{k:03d}.png" for k in range(nf)]
    stamp_path = assist_dir / "hoop_stamp.json"
    key = {
        "v": 2,
        "frames": _frame_sig_list(frame_paths),
        "mattes": _frame_sig_list(matte_paths),
        "hoop_sha256": sha256_file(hoop_onnx),
    }
    if not force and _stamp_ok(stamp_path, key, seg_paths + prob_paths):
        return seg_paths, prob_paths

    sess = _create_ort_session(hoop_onnx, device)
    provider = sess.get_providers()[0]
    inp = sess.get_inputs()[0]
    in_name = inp.name
    in_ch = int(inp.shape[1]) if len(inp.shape) >= 2 and isinstance(inp.shape[1], int) else 12
    meta_map = sess.get_modelmeta().custom_metadata_map or {}
    core_mode = str(meta_map.get("core_mode", "k65"))
    threshold = float(meta_map.get("recommended_thr", 0.45))
    batch_size = 8 if provider == "CUDAExecutionProvider" else 1
    print(f"hoop seg ({provider}, ch={in_ch}, core={core_mode}, thr={threshold:.2f}): {nf} frames", flush=True)

    bg_med = None
    if in_ch == 12:
        sample_idx = np.linspace(0, nf - 1, min(nf, 24), dtype=int)
        bg_samples = []
        for j in sample_idx:
            bgr = cv2.imread(str(frame_paths[int(j)]), cv2.IMREAD_COLOR)
            if bgr is None:
                raise FileNotFoundError(frame_paths[int(j)])
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            bg_samples.append(cv2.resize(rgb, (HALF_W, HALF_H), interpolation=cv2.INTER_AREA))
        bg_med = np.median(np.stack(bg_samples, axis=0), axis=0).astype(np.uint8)

    half_cache: dict[int, np.ndarray] = {}
    fw = fh = 0

    def _get_half(j: int, cur: int) -> np.ndarray:
        nonlocal fw, fh
        if j not in half_cache:
            bgr = cv2.imread(str(frame_paths[j]), cv2.IMREAD_COLOR)
            if bgr is None:
                raise FileNotFoundError(frame_paths[j])
            fh, fw = bgr.shape[:2]
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            half_cache[j] = cv2.resize(rgb, (HALF_W, HALF_H), interpolation=cv2.INTER_AREA)
            for old in [i for i in half_cache if abs(i - cur) > 6 + batch_size]:
                del half_cache[old]
        return half_cache[j]

    cores_full: list[np.ndarray] = []
    cores_half: list[np.ndarray] = []
    for mp in matte_paths:
        m = cv2.imread(str(mp), cv2.IMREAD_GRAYSCALE)
        if m is None:
            raise FileNotFoundError(mp)
        c_full = solid_core(m, mode=core_mode)
        cores_full.append(c_full)
        cores_half.append(cv2.resize(c_full, (HALF_W, HALF_H), interpolation=cv2.INTER_NEAREST))

    assist_dir.mkdir(parents=True, exist_ok=True)
    k = 0
    while k < nf:
        end = min(nf, k + batch_size)
        batch_list = []
        for idx in range(k, end):
            win_idx = [j for j in range(max(0, idx - 4), min(nf, idx + 5))]
            win = np.stack([_get_half(j, idx) for j in win_idx], axis=0)
            curr = _get_half(idx, idx)
            prev = _get_half(max(0, idx - 1), idx)
            nxt = _get_half(min(nf - 1, idx + 1), idx)
            med = np.median(win, axis=0)
            med9 = np.clip(np.rint(np.abs(curr.astype(np.float32) - med).max(axis=-1)), 0, 255).astype(np.uint8)
            bgd = compute_bgdiff_frame(curr, bg_med) if bg_med is not None else None
            batch_list.append(pack_hoop_tensor(curr, prev, nxt, med9, cores_half[idx], bgdiff_u8=bgd))

        logits = sess.run(None, {in_name: np.ascontiguousarray(np.stack(batch_list, axis=0), dtype=np.float32)})[0]
        probs = (1.0 / (1.0 + np.exp(-np.clip(logits[:, 0], -40.0, 40.0)))).astype(np.float32)

        for i, prob in enumerate(probs):
            f_idx = k + i
            prob_full = cv2.resize(prob, (fw, fh), interpolation=cv2.INTER_LINEAR)
            mask = ((prob_full >= threshold) & (cores_full[f_idx] == 0)).astype(np.uint8)
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
            cv2.imwrite(str(seg_paths[f_idx]), mask * 255)
            p_u8 = np.clip(np.rint(prob * 255.0), 0, 255).astype(np.uint8)
            cv2.imwrite(str(prob_paths[f_idx]), p_u8)

        k = end
        if k % 50 == 0 or k == nf:
            print(f"hoop seg {k}/{nf}", flush=True)

    filter_transient_hoop_flashes(seg_paths)
    _write_stamp(stamp_path, key)
    return seg_paths, prob_paths


def filter_transient_hoop_flashes(seg_paths: list[Path], min_window_frames: int = 3) -> int:
    """Suppress 1-2 frame isolated HoopSegNet false-positive wall flashes while preserving real hoops."""
    nf = len(seg_paths)
    if nf < 5:
        return 0
    small_masks: list[np.ndarray] = []
    areas_full: list[int] = []
    orig_shape: tuple[int, int] | None = None
    for p in seg_paths:
        m = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        if m is None:
            small_masks.append(np.zeros((136, 240), dtype=np.uint8))
            areas_full.append(0)
            continue
        if orig_shape is None:
            orig_shape = m.shape[:2]
        areas_full.append(int((m > 127).sum()))
        sh = max(32, m.shape[0] // 4)
        sw = max(32, m.shape[1] // 4)
        small_masks.append((cv2.resize(m, (sw, sh), interpolation=cv2.INTER_AREA) > 32).astype(np.uint8))

    if orig_shape is None:
        return 0
    k_dil = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31))
    dilated = [
        cv2.dilate(sm, k_dil) > 0 if areas_full[i] >= 350 else np.zeros_like(sm, dtype=bool)
        for i, sm in enumerate(small_masks)
    ]

    cleared = 0
    for k in range(nf):
        if areas_full[k] == 0:
            continue
        m_full = cv2.imread(str(seg_paths[k]), cv2.IMREAD_GRAYSCALE)
        if m_full is None:
            continue
        n_cc, lab, _, _ = cv2.connectedComponentsWithStats((m_full > 127).astype(np.uint8))
        if n_cc <= 1:
            continue
        sh, sw = small_masks[k].shape[:2]
        win_lo, win_hi = max(0, k - 3), min(nf, k + 4)
        drop_ids: list[int] = []
        for c in range(1, n_cc):
            comp_s = cv2.resize((lab == c).astype(np.uint8), (sw, sh), interpolation=cv2.INTER_AREA) > 0
            if not comp_s.any():
                continue
            hits = sum(1 for j in range(win_lo, win_hi) if j != k and bool((comp_s & dilated[j]).any()))
            if hits < (min_window_frames - 1):
                drop_ids.append(c)
        if drop_ids:
            m_clean = m_full.copy()
            m_clean[np.isin(lab, drop_ids)] = 0
            cv2.imwrite(str(seg_paths[k]), m_clean)
            cleared += len(drop_ids)
    return cleared


# ------------------------------------------------------------------ DancerParseNet (18-ch, 960x544)
def build_pose_priors(
    kp: np.ndarray | None,
    head: tuple[float, float, float] | None,
    fw: int,
    fh: int,
    include_limbs: bool = True,
) -> np.ndarray:
    """Build 5 (or 3) soft anatomical prior channels (C, 544, 960) uint8: [head, torso, skirt, arms, legs]."""
    n_ch = 5 if include_limbs else 3
    out = np.zeros((n_ch, HALF_H, HALF_W), dtype=np.uint8)
    sx = HALF_W / float(max(fw, 1))
    sy = HALF_H / float(max(fh, 1))

    hx = hy = hr = None
    if head is not None:
        hx, hy, hr = float(head[0]) * sx, float(head[1]) * sy, float(head[2]) * 0.5 * (sx + sy)
    else:
        est = estimate_head_from_pose(kp)
        if est is not None:
            hx, hy, hr = est[0] * sx, est[1] * sy, est[2] * 0.5 * (sx + sy)

    sh_ok = kp is not None and kp.shape[0] >= 13 and (kp[[L_SHOULDER, R_SHOULDER], 2] >= 0.30).all()
    hip_ok = kp is not None and kp.shape[0] >= 13 and (kp[[L_HIP, R_HIP], 2] >= 0.30).all()

    if hx is not None and hy is not None and hr is not None:
        r_h = max(12, int(round(1.30 * hr)))
        cv2.circle(out[0], (int(round(hx)), int(round(hy - 0.10 * hr))), r_h, 255, -1)

    sh_w = 50.0
    if sh_ok and hip_ok and kp is not None:
        ls = np.array([kp[L_SHOULDER, 0] * sx, kp[L_SHOULDER, 1] * sy], dtype=np.float32)
        rs = np.array([kp[R_SHOULDER, 0] * sx, kp[R_SHOULDER, 1] * sy], dtype=np.float32)
        lh = np.array([kp[L_HIP, 0] * sx, kp[L_HIP, 1] * sy], dtype=np.float32)
        rh = np.array([kp[R_HIP, 0] * sx, kp[R_HIP, 1] * sy], dtype=np.float32)
        lw = ls + 0.68 * (lh - ls)
        rw = rs + 0.68 * (rh - rs)
        sh_w = max(18.0, float(np.hypot(*(ls - rs))))
        pad_t = 0.28 * sh_w
        pad_s = 0.55 * sh_w
        v_lr = ls - rs
        u_lr = v_lr / max(1.0, float(np.hypot(*v_lr)))
        poly_top = np.array([ls + u_lr * pad_t, rs - u_lr * pad_t, rw - u_lr * pad_t, lw + u_lr * pad_t], dtype=np.int32)
        cv2.fillConvexPoly(out[1], poly_top, 255)

        torso_h = max(30.0, float(0.5 * (lh[1] + rh[1]) - 0.5 * (ls[1] + rs[1])))
        lb = lh + np.array([0.0, 0.72 * torso_h], dtype=np.float32)
        rb = rh + np.array([0.0, 0.72 * torso_h], dtype=np.float32)
        if kp.shape[0] >= 15 and (kp[[13, 14], 2] >= 0.30).all():
            lk = np.array([kp[13, 0] * sx, kp[13, 1] * sy], dtype=np.float32)
            rk = np.array([kp[14, 0] * sx, kp[14, 1] * sy], dtype=np.float32)
            lb = lh + 0.68 * (lk - lh)
            rb = rh + 0.68 * (rk - rh)
        poly_sk = np.array(
            [lw + u_lr * pad_s, rw - u_lr * pad_s, rb - u_lr * (pad_s * 1.15), lb + u_lr * (pad_s * 1.15)],
            dtype=np.int32,
        )
        cv2.fillConvexPoly(out[2], poly_sk, 255)
    elif hx is not None and hy is not None and hr is not None:
        sh_w = max(24.0, 1.8 * hr)
        cv2.rectangle(out[1], (int(hx - 1.3 * hr), int(hy + 0.8 * hr)), (int(hx + 1.3 * hr), int(hy + 2.9 * hr)), 255, -1)
        cv2.rectangle(out[2], (int(hx - 1.6 * hr), int(hy + 2.8 * hr)), (int(hx + 1.6 * hr), int(hy + 5.2 * hr)), 255, -1)

    if include_limbs and kp is not None and kp.shape[0] >= 17:
        arm_t = max(14, min(46, int(round(0.46 * sh_w))))
        leg_t = max(18, min(56, int(round(0.56 * sh_w))))
        for sh_i, el_i, wr_i in ((L_SHOULDER, L_ELBOW, L_WRIST), (R_SHOULDER, R_ELBOW, R_WRIST)):
            if kp[sh_i, 2] >= 0.28 and kp[el_i, 2] >= 0.28:
                p_sh = (int(round(kp[sh_i, 0] * sx)), int(round(kp[sh_i, 1] * sy)))
                p_el = (int(round(kp[el_i, 0] * sx)), int(round(kp[el_i, 1] * sy)))
                cv2.line(out[3], p_sh, p_el, 255, arm_t, cv2.LINE_AA)
            if kp[el_i, 2] >= 0.28 and kp[wr_i, 2] >= 0.28:
                p_el_f = np.array([kp[el_i, 0] * sx, kp[el_i, 1] * sy], dtype=np.float32)
                p_wr_f = np.array([kp[wr_i, 0] * sx, kp[wr_i, 1] * sy], dtype=np.float32)
                p_hd_f = p_wr_f + 0.38 * (p_wr_f - p_el_f)
                cv2.line(
                    out[3],
                    (int(round(p_el_f[0])), int(round(p_el_f[1]))),
                    (int(round(p_hd_f[0])), int(round(p_hd_f[1]))),
                    255,
                    arm_t,
                    cv2.LINE_AA,
                )
        for hip_i, kn_i, an_i in ((11, 13, 15), (12, 14, 16)):
            if kp[hip_i, 2] >= 0.28 and kp[kn_i, 2] >= 0.28:
                p_hi = (int(round(kp[hip_i, 0] * sx)), int(round(kp[hip_i, 1] * sy)))
                p_kn = (int(round(kp[kn_i, 0] * sx)), int(round(kp[kn_i, 1] * sy)))
                cv2.line(out[4], p_hi, p_kn, 255, leg_t, cv2.LINE_AA)
            if kp[kn_i, 2] >= 0.28 and kp[an_i, 2] >= 0.28:
                p_kn_f = np.array([kp[kn_i, 0] * sx, kp[kn_i, 1] * sy], dtype=np.float32)
                p_an_f = np.array([kp[an_i, 0] * sx, kp[an_i, 1] * sy], dtype=np.float32)
                p_ft_f = p_an_f + 0.18 * (p_an_f - p_kn_f)
                cv2.line(
                    out[4],
                    (int(round(p_kn_f[0])), int(round(p_kn_f[1]))),
                    (int(round(p_ft_f[0])), int(round(p_ft_f[1]))),
                    255,
                    int(round(leg_t * 0.85)),
                    cv2.LINE_AA,
                )

    for c in range(n_ch):
        if out[c].any():
            out[c] = cv2.GaussianBlur(out[c], (0, 0), 7.0)
    return out


def heal_limb_dropouts_half(
    mattes_h: list[np.ndarray],
    pose_arr: np.ndarray,
    fw: int,
    fh: int,
) -> list[np.ndarray]:
    """Recover single-frame BiRefNet arm/hand/leg cutouts at half-res by bone-aligned warping from t±1."""
    nf = len(mattes_h)
    if nf < 3 or pose_arr is None or len(pose_arr) < nf or pose_arr.shape[1] < 17:
        return mattes_h
    sx, sy = HALF_W / float(max(fw, 1)), HALF_H / float(max(fh, 1))
    bones = ((5, 7), (7, 9), (6, 8), (8, 10), (11, 13), (13, 15), (12, 14), (14, 16))
    k5 = np.ones((5, 5), np.uint8)
    healed = [m.copy() for m in mattes_h]

    for k in range(1, nf - 1):
        kp_c, kp_p, kp_n = pose_arr[k], pose_arr[k - 1], pose_arr[k + 1]
        cur_bin = mattes_h[k] > 127
        prev_bin = (mattes_h[k - 1] > 127).astype(np.uint8)
        next_bin = (mattes_h[k + 1] > 127).astype(np.uint8)
        sh_w = 55.0
        if kp_c[L_SHOULDER, 2] >= 0.30 and kp_c[R_SHOULDER, 2] >= 0.30:
            sh_w = float(
                np.clip(
                    math.hypot(
                        (kp_c[L_SHOULDER, 0] - kp_c[R_SHOULDER, 0]) * sx,
                        (kp_c[L_SHOULDER, 1] - kp_c[R_SHOULDER, 1]) * sy,
                    ),
                    24.0,
                    120.0,
                )
            )
        rad = max(14, int(round(0.45 * sh_w)))

        def _warp(src_bin: np.ndarray, kp_nbr: np.ndarray, u: int, v: int) -> np.ndarray:
            pu_c = kp_c[u, :2].astype(np.float64) * [sx, sy]
            pv_c = kp_c[v, :2].astype(np.float64) * [sx, sy]
            pu_n = kp_nbr[u, :2].astype(np.float64) * [sx, sy]
            pv_n = kp_nbr[v, :2].astype(np.float64) * [sx, sy]
            vc, vn = pv_c - pu_c, pv_n - pu_n
            lc, ln = float(np.hypot(*vc)), float(np.hypot(*vn))
            if lc < 10.0 or ln < 10.0:
                return np.zeros((HALF_H, HALF_W), dtype=bool)
            sc = float(np.clip(lc / ln, 0.72, 1.38))
            ang = math.atan2(vc[1], vc[0]) - math.atan2(vn[1], vn[0])
            ca, sa = sc * math.cos(ang), sc * math.sin(ang)
            rot = np.array([[ca, -sa], [sa, ca]], dtype=np.float64)
            trans = pu_c - rot @ pu_n
            mat = np.hstack([rot, trans[:, None]]).astype(np.float32)
            return cv2.warpAffine(src_bin, mat, (HALF_W, HALF_H), flags=cv2.INTER_NEAREST, borderValue=0) > 0

        for u, v in bones:
            if min(kp_c[u, 2], kp_c[v, 2], kp_p[u, 2], kp_p[v, 2], kp_n[u, 2], kp_n[v, 2]) < 0.25:
                continue
            pu = (int(round(kp_c[u, 0] * sx)), int(round(kp_c[u, 1] * sy)))
            pv_f = kp_c[v, :2].astype(np.float64) * [sx, sy]
            pu_f = kp_c[u, :2].astype(np.float64) * [sx, sy]
            if v in (L_WRIST, R_WRIST):
                pv_f = pv_f + 0.40 * (pv_f - pu_f)
            pv = (int(round(pv_f[0])), int(round(pv_f[1])))
            cap = np.zeros((HALF_H, HALF_W), dtype=np.uint8)
            cv2.line(cap, pu, pv, 1, 2 * rad)
            cap_b = cap > 0
            consensus = _warp(prev_bin, kp_p, u, v) & _warp(next_bin, kp_n, u, v) & cap_b
            if not consensus.any():
                continue
            missing = consensus & ~cur_bin
            if int(missing.sum()) >= 40 and int(missing.sum()) >= int(0.18 * consensus.sum()):
                fill = cv2.dilate(missing.astype(np.uint8), k5) > 0
                healed[k][fill & cap_b] = 255
    return healed


def pack_parse_input(
    curr_rgb: np.ndarray,
    prev_rgb: np.ndarray,
    next_rgb: np.ndarray,
    m_cur: np.ndarray,
    m_prev: np.ndarray,
    m_next: np.ndarray,
    pose_priors: np.ndarray | None = None,
    hoop_prob: np.ndarray | None = None,
) -> np.ndarray:
    """Pack half-res (12/15/17/18, 544, 960) float32 tensor for DancerParseNet."""
    p_ch = int(pose_priors.shape[0]) if pose_priors is not None else 0
    h_ch = 1 if hoop_prob is not None else 0
    n_ch = 12 + p_ch + h_ch
    x = np.empty((n_ch, HALF_H, HALF_W), dtype=np.float32)
    scale_rgb = 2.0 / 255.0
    x[0:3] = curr_rgb.transpose(2, 0, 1) * scale_rgb - 1.0
    x[3:6] = prev_rgb.transpose(2, 0, 1) * scale_rgb - 1.0
    x[6:9] = next_rgb.transpose(2, 0, 1) * scale_rgb - 1.0
    scale_m = 1.0 / 255.0
    x[9] = m_cur * scale_m
    x[10] = m_prev * scale_m
    x[11] = m_next * scale_m
    if pose_priors is not None:
        x[12 : 12 + p_ch] = pose_priors * scale_m
    if hoop_prob is not None:
        x[12 + p_ch] = hoop_prob * scale_m
    return x


def _recover_catastrophic_torso_collapse(
    lab: np.ndarray,
    kp_k: np.ndarray,
    head_k: tuple[float, float, float] | None,
) -> np.ndarray:
    """Recover torso + neck + pelvis when >50% of shoulder-to-hip quad collapses inside bright LED rings."""
    fh, fw = lab.shape[:2]
    sh_ok = float(kp_k[L_SHOULDER, 2]) >= 0.30 and float(kp_k[R_SHOULDER, 2]) >= 0.30
    hp_ok = float(kp_k[L_HIP, 2]) >= 0.30 and float(kp_k[R_HIP, 2]) >= 0.30
    if not (sh_ok and hp_ok):
        return lab

    sh_l, sh_r = kp_k[L_SHOULDER, :2], kp_k[R_SHOULDER, :2]
    hp_l, hp_r = kp_k[L_HIP, :2], kp_k[R_HIP, :2]
    sh_mid = 0.5 * (sh_l + sh_r)
    hp_mid = 0.5 * (hp_l + hp_r)
    torso_h = max(float(np.hypot(*(hp_mid - sh_mid))), 40.0)

    core_poly = np.array([sh_l, sh_r, hp_r, hp_l], dtype=np.int32)
    core_q = np.zeros((fh, fw), dtype=np.uint8)
    cv2.fillPoly(core_q, [core_poly], 1)
    cq_sum = int(core_q.sum())
    if cq_sum <= 200 or float(((core_q > 0) & (lab > 0)).sum()) / float(cq_sum) >= 0.50:
        return lab

    out = lab.copy()
    full_poly = np.array(
        [
            sh_l - 0.16 * (sh_r - sh_l),
            sh_r - 0.16 * (sh_l - sh_r),
            hp_r - 0.10 * (hp_l - hp_r) + 0.28 * (hp_r - sh_r),
            hp_l - 0.10 * (hp_r - hp_l) + 0.28 * (hp_l - sh_l),
        ],
        dtype=np.int32,
    )
    recover_q = np.zeros((fh, fw), dtype=np.uint8)
    cv2.fillPoly(recover_q, [full_poly], 1)

    est_head = estimate_head_from_pose(kp_k, head_k)
    if est_head is not None:
        hx, hy, hr = est_head
    else:
        hx, hy, hr = float(sh_mid[0]), float(sh_mid[1] - 0.45 * torso_h), 0.35 * torso_h

    neck_hw = max(6, int(round(0.22 * np.hypot(*(sh_r - sh_l)))))
    cv2.line(
        recover_q,
        (int(round(hx)), int(round(hy + 0.15 * hr))),
        (int(round(sh_mid[0])), int(round(sh_mid[1] + 0.15 * torso_h))),
        1,
        thickness=2 * neck_hw,
    )

    yy = np.arange(fh, dtype=np.float32)[:, None]
    waist_y = float(hp_mid[1]) - 0.10 * torso_h
    rec_m = (recover_q > 0) & (out == 0)
    if rec_m.any():
        out[rec_m & (yy >= waist_y)] = 2  # skirt
        out[rec_m & (yy < waist_y)] = 1   # top

    # Heal dark background-hallucinated hair patches painted onto lower chest/stomach during collapse
    low_torso = (recover_q > 0) & (yy >= float(sh_mid[1]) + 0.22 * torso_h) & (out == 3)
    if low_torso.any():
        out[low_torso & (yy >= waist_y)] = 2
        out[low_torso & (yy < waist_y)] = 1
    return out


def run_dancer_parse_stage(
    frame_paths: list[Path],
    matte_paths: list[Path],
    seg_paths: list[Path],
    pose_arr: np.ndarray,
    dancer_onnx: Path,
    assist_dir: Path,
    heads: dict[int, tuple[float, float, float]] | None = None,
    device: str = "auto",
    force: bool = False,
) -> list[Path]:
    """Run DancerParseNet with streaming bilateral logit smoothing + catastrophic torso recovery."""
    nf = len(frame_paths)
    out_paths = [assist_dir / f"dancer{k:03d}.png" for k in range(nf)]
    stamp_path = assist_dir / "dancer_stamp.json"
    key = {
        "frames": _frame_sig_list(frame_paths),
        "mattes": _frame_sig_list(matte_paths),
        "segs": _frame_sig_list(seg_paths),
        "dancer_sha256": sha256_file(dancer_onnx),
        "heads": sorted((int(k), list(v)) for k, v in heads.items()) if heads else None,
    }
    if not force and _stamp_ok(stamp_path, key, out_paths):
        return out_paths

    sess = _create_ort_session(dancer_onnx, device)
    provider = sess.get_providers()[0]
    inp = sess.get_inputs()[0]
    in_name = inp.name
    in_ch = int(inp.shape[1]) if len(inp.shape) >= 2 and isinstance(inp.shape[1], int) else 18

    frames_h: list[np.ndarray] = []
    mattes_h: list[np.ndarray] = []
    hoops_h: list[np.ndarray] = []
    fw = fh = 0
    for k in range(nf):
        bgr = cv2.imread(str(frame_paths[k]), cv2.IMREAD_COLOR)
        if bgr is None:
            raise FileNotFoundError(frame_paths[k])
        fh, fw = bgr.shape[:2]
        frames_h.append(cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), (HALF_W, HALF_H), interpolation=cv2.INTER_AREA))
        m = cv2.imread(str(matte_paths[k]), cv2.IMREAD_GRAYSCALE)
        if m is None:
            raise FileNotFoundError(matte_paths[k])
        mattes_h.append(cv2.resize(m, (HALF_W, HALF_H), interpolation=cv2.INTER_AREA))
        s = cv2.imread(str(seg_paths[k]), cv2.IMREAD_GRAYSCALE)
        if s is None:
            raise FileNotFoundError(seg_paths[k])
        hoops_h.append(cv2.resize(s, (HALF_W, HALF_H), interpolation=cv2.INTER_AREA))

    if nf >= 3 and pose_arr is not None:
        mattes_h = heal_limb_dropouts_half(mattes_h, pose_arr, fw, fh)

    def _head_at(idx: int) -> tuple[float, float, float] | None:
        if not heads:
            return None
        ks = sorted(heads)
        return (
            float(np.interp(idx, ks, [heads[j][0] for j in ks])),
            float(np.interp(idx, ks, [heads[j][1] for j in ks])),
            float(np.interp(idx, ks, [heads[j][2] for j in ks])),
        )

    poses_h: list[np.ndarray] | None = None
    if in_ch >= 15:
        include_limbs = in_ch >= 17
        poses_h = [
            build_pose_priors(
                pose_arr[k] if pose_arr is not None and k < len(pose_arr) else None,
                _head_at(k),
                fw,
                fh,
                include_limbs=include_limbs,
            )
            for k in range(nf)
        ]

    use_temporal = nf >= 3
    bs = 8 if provider == "CUDAExecutionProvider" else 1
    print(f"dancer parse ({provider}, ch={in_ch}, temp={use_temporal}): {nf} frames", flush=True)

    assist_dir.mkdir(parents=True, exist_ok=True)
    logits_buf: dict[int, np.ndarray] = {}
    frames_f32: dict[int, np.ndarray] = {}

    def _get_f32(idx: int) -> np.ndarray:
        arr = frames_f32.get(idx)
        if arr is None:
            arr = frames_h[idx].astype(np.float32)
            frames_f32[idx] = arr
        return arr

    def _emit(k: int) -> None:
        if not use_temporal:
            lg_s = logits_buf[k]
        else:
            fc = _get_f32(k)
            lg_acc = logits_buf[k].astype(np.float32)
            w_acc = np.ones((HALF_H, HALF_W), dtype=np.float32)
            inv_2s = -1.0 / (2.0 * 12.0 * 12.0)
            for dk, wt in ((-1, 0.18), (1, 0.18)):
                j = k + dk
                if 0 <= j < nf and j in logits_buf:
                    diff = np.abs(fc - _get_f32(j)).mean(axis=2)
                    wj = wt * np.exp((diff * diff) * inv_2s)
                    lg_acc += logits_buf[j] * wj[None]
                    w_acc += wj
            lg_s = lg_acc / w_acc[None]

        lg_full = cv2.resize(lg_s.transpose(1, 2, 0), (fw, fh), interpolation=cv2.INTER_LINEAR)
        lab = np.argmax(lg_full, axis=-1).astype(np.uint8)
        if pose_arr is not None and k < len(pose_arr):
            lab = _recover_catastrophic_torso_collapse(lab, pose_arr[k], _head_at(k))
        cv2.imwrite(str(out_paths[k]), lab)

    next_emit = 0
    for start in range(0, nf, bs):
        end = min(nf, start + bs)
        batch = []
        for k in range(start, end):
            kp_idx = max(0, k - 1)
            kn_idx = min(nf - 1, k + 1)
            pp = poses_h[k] if poses_h is not None else None
            hp = hoops_h[k] if in_ch == 18 else None
            batch.append(
                pack_parse_input(
                    frames_h[k],
                    frames_h[kp_idx],
                    frames_h[kn_idx],
                    mattes_h[k],
                    mattes_h[kp_idx],
                    mattes_h[kn_idx],
                    pose_priors=pp,
                    hoop_prob=hp,
                )
            )
        logits = sess.run(None, {in_name: np.ascontiguousarray(np.stack(batch), dtype=np.float32)})[0]
        for i, k in enumerate(range(start, end)):
            logits_buf[k] = logits[i]
        ready_until = (end - 2) if (use_temporal and end < nf) else end
        while next_emit < ready_until:
            _emit(next_emit)
            drop_k = next_emit - 2
            if drop_k >= 0:
                logits_buf.pop(drop_k, None)
                frames_f32.pop(drop_k, None)
            next_emit += 1

    while next_emit < nf:
        _emit(next_emit)
        next_emit += 1

    _write_stamp(stamp_path, key)
    return out_paths


# ------------------------------------------------------------------ HandRefinerNet (14-ch, 256x256)
def hand_box_size_for_head(head_r: float | None) -> int:
    """Scale wrist crop size for distant subjects; close-ups (head_r >= 190) stay 256."""
    if head_r is None or float(head_r) >= 190.0:
        return HAND_SIZE
    sz = int(round(np.clip(HAND_SIZE * (float(head_r) / 190.0), 104.0, float(HAND_SIZE))))
    return sz + (sz % 2)


def hand_crop_box(
    wrist: tuple[float, float],
    elbow: tuple[float, float],
    fw: int,
    fh: int,
    size: int = HAND_SIZE,
) -> tuple[int, int, float, float]:
    """Compute top-left (x0, y0) and center (hx, hy) shifted toward fingertips."""
    wx, wy = float(wrist[0]), float(wrist[1])
    ex, ey = float(elbow[0]), float(elbow[1])
    hx = wx + 0.28 * (wx - ex)
    hy = wy + 0.28 * (wy - ey)
    x0 = int(np.clip(round(hx - size * 0.5), 0, max(0, fw - size)))
    y0 = int(np.clip(round(hy - size * 0.5), 0, max(0, fh - size)))
    return x0, y0, hx, hy


def render_pose_priors_crop(
    wrist_rel: tuple[float, float],
    elbow_rel: tuple[float, float],
    size: int = HAND_SIZE,
) -> tuple[np.ndarray, np.ndarray]:
    """Build (wrist_gauss, forearm_capsule) in [0, 1] inside a 256x256 wrist crop."""
    wx, wy = float(wrist_rel[0]), float(wrist_rel[1])
    ex, ey = float(elbow_rel[0]), float(elbow_rel[1])
    hx = wx + 0.35 * (wx - ex)
    hy = wy + 0.35 * (wy - ey)

    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    wrist_g = np.exp(-0.5 * ((xx - wx) ** 2 + (yy - wy) ** 2) / (34.0 ** 2)).astype(np.float32)

    vx, vy = hx - ex, hy - ey
    vlen2 = max(vx * vx + vy * vy, 1.0)
    t = np.clip(((xx - ex) * vx + (yy - ey) * vy) / vlen2, 0.0, 1.0)
    px = ex + t * vx
    py = ey + t * vy
    forearm_g = np.exp(-0.5 * ((xx - px) ** 2 + (yy - py) ** 2) / (22.0 ** 2)).astype(np.float32)
    return wrist_g, forearm_g


def soft_radial_blend(size: int = HAND_SIZE, inner_r: float = 0.62, outer_r: float = 0.98) -> np.ndarray:
    """Smooth radial cosine blend weight inside a square hand box."""
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    c = (size - 1) * 0.5
    r = np.hypot(xx - c, yy - c) / max(c, 1.0)
    t = np.clip((r - inner_r) / max(outer_r - inner_r, 1e-4), 0.0, 1.0)
    return (0.5 * (1.0 + np.cos(math.pi * t))).astype(np.float32)


def pack_hand_tensor(
    curr_rgb: np.ndarray,
    prev_rgb: np.ndarray,
    next_rgb: np.ndarray,
    matte_f: np.ndarray,
    hoop_prob_f: np.ndarray,
    hoop_band_f: np.ndarray,
    wrist_g: np.ndarray,
    forearm_g: np.ndarray,
) -> np.ndarray:
    """Pack (14, H, W) float32 tensor for HandRefinerNet."""
    h, w = curr_rgb.shape[:2]
    c = curr_rgb.astype(np.float32)
    p = prev_rgb.astype(np.float32)
    n = next_rgb.astype(np.float32)
    out = np.empty((HAND_IN_CH, h, w), dtype=np.float32)
    out[0:3] = (c * (2.0 / 255.0) - 1.0).transpose(2, 0, 1)
    out[3:6] = ((c - p) * (1.0 / 255.0)).transpose(2, 0, 1)
    out[6:9] = ((c - n) * (1.0 / 255.0)).transpose(2, 0, 1)
    out[9] = np.clip(matte_f, 0.0, 1.0)
    out[10] = np.clip(hoop_prob_f, 0.0, 1.0)
    out[11] = np.clip(hoop_band_f, 0.0, 1.0)
    out[12] = np.clip(wrist_g, 0.0, 1.0)
    out[13] = np.clip(forearm_g, 0.0, 1.0)
    return out


def run_hand_refine_stage(
    frame_paths: list[Path],
    matte_paths: list[Path],
    prob_paths: list[Path],
    pose_arr: np.ndarray,
    hand_onnx: Path,
    assist_dir: Path,
    heads: dict[int, tuple[float, float, float]] | None = None,
    device: str = "auto",
    force: bool = False,
) -> dict[int, tuple[tuple[int, int, int, np.ndarray], ...]]:
    """Run 14-ch 256x256 HandRefinerNet inside confident wrist boxes and cache in hands.npz."""
    nf = len(frame_paths)
    cache_path = assist_dir / "hands.npz"
    stamp_path = assist_dir / "hand_stamp.json"
    key = {
        "frames": _frame_sig_list(frame_paths),
        "mattes": _frame_sig_list(matte_paths),
        "probs": _frame_sig_list(prob_paths),
        "hand_sha256": sha256_file(hand_onnx),
    }

    def _unpack_npz(npz_path: Path) -> dict[int, tuple[tuple[int, int, int, np.ndarray], ...]]:
        data = np.load(npz_path)
        meta = data["meta"]
        probs_u8 = data["probs_u8"]
        out_map: dict[int, tuple[tuple[int, int, int, np.ndarray], ...]] = {}
        grouped: dict[int, list[tuple[int, int, int, np.ndarray]]] = {}
        for row, pr_u8 in zip(meta, probs_u8):
            fk, x0, y0, bsz = (int(v) for v in row)
            grouped.setdefault(fk, []).append((x0, y0, bsz, pr_u8.astype(np.float32) * (1.0 / 255.0)))
        for fk, items in grouped.items():
            out_map[fk] = tuple(items)
        return out_map

    if not force and _stamp_ok(stamp_path, key, [cache_path]):
        return _unpack_npz(cache_path)

    sess = _create_ort_session(hand_onnx, device)
    in_name = sess.get_inputs()[0].name
    provider = sess.get_providers()[0]

    hr_seq: list[float] = []
    for k in range(nf):
        if heads:
            ks = sorted(heads)
            hr_seq.append(float(np.interp(k, ks, [heads[j][2] for j in ks])))
        else:
            est = estimate_head_from_pose(pose_arr[k] if k < len(pose_arr) else None)
            hr_seq.append(float(est[2]) if est is not None else 190.0)

    hand_pose = fill_hand_pose_gaps(pose_arr[:nf], hr_seq) if nf > 0 else pose_arr
    print(f"hand refine ({provider}): {nf} frames", flush=True)

    meta_rows: list[list[int]] = []
    probs_u8_list: list[np.ndarray] = []

    for k in range(nf):
        kp_k = hand_pose[k]
        bgr_c = cv2.imread(str(frame_paths[k]), cv2.IMREAD_COLOR)
        if bgr_c is None:
            raise FileNotFoundError(frame_paths[k])
        fh, fw = bgr_c.shape[:2]
        box_sz = hand_box_size_for_head(hr_seq[k])
        if box_sz > min(fw, fh):
            box_sz = max(32, min(fw, fh))
        boxes: list[tuple[int, int, tuple[float, float], tuple[float, float]]] = []
        for ei, wi in ((L_ELBOW, L_WRIST), (R_ELBOW, R_WRIST)):
            if float(kp_k[wi, 2]) < 0.35 or float(kp_k[ei, 2]) < 0.25:
                continue
            wx, wy = float(kp_k[wi, 0]), float(kp_k[wi, 1])
            if not (0.0 <= wx < fw and 0.0 <= wy < fh):
                continue
            x0, y0, _, _ = hand_crop_box((wx, wy), (float(kp_k[ei, 0]), float(kp_k[ei, 1])), fw, fh, size=box_sz)
            boxes.append((x0, y0, (wx - x0, wy - y0), (float(kp_k[ei, 0]) - x0, float(kp_k[ei, 1]) - y0)))
        if not boxes:
            continue

        bgr_p = cv2.imread(str(frame_paths[max(0, k - 1)]), cv2.IMREAD_COLOR)
        bgr_n = cv2.imread(str(frame_paths[min(nf - 1, k + 1)]), cv2.IMREAD_COLOR)
        m_full = cv2.imread(str(matte_paths[k]), cv2.IMREAD_GRAYSCALE)
        hp_raw = cv2.imread(str(prob_paths[k]), cv2.IMREAD_GRAYSCALE)
        if bgr_p is None or bgr_n is None or m_full is None or hp_raw is None:
            raise FileNotFoundError(f"Missing frame/matte/prob near index {k}")
        hp_full = (
            hp_raw
            if hp_raw.shape[:2] == (fh, fw)
            else cv2.resize(hp_raw, (fw, fh), interpolation=cv2.INTER_LINEAR)
        )
        hp_f = hp_full.astype(np.float32) * (1.0 / 255.0)
        m_bin = (m_full >= 128).astype(np.float32)

        batch = []
        sc = HAND_SIZE / float(box_sz)
        for x0, y0, w_rel, e_rel in boxes:
            c_rgb = cv2.cvtColor(bgr_c[y0 : y0 + box_sz, x0 : x0 + box_sz], cv2.COLOR_BGR2RGB)
            p_rgb = cv2.cvtColor(bgr_p[y0 : y0 + box_sz, x0 : x0 + box_sz], cv2.COLOR_BGR2RGB)
            n_rgb = cv2.cvtColor(bgr_n[y0 : y0 + box_sz, x0 : x0 + box_sz], cv2.COLOR_BGR2RGB)
            m_c = m_bin[y0 : y0 + box_sz, x0 : x0 + box_sz]
            hp_c = hp_f[y0 : y0 + box_sz, x0 : x0 + box_sz]
            hb_c = np.zeros((HAND_SIZE, HAND_SIZE), dtype=np.float32)
            if box_sz != HAND_SIZE:
                c_rgb = cv2.resize(c_rgb, (HAND_SIZE, HAND_SIZE), interpolation=cv2.INTER_LINEAR)
                p_rgb = cv2.resize(p_rgb, (HAND_SIZE, HAND_SIZE), interpolation=cv2.INTER_LINEAR)
                n_rgb = cv2.resize(n_rgb, (HAND_SIZE, HAND_SIZE), interpolation=cv2.INTER_LINEAR)
                m_c = (cv2.resize(m_c, (HAND_SIZE, HAND_SIZE), interpolation=cv2.INTER_NEAREST) > 0.5).astype(np.float32)
                hp_c = cv2.resize(hp_c, (HAND_SIZE, HAND_SIZE), interpolation=cv2.INTER_LINEAR)
            wg, fg = render_pose_priors_crop((w_rel[0] * sc, w_rel[1] * sc), (e_rel[0] * sc, e_rel[1] * sc), HAND_SIZE)
            batch.append(pack_hand_tensor(c_rgb, p_rgb, n_rgb, m_c, hp_c, hb_c, wg, fg))

        logits = sess.run(None, {in_name: np.ascontiguousarray(np.stack(batch), dtype=np.float32)})[0][:, 0]
        probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -20.0, 20.0)))
        for (x0, y0, _, _), pr in zip(boxes, probs):
            meta_rows.append([k, x0, y0, box_sz])
            probs_u8_list.append(np.clip(np.rint(pr * 255.0), 0, 255).astype(np.uint8))

    assist_dir.mkdir(parents=True, exist_ok=True)
    meta_arr = np.array(meta_rows, dtype=np.int32) if meta_rows else np.zeros((0, 4), dtype=np.int32)
    probs_arr = np.stack(probs_u8_list, axis=0) if probs_u8_list else np.zeros((0, HAND_SIZE, HAND_SIZE), dtype=np.uint8)
    np.savez_compressed(cache_path, meta=meta_arr, probs_u8=probs_arr)
    _write_stamp(stamp_path, key)
    return _unpack_npz(cache_path)


# ------------------------------------------------------------------ Clean Background Plate & Alpha Fusion
def compute_clean_background(
    frame_paths: list[Path],
    matte_paths: list[Path],
    assist_dir: Path,
    n_samples: int = 17,
    force: bool = False,
) -> Path:
    """Compute half-res masked median clean-background plate and save upsampled full-res PNG."""
    nf = len(frame_paths)
    bg_path = assist_dir / "clean_bg.png"
    stamp_path = assist_dir / "bg_stamp.json"
    key = {
        "frames": _frame_sig_list(frame_paths),
        "mattes": _frame_sig_list(matte_paths),
        "n_samples": int(n_samples),
    }
    if not force and _stamp_ok(stamp_path, key, [bg_path]):
        return bg_path

    idxs = np.linspace(0, nf - 1, min(nf, n_samples), dtype=int)
    frames_h: list[np.ndarray] = []
    bg_masks: list[np.ndarray] = []
    k_dil = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    fw = fh = 0

    for j in idxs:
        bgr = cv2.imread(str(frame_paths[int(j)]), cv2.IMREAD_COLOR)
        m = cv2.imread(str(matte_paths[int(j)]), cv2.IMREAD_GRAYSCALE)
        if bgr is None or m is None:
            raise FileNotFoundError(f"Failed to read frame/matte for clean_bg at index {j}")
        fh, fw = bgr.shape[:2]
        hw, hh = max(1, fw // 2), max(1, fh // 2)
        rgb_h = cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), (hw, hh), interpolation=cv2.INTER_AREA)
        m_h = cv2.resize(m, (hw, hh), interpolation=cv2.INTER_AREA)
        fg_dil = cv2.dilate((m_h >= 20).astype(np.uint8), k_dil) > 0
        frames_h.append(rgb_h.astype(np.float32))
        bg_masks.append(~fg_dil)

    stack = np.stack(frames_h, axis=0)
    valid = np.stack(bg_masks, axis=0)
    masked = np.where(valid[..., None], stack, np.nan)
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore", RuntimeWarning)
        med = np.nanmedian(masked, axis=0)
    fallback = np.median(stack, axis=0)
    bg_half = np.clip(np.round(np.where(np.isnan(med), fallback, med)), 0, 255).astype(np.uint8)
    bg_full = cv2.resize(bg_half, (fw, fh), interpolation=cv2.INTER_LINEAR)

    assist_dir.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(bg_path), cv2.cvtColor(bg_full, cv2.COLOR_RGB2BGR))
    _write_stamp(stamp_path, key)
    return bg_path


def run_assist_pipeline(
    frame_paths: list[Path],
    matte_paths: list[Path],
    model_paths: dict[str, Path],
    work_dir: Path,
    heads: dict[int, tuple[float, float, float]] | None = None,
    device: str = "auto",
    force: bool = False,
) -> AssistArtifacts:
    """Run and cache all 4 assistive ONNX models plus static background plate."""
    assist_dir = work_dir / "assist"
    assist_dir.mkdir(parents=True, exist_ok=True)

    bg_path = compute_clean_background(frame_paths, matte_paths, assist_dir, force=force)
    pose_arr = run_pose_stage(frame_paths, model_paths["rtmpose_m.onnx"], assist_dir, force=force)
    seg_paths, prob_paths = run_hoop_seg_stage(
        frame_paths, matte_paths, model_paths["hoop_seg.onnx"], assist_dir, device=device, force=force
    )
    dancer_paths = run_dancer_parse_stage(
        frame_paths,
        matte_paths,
        seg_paths,
        pose_arr,
        model_paths["dancer_parse.onnx"],
        assist_dir,
        heads=heads,
        device=device,
        force=force,
    )
    hand_boxes = run_hand_refine_stage(
        frame_paths,
        matte_paths,
        prob_paths,
        pose_arr,
        model_paths["hand_refine.onnx"],
        assist_dir,
        heads=heads,
        device=device,
        force=force,
    )
    return AssistArtifacts(
        assist_dir=assist_dir,
        clean_bg_path=bg_path,
        seg_paths=tuple(seg_paths),
        prob_paths=tuple(prob_paths),
        dancer_paths=tuple(dancer_paths),
        hand_boxes=hand_boxes,
    )


def _assemble_hand_maps(
    fh: int,
    fw: int,
    boxes: tuple[tuple[int, int, int, np.ndarray], ...],
) -> tuple[np.ndarray, np.ndarray] | None:
    if not boxes:
        return None
    p_num = np.zeros((fh, fw), dtype=np.float32)
    p_den = np.zeros((fh, fw), dtype=np.float32)
    for x0, y0, box_sz, pr_256 in boxes:
        pr_box = pr_256 if box_sz == HAND_SIZE else cv2.resize(pr_256, (box_sz, box_sz), interpolation=cv2.INTER_LINEAR)
        bw_box = soft_radial_blend(box_sz)
        x1 = min(fw, x0 + box_sz)
        y1 = min(fh, y0 + box_sz)
        pw = x1 - x0
        ph = y1 - y0
        if pw <= 0 or ph <= 0:
            continue
        w_slice = bw_box[:ph, :pw]
        p_num[y0:y1, x0:x1] += pr_box[:ph, :pw] * w_slice
        p_den[y0:y1, x0:x1] += w_slice
    if not (p_den > 0.0).any():
        return None
    p_hand = np.where(p_den > 1e-6, p_num / np.maximum(p_den, 1e-6), 0.0).astype(np.float32)
    blend_w = np.clip(p_den, 0.0, 1.0).astype(np.float32)
    return p_hand, blend_w


def fuse_assisted_alpha(
    rgb_u8: np.ndarray,
    a_pm: np.ndarray,
    clean_bg_u8: np.ndarray,
    seg_u8: np.ndarray,
    dancer_lab: np.ndarray,
    hoop_prob_u8: np.ndarray | None = None,
    hand_boxes: tuple[tuple[int, int, int, np.ndarray], ...] = (),
    cutout_mode: str = "full",
) -> np.ndarray:
    """Fuse stock BiRefNet alpha with DancerParse, HoopSeg, and HandRefiner predictions."""
    fh, fw = a_pm.shape[:2]
    rgb_f = rgb_u8.astype(np.float32)
    bg_f = clean_bg_u8.astype(np.float32)
    diff_bg = np.max(np.abs(rgb_f - bg_f), axis=-1)

    # 1. Body / limb dropout recovery (fires only where dancer_lab extends outside BiRefNet matte, >=400px)
    dancer_bin = (dancer_lab > 0).astype(np.uint8)
    seg_bin_pre = (seg_u8 > 127).astype(np.uint8) if cutout_mode == "full" else np.zeros((fh, fw), dtype=np.uint8)
    subj_union_pre = (dancer_bin > 0) | (seg_bin_pre > 0)
    # When DancerParse detects the dancer, suppress far-away BiRefNet room hallucinations outside a generous envelope
    if int(dancer_bin.sum()) >= 200:
        ys_u, xs_u = np.nonzero(subj_union_pre)
        subj_h = max(1, int(ys_u.max()) - int(ys_u.min()) + 1)
        r_env = int(np.clip(round(0.08 * subj_h), 28, 72))
        k_env = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_env + 1, 2 * r_env + 1))
        env = cv2.GaussianBlur(cv2.dilate(subj_union_pre.astype(np.uint8), k_env).astype(np.float32), (0, 0), 3.0)
        a_pm = np.where(env < 0.02, 0.0, a_pm * np.clip(env, 0.0, 1.0)).astype(np.float32)

    pm_near = cv2.dilate((a_pm >= 0.45).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))
    missing_core = (dancer_bin > 0) & (pm_near == 0)
    a_body_rec = np.zeros_like(a_pm)
    if int(missing_core.sum()) >= 400:
        n_cc, cc_lab, stats, _ = cv2.connectedComponentsWithStats(missing_core.astype(np.uint8))
        keep = np.zeros((fh, fw), dtype=np.uint8)
        for ci in range(1, n_cc):
            if int(stats[ci, cv2.CC_STAT_AREA]) >= 400:
                keep[cc_lab == ci] = 1
        if keep.any():
            grow = cv2.dilate(keep, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
            rec_region = ((grow > 0) & (dancer_bin > 0)).astype(np.float32)
            diff_body = np.linalg.norm(rgb_f - bg_f, axis=-1)
            inner_erode = cv2.erode(dancer_bin, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19))).astype(np.float32)
            fg_w = np.clip((diff_body - 10.0) / 18.0, 0.0, 1.0)
            rec_mask = rec_region * np.maximum(inner_erode, fg_w)
            rec_mask = cv2.morphologyEx(
                (rec_mask >= 0.45).astype(np.uint8),
                cv2.MORPH_CLOSE,
                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)),
            )
            a_body_rec = cv2.GaussianBlur(rec_mask.astype(np.float32), (0, 0), 1.4)

    seg_bin = (seg_u8 > 127).astype(np.uint8)
    hand_maps = _assemble_hand_maps(fh, fw, hand_boxes)

    if cutout_mode == "dancer-only":
        a_out = np.maximum(a_pm, a_body_rec)
        # Suppress off-body hoop arcs
        dancer_keep = cv2.dilate(dancer_bin, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))) > 0
        offbody_hoop = (seg_bin > 0) & (~dancer_keep)
        if offbody_hoop.any():
            a_out = np.where(offbody_hoop, 0.0, a_out)
        # Blend HandRefiner directly inside confident wrist boxes to erase gripped hoop stubs
        if hand_maps is not None:
            p_hand, blend_w = hand_maps
            a_out = a_out * (1.0 - blend_w) + p_hand * blend_w
        return np.clip(a_out, 0.0, 1.0).astype(np.float32)

    if cutout_mode != "full":
        raise ValueError(f"Unsupported --cutout-mode {cutout_mode!r}; expected 'full' or 'dancer-only'")

    # 2. Full mode: missing off-body hoop arc recovery anchored to foreground
    a_hoop_rec = np.zeros_like(a_pm)
    if seg_bin.any():
        pm_touch = cv2.dilate((a_pm >= 0.35).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))) > 0
        n_sc, sc_lab, sc_stats, _ = cv2.connectedComponentsWithStats(seg_bin)
        seg_clean = np.zeros_like(seg_bin)
        for ci in range(1, n_sc):
            area = int(sc_stats[ci, cv2.CC_STAT_AREA])
            comp = sc_lab == ci
            if (area >= 120 and bool((comp & pm_touch).any())) or area >= 1800:
                seg_clean[comp] = 1

        if seg_clean.any():
            corridor = seg_clean > 0
            vals = diff_bg[corridor]
            p80 = float(np.percentile(vals, 80)) if vals.size else 24.0
            lo_t = max(15.0, min(28.0, 0.50 * p80))
            hi_t = max(lo_t + 8.0, min(48.0, 0.80 * p80))
            w_motion = np.clip((diff_bg - lo_t) / max(hi_t - lo_t, 1.0), 0.0, 1.0)

            dt = cv2.distanceTransform(seg_clean, cv2.DIST_L2, 3)
            dt_max = cv2.dilate(dt, np.ones((7, 7), np.uint8))
            center_core = np.clip((dt - 0.52 * np.maximum(dt_max, 2.0)) / 2.0, 0.0, 1.0) * corridor

            ridge_gate = diff_bg >= max(18.0, 0.78 * lo_t)
            raw_hoop = np.where(corridor, np.maximum(w_motion, 0.55 * center_core * ridge_gate), 0.0).astype(np.float32)
            h_bin = (raw_hoop >= 0.42).astype(np.uint8)
            h_bridged = cv2.dilate(h_bin, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
            n_hc, hc_lab, _, _ = cv2.connectedComponentsWithStats(h_bridged)
            valid_h = np.zeros((fh, fw), dtype=bool)
            for ci in range(1, n_hc):
                comp = (hc_lab == ci) & (h_bin > 0)
                area = int(comp.sum())
                if (area >= 90 and bool((comp & pm_touch).any())) or area >= 1200:
                    valid_h |= comp
            valid_h = cv2.dilate(valid_h.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
            a_hoop_rec = cv2.GaussianBlur((raw_hoop * valid_h).astype(np.float32), (0, 0), 0.75)

    a_out = np.maximum(a_pm, np.maximum(a_body_rec, a_hoop_rec))

    # 3. Hoop-preserving hand refinement inside confident wrist boxes
    if hand_maps is not None:
        p_hand, blend_w = hand_maps
        a_out = np.maximum(a_out, blend_w * p_hand * (p_hand >= 0.55).astype(np.float32))
        if hoop_prob_u8 is not None:
            hp_full = cv2.resize(hoop_prob_u8, (fw, fh), interpolation=cv2.INTER_LINEAR).astype(np.float32) * (1.0 / 255.0)
        else:
            hp_full = (seg_u8 > 127).astype(np.float32)
        carve = (blend_w > 0.0) & (p_hand < 0.20) & (hp_full < 0.20) & (diff_bg < 22.0)
        if carve.any():
            a_out[carve] *= 1.0 - 0.85 * blend_w[carve]

    return np.clip(a_out, 0.0, 1.0).astype(np.float32)
