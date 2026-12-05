"""Shared by make_toon_hoop.py and measure.py: the clip config, and the three stages that turn a video into traced regions.

  frames    ffmpeg pulls the loop frames out of the recording
  mattes    BiRefNet cuts her out; it also outlines the hoop as a thin ring          (~13 s a frame on CPU)
  regions   her silhouette without the hoop, split into top / skirt / hair / skin by colour

Each stage keeps its results in the clip's work folder with a stamp of the settings they were made from, and runs
again only when those settings change.

Sizes inside stage_regions are in pixels of 1080p footage with the dancer filling most of the frame height. Its
rules are written for a dark top, a coloured skirt and dark hair (see CLUSTERS in a clip config); another outfit
needs those rules changed, not only the numbers.
"""
from __future__ import annotations

import json
import os
import runpy
import subprocess
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy import ndimage as ndi

HERE = Path(__file__).resolve().parent
L_TOP, L_SKIRT, L_HAIR, L_SKIN = 1, 2, 3, 4
BRIGHTEN = 1.8                 # the footage is lifted this much before colours are compared (dark stage lighting)
REGIONS_VERSION = 1            # bump when stage_regions changes, so cached regions are rebuilt

REQUIRED = ("VIDEO", "CLIP_START", "NF", "OUT_STEM", "VIEW", "VIEW_X0")
DEFAULTS = dict(
    FRAME_STEP=1, FRAME_ZOOM=None, FRAME_MS=80, OUT_DIR=".", FRAMES_DIR=None,
    MATTE_MODEL="birefnet-general", MATTE_CROP=None,
    VIEW_Y0=None, VIEW_DRIFT=0.0,
    HOOP_RADIUS=None, HOOP_AROUND_BODY=True, HOOP_HINTS={}, HOOP=None, HOOP_SCALE=1.0,
    HEADS=None, HAIR_PATCHES={},
    CENTERS=None, CLUSTERS=None,
    PALETTE={}, STYLES={},
)
# which measure.py step fills in a setting that is still missing
HOW = dict(HOOP="measure.py CLIP hoop", HOOP_RADIUS="read it off the sheets from: measure.py CLIP grid",
           HEADS="read them off the sheets from: measure.py CLIP grid", CENTERS="measure.py CLIP colours",
           CLUSTERS="measure.py CLIP colours, then say which cluster is which")


class Clip:
    """One clip config (a .py file of upper-case settings) plus where its video, work folder and outputs are."""

    def __init__(self, ref: str):
        path = Path(ref)
        if not path.is_file():
            path = HERE / "clips" / (ref if ref.endswith(".py") else f"{ref}.py")
        if not path.is_file():
            have = ", ".join(sorted(p.stem for p in (HERE / "clips").glob("*.py"))) or "none"
            raise SystemExit(f"no clip config {ref!r} (in clips/: {have})")
        self.path = path.resolve()
        self.name = self.path.stem
        given = {k: v for k, v in runpy.run_path(str(self.path)).items() if k.isupper()}
        missing = [k for k in REQUIRED if k not in given]
        unknown = [k for k in given if k not in REQUIRED and k not in DEFAULTS]
        if missing or unknown:
            raise SystemExit(f"{self.path.name}: " + "; ".join(
                s for s in (missing and f"missing {', '.join(missing)}", unknown and f"unknown {', '.join(unknown)}") if s))
        self.__dict__.update({**DEFAULTS, **given})
        self.video = (self.path.parent / self.VIDEO).resolve()
        self.out_dir = (self.path.parent / self.OUT_DIR).resolve()
        self.work = Path(os.environ.get("TOON_WORK") or HERE / "work" / self.name)
        self.FRAMES_DIR = self.FRAMES_DIR or f"{self.OUT_STEM}-frames"
        self._size = None

    def need(self, *names: str) -> None:
        """Stop with a pointer to the measuring step when a measured setting has not been filled in yet."""
        for n in names:
            v = getattr(self, n)
            if v is None or (n == "HOOP" and (len(v) != self.NF or any(e is None for e in v))):
                what = f"{n} must have one ellipse per frame ({self.NF})" if n == "HOOP" and v is not None else f"{n} is not set"
                raise SystemExit(f"{self.path.name}: {what}. Get it with: {HOW.get(n, 'see clips/laribug-building-up.py')}")

    @property
    def size(self) -> tuple[int, int]:
        """Frame width, height."""
        if self._size is None:
            h, w = self.frame(0).shape[:2]
            self._size = (w, h)
        return self._size

    def frame(self, k: int) -> np.ndarray:
        return cv2.imread(str(self.work / "frames" / f"f{k + 1:04d}.png"))

    def matte(self, k: int) -> np.ndarray:
        return (cv2.imread(str(self.work / "pm" / f"m{k:03d}.png"), 0) > 127).astype(np.uint8)

    def head_at(self, k: int) -> tuple[float, float, float]:
        ks = sorted(self.HEADS)
        return tuple(float(np.interp(k, ks, [self.HEADS[j][i] for j in ks])) for i in range(3))

    def view_origin(self, k: int) -> tuple[float, float]:
        """Top-left corner of the square view in frame k, in video pixels."""
        y0 = self.VIEW_Y0 if self.VIEW_Y0 is not None else self.size[1] - self.VIEW
        return self.VIEW_X0 + self.VIEW_DRIFT * k / self.NF, float(y0)

    def hair_patches(self, k: int) -> list[tuple[float, float, float]]:
        v = self.HAIR_PATCHES.get(k, [])
        return [v] if v and not isinstance(v[0], (tuple, list)) else list(v)


def ellipse_points(e, n: int = 720) -> np.ndarray:
    cx, cy, a, b, ang = e[:5]
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    c, s = np.cos(ang), np.sin(ang)
    return np.c_[cx + a * np.cos(t) * c - b * np.sin(t) * s, cy + a * np.cos(t) * s + b * np.sin(t) * c]


def near_half(e, pts: np.ndarray) -> np.ndarray:
    """True for the points on the half of the ring that hangs lower in the picture: the half in front of her."""
    down = np.array([-np.sin(e[4]), np.cos(e[4])])
    if down[1] < 0:
        down = -down
    return (pts - np.array(e[:2])) @ down > 0


def ellipse_band(e, width: int, shape: tuple[int, int]) -> np.ndarray:
    """uint8 mask (0/255) of a band of the given width along the ellipse."""
    band = np.zeros(shape, np.uint8)
    cv2.ellipse(band, (int(round(e[0])), int(round(e[1]))), (int(round(e[2])), int(round(e[3]))), np.degrees(e[4]), 0, 360, 255, width)
    return band


def smooth_colour(frame: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The frame lifted by BRIGHTEN, and that same picture flattened by mean shift, in Lab (float32)."""
    bright = np.clip(frame.astype(np.float32) * BRIGHTEN, 0, 255).astype(np.uint8)
    return bright, cv2.cvtColor(cv2.pyrMeanShiftFiltering(bright, 10, 22, maxLevel=1), cv2.COLOR_BGR2LAB).astype(np.float32)


def nearest_cluster(lab: np.ndarray, centers: np.ndarray) -> np.ndarray:
    h, w = lab.shape[:2]
    cl = np.zeros((h, w), np.uint8)
    for y0 in range(0, h, 120):
        blk = lab[y0:y0 + 120].reshape(-1, 3)
        cl[y0:y0 + 120] = np.argmin(((blk[:, None, :] - centers[None]) ** 2).sum(-1), axis=1).reshape(-1, w)
    return cl


# ------------------------------------------------------------------ stage bookkeeping
def _done(d: Path, key, pattern: str, n: int) -> bool:
    stamp = d / "stamp.json"
    return stamp.is_file() and json.loads(stamp.read_text()) == json.loads(json.dumps(key)) and len(list(d.glob(pattern))) >= n


def _begin(d: Path, patterns: tuple[str, ...]) -> None:
    d.mkdir(parents=True, exist_ok=True)
    for pat in patterns + ("stamp.json",):
        for f in d.glob(pat):
            f.unlink()


def frames_key(clip: Clip) -> list:
    return [clip.video.name, clip.CLIP_START, clip.FRAME_STEP, clip.NF] + ([clip.FRAME_ZOOM] if clip.FRAME_ZOOM else [])


def frame_filter(step: int, zoom=None, size=None) -> str:
    """ffmpeg filter: every step-th frame, and with zoom (x, y, w, h) that window blown up to the full frame size."""
    vf = rf"select=not(mod(n\,{int(step)}))"
    if zoom:
        x, y, w, h = (int(v) for v in zoom)
        vf += f",crop={w}:{h}:{x}:{y},scale={size[0]}:{size[1]}:flags=lanczos"
    return vf


def video_info(path: Path) -> tuple[int, int, float]:
    """Width, height and frames per second of a video."""
    out = subprocess.check_output(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                                   "stream=width,height,r_frame_rate", "-of", "csv=p=0", str(path)], text=True).strip().split(",")
    num, den = out[2].split("/")
    return int(out[0]), int(out[1]), float(num) / float(den)


def mattes_key(clip: Clip) -> list:
    return frames_key(clip) + [clip.MATTE_MODEL, clip.MATTE_CROP]


# ------------------------------------------------------------------ the stages
def stage_frames(clip: Clip) -> None:
    out, key = clip.work / "frames", frames_key(clip)
    if _done(out, key, "f*.png", clip.NF):
        return
    if not clip.video.is_file():
        raise SystemExit(f"video not found: {clip.video}")
    _begin(out, ("f*.png",))
    subprocess.check_call(["ffmpeg", "-v", "error", "-y", "-ss", str(clip.CLIP_START), "-i", str(clip.video), "-an",
                           "-vf", frame_filter(clip.FRAME_STEP, clip.FRAME_ZOOM, video_info(clip.video)[:2] if clip.FRAME_ZOOM else None),
                           "-fps_mode", "passthrough",
                           "-frames:v", str(clip.NF), str(out / "f%04d.png")])
    got = len(list(out.glob("f*.png")))
    if got != clip.NF:
        raise SystemExit(f"ffmpeg gave {got} frames, expected {clip.NF}: does the video reach that far?")
    (out / "stamp.json").write_text(json.dumps(key))
    print(f"frames: {got} from {clip.video.name}", flush=True)


def stage_mattes(clip: Clip) -> None:
    stage_frames(clip)
    out, key = clip.work / "pm", mattes_key(clip)
    if _done(out, key, "m*.png", clip.NF):
        return
    from rembg import new_session, remove
    _begin(out, ("m*.png",))
    fw, fh = clip.size
    sess = new_session(clip.MATTE_MODEL)
    for k in range(clip.NF):
        f = clip.frame(k)[..., ::-1]
        if clip.MATTE_CROP:                                              # a narrower window that follows her
            c0, drift, cw = clip.MATTE_CROP
            x0 = int(np.clip(round(c0 + drift * k / clip.NF), 0, fw - cw))
        else:
            x0, cw = 0, fw
        m = np.array(remove(Image.fromarray(np.ascontiguousarray(f[:, x0:x0 + cw])), session=sess, only_mask=True))
        full = np.zeros((fh, fw), np.uint8)
        full[:, x0:x0 + cw] = m
        cv2.imwrite(str(out / f"m{k:03d}.png"), full)
        print(f"matte {k + 1}/{clip.NF}", flush=True)
    (out / "stamp.json").write_text(json.dumps(key))


def stage_regions(clip: Clip) -> None:
    """Per frame: label map (0 none, 1 top, 2 skirt, 3 hair, 4 skin), lit-tone mask, and a mask of dark facial features."""
    clip.need("HOOP", "HEADS", "CENTERS", "CLUSTERS")
    stage_mattes(clip)
    out = clip.work / "regions"
    key = mattes_key(clip) + [REGIONS_VERSION, BRIGHTEN, clip.HOOP, clip.HEADS, clip.HAIR_PATCHES, clip.CENTERS, clip.CLUSTERS]
    if _done(out, key, "l*.png", clip.NF):
        return
    _begin(out, ("l*.png", "t*.png", "f*.png"))
    NF = clip.NF
    FW, FH = clip.size
    centers = np.array(clip.CENTERS, np.float32)
    cs = clip.CLUSTERS
    C_DARK, C_SKIRT, C_HAIR = cs["dark"], cs["skirt"], cs["hair"]
    k_bridge = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (145, 145))
    k_solid = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (65, 65))
    yy, xx = np.indices((FH, FW))
    waist: dict[int, float] = {}
    for k in range(NF):
        m = clip.matte(k)
        bright, smooth = smooth_colour(clip.frame(k))
        cl = nearest_cluster(smooth, centers)

        e = clip.HOOP[k]
        # ---- her silhouette without the hoop: whatever the matte has along the ring that is not solid body
        band = ellipse_band(e, 130, (FH, FW))
        off = cv2.morphologyEx(((m > 0) & (band == 0)).astype(np.uint8), cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
        n, lab_, st, _ = cv2.connectedComponentsWithStats(off)
        off = np.isin(lab_, [c for c in range(1, n) if st[c, 4] > 600]).astype(np.uint8)
        bridged = cv2.morphologyEx(cv2.copyMakeBorder(off, 150, 150, 150, 150, cv2.BORDER_CONSTANT), cv2.MORPH_CLOSE, k_bridge)[150:-150, 150:-150]
        # ... or where it has the colour of lit skin (the hoop is grey), so an arm reaching through the ring stays whole
        fleshy = cv2.morphologyEx(((m > 0) & (band > 0) & (cl >= cs["flesh_from"])).astype(np.uint8), cv2.MORPH_OPEN, np.ones((7, 7), np.uint8)) > 0
        solid = cv2.morphologyEx(m, cv2.MORPH_OPEN, k_solid) > 0      # too thick to be the hoop: head and torso
        p = (off > 0) | ((m > 0) & (band > 0) & ((bridged > 0) | fleshy | solid))
        p = cv2.morphologyEx(p.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
        p = cv2.morphologyEx(p, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        n, lab_, st, _ = cv2.connectedComponentsWithStats(p)
        big = 1 + int(np.argmax(st[1:, 4]))
        # besides the body itself, keep only pieces that are clearly not bits of hoop: sizeable and off the ring
        p = np.isin(lab_, [c for c in range(1, n) if c == big or (st[c, 4] > 3000 and (band[lab_ == c] > 0).mean() < 0.3)])

        hx, hy, hr = clip.head_at(k)
        dist = np.hypot(xx - hx, yy - hy)
        head = p & (dist < hr)
        dk = p & np.isin(cl, [C_DARK, C_HAIR]) & ~head
        # dark pieces cut off from the torso once the head is taken away are hair too (ponytail, flying ends)
        n, lab_, st, _ = cv2.connectedComponentsWithStats(cv2.morphologyEx(dk.astype(np.uint8), cv2.MORPH_OPEN, np.ones((9, 9), np.uint8)))
        if n > 1:
            torso = 1 + int(np.argmax(st[1:, 4]))
            by_head = cv2.dilate(head.astype(np.uint8), np.ones((31, 31), np.uint8)) > 0
            ok = [c for c in range(1, n) if c != torso and 150 < st[c, 4] < 30000 and by_head[lab_ == c].any()]
            loose = np.isin(lab_, ok) & (dist < 3.0 * hr) & (yy < hy + 1.3 * hr)
            head |= cv2.dilate(loose.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool) & dk

        dark = cl == C_DARK
        lab = np.zeros((FH, FW), np.uint8)
        lab[p] = L_SKIN
        lab[p & dark] = L_TOP
        # skirt: its own colour, and anything dark below where that colour starts in that column
        blue = cv2.morphologyEx((p & (cl == C_SKIRT)).astype(np.uint8), cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
        n, lab_, st, _ = cv2.connectedComponentsWithStats(blue)
        blue = np.isin(lab_, [c for c in range(1, n) if st[c, 4] > 1500 and st[c, 1] + st[c, 3] > 700])
        cols = np.where(blue.any(0))[0]
        xs = np.arange(FW)
        if blue.sum() > 9000:
            top_y = ndi.minimum_filter1d(np.interp(xs, cols, np.argmax(blue[:, cols], axis=0)), 61)
            waist[k] = float(np.median(top_y[cols]))
            span = (xs >= cols.min() - 60) & (xs <= cols.max() + 60)
        else:                                                    # too dark to see: the waist is where it was a moment ago
            known = sorted(waist)
            top_y = np.full(FW, np.interp(k, known, [waist[j] for j in known]) if known else FH * 5 / 6)
            tx = np.where((p & dark)[int(top_y[0]):].any(0))[0]
            span = (xs >= tx.min()) & (xs <= tx.max()) if len(tx) else np.zeros(FW, bool)
        below = yy >= top_y[None, :] - 6
        lab[p & (dark | (cl == C_SKIRT)) & below & span[None, :] & ~head] = L_SKIRT
        lab[head & np.isin(cl, [C_DARK, C_HAIR])] = L_HAIR
        # hair colour further out is hair lying on her back, unless it borders lit skin: then it is skin in shadow
        n, lab_, st, _ = cv2.connectedComponentsWithStats((p & (cl == C_HAIR) & (lab != L_SKIRT) & ~head & (dist < 3.2 * hr)).astype(np.uint8))
        skinny = (p & (cl >= cs["shade_from"]) & ~head).astype(np.uint8)
        for c in range(1, n):
            if st[c, 4] < 60:
                continue
            x_, y_, w_, h_ = st[c, :4]
            sl = np.s_[max(0, y_ - 12):y_ + h_ + 12, max(0, x_ - 12):x_ + w_ + 12]
            comp = (lab_[sl] == c).astype(np.uint8)
            ring = cv2.dilate(comp, np.ones((19, 19), np.uint8)).astype(bool) & ~comp.astype(bool) & p[sl]
            if ring.sum() and skinny[sl][ring].mean() < 0.3:
                lab[sl][comp > 0] = L_HAIR

        # pale pieces that hang off the hair alone, touching neither her top nor her skirt, are hair in motion blur
        n, lab_, st, _ = cv2.connectedComponentsWithStats(((lab == L_SKIN) & (dist > hr)).astype(np.uint8))
        clothes = cv2.dilate(np.isin(lab, [L_TOP, L_SKIRT]).astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
        for c in range(1, n):
            piece = lab_ == c
            if st[c, 4] < 25000 and dist[piece].min() < 1.5 * hr and not clothes[piece].any():
                lab[piece] = L_HAIR

        for px_, py_, pr_ in clip.hair_patches(k):               # hand-marked: everything in the circle is hair
            lab[p & (np.hypot(xx - px_, yy - py_) < pr_)] = L_HAIR

        # facial features: clearly darker than the skin around them, inside the face
        face = ndi.binary_fill_holes(head & (lab == L_SKIN))
        grey = cv2.cvtColor(bright, cv2.COLOR_BGR2GRAY).astype(np.float32)
        local = cv2.GaussianBlur(np.where(face, grey, 0), (0, 0), 14) / (cv2.GaussianBlur(face.astype(np.float32), (0, 0), 14) + 1e-3)
        feat = cv2.erode(face.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool) & (cv2.GaussianBlur(grey, (0, 0), 1.2) < 0.62 * local)
        feat = cv2.morphologyEx(feat.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        lab[face & (lab == L_HAIR)] = L_SKIN                     # eyes and lips are not hair

        # where the blurred hoop crosses in front of her, take the labels from either side of it
        pts = ellipse_points(e)
        near = pts[near_half(e, pts)].astype(np.int32)
        cross = np.zeros((FH, FW), np.uint8)
        for q in near:
            cv2.circle(cross, (int(q[0]), int(q[1])), 44, 255, -1)
        cross = (cross > 0) & p & ~head
        if cross.any():
            idx = ndi.distance_transform_edt(cross | ~p, return_distances=False, return_indices=True)
            lab[cross] = lab[idx[0], idx[1]][cross]
        lit = (cl >= cs["lit_from"]) | ((lab == L_HAIR) & (cl == C_HAIR)) | ((lab == L_SKIRT) & (cl == C_SKIRT))
        if cross.any():
            lit[cross] = lit[idx[0], idx[1]][cross]

        # tidy: majority filter, then hand specks to their neighbours
        classes = np.array([L_TOP, L_SKIRT, L_HAIR, L_SKIN], np.uint8)
        for _ in range(2):
            votes = np.stack([cv2.blur((lab == c).astype(np.float32), (9, 9)) for c in classes])
            lab[p] = classes[np.argmax(votes, 0)][p]
        for c in classes:
            n, lab_, st, _ = cv2.connectedComponentsWithStats((lab == c).astype(np.uint8))
            small = np.isin(lab_, [i for i in range(1, n) if st[i, 4] < 250])
            if small.any():
                idx = ndi.distance_transform_edt(small | ~p, return_distances=False, return_indices=True)
                lab[small] = lab[idx[0], idx[1]][small]
        cv2.imwrite(str(out / f"l{k:03d}.png"), lab)
        cv2.imwrite(str(out / f"t{k:03d}.png"), (lit & p).astype(np.uint8) * 255)
        cv2.imwrite(str(out / f"f{k:03d}.png"), (feat > 0).astype(np.uint8) * 255)
        print(f"regions {k + 1}/{NF}", flush=True)
    (out / "stamp.json").write_text(json.dumps(key))

