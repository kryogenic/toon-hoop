#!/usr/bin/env python3
"""Measuring tools for a clip config: what make_toon_hoop.py cannot work out by itself.

    python measure.py CLIP grid [--frames ...]   gridded frame sheets, to read coordinates off
    python measure.py CLIP framing               where she is in each frame and how far she travels
    python measure.py CLIP hoop [--refit]        fit the hoop's ellipse in every frame
    python measure.py CLIP colours [--k 9]       cluster the colours of her pixels
    python measure.py CLIP labels                check sheet of the top / skirt / hair / skin split

CLIP is a config in clips/ by name, or a path to one. Sheets and results go to work/<clip>/review and
work/<clip>/measure; nothing is written into the config: results come as blocks to paste in.

The quick way to a new clip is new_clip.py, which runs these measurements itself from a video and a start time
and leaves the hoop to be checked. The steps below are the same job by hand, and the way to correct its result.

A new clip, start to finish (each step fills in part of the config; frame numbers are 0-based, pixels are video pixels):

  1  Choose the loop: where it starts, every how many frames, how many frames, so that the frame after the last
     looks like the first (lari/cutout-building-up/1_find_loop.py searches a clip for one). Copy
     clips/laribug-building-up.py, set VIDEO, CLIP_START, FRAME_STEP, NF, FRAME_MS and the OUT_ names, and set
     MATTE_CROP = None, HOOP = None, HEADS = None, CENTERS = None, CLUSTERS = None, HOOP_HINTS = {}, HAIR_PATCHES = {}.
  2  grid       look at the frames. Read off HOOP_RADIUS: a range that holds the hoop's half-length in every frame.
  3  framing    cuts her out (slow, once) and prints her extent and travel: set VIEW, VIEW_X0, VIEW_DRIFT.
                If the hoop comes out patchy in the mattes, set MATTE_CROP to a narrower window that follows her.
  4  hoop       fits every frame and writes review sheets. For each frame where the yellow ellipse is not on the
                hoop, read an estimate off the sheet into HOOP_HINTS and run it again (quick: only hints are redone).
                Frames it doubts itself are marked "?". When all are right, run it with --write (or paste
                measure/HOOP.txt into the config).
  5  grid       again, for HEADS: head centre and hair radius on every second frame or so.
  6  colours    prints the clusters and writes a sheet showing where each one is. Paste measure/CENTERS.txt and
                fill in CLUSTERS (which cluster is her top, her skirt, her hair, where skin starts).
  7  labels     check the split. Fix HEADS, CLUSTERS or add HAIR_PATCHES until it is right.
  8  make_toon_hoop.py CLIP --frames 1 10 20 30 --sizes 512 --out /some/dir     quick look, then the full build.

What these tools do not do: decide which half of the hoop is in front (make_toon_hoop.py draws the lower half in
front), and cope with another kind of outfit (the rules in toonlib.stage_regions expect a dark top, a coloured skirt
and dark hair). Sizes assume 1080p footage with the dancer filling most of the frame height.
"""
from __future__ import annotations

import argparse
import itertools
import json
import re
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import minimize

from toonlib import (L_HAIR, L_SKIN, L_SKIRT, L_TOP, Clip, ellipse_band, ellipse_points, mattes_key, nearest_cluster,
                     smooth_colour, stage_frames, stage_mattes, stage_regions)

K27 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (27, 27))
K41 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (41, 41))
K65 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (65, 65))
HOOP_FIT_VERSION = 8


# ------------------------------------------------------------------------------- shared
def core_thin(m: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The matte's solid part (her body) and its thin part (the hoop's outline, fingers, wisps of hair)."""
    core = cv2.morphologyEx(m, cv2.MORPH_OPEN, K27)
    return core, m & (1 - cv2.dilate(core, np.ones((9, 9), np.uint8)))


def solid_of(m: np.ndarray) -> np.ndarray:
    """Her head and torso: the part of the matte too thick to be hoop, limb or hair."""
    return cv2.morphologyEx(m, cv2.MORPH_OPEN, K65)


def size_rule(picks: list) -> tuple[float, float] | None:
    """How big this clip's hoop looks by how open it is: half-length = a + b * (half-width / half-length).

    The hoop is one size; it looks larger the more it is tilted toward the camera. Learned from the fits that sit
    well on their evidence, and used to turn down candidates of the wrong size.
    """
    sel = np.array([c[:7] for c in picks if c is not None and c[6] >= 0.75])
    if len(sel) < 8:
        return None
    r, a = sel[:, 3] / sel[:, 2], sel[:, 2]
    b1, b0 = np.polyfit(r, a, 1)
    for _ in range(3):
        keep = np.abs(a - (b0 + b1 * r)) < 40
        if keep.sum() < 6:
            break
        b1, b0 = np.polyfit(r[keep], a[keep], 1)
    return float(b0), float(b1)


def choose(pool: list, rule) -> tuple[list | None, str]:
    """The best candidate of a frame's pool and why to doubt it: "" or some of
    line (as thin as a straight line: a hoop seen edge-on, or not a hoop), weak (under 70% of the ring on hoop
    pixels), rival (a very different ellipse did nearly as well); "none" when there is no candidate."""
    if not pool:
        return None, "none"

    def worth(c):                       # fits its evidence, is the size this clip's hoop is, accounts for the big pieces
        size = np.exp(-0.5 * ((c[2] - (rule[0] + rule[1] * c[3] / c[2])) / 45) ** 2) if rule else 1.0
        return c[7] * size * (0.25 + c[8])

    top = max(pool, key=worth)
    doubt = []
    if top[3] / top[2] < 0.1:
        doubt.append("line")
    if top[6] < 0.7:
        doubt.append("weak")
    if any(worth(c) >= 0.6 * worth(top) and ring_gap(c, top) > 60 for c in pool):
        doubt.append("rival")
    return top[:7], "+".join(doubt)


def components(mask: np.ndarray, min_area: int) -> np.ndarray:
    n, lab, st, _ = cv2.connectedComponentsWithStats(mask)
    return np.isin(lab, [c for c in range(1, n) if st[c, 4] > min_area]).astype(np.uint8)


def gridded(clip: Clip, k: int) -> np.ndarray:
    """Frame k, lifted, with a labelled coordinate grid."""
    f = np.clip(clip.frame(k).astype(np.float32) * 1.5, 0, 255).astype(np.uint8)
    h, w = f.shape[:2]
    step = max(40, int(round(w / 8 / 40)) * 40)
    for gx in range(step, w, step):
        cv2.line(f, (gx, 0), (gx, h), (90, 90, 90), 1)
        cv2.putText(f, str(gx), (gx + 4, h - 10), 0, 1.0, (200, 200, 200), 2)
    for gy in range(step, h, step):
        cv2.line(f, (0, gy), (w, gy), (90, 90, 90), 1)
        cv2.putText(f, str(gy), (4, gy - 6), 0, 1.0, (200, 200, 200), 2)
    return f


def draw_ellipse(img: np.ndarray, e, colour, width: int = 4) -> None:
    cv2.ellipse(img, (int(e[0]), int(e[1])), (int(e[2]), int(e[3])), np.degrees(e[4]), 0, 360, colour, width)
    cv2.circle(img, (int(e[0]), int(e[1])), 10, colour, -1)


def write_sheets(tiles: list[np.ndarray], cols: int, rows: int, stem: Path) -> list[Path]:
    stem.parent.mkdir(parents=True, exist_ok=True)
    for old in stem.parent.glob(f"{stem.name}_*.png"):
        old.unlink()
    out = []
    for s in range(0, len(tiles), cols * rows):
        t = tiles[s:s + cols * rows]
        t += [np.zeros_like(t[0])] * (-len(t) % cols)
        fn = stem.parent / f"{stem.name}_{s // (cols * rows)}.png"
        cv2.imwrite(str(fn), np.vstack([np.hstack(t[r:r + cols]) for r in range(0, len(t), cols)]))
        out.append(fn)
    print(f"wrote {len(out)} sheet(s): {stem}_*.png")
    return out


def tile(img: np.ndarray, width: int, label: str) -> np.ndarray:
    t = cv2.resize(img, (width, round(img.shape[0] * width / img.shape[1])), interpolation=cv2.INTER_AREA)
    cv2.putText(t, label, (5, 22), 0, 0.7, (0, 0, 0), 4)
    cv2.putText(t, label, (5, 22), 0, 0.7, (255, 255, 255), 2)
    return t


def hoop_complete(clip: Clip) -> bool:
    return clip.HOOP is not None and len(clip.HOOP) == clip.NF and all(e is not None for e in clip.HOOP)


def ring_gap(a, b) -> float:
    """How far apart two ellipses are: mean distance from points of one to the other, both ways (pixels)."""
    pa, pb = ellipse_points(a, 120), ellipse_points(b, 120)
    d = np.hypot(pa[:, None, 0] - pb[None, :, 0], pa[:, None, 1] - pb[None, :, 1])
    return float((d.min(1).mean() + d.min(0).mean()) / 2)


# ------------------------------------------------------------------------------- grid
def cmd_grid(clip: Clip, args) -> None:
    """Frames with a coordinate grid, and whatever the config already says drawn over them."""
    stage_frames(clip)
    frames = args.frames if args.frames else range(clip.NF)
    big = len(frames) <= 4
    tiles = []
    for k in frames:
        f = gridded(clip, k)
        x0, y0 = clip.view_origin(k)
        cv2.rectangle(f, (int(x0), int(y0)), (int(x0 + clip.VIEW), int(y0 + clip.VIEW)), (0, 200, 0), 3)       # the view
        if hoop_complete(clip):
            draw_ellipse(f, clip.HOOP[k], (0, 255, 255))
        if clip.HEADS:
            hx, hy, hr = clip.head_at(k)
            cv2.circle(f, (int(hx), int(hy)), int(hr), (0, 0, 255), 3)
        for px, py, pr in clip.hair_patches(k):
            cv2.circle(f, (int(px), int(py)), int(pr), (255, 0, 255), 3)
        tiles.append(tile(f, 960 if big else 640, str(k)))
    write_sheets(tiles, 2 if big else 3, 2 if big else 3, clip.work / "review" / "grid")
    print("green: the view   yellow: HOOP   red: HEADS   magenta: HAIR_PATCHES")


# ------------------------------------------------------------------------------- framing
def cmd_framing(clip: Clip, args) -> None:
    """Where her body is in each frame, and how far she travels over the loop."""
    stage_mattes(clip)
    fw, fh = clip.size
    rows = []
    for k in range(clip.NF):
        core, _ = core_thin(clip.matte(k))
        ys, xs = np.where(core > 0)
        if not len(xs):
            raise SystemExit(f"frame {k}: the matte is empty")
        rows.append((float(xs.mean()), int(xs.min()), int(xs.max()), int(ys.min()), int(ys.max())))
    r = np.array(rows, float)
    ks = np.arange(clip.NF)
    slope, at0 = np.polyfit(ks, r[:, 0], 1)
    drift = slope * clip.NF
    print("frame  centre-x   x from..to    y from..to   (her body in the matte, without thin parts)")
    for k in range(0, clip.NF, max(1, clip.NF // 14)):
        print(f"{k:5d}  {r[k, 0]:8.0f}   {int(r[k, 1]):4d}..{int(r[k, 2]):<4d}   {int(r[k, 3]):4d}..{int(r[k, 4]):<4d}")
    left, right = (r[:, 1] - slope * ks).min(), (r[:, 2] - slope * ks).max()
    print(f"\nshe travels {drift:+.0f} px over the loop (straight-line fit to her centre; last frame minus first: {r[-1, 0] - r[0, 0]:+.0f})")
    print(f"following her at that rate she spans x {left:.0f}..{right:.0f} (as at frame 0) and y {r[:, 3].min():.0f}..{r[:, 4].max():.0f} of {fh}")
    side = max(right - left, fh - r[:, 3].min())
    print("a view that just holds her body (the hoop reaches further out; widen the view or lower HOOP_SCALE to taste):")
    print(f"    VIEW = {side:.0f}\n    VIEW_X0 = {(left + right) / 2 - side / 2:.0f}\n    VIEW_DRIFT = {drift:.0f}")
    print(f"this config has VIEW = {clip.VIEW}, VIEW_X0 = {clip.VIEW_X0}, VIEW_DRIFT = {clip.VIEW_DRIFT}")


# ------------------------------------------------------------------------------- hoop
N = 360
TH = np.linspace(0, 2 * np.pi, N, endpoint=False)
CT, ST = np.cos(TH), np.sin(TH)


class HoopFitter:
    """Fits the hoop's ellipse to hoop pixels: the thin ring in the matte plus what moves between frames.

    An ellipse is (cx, cy, half-length A, half-width B, angle of the long axis in radians).
    """

    def __init__(self, clip: Clip):
        self.clip = clip
        self.fw, self.fh = clip.size
        self.lo, self.hi = clip.HOOP_RADIUS
        self.span = self.hi - self.lo
        self.chest = (0.0, 0.0)
        self.torso = [self.chest]

    def curve(self, p):
        cx, cy, A, B, ang = p
        c, s = np.cos(ang), np.sin(ang)
        x = cx + A * CT * c - B * ST * s
        y = cy + A * CT * s + B * ST * c
        return x, y, np.hypot(A * ST, B * CT) * 2 * np.pi / N              # arc length per sample

    def visible(self, p, core):
        x, y, w = self.curve(p)
        ok = (x >= 0) & (x < self.fw - 1) & (y >= 0) & (y < self.fh - 1)
        xi, yi = np.clip(x, 0, self.fw - 1).astype(int), np.clip(y, 0, self.fh - 1).astype(int)
        return xi, yi, w, ok & (core[yi, xi] == 0)

    def measure(self, p, DT, core) -> tuple[float, float]:
        """Supported length (px, with the stretches across her body that follow a streak), and the share of the
        ring's visible part (in the frame, off her body) that has hoop pixels under it."""
        xi, yi, w, vis = self.visible(p, core)
        if p[3] < 25:                                   # edge-on: both sides fall on the same line, count it once
            xi, yi, w, vis = xi[:N // 2], yi[:N // 2], w[:N // 2], vis[:N // 2]
        sup = vis & (DT[yi, xi] < 9)
        L, V = float((w * sup).sum()), float((w * vis).sum())
        return L, (L / V if V > 50 else 0.0)

    def inside(self, p, pt, grow: float = 120) -> bool:
        """Is a point of her body where the hoop could be around it? Across the hoop (its short axis) anywhere up to
        `grow` outside, since a hoop seen edge-on is thin. Along it, no further out than 85% of the half-length: a
        hoop around her reaches past her on both sides (hand-checked ellipses never have her beyond 73%)."""
        cx, cy, A, B, ang = p[:5]
        c, s = np.cos(ang), np.sin(ang)
        u = (pt[0] - cx) * c + (pt[1] - cy) * s
        v = -(pt[0] - cx) * s + (pt[1] - cy) * c
        return (u / (0.85 * A)) ** 2 + (v / (B + grow)) ** 2 <= 1

    def score(self, p, DT, core) -> float:
        if not (self.lo < p[2] < self.hi) or p[3] < 3 or p[3] > p[2]:
            return 0.0
        if self.clip.HOOP_AROUND_BODY and not any(self.inside(p, t) for t in self.torso):      # she is inside the hoop
            return 0.0
        L, f = self.measure(p, DT, core)
        return L * f * f

    def cost(self, p, DT, core, cap: float = 30.0) -> float:
        """Mean squared distance from the visible ring to the nearest hoop pixel (capped)."""
        if p[3] < 3 or p[3] > p[2]:
            return 1e6
        xi, yi, w, vis = self.visible(p, core)
        if (w * vis).sum() < 200:
            return 1e6
        d = np.minimum(DT[yi, xi], cap)
        return float((w * vis * d * d).sum() / (w * vis).sum())

    def auto_cost(self, p, DT, core) -> float:
        lo, hi = self.lo + 0.28 * self.span, self.hi - 0.19 * self.span
        return self.cost(p, DT, core) + 0.02 * max(0, lo - p[2]) ** 2 + 0.02 * max(0, p[2] - hi) ** 2

    def hint_cost(self, p, DT, core, cap, p0) -> float:
        # stay near the hand estimate: the evidence is partial in the frames that need one
        cx, cy, A, B, ang = p
        prior = (((cx - p0[0]) / 120) ** 2 + ((cy - p0[1]) / 120) ** 2 + ((A - p0[2]) / 60) ** 2
                 + ((B - p0[3]) / max(60, 0.6 * p0[3])) ** 2 + ((ang - p0[4]) / 0.25) ** 2)
        lo, hi = self.lo + 0.06 * self.span, self.hi - 0.22 * self.span
        return self.cost(p, DT, core, cap) / cap + 3.0 * prior + 0.02 * max(0, lo - A) ** 2 + 0.02 * max(0, A - hi) ** 2

    # ---- what counts as hoop pixels
    def evidence(self) -> list[np.ndarray]:
        """Per frame, a mask of hoop pixels (also saved as thin###.png): thin streaks that differ from the frames around.

        The hoop is never still, so against the median of the neighbouring frames it shows as a thin ring, blurred arcs
        included. A top-hat keeps what is narrower than 41 px (her limbs and body are wider), what is there in a
        quarter of all frames is taken off (stage lights flickering), and her body and its surroundings are left out.
        """
        clip, nf = self.clip, self.clip.NF
        print("hoop: gathering evidence", flush=True)
        F = np.stack([clip.frame(k) for k in range(nf)])
        R = np.zeros((nf, self.fh, self.fw), np.float32)
        for k in range(nf):
            idx = [j for j in range(k - 4, k + 5) if 0 <= j < nf]
            d = np.abs(F[k].astype(np.float32) - np.median(F[idx], axis=0)).max(-1)     # differs from the frames around it
            R[k] = cv2.morphologyEx(cv2.GaussianBlur(d, (0, 0), 1.5), cv2.MORPH_TOPHAT, K41)
        del F
        R = np.clip(R - np.percentile(R, 75, axis=0), 0, None)
        out = []
        for k in range(nf):
            away = cv2.dilate(solid_of(clip.matte(k)), np.ones((41, 41), np.uint8)) == 0
            ev = cv2.morphologyEx(((R[k] > 6) & away).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
            ev = components(ev, 200)
            cv2.imwrite(str(clip.work / "measure" / f"thin{k:03d}.png"), ev * 255)
            out.append(ev)
        return out

    def set_chest(self, core) -> None:
        """Three points down her body (chest, waist, hips) from the solid part of the matte: the hoop is around one of them."""
        ys, xs = np.where(core > 0)
        y0, y1 = ys.min(), ys.max()
        self.torso = []
        for lo, hi in ((0.20, 0.48), (0.42, 0.64), (0.58, 0.82)):
            band = (ys >= y0 + lo * (y1 - y0)) & (ys <= y0 + hi * (y1 - y0))
            self.torso.append((float(xs[band].mean()), float(ys[band].mean())))
        self.chest = self.torso[0]

    # ---- fitting
    def candidates(self, thin, core, rng, keep: int = 10) -> list[list[float]]:
        """Refined candidate ellipses for one frame, best fit first:
        [cx, cy, A, B, angle, supported length, support share, score, share of the largest evidence pieces it lies on]."""
        DT = cv2.distanceTransform(1 - thin, cv2.DIST_L2, 3)
        ys, xs = np.where(thin > 0)
        if len(xs) < 300:
            return []
        cands = []
        for _ in range(4000):                                   # ellipses through five hoop pixels
            i = rng.choice(len(xs), 5, replace=False)
            try:
                (cx, cy), (d1, d2), ang = cv2.fitEllipse(np.c_[xs[i], ys[i]].astype(np.float32))
            except cv2.error:
                continue
            if not np.isfinite([cx, cy, d1, d2, ang]).all():
                continue
            if d1 < d2:
                d1, d2, ang = d2, d1, ang + 90
            p = (cx, cy, d1 / 2, d2 / 2, np.radians(ang))
            sc = self.score(p, DT, core)
            if sc > 0:
                cands.append((sc, p))
        open_ = []
        for _ in range(300):                                    # edge-on: a line through the hoop pixels
            i = rng.choice(len(xs), 2, replace=False)
            p0 = np.array([xs[i[0]], ys[i[0]]], float)
            v = np.array([xs[i[1]], ys[i[1]]], float) - p0
            length = np.hypot(*v)
            if length < 150:
                continue
            v /= length
            nrm = np.array([-v[1], v[0]])
            d, t = (np.c_[xs, ys] - p0) @ nrm, (np.c_[xs, ys] - p0) @ v
            inl = np.abs(d) < 12
            if inl.sum() < 300:
                continue
            t0, t1 = np.percentile(t[inl], [1, 99])
            ang = np.arctan2(v[1], v[0])
            for A in (self.lo + 0.39 * self.span, self.lo + 0.56 * self.span, self.lo + 0.72 * self.span):
                for c0 in ((t0 + t1) / 2, t0 + A, t1 - A):
                    c = p0 + v * c0
                    for B in (5, 12, 22, 35, 50):
                        p = (c[0], c[1], A, B, ang)
                        sc = self.score(p, DT, core)
                        if sc > 0:
                            cands.append((sc, p))
                # ... or the line is the one sharp arc of an open hoop whose other arc is blurred or behind her:
                # ellipses lying against the line from either side
                for c0 in ((t0 + t1) / 2, t0 + 0.6 * A, t1 - 0.6 * A):
                    for B in (0.15 * A, 0.3 * A, 0.5 * A, 0.7 * A):
                        for side in (1, -1):
                            c = p0 + v * c0 + nrm * side * B
                            p = (c[0], c[1], A, B, ang)
                            sc = self.score(p, DT, core)
                            if sc > 0:
                                open_.append((sc, p))
        # whole pieces of evidence: an ellipse through each of the largest pieces, and through each two or three of them
        arcs = []
        n, lab, st, _ = cv2.connectedComponentsWithStats(thin)
        big = sorted(range(1, n), key=lambda c: -st[c, 4])[:6]
        pts_of = {}
        for c in big:
            cy_, cx_ = np.where(lab == c)
            pts_of[c] = np.c_[cx_, cy_].astype(np.float32)[::max(1, len(cx_) // 400)]
        for r in (1, 2, 3):
            for combo in itertools.combinations(big, r):
                pts = np.vstack([pts_of[c] for c in combo])
                if len(pts) < 20:
                    continue
                for fn in (cv2.fitEllipse, cv2.fitEllipseAMS, cv2.fitEllipseDirect):
                    try:
                        (cx, cy), (d1, d2), ang = fn(pts)
                    except cv2.error:
                        continue
                    if not np.isfinite([cx, cy, d1, d2, ang]).all():
                        continue
                    if d1 < d2:
                        d1, d2, ang = d2, d1, ang + 90
                    p = (cx, cy, d1 / 2, d2 / 2, np.radians(ang))
                    sc = self.score(p, DT, core)
                    if sc > 0:
                        arcs.append((sc, p))
        arcs.sort(key=lambda t: -t[0])
        open_.sort(key=lambda t: -t[0])
        cands.sort(key=lambda t: -t[0])
        out = []
        for _, p in cands[:keep] + arcs[:keep] + open_[:keep]:
            simplex = np.array(p) + np.vstack([np.zeros(5), np.diag([10, 10, 10, 6, 0.03])])
            r = minimize(lambda q: self.auto_cost(q, DT, core), p, method="Nelder-Mead",
                         options=dict(xatol=0.2, fatol=1e-3, maxiter=1500, initial_simplex=simplex))
            sc = self.score(r.x, DT, core)
            if sc > 0:
                out.append([float(v) for v in r.x] + list(self.measure(r.x, DT, core)) + [sc])
        # how much of the three largest pieces of evidence each one lies on: the hoop is usually among them
        by, bx = np.where(np.isin(lab, big[:3]))
        by, bx = by[::max(1, len(bx) // 3000)], bx[::max(1, len(bx) // 3000)]
        for c in out:
            pts = ellipse_points(c, 240)
            d = np.hypot(bx[:, None] - pts[None, :, 0], by[:, None] - pts[None, :, 1]).min(1)
            c.append(float((d < 14).mean()))
        return sorted(out, key=lambda c: -c[7])

    def pool(self, thin, core, k: int) -> list[list[float]]:
        """Candidates for frame k from two random draws."""
        return [c for seed in (3, 4) for c in self.candidates(thin, core, np.random.default_rng(seed * 100 + k))]

    def fit_hint(self, thin, core, hint):
        DT = cv2.distanceTransform(1 - thin, cv2.DIST_L2, 3)
        p0 = np.array([*hint[:4], np.radians(hint[4])], float)
        p = p0.copy()
        for cap in (60, 30):
            simplex = p + np.vstack([np.zeros(5), np.diag([15, 15, 12, 10, 0.05])])
            p = minimize(lambda q: self.hint_cost(q, DT, core, cap, p0), p, method="Nelder-Mead",
                         options=dict(xatol=0.2, fatol=1e-4, maxiter=2000, initial_simplex=simplex)).x
        return [float(v) for v in p] + list(self.measure(p, DT, core))


def fit_hoop(clip: Clip, refit: bool = False) -> tuple[list, dict[int, str]]:
    """Fit every frame (cached), apply HOOP_HINTS, write the review sheets and measure/HOOP.txt.

    Returns the fits (None where there is none) and, for frames without a hint, why the automatic fit is in doubt.
    """
    clip.need("HOOP_RADIUS")
    stage_mattes(clip)
    work = clip.work / "measure"
    work.mkdir(parents=True, exist_ok=True)
    fitter = HoopFitter(clip)
    nf = clip.NF
    key = json.loads(json.dumps(mattes_key(clip) + [HOOP_FIT_VERSION, clip.HOOP_RADIUS, clip.HOOP_AROUND_BODY]))
    auto_file = work / "hoop_auto.json"
    saved = json.loads(auto_file.read_text()) if auto_file.is_file() else {}
    cores = [solid_of(clip.matte(k)) for k in range(nf)]
    if saved.get("key") == key and not refit and len(list(work.glob("thin*.png"))) >= nf:
        auto, doubts = saved["fits"], saved["doubts"]
        print("hoop: reusing the automatic fits (--refit to redo them)")
    else:
        masks = fitter.evidence()
        pools = []
        for k in range(nf):
            fitter.set_chest(cores[k])
            pools.append(fitter.pool(masks[k], cores[k], k))
            print(f"hoop {k}: {len(pools[k])} candidates", flush=True)
        rule = size_rule([choose(p, None)[0] for p in pools])
        if rule:
            print(f"hoop: half-length looks like {rule[0]:.0f} + {rule[1]:.0f} x openness in this clip")
        auto, doubts = map(list, zip(*(choose(p, rule) for p in pools)))
        auto_file.write_text(json.dumps(dict(key=key, fits=auto, doubts=doubts, rule=rule)))
    thins = [(cv2.imread(str(work / f"thin{k:03d}.png"), 0) > 0).astype(np.uint8) for k in range(nf)]

    fits, chests = list(auto), []
    for k in range(nf):
        fitter.set_chest(cores[k])
        chests.append(fitter.chest)
        if k in clip.HOOP_HINTS:
            fits[k] = fitter.fit_hint(thins[k], cores[k], clip.HOOP_HINTS[k])
    (work / "hoop_fits.json").write_text(json.dumps(fits))
    doubt = {k: doubts[k] for k in range(nf) if doubts[k] and k not in clip.HOOP_HINTS}

    tiles = []
    for k in range(nf):
        f = gridded(clip, k)
        f[thins[k] > 0] = (f[thins[k] > 0] * 0.4 + np.array([255, 128, 0]) * 0.6).astype(np.uint8)
        label = f"{k} -"
        if fits[k]:
            draw_ellipse(f, fits[k], (0, 255, 255))
            label = f"{k} A{fits[k][2]:.0f} B{fits[k][3]:.0f} a{np.degrees(fits[k][4]):.0f} on{fits[k][6] * 100:.0f}%"
        label += " HINT" if k in clip.HOOP_HINTS else f" ? {doubt[k]}" if k in doubt else ""
        cv2.circle(f, (int(chests[k][0]), int(chests[k][1])), 10, (0, 0, 255), -1)
        tiles.append(tile(f, 640, label))
    write_sheets(tiles, 3, 3, clip.work / "review" / "hoop")
    print("blue: hoop pixels found   yellow: the fit   red dot: her chest   on%: how much of the visible ring lies on hoop pixels")
    if all(fits):
        (work / "HOOP.txt").write_text(hoop_block(fits) + "\n")
    return fits, doubt


def hoop_block(fits: list) -> str:
    lines = ["HOOP = ["]
    for s in range(0, len(fits), 3):
        lines.append("    " + " ".join("None," if e is None else f"({e[0]:.1f}, {e[1]:.1f}, {e[2]:.1f}, {e[3]:.1f}, {e[4]:.3f})," for e in fits[s:s + 3]))
    return "\n".join(lines + ["]"])


def cmd_hoop(clip: Clip, args) -> None:
    fits, doubt = fit_hoop(clip, args.refit)
    nf = clip.NF
    missing = [k for k in range(nf) if fits[k] is None]
    if missing:
        print(f"no fit at all in frames {missing}: these need a HOOP_HINTS entry")
    if doubt:
        print(f"{len(doubt)} automatic fits it is least sure of, look at these first: " + ", ".join(f"{k} ({why})" for k, why in doubt.items() if why != "none"))
    if hoop_complete(clip):
        gaps = {k: ring_gap(fits[k], clip.HOOP[k]) for k in range(nf) if fits[k]}
        far = {k: round(g) for k, g in gaps.items() if g > 40}
        print(f"against HOOP in the config: median {np.median(list(gaps.values())):.1f} px apart; more than 40 px in {len(far)} frames {far if far else ''}")
    if missing:
        return
    if args.write:
        text = clip.path.read_text()
        new, n = re.subn(r"^HOOP = (None|\[.*?^\])[^\n]*$", lambda m: hoop_block(fits), text, count=1, flags=re.M | re.S)
        if n != 1:
            raise SystemExit(f"could not find the HOOP setting in {clip.path.name}; paste {clip.work / 'measure' / 'HOOP.txt'} in by hand")
        clip.path.write_text(new)
        print(f"wrote HOOP into {clip.path}")
    else:
        print(f"when every frame is right: add --write to put them in the config, or paste {clip.work / 'measure' / 'HOOP.txt'}")


# ------------------------------------------------------------------------------- colours
SHOW = [(40, 40, 40), (255, 80, 0), (0, 160, 255), (0, 220, 0), (200, 0, 200), (0, 220, 220), (255, 255, 255), (120, 120, 255),
        (255, 200, 120), (0, 0, 200), (120, 255, 120), (200, 200, 0)]


def sample_colours(clip: Clip) -> tuple[np.ndarray, list]:
    """Colours (Lab) of a sample of her pixels from every second frame, and a few whole frames to show them on."""
    stage_mattes(clip)
    fw, fh = clip.size
    rng = np.random.default_rng(0)
    with_hoop = hoop_complete(clip)
    if not with_hoop:
        print("colours: HOOP is not in the config yet, so every thin part of the matte is left out (fingers and loose hair too)")
    sampled = list(range(0, clip.NF, 2))
    shown = set(sampled[:: max(1, len(sampled) // 6)][:7])
    samples, previews = [], []
    for k in sampled:
        m = clip.matte(k)
        core, thin = core_thin(m)
        hoop = thin.astype(bool) & (ellipse_band(clip.HOOP[k], 70, (fh, fw)) > 0) if with_hoop else thin.astype(bool)
        person = cv2.morphologyEx((m.astype(bool) & ~hoop).astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        n, lab_, st, _ = cv2.connectedComponentsWithStats(person)
        if n < 2:
            continue
        big = 1 + int(np.argmax(st[1:, 4]))
        person = np.isin(lab_, [c for c in range(1, n) if c == big or st[c, 4] > 4000])
        _, lab = smooth_colour(clip.frame(k))
        px = lab[person]
        samples.append(px[rng.choice(len(px), min(8000, len(px)), replace=False)])
        if k in shown:
            previews.append((k, lab, person))
        print(f"colours: frame {k}", flush=True)
    return np.vstack(samples), previews


def colour_sheet(clip: Clip, centers: np.ndarray, previews: list) -> Path:
    fw, fh = clip.size
    n = len(centers)
    bgr = cv2.cvtColor(centers[None].astype(np.uint8), cv2.COLOR_LAB2BGR)[0]
    tiles = []
    for k, lab, person in previews:
        cl = nearest_cluster(lab, centers)
        vis = np.zeros((fh, fw, 3), np.uint8)
        for i in range(n):
            vis[(cl == i) & person] = SHOW[i]
        w = min(fw, fh * 7 // 9)
        x0 = min(max(0, int(np.median(np.where(person)[1])) - w // 2), fw - w)
        both = np.hstack([cv2.cvtColor(lab.astype(np.uint8), cv2.COLOR_LAB2BGR)[:, x0:x0 + w], vis[:, x0:x0 + w]])
        tiles.append(tile(cv2.resize(both, (560, 360)), 560, str(k)))
    tiles += [np.zeros_like(tiles[0])] * (-len(tiles) % 3)
    body = np.vstack([np.hstack(tiles[r:r + 3]) for r in range(0, len(tiles), 3)])
    legend = np.zeros((70, body.shape[1], 3), np.uint8)
    cw = body.shape[1] // n
    for i in range(n):                                         # top: the colour used on the sheet; bottom: the real colour
        legend[:35, i * cw:(i + 1) * cw] = SHOW[i]
        legend[35:, i * cw:(i + 1) * cw] = bgr[i]
        cv2.putText(legend, str(i), (i * cw + 8, 26), 0, 0.8, (0, 0, 0), 4)
        cv2.putText(legend, str(i), (i * cw + 8, 26), 0, 0.8, (255, 255, 255), 2)
    (clip.work / "review").mkdir(parents=True, exist_ok=True)
    sheet = clip.work / "review" / "colours.png"
    cv2.imwrite(str(sheet), np.vstack([body, legend]))
    print(f"wrote {sheet}  (left: the footage, flattened; right: which cluster each pixel went to; bottom: the key)")
    return sheet


def centers_block(centers) -> str:
    rows = ["CENTERS = ["] + ["    " + " ".join(f"({c[0]:.0f}, {c[1]:.0f}, {c[2]:.0f})," for c in centers[s:s + 5]) for s in range(0, len(centers), 5)]
    return "\n".join(rows + ["]"])


def cmd_colours(clip: Clip, args) -> None:
    work = clip.work / "measure"
    work.mkdir(parents=True, exist_ok=True)
    if args.k > len(SHOW):
        raise SystemExit(f"--k up to {len(SHOW)}")
    cv2.setRNGSeed(0)
    X, previews = sample_colours(clip)
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 60, 0.2)
    _, labels, centers = cv2.kmeans(X, args.k, None, crit, 5, cv2.KMEANS_PP_CENTERS)
    order = np.argsort(centers[:, 0])
    centers = centers[order]
    share = np.bincount(np.argsort(order)[labels.ravel()], minlength=args.k) / len(X)
    bgr = cv2.cvtColor(centers[None].astype(np.uint8), cv2.COLOR_LAB2BGR)[0]
    print("\ncluster   Lab (OpenCV 8-bit)    looks like (R G B)   share of her pixels")
    for i, (c, b) in enumerate(zip(centers, bgr)):
        print(f"{i:7d}   {c[0]:5.0f} {c[1]:5.0f} {c[2]:5.0f}     {b[2]:3d} {b[1]:3d} {b[0]:3d}          {share[i] * 100:4.1f}%")

    print()
    colour_sheet(clip, centers, previews)
    (work / "CENTERS.txt").write_text(centers_block(centers) + "\n")
    print(f"paste into the config: {work / 'CENTERS.txt'}")
    print("then set CLUSTERS = dict(dark=, skirt=, hair=, shade_from=, flesh_from=, lit_from=) from the sheet")
    if clip.CENTERS is not None and len(clip.CENTERS) == args.k:
        gap = np.abs(np.array(clip.CENTERS, np.float32) - centers).max(1)
        print("against CENTERS in the config, largest difference per cluster: " + " ".join(f"{g:.0f}" for g in gap))


# ------------------------------------------------------------------------------- labels
def cmd_labels(clip: Clip, args) -> None:
    """The region split of every frame, cut to the view, with the head circle and the hoop drawn in."""
    stage_regions(clip)
    fw, fh = clip.size
    show = {L_TOP: (60, 50, 50), L_SKIRT: (170, 80, 40), L_HAIR: (180, 170, 30), L_SKIN: (200, 215, 255)}
    tiles = []
    for k in range(clip.NF):
        lab = cv2.imread(str(clip.work / "regions" / f"l{k:03d}.png"), 0)
        lit = cv2.imread(str(clip.work / "regions" / f"t{k:03d}.png"), 0) > 0
        feat = cv2.imread(str(clip.work / "regions" / f"f{k:03d}.png"), 0) > 0
        vis = np.zeros((fh, fw, 3), np.uint8)
        for c, col in show.items():
            vis[lab == c] = col
            vis[(lab == c) & ~lit] = (np.array(col) * 0.65).astype(np.uint8)
        vis[feat] = (0, 0, 0)
        hx, hy, hr = clip.head_at(k)
        cv2.circle(vis, (int(hx), int(hy)), int(hr), (0, 0, 255), 3)
        draw_ellipse(vis, clip.HOOP[k], (0, 255, 255), 3)
        x0, y0 = clip.view_origin(k)
        cut = cv2.warpAffine(vis, np.float32([[1, 0, -x0], [0, 1, -y0]]), (clip.VIEW, clip.VIEW), borderValue=(40, 0, 40))
        tiles.append(tile(cut, 320, str(k)))
    write_sheets(tiles, 6, 4, clip.work / "review" / "labels")
    print("dark grey: top   blue: skirt   teal: hair   pale: skin (each darker where it is in shade)   red: HEADS   yellow: HOOP")


def main() -> None:
    ap = argparse.ArgumentParser(description="Measuring tools for a clip config. See the top of this file for the steps.")
    ap.add_argument("clip", help="a config in clips/ by name, or a path to one")
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("grid", help="gridded frame sheets")
    g.add_argument("--frames", type=int, nargs="*", help="only these frames (0-based); four or fewer are drawn larger")
    sub.add_parser("framing", help="her extent and travel, for VIEW / VIEW_X0 / VIEW_DRIFT")
    h = sub.add_parser("hoop", help="fit the hoop in every frame")
    h.add_argument("--refit", action="store_true", help="redo the automatic fits even if nothing they depend on changed")
    h.add_argument("--write", action="store_true", help="put the result into the config's HOOP setting")
    c = sub.add_parser("colours", help="cluster the colours of her pixels")
    c.add_argument("--k", type=int, default=9, help="number of clusters")
    sub.add_parser("labels", help="check sheet of the region split")
    args = ap.parse_args()
    clip = Clip(args.clip)
    dict(grid=cmd_grid, framing=cmd_framing, hoop=cmd_hoop, colours=cmd_colours, labels=cmd_labels)[args.cmd](clip, args)


if __name__ == "__main__":
    main()
