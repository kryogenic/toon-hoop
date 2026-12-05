#!/usr/bin/env python3
"""Hoop-dance emote as a traced cartoon: the real dance and the real hoop path, redrawn in flat colour.

Not a rig. Every frame is traced from the video, so her pose and the hoop are where they really were:

  1 frames    ffmpeg pulls the loop frames out of the recording
  2 mattes    BiRefNet cuts her out; it also outlines the hoop, which is how the hoop is found   (~13 s a frame, CPU)
  3 regions   her silhouette without the hoop, split into skin / hair / top / skirt by colour
  4 draw      flat fills in two tones, ink outline, and the hoop redrawn as a clean ring on its measured path
  5 export    GIF + WebP at full size, 112, 56 and 28, a preview sheet and the full-size frames

Stages 1-3 are in toonlib.py. What is particular to one clip (which video and frames, the framing, the measured
hoop and head positions, the footage's colours, the palette) is in a config file in clips/. new_clip.py writes
one from a video and a start time; measure.py has the tools to check and correct it.

The half of the ring that hangs lower in the picture is drawn in front of her, the other half behind.

    python make_toon_hoop.py laribug-building-up                              # everything
    python make_toon_hoop.py laribug-building-up --frames 1 13 22 40 --sizes 512 --out /some/dir   # quick look: try-512.png

Needs numpy, opencv, scipy, pillow, rembg and ffmpeg (../cosplay/.venv has them). Writes only the files named by
OUT_STEM / FRAMES_DIR in the config, into its OUT_DIR or --out. Intermediates go to work/<clip>/ (or $TOON_WORK).
"""
from __future__ import annotations

import argparse
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

from toonlib import L_HAIR, L_SKIN, L_SKIRT, L_TOP, Clip, ellipse_points, near_half, stage_regions

GIF_MAX_BYTES = 1_000_000     # Twitch refuses emote uploads over 1 MB
DARK = (24, 24, 27)           # Twitch dark chat background, used to bake GIF edges

# the look; a clip config overrides any of these in its PALETTE
PALETTE = dict(
    INK=(24, 20, 38),
    SKIN=(255, 236, 224), SKIN_SH=(236, 196, 198),
    HAIR=(46, 52, 88), HAIR_HI=(84, 98, 150),
    TIP=(38, 192, 178), TIP_SH=(20, 132, 134),        # hair below the crown and loose ends; TIP=None for one colour
    TOP=(46, 42, 62),
    SKIRT=(38, 100, 122), SKIRT_SH=(26, 60, 86),
    LIP=(20, 118, 130),
    SILVER=(236, 240, 250), SILVER_SH=(150, 168, 202), SILVER_HI=(255, 255, 255), SILVER_BACK_HI=(190, 204, 230),
    HOLO=[(255, 170, 224), (150, 240, 232)],
)

# per output size (widths in source pixels); a clip config overrides whole entries in its STYLES
# ss = supersampling; soft = how much the traced shapes are rounded off; out/inner = ink widths; hoop = tube width
STYLES = {
    512: dict(ss=2, soft=3.5, out=7.0, inner=3.0, hoop=19.0, hoop_ink=0.8, face=True, tones=True),
    112: dict(ss=6, soft=7.0, out=13.0, inner=5.0, hoop=28.0, hoop_ink=0.75, face=False, tones=True),
    56: dict(ss=10, soft=11.0, out=18.0, inner=0.0, hoop=40.0, hoop_ink=0.6, face=False, tones=True),
    28: dict(ss=16, soft=15.0, out=20.0, inner=0.0, hoop=56.0, hoop_ink=0.45, face=False, tones=False),
}

clip: Clip                    # set in main()
pal: SimpleNamespace


# -------------------------------------------------------------------- stage 4: draw
class Frame:
    """One frame's traced data, cut to the view."""

    def __init__(self, k: int):
        self.k = k
        self.x0, self.y0 = clip.view_origin(k)
        regions = clip.work / "regions"
        self.lab = self.cut(cv2.imread(str(regions / f"l{k:03d}.png"), 0))
        self.lit = self.cut(cv2.imread(str(regions / f"t{k:03d}.png"), 0)) > 0
        self.feat = self.cut(cv2.imread(str(regions / f"f{k:03d}.png"), 0)) > 0
        hx, hy, hr = clip.head_at(k)
        self.head = (hx - self.x0, hy - self.y0, hr)
        # the hoop, shrunk a little about the middle of her top so it stays in view
        ys, xs = np.where(self.lab == L_TOP)
        anchor = np.array([xs.mean(), ys.mean()]) if len(xs) else np.array([clip.VIEW / 2, clip.VIEW / 2])
        e = clip.HOOP[k]
        pts = ellipse_points(e)
        self.near = near_half(e, pts)
        self.ring = anchor + clip.HOOP_SCALE * (pts - [self.x0, self.y0] - anchor)

    def cut(self, img: np.ndarray) -> np.ndarray:
        m = np.float32([[1, 0, -self.x0], [0, 1, -self.y0]])
        return cv2.warpAffine(img, m, (clip.VIEW, clip.VIEW), flags=cv2.INTER_NEAREST, borderValue=0)


def soften(mask: np.ndarray, size: int, sigma: float) -> np.ndarray:
    """A traced mask at drawing resolution with its edge rounded off (0..1)."""
    small = cv2.resize(mask.astype(np.float32), (size, size), interpolation=cv2.INTER_AREA)
    return cv2.GaussianBlur(small, (0, 0), max(sigma, 0.5))


def disk(r: float) -> np.ndarray:
    r = max(1, int(round(r)))
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def runs(sel: np.ndarray) -> list[np.ndarray]:
    """Index runs of a cyclic boolean array."""
    n = len(sel)
    if sel.all():
        return [np.arange(n)]
    if not sel.any():
        return []
    start = int(np.argmax(~sel))
    idx = (np.arange(n) + start) % n
    out, cur = [], []
    for i in idx:
        if sel[i]:
            cur.append(i)
        elif cur:
            out.append(np.array(cur))
            cur = []
    if cur:
        out.append(np.array(cur))
    return out


def draw_hoop(img: np.ndarray, alpha: np.ndarray, fr: Frame, front: bool, sc: float, st: dict) -> None:
    w = st["hoop"] * sc
    ow = st["out"] * sc * st["hoop_ink"]
    sel = fr.near == front
    for run in runs(sel):
        if len(run) < 4:
            continue
        pts = (fr.ring[run] * sc)
        poly = [np.round(pts * 16).astype(np.int32)]

        def line(p, col, width):
            cv2.polylines(img, p, False, col, max(1, int(round(width))), cv2.LINE_AA, shift=4)
            cv2.polylines(alpha, p, False, 255, max(1, int(round(width))), cv2.LINE_AA, shift=4)

        inner = [np.round(pts[3:-3] * 16).astype(np.int32)] if (len(run) > 14 and not sel.all()) else poly
        line(inner, pal.INK, w + 2 * ow)                                   # no ink across the ends, where the two halves join
        line(poly, pal.SILVER if front else pal.SILVER_SH, w)
        n = len(run)
        if st["tones"]:
            up = np.array([0.0, -0.22 * w])
            a0, a1 = int(n * 0.08), int(n * 0.92)
            if a1 - a0 > 6:
                line([np.round((pts[a0:a1] + up) * 16).astype(np.int32)], pal.SILVER_HI if front else pal.SILVER_BACK_HI, w * 0.26)
            if front and st["ss"] <= 6:                                 # holographic tape: a pink and a teal glint
                for (b0, b1), col in zip(((0.14, 0.40), (0.58, 0.86)), pal.HOLO):
                    i0, i1 = int(n * b0), int(n * b1)
                    if i1 - i0 > 6:
                        line([np.round((pts[i0:i1] - up * 0.9) * 16).astype(np.int32)], col, w * 0.26)


def draw(k: int, px: int) -> Image.Image:
    st = clip.styles[px]
    size = px * st["ss"]
    sc = size / clip.VIEW                                                   # source pixels -> drawing pixels
    fr = Frame(k)
    sig = st["soft"] * sc
    person = soften(fr.lab > 0, size, sig) > 0.5
    cover = np.stack([soften(fr.lab == c, size, sig) for c in (L_TOP, L_SKIRT, L_HAIR, L_SKIN)])
    lab = np.array([L_TOP, L_SKIRT, L_HAIR, L_SKIN], np.uint8)[np.argmax(cover, 0)]
    lab[~person] = 0
    lit = soften(fr.lit, size, sig * 1.2) > 0.5
    yy, xx = np.indices((size, size))
    hx, hy, hr = (v * sc for v in fr.head)
    # dip-dyed: everything that hangs below the crown, plus the ponytail and loose ends outside the head
    far = (np.hypot(xx - hx, yy - hy) > hr * 0.92) | (yy > hy + 0.22 * hr + 0.07 * hr * np.sin((xx - hx) / (0.11 * hr)))

    img = np.zeros((size, size, 3), np.uint8)
    alpha = np.zeros((size, size), np.uint8)
    draw_hoop(img, alpha, fr, False, sc, st)

    outline = cv2.dilate(person.astype(np.uint8), disk(st["out"] * sc)) > 0
    img[outline] = pal.INK
    alpha[outline] = 255
    fill = np.zeros((size, size, 3), np.uint8)
    tones = st["tones"]
    fill[lab == L_SKIN] = pal.SKIN_SH
    fill[(lab == L_SKIN) & (lit | (not tones))] = pal.SKIN
    fill[lab == L_TOP] = pal.TOP
    fill[lab == L_SKIRT] = pal.SKIRT_SH if tones else pal.SKIRT
    fill[(lab == L_SKIRT) & lit] = pal.SKIRT
    fill[lab == L_HAIR] = pal.HAIR
    if tones:
        fill[(lab == L_HAIR) & lit] = pal.HAIR_HI
    if pal.TIP is not None:
        fill[(lab == L_HAIR) & far] = pal.TIP_SH if tones else pal.TIP
        if tones:
            fill[(lab == L_HAIR) & far & lit] = pal.TIP
    img[person] = fill[person]

    if st["inner"] > 0:                                                 # ink where two regions meet
        edge = np.zeros((size, size), bool)
        edge[:-1] |= lab[:-1] != lab[1:]
        edge[:, :-1] |= lab[:, :-1] != lab[:, 1:]
        edge &= person & cv2.erode(person.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
        img[cv2.dilate(edge.astype(np.uint8), disk(st["inner"] * sc * 0.5)).astype(bool) & person] = pal.INK
    if st["face"]:                                                      # eyes and brows in ink, the mouth in teal
        feat = soften(fr.feat, size, 0.8 * sc) > 0.4
        n, lab_, stt, cen = cv2.connectedComponentsWithStats(feat.astype(np.uint8))
        keep = [i for i in range(1, n) if stt[i, 4] > 6]
        img[np.isin(lab_, keep)] = pal.INK
        low = [i for i in keep if cen[i, 1] > hy + 0.22 * hr and abs(cen[i, 0] - hx) < 0.7 * hr and stt[i, 4] > 30]
        if low:
            img[lab_ == max(low, key=lambda i: cen[i, 1])] = pal.LIP

    draw_hoop(img, alpha, fr, True, sc, st)
    rgba = Image.fromarray(np.dstack([img, alpha]), "RGBA")
    return rgba.convert("RGBa").reduce(st["ss"]).convert("RGBA")


# -------------------------------------------------------------------- stage 5: output
def bake(rgba: np.ndarray) -> np.ndarray:
    """Blend partial pixels onto DARK and make alpha 1-bit, for GIF."""
    a = rgba[..., 3:].astype(np.float32) / 255.0
    rgb = rgba[..., :3] * a + np.array(DARK, np.float32) * (1 - a)
    keep = a[..., 0] >= 0.42
    return np.dstack([np.where(keep[..., None], rgb, 0), keep * 255.0]).round().astype(np.uint8)


def encode_gif(frames: list[np.ndarray], out: Path, colours: int) -> int:
    opaque = np.concatenate([f[..., :3][f[..., 3] > 0] for f in frames])
    if len(opaque) > 4_000_000:
        opaque = opaque[:: len(opaque) // 4_000_000 + 1]
    side = int(np.ceil(np.sqrt(len(opaque))))
    pool = np.zeros((side * side, 3), np.uint8)
    pool[: len(opaque)] = opaque
    pool[len(opaque):] = opaque[: side * side - len(opaque)]
    pal = Image.fromarray(pool.reshape(side, side, 3), "RGB").quantize(colours, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
    table = np.array(pal.getpalette()[: colours * 3], np.uint8).reshape(-1, 3)
    palette = table.flatten().tolist() + [0] * (768 - table.size)
    tree = cKDTree(table.astype(np.float32))
    indexed = []
    for f in frames:
        idx = tree.query(f[..., :3].reshape(-1, 3).astype(np.float32))[1].reshape(f.shape[:2]).astype(np.uint8)
        idx[f[..., 3] == 0] = colours
        im = Image.fromarray(idx, "P")
        im.putpalette(palette)
        indexed.append(im)
    indexed[0].save(out, save_all=True, append_images=indexed[1:], duration=clip.FRAME_MS, loop=0, transparency=colours, disposal=2, optimize=False)
    gif = Image.open(out)
    if gif.n_frames != len(frames):
        raise SystemExit(f"{out.name}: wrote {gif.n_frames} frames, expected {len(frames)}")
    return out.stat().st_size


def write_gif(frames: list[np.ndarray], out: Path) -> None:
    """Use as many colours as fit under Twitch's 1 MB limit."""
    for colours in (255, 191, 127, 95, 63, 47, 31):
        size = encode_gif(frames, out, colours)
        if size <= GIF_MAX_BYTES:
            break
    h, w = frames[0].shape[:2]
    print(f"wrote {out.name} {w}x{h} {len(frames)} frames {colours} colours {size} bytes" + ("" if size <= GIF_MAX_BYTES else "  ** over 1 MB **"))


def write_webp(frames: list[Image.Image], out: Path) -> None:
    frames[0].save(out, save_all=True, append_images=frames[1:], duration=clip.FRAME_MS, loop=0, lossless=True, quality=100, method=6)
    print(f"wrote {out.name} {frames[0].width}x{frames[0].height} {len(frames)} frames {out.stat().st_size} bytes")


def on_bg(im: Image.Image, bg, scale: int = 1) -> Image.Image:
    base = Image.new("RGBA", im.size, tuple(bg) + (255,))
    base.alpha_composite(im)
    if scale != 1:
        base = base.resize((im.width * scale, im.height * scale), Image.NEAREST)
    return base.convert("RGB")


def sheet(rows: list[list[Image.Image]], bgs: list, out: Path, pad: int = 8) -> None:
    strips = []
    for tiles, bg in zip(rows, bgs):
        row = Image.new("RGB", (sum(t.width + pad for t in tiles) + pad, tiles[0].height + 2 * pad), bg)
        x = pad
        for t in tiles:
            row.paste(t, (x, pad))
            x += t.width + pad
        strips.append(row)
    im = Image.new("RGB", (max(r.width for r in strips), sum(r.height for r in strips)), DARK)
    y = 0
    for r in strips:
        im.paste(r, (0, y))
        y += r.height
    im.save(out)
    print(f"wrote {out.name} {im.size[0]}x{im.size[1]}")


def main() -> None:
    global clip, pal
    ap = argparse.ArgumentParser(description="Build a traced-cartoon hoop emote from a clip config.")
    ap.add_argument("clip", help="a config in clips/ by name, or a path to one")
    ap.add_argument("--out", type=Path, help="write here instead of the config's OUT_DIR")
    ap.add_argument("--sizes", type=int, nargs="*", default=[512, 112, 56, 28])
    ap.add_argument("--frames", type=int, nargs="*", help="only these frame numbers (1-based); writes try-<size>.png, no animations")
    args = ap.parse_args()
    clip = Clip(args.clip)
    unknown = [k for k in clip.PALETTE if k not in PALETTE]
    if unknown:
        raise SystemExit(f"{clip.path.name}: unknown PALETTE entries {', '.join(unknown)}")
    pal = SimpleNamespace(**{**PALETTE, **clip.PALETTE})
    clip.styles = {**STYLES, **clip.STYLES}
    missing = [s for s in args.sizes if s not in clip.styles]
    if missing:
        raise SystemExit(f"no style for size {missing}: add one to STYLES")
    out = args.out or clip.out_dir
    out.mkdir(parents=True, exist_ok=True)
    stage_regions(clip)
    NF, stem = clip.NF, clip.OUT_STEM

    which = [f - 1 for f in args.frames] if args.frames else list(range(NF))
    sets: dict[int, list[Image.Image]] = {}
    for size in args.sizes:
        sets[size] = [draw(k, size) for k in which]
        print(f"drew {len(which)} frames at {size}px", flush=True)

    light = (239, 239, 241)
    if args.frames:
        for size, frames in sets.items():
            scale = max(1, 224 // size) if size < 224 else 1
            cols = 10 if size < 224 else 6
            rows = [frames[i:i + cols] for i in range(0, len(frames), cols)]
            sheet([[on_bg(f, bg, scale) for f in r] for r in rows for bg in (DARK, light)], [bg for _ in rows for bg in (DARK, light)],
                  out / f"try-{size}.png", pad=0)
        return

    if 512 in sets:
        fdir = out / clip.FRAMES_DIR
        fdir.mkdir(exist_ok=True)
        for i, f in enumerate(sets[512]):
            f.save(fdir / f"frame-{i + 1:02d}.png")
    for size, frames in sets.items():
        name = stem if size == 512 else f"{stem}-{size}"
        write_gif([bake(np.array(f)) for f in frames], out / f"{name}.gif")
        write_webp(frames, out / f"{name}.webp")
    if all(s in sets for s in (512, 112, 56, 28)):
        picks = list(range(0, NF, 5))
        rows, bgs = [], []
        rows.append([on_bg(sets[512][i], DARK) for i in picks[::2][:6]]); bgs.append(DARK)
        for size, scale in ((112, 1), (56, 1), (28, 1)):
            for bg in (DARK, light):
                rows.append([on_bg(sets[size][i], bg, scale) for i in picks]); bgs.append(bg)
        rows.append([on_bg(sets[56][i], DARK, 4) for i in picks]); bgs.append(DARK)
        for bg in (DARK, light):
            rows.append([on_bg(sets[28][i], bg, 8) for i in picks]); bgs.append(bg)
        sheet(rows, bgs, out / f"{stem}-preview.png")


if __name__ == "__main__":
    main()
