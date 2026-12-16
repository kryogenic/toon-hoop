"""Smart subject auto-framing, explicit square view framing, and small-emote zoom tracking."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class FramingPlan:
    """Resolved framing geometry and per-frame small-emote zoom tracking curve."""

    frame_w: int
    frame_h: int
    nf: int
    view: int
    view_x0: float
    view_y0: float
    view_drift: float
    small_zoom: bool
    zoom_cx_curve: np.ndarray  # length nf, subject horizontal offset within view

    def view_origin(self, k: int) -> tuple[float, float]:
        """Top-left (x0, y0) of the square view box on frame k."""
        x0 = self.view_x0 + self.view_drift * float(k) / float(max(self.nf, 1))
        return float(x0), float(self.view_y0)

    def zoom_window_for_size(self, k: int, px: int) -> tuple[float, float, float]:
        """Compute (zx0, zy0, v_sub) sub-window within the square view for output size px."""
        v_full = float(self.view)
        if not self.small_zoom:
            return 0.0, 0.0, v_full

        if px <= 32:
            zoom = 1.20 if v_full >= 1360.0 else 1.12
        elif px <= 60 and v_full >= 1360.0:
            zoom = 1.08
        else:
            zoom = 1.0

        if zoom <= 1.001:
            return 0.0, 0.0, v_full

        v_sub = v_full / zoom
        track = 0.45
        cx_subj = float(self.zoom_cx_curve[k % self.nf])
        cx_focus = (1.0 - track) * (0.5 * v_full) + track * cx_subj
        zx0 = cx_focus - 0.5 * v_sub
        y_bias = 0.90 if self.view_y0 < -20.0 else 0.55
        zy0 = (v_full - v_sub) * y_bias
        return float(zx0), float(zy0), float(v_sub)


def periodic_gaussian_smooth(raw: np.ndarray) -> np.ndarray:
    """Apply periodic wrap-padded Gaussian smoothing matching clip-loop centroid tracking."""
    nf = len(raw)
    if nf <= 1:
        return raw.astype(np.float64, copy=True)
    rad = min(24, max(1, nf // 2))
    sig = max(2.0, min(10.0, nf / 12.0))
    gx = np.arange(-rad, rad + 1, dtype=np.float64)
    gw = np.exp(-0.5 * (gx / sig) ** 2)
    gw /= gw.sum()
    return np.convolve(np.pad(raw.astype(np.float64), (rad, rad), mode="wrap"), gw, mode="valid")


def _head_x_at(heads: dict[int, tuple[float, float, float]], k: int) -> float:
    ks = sorted(heads)
    return float(np.interp(k, ks, [heads[j][0] for j in ks]))


def build_framing_plan(
    frame_w: int,
    frame_h: int,
    nf: int,
    bboxes: list[tuple[int, int, int, int] | None],
    centroids_x: list[float | None],
    view: int | None = None,
    view_x0: float | None = None,
    view_y0: float | None = None,
    view_drift: float = 0.0,
    pad: float = 0.08,
    small_zoom: bool = True,
    heads: dict[int, tuple[float, float, float]] | None = None,
    extra_pad_ratio: float = 0.0,
) -> FramingPlan:
    """Resolve view box (explicit or auto-framed from matte bboxes) and Gaussian tracking curve."""
    valid_boxes = [b for b in bboxes if b is not None]

    if valid_boxes:
        ux0 = min(b[0] for b in valid_boxes)
        uy0 = min(b[1] for b in valid_boxes)
        ux1 = max(b[2] for b in valid_boxes)
        uy1 = max(b[3] for b in valid_boxes)
        subj_cx = 0.5 * (ux0 + ux1)
        subj_cy = 0.5 * (uy0 + uy1)
        bw = max(1, ux1 - ux0)
        bh = max(1, uy1 - uy0)
    else:
        subj_cx = 0.5 * frame_w
        subj_cy = 0.5 * frame_h
        bw = frame_w
        bh = frame_h

    if view is None:
        eff_pad = max(0.0, float(pad)) + max(0.0, float(extra_pad_ratio))
        side = max(64, int(round(max(bw, bh) * (1.0 + 2.0 * eff_pad))))
        resolved_view = side
        resolved_x0 = float(view_x0) if view_x0 is not None else float(subj_cx - 0.5 * resolved_view)
        resolved_y0 = float(view_y0) if view_y0 is not None else float(subj_cy - 0.5 * resolved_view)
    else:
        resolved_view = max(16, int(view))
        resolved_x0 = float(view_x0) if view_x0 is not None else float(subj_cx - 0.5 * resolved_view)
        resolved_y0 = float(view_y0) if view_y0 is not None else float(frame_h - resolved_view)

    raw_cx = np.empty(nf, dtype=np.float64)
    for k in range(nf):
        origin_x = resolved_x0 + view_drift * float(k) / float(max(nf, 1))
        if heads:
            cx_world = _head_x_at(heads, k)
        elif centroids_x[k] is not None:
            cx_world = float(centroids_x[k])  # type: ignore[arg-type]
        else:
            cx_world = subj_cx
        raw_cx[k] = cx_world - origin_x

    curve = periodic_gaussian_smooth(raw_cx)

    return FramingPlan(
        frame_w=frame_w,
        frame_h=frame_h,
        nf=nf,
        view=resolved_view,
        view_x0=resolved_x0,
        view_y0=resolved_y0,
        view_drift=float(view_drift),
        small_zoom=bool(small_zoom),
        zoom_cx_curve=curve,
    )
