"""Body keypoints with RTMPose-m (ONNX, CPU, ~50 ms a frame): where her head, shoulders and hips are.

The model file is models/rtmpose-m/end2end.onnx, from
https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/rtmpose-m_simcc-body7_pt-body7_420e-256x192-e48f03d0_20230504.zip
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

MODEL = Path(__file__).resolve().parent / "models" / "rtmpose-m" / "end2end.onnx"
NOSE, L_EYE, R_EYE, L_EAR, R_EAR, L_SHOULDER, R_SHOULDER, L_ELBOW, R_ELBOW, L_WRIST, R_WRIST, L_HIP, R_HIP = range(13)
IN_W, IN_H = 192, 256


class Pose:
    def __init__(self):
        import onnxruntime as ort
        if not MODEL.is_file():
            raise SystemExit(f"pose model missing: {MODEL} (see the top of pose.py for where it comes from)")
        self.sess = ort.InferenceSession(str(MODEL), providers=["CPUExecutionProvider"])
        self.inp = self.sess.get_inputs()[0].name

    def __call__(self, bgr: np.ndarray, box) -> tuple[np.ndarray, np.ndarray]:
        """17 COCO keypoints (x, y in image pixels) and their scores, for the person in box (x0, y0, x1, y1)."""
        x0, y0, x1, y1 = box
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        w, h = (x1 - x0) * 1.25, (y1 - y0) * 1.25
        if w > h * IN_W / IN_H:
            h = w * IN_H / IN_W
        else:
            w = h * IN_W / IN_H
        m = np.float32([[IN_W / w, 0, IN_W / 2 - cx * IN_W / w], [0, IN_H / h, IN_H / 2 - cy * IN_H / h]])
        img = cv2.warpAffine(bgr, m, (IN_W, IN_H), flags=cv2.INTER_LINEAR)[..., ::-1].astype(np.float32)
        img = (img - np.float32([123.675, 116.28, 103.53])) / np.float32([58.395, 57.12, 57.375])
        sx, sy = self.sess.run(None, {self.inp: img.transpose(2, 0, 1)[None]})
        px, py = sx[0].argmax(1) / 2.0, sy[0].argmax(1) / 2.0
        score = np.minimum(sx[0].max(1), sy[0].max(1))
        return np.c_[(px - m[0, 2]) / m[0, 0], (py - m[1, 2]) / m[1, 1]], score


def box_of(kp: np.ndarray, score: np.ndarray, shape, grow: float = 0.25, floor: float = 0.3):
    """A box around the keypoints the model is sure of, grown a little: where to look in the next frame."""
    good = kp[score > floor] if (score > floor).sum() >= 4 else kp
    x0, y0, x1, y1 = good[:, 0].min(), good[:, 1].min(), good[:, 0].max(), good[:, 1].max()
    gx, gy = grow * (x1 - x0), grow * (y1 - y0)
    return max(0.0, x0 - gx), max(0.0, y0 - gy), min(shape[1] - 1.0, x1 + gx), min(shape[0] - 1.0, y1 + gy)


def track(frames) -> np.ndarray:
    """Keypoints for a run of frames (BGR images), following her from one frame to the next: (n, 17, 3) of x, y, score.

    Needs no cut-out: the first frame is searched whole, each later one around where she was in the one before.
    """
    pose, out, box = Pose(), [], None
    for f in frames:
        if box is None:
            kp, sc = pose(f, (0, 0, f.shape[1] - 1, f.shape[0] - 1))
            box = box_of(kp, sc, f.shape)
        kp, sc = pose(f, box)
        kp, sc = pose(f, box_of(kp, sc, f.shape))
        box = box_of(kp, sc, f.shape)
        out.append(np.c_[kp, sc])
    return np.array(out)
