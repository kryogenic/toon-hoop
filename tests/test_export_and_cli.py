"""End-to-end CLI and export pipeline tests using synthetic ffmpeg videos and cached mattes."""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from emote_cutout.cli import main as cli_main
from emote_cutout.config import CutoutConfig
from emote_cutout.cutout import run_pipeline


class _FakeMatteSession:
    """Fast deterministic matte session returning a mask matching the bright synthetic subject."""

    def predict(self, img: Image.Image) -> list[Image.Image]:
        arr = np.asarray(img.convert("RGB"))
        # Background in synthetic clip is dark (<= 45), foreground shape is bright warm orange/gold
        fg = (arr[..., 0].astype(np.int16) > 120).astype(np.uint8) * 255
        mask = cv2.GaussianBlur(fg, (5, 5), 1.0)
        return [Image.fromarray(mask, mode="L")]


def _make_synthetic_video(out_mp4: Path, frames: int = 12, width: int = 320, height: int = 240, fps: int = 25) -> None:
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise unittest.SkipTest("ffmpeg not installed")
    raw_frames = []
    for k in range(frames):
        canvas = np.full((height, width, 3), (18, 26, 42), dtype=np.uint8)
        cx = int(120 + 60 * np.sin(2.0 * np.pi * k / frames))
        cy = 120
        # Main subject circle + secondary prop circle
        cv2.circle(canvas, (cx, cy), 46, (235, 130, 50), -1, lineType=cv2.LINE_AA)
        cv2.circle(canvas, (cx + 48, cy - 35), 16, (230, 210, 70), -1, lineType=cv2.LINE_AA)
        raw_frames.append(canvas.tobytes())

    subprocess.run(
        [
            ffmpeg,
            "-v", "error",
            "-y",
            "-f", "rawvideo",
            "-pix_fmt", "rgb24",
            "-s", f"{width}x{height}",
            "-r", str(fps),
            "-i", "-",
            "-c:v", "libx264",
            "-pix_fmt", "yuv420p",
            str(out_mp4),
        ],
        input=b"".join(raw_frames),
        check=True,
    )


class EndToEndPipelineTests(unittest.TestCase):
    def test_video_pipeline_with_mock_matte_and_stamp_cache(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            vid = root / "synthetic.mp4"
            _make_synthetic_video(vid, frames=12, width=320, height=240, fps=25)

            out_dir = root / "out"
            work_dir = root / "work"
            cfg = CutoutConfig(
                video=vid,
                start=0.0,
                duration=0.48,
                step=1,
                out_dir=out_dir,
                name="dance",
                work_dir=work_dir,
                sizes=(512, 112, 56, 28),
                workers=2,
                assist="off",
            )

            res1 = run_pipeline(cfg, session_factory=_FakeMatteSession)
            self.assertEqual(res1.nf, 12)
            self.assertTrue((work_dir / "frames" / "stamp.json").is_file())
            self.assertTrue((work_dir / "pm" / "stamp.json").is_file())

            # Check WebP outputs
            for stem in ("dance", "dance-112", "dance-56", "dance-28"):
                wp = out_dir / f"{stem}.webp"
                self.assertTrue(wp.is_file(), f"missing {wp}")
                with Image.open(wp) as im:
                    self.assertEqual(im.n_frames, 12)
                    self.assertEqual(im.mode, "RGBA")

            # Check GIF outputs & Twitch <1MB constraint
            for stem, sz in (("dance", 512), ("dance-112", 112), ("dance-56", 56), ("dance-28", 28)):
                gp = out_dir / f"{stem}.gif"
                self.assertTrue(gp.is_file(), f"missing {gp}")
                if sz <= 112:
                    self.assertLessEqual(gp.stat().st_size, 1_000_000)
                with Image.open(gp) as gim:
                    self.assertEqual(gim.n_frames, 12)
                    rgba = np.asarray(gim.convert("RGBA"))
                    # Corner pixels must be transparent
                    self.assertEqual(int(rgba[0, 0, 3]), 0)

            # Check PNG frame sequence and preview sheet
            pngs = sorted((out_dir / "dance-frames").glob("frame-*.png"))
            self.assertEqual(len(pngs), 12)
            self.assertTrue((out_dir / "dance-preview.png").is_file())

            # Stamp cache hit check: modifying nothing should keep frame & matte mtimes unchanged
            frame0 = work_dir / "frames" / "f0001.png"
            matte0 = work_dir / "pm" / "m000.png"
            mtime_f = frame0.stat().st_mtime_ns
            mtime_m = matte0.stat().st_mtime_ns

            calls = {"n": 0}

            def _fail_if_called() -> _FakeMatteSession:
                calls["n"] += 1
                return _FakeMatteSession()

            res2 = run_pipeline(cfg, session_factory=_fail_if_called)
            self.assertEqual(calls["n"], 0)
            self.assertEqual(frame0.stat().st_mtime_ns, mtime_f)
            self.assertEqual(matte0.stat().st_mtime_ns, mtime_m)
            self.assertEqual(res2.nf, 12)

            # Also verify cached-matte CLI mode (--frames-dir + --mattes-dir) and .py clip config mode
            cli_out = root / "cli_out"
            rc = cli_main(
                [
                    "--frames-dir", str(work_dir / "frames"),
                    "--mattes-dir", str(work_dir / "pm"),
                    "--out", str(cli_out),
                    "--name", "cached",
                    "--sizes", "112", "56", "28",
                    "--no-assist",
                    "--workers", "1",
                ]
            )
            self.assertEqual(rc, 0)
            self.assertTrue((cli_out / "cached.webp").is_file())
            self.assertTrue((cli_out / "cached-56.gif").is_file())
            self.assertTrue((cli_out / "cached-28.gif").is_file())
            self.assertTrue((cli_out / "cached-preview.png").is_file())

            # .py clip config mode referencing pre-extracted mattes via CLI override
            clip_py = root / "clip_demo.py"
            clip_py.write_text(
                "\n".join(
                    [
                        f'VIDEO = "{vid.name}"',
                        "CLIP_START = 0.0",
                        "FRAME_STEP = 1",
                        "NF = 8",
                        "FRAME_MS = 60",
                        "VIEW = 220",
                        "VIEW_X0 = 50",
                        "VIEW_Y0 = 10",
                        f'OUT_DIR = {json.dumps(str(root / "py_out"))}',
                        'OUT_STEM = "pydemo"',
                    ]
                ),
                encoding="utf-8",
            )
            rc_py = cli_main(
                [
                    str(clip_py),
                    "--mattes-dir", str(work_dir / "pm"),
                    "--sizes", "512", "56",
                    "--no-png-frames",
                    "--no-assist",
                    "--workers", "1",
                ]
            )
            self.assertEqual(rc_py, 0)
            self.assertTrue((root / "py_out" / "pydemo.webp").is_file())
            self.assertTrue((root / "py_out" / "pydemo-56.gif").is_file())
            self.assertFalse((root / "py_out" / "pydemo-frames").exists())

    def test_module_cli_help(self) -> None:
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = ""
        env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1] / "src")
        proc = subprocess.run(
            [sys.executable, "-m", "emote_cutout", "--help"],
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertIn("--erase-overlay", proc.stdout)
        self.assertIn("--matte-onnx", proc.stdout)


if __name__ == "__main__":
    unittest.main()
