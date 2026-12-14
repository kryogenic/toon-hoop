"""Unit tests for config loading, ORT provider selection, framing, and matte cleanup."""

from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from emote_cutout.cli import build_parser, config_from_args
from emote_cutout.config import load_clip_config, parse_overlay_box, parse_sizes
from emote_cutout.cutout import (
    decontaminate_edges,
    heal_overlay_box,
    normalize_alpha,
    remove_specks,
    render_premultiplied_sizes,
)
from emote_cutout.extract import frame_filter, list_sorted_images, select_ort_providers
from emote_cutout.framing import build_framing_plan, periodic_gaussian_smooth


class ConfigTests(unittest.TestCase):
    def test_parse_sizes_variants(self) -> None:
        self.assertEqual(parse_sizes(["512", "112", "56", "28"]), (512, 112, 56, 28))
        self.assertEqual(parse_sizes(["512,112,56,28", "56"]), (512, 112, 56, 28))
        with self.assertRaises(ValueError):
            parse_sizes(["2"])

    def test_parse_overlay_box(self) -> None:
        self.assertEqual(parse_overlay_box("10, 20, 100, 80"), (10, 20, 100, 80))
        with self.assertRaises(ValueError):
            parse_overlay_box("10,20,5,80")

    def test_load_clip_config_and_cli_override(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            vid = root / "sample.mp4"
            vid.write_bytes(b"")
            cfg_py = root / "sample_clip.py"
            cfg_py.write_text(
                "\n".join(
                    [
                        'VIDEO = "sample.mp4"',
                        "CLIP_START = 3.5",
                        "FRAME_STEP = 2",
                        "NF = 24",
                        "FRAME_MS = 80",
                        "VIEW = 800",
                        "VIEW_X0 = 120.0",
                        "VIEW_Y0 = -40.0",
                        "VIEW_DRIFT = 16.0",
                        'OUT_DIR = "./custom_out"',
                        'OUT_STEM = "demo-emote"',
                        'MATTE_MODEL = "birefnet-general"',
                        "MATTE_CROP = (100.0, 20.0, 900)",
                        "HEADS = {0: (500.0, 300.0, 40.0), 23: (540.0, 300.0, 40.0)}",
                    ]
                ),
                encoding="utf-8",
            )
            loaded = load_clip_config(cfg_py)
            self.assertEqual(loaded["video"], vid.resolve())
            self.assertEqual(loaded["start"], 3.5)
            self.assertEqual(loaded["step"], 2)
            self.assertEqual(loaded["frames"], 24)
            self.assertEqual(loaded["view"], 800)
            self.assertEqual(loaded["name"], "demo-emote")
            self.assertEqual(loaded["matte_crop"], (100.0, 20.0, 900))
            self.assertIn(0, loaded["heads"])

            args = build_parser().parse_args([str(cfg_py), "--name", "override-name", "--no-small-zoom"])
            cfg = config_from_args(args)
            self.assertEqual(cfg.resolved_stem(), "override-name")
            self.assertFalse(cfg.small_zoom)
            self.assertEqual(cfg.view, 800)


class ExtractHelpersTests(unittest.TestCase):
    def test_select_ort_providers(self) -> None:
        avail = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        self.assertEqual(select_ort_providers("auto", avail), ["CUDAExecutionProvider", "CPUExecutionProvider"])
        self.assertEqual(select_ort_providers("cpu", avail), ["CPUExecutionProvider"])
        self.assertEqual(select_ort_providers("coreml", avail), ["CPUExecutionProvider"])

        mac_avail = ["CoreMLExecutionProvider", "CPUExecutionProvider"]
        self.assertEqual(select_ort_providers("auto", mac_avail), ["CoreMLExecutionProvider", "CPUExecutionProvider"])

        win_avail = ["DmlExecutionProvider", "CPUExecutionProvider"]
        self.assertEqual(select_ort_providers("dml", win_avail), ["DmlExecutionProvider", "CPUExecutionProvider"])

    def test_list_sorted_images_natural_order(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            for name in ("f10.png", "f2.png", "f1.png", "notes.txt"):
                (d / name).write_bytes(b"x")
            got = [p.name for p in list_sorted_images(d)]
            self.assertEqual(got, ["f1.png", "f2.png", "f10.png"])

    def test_frame_filter(self) -> None:
        self.assertEqual(frame_filter(2), r"select=not(mod(n\,2))")
        self.assertEqual(
            frame_filter(3, zoom=(10, 20, 100, 100), size=(320, 240)),
            r"select=not(mod(n\,3)),crop=100:100:10:20,scale=320:240:flags=lanczos",
        )


class FramingTests(unittest.TestCase):
    def test_auto_framing_and_explicit_y0_default(self) -> None:
        bboxes = [(100, 50, 300, 250), (110, 60, 320, 260)]
        cxs = [200.0, 215.0]
        auto_plan = build_framing_plan(640, 360, 2, bboxes, cxs, pad=0.10)
        # Union bbox is 220x210, padded by 10% each side -> 220 * 1.2 = 264
        self.assertEqual(auto_plan.view, 264)
        self.assertAlmostEqual(auto_plan.view_x0, 210.0 - 132.0, places=3)
        self.assertAlmostEqual(auto_plan.view_y0, 155.0 - 132.0, places=3)

        explicit_plan = build_framing_plan(
            640, 360, 2, bboxes, cxs, view=400, view_x0=100.0, view_y0=None, view_drift=20.0
        )
        # Default y0 with explicit --view is frame_h - view = 360 - 400 = -40
        self.assertEqual(explicit_plan.view_y0, -40.0)
        self.assertEqual(explicit_plan.view_origin(0), (100.0, -40.0))
        self.assertEqual(explicit_plan.view_origin(1), (110.0, -40.0))

    def test_periodic_gaussian_and_small_zoom(self) -> None:
        self.assertEqual(len(periodic_gaussian_smooth(np.array([12.0]))), 1)
        curve = periodic_gaussian_smooth(np.array([10.0, 20.0, 30.0, 20.0]))
        self.assertEqual(len(curve), 4)

        plan = build_framing_plan(
            1920,
            1080,
            10,
            [(400, 200, 900, 1000)] * 10,
            [650.0] * 10,
            view=1400,
            view_x0=0.0,
            view_y0=-320.0,
            small_zoom=True,
        )
        self.assertEqual(plan.zoom_window_for_size(0, 512), (0.0, 0.0, 1400.0))
        zx0_56, _, v_56 = plan.zoom_window_for_size(0, 56)
        self.assertAlmostEqual(v_56, 1400.0 / 1.08, places=3)
        zx0_28, _, v_28 = plan.zoom_window_for_size(0, 28)
        self.assertAlmostEqual(v_28, 1400.0 / 1.20, places=3)
        self.assertGreater(zx0_28, 0.0)
        self.assertGreater(zx0_56, 0.0)


class CutoutCleanupTests(unittest.TestCase):
    def test_normalize_and_remove_specks_preserves_border_split_prop(self) -> None:
        m = np.zeros((200, 200), dtype=np.uint8)
        m[2:5, 2:5] = 4  # faint tail -> 0.0
        m[40:140, 40:120] = 250  # main subject (8000 px) -> 1.0
        m[10:15, 10:15] = 255  # tiny background speck (25 px < 350)
        m[160:190, 160:185] = 255  # border-split prop (750 px >= 350)

        a = normalize_alpha(m)
        self.assertEqual(float(a[3, 3]), 0.0)
        self.assertEqual(float(a[80, 80]), 1.0)

        cleaned = remove_specks(a, min_speck_area=350)
        self.assertEqual(float(cleaned[12, 12]), 0.0)
        self.assertGreater(float(cleaned[80, 80]), 0.99)
        self.assertGreater(float(cleaned[175, 175]), 0.99)

    def test_heal_overlay_box(self) -> None:
        rgb = np.zeros((100, 140, 3), dtype=np.uint8)
        m = np.zeros((100, 140), dtype=np.uint8)
        # Warm skin/prop region behind overlay box (20,20,100,70)
        rgb[15:80, 15:110] = (210, 150, 110)
        m[15:80, 15:110] = 255
        # Dark/blueish overlay text stripe inside box
        rgb[40:48, 35:85] = (30, 40, 180)
        m[40:48, 35:85] = 40

        heal_overlay_box(rgb, m, (20, 20, 100, 70))
        # Healed matte and color should match surrounding warm subject
        self.assertGreater(int(m[44, 60]), 200)
        self.assertGreater(int(rgb[44, 60, 0]), 150)

    def test_decontaminate_edges_and_premultiplied_padding(self) -> None:
        fh, fw = 120, 120
        rgb = np.zeros((fh, fw, 3), dtype=np.float32)
        alpha = np.zeros((fh, fw), dtype=np.float32)
        # Bright blue background everywhere outside
        rgb[:, :] = (10.0, 20.0, 230.0)
        # Solid warm red subject interior
        rgb[35:85, 35:85] = (230.0, 70.0, 40.0)
        alpha[35:85, 35:85] = 1.0
        # Semi-transparent edge ring contaminated with blue background
        alpha[34, 35:85] = 0.5
        rgb[34, 35:85] = 0.5 * np.array([230.0, 70.0, 40.0]) + 0.5 * np.array([10.0, 20.0, 230.0])

        clean = decontaminate_edges(rgb, alpha)
        # Red channel should be recovered up, blue channel suppressed
        self.assertGreater(float(clean[34, 60, 0]), float(rgb[34, 60, 0]) + 40.0)
        self.assertLess(float(clean[34, 60, 2]), float(rgb[34, 60, 2]) - 40.0)

        # Render with view extending outside top edge (y0 = -40) -> transparent border must be pure (0,0,0,0)
        plan = build_framing_plan(
            fw, fh, 1, [(35, 35, 85, 85)], [60.0], view=140, view_x0=-10.0, view_y0=-40.0, small_zoom=False
        )
        rendered = render_premultiplied_sizes(clean, alpha, plan, 0, (56,))
        rgba = rendered[56]
        self.assertEqual(rgba.shape, (56, 56, 4))
        self.assertTrue(np.all(rgba[0, :, :] == 0))


if __name__ == "__main__":
    unittest.main()
