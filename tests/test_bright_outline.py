"""Unit and ONNX smoke tests for bright background outline refinement, fallback fade, and fading border."""

from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from emote_cutout.cli import build_parser, config_from_args
from emote_cutout.config import load_clip_config, parse_rgb_color
from emote_cutout.models import VITMATTE_MODEL_NAME, default_models_dir, resolve_refine_model, verify_refine_model
from emote_cutout.refine import (
    VITMATTE_DIVISIBILITY,
    apply_bright_outline_fade,
    apply_fading_border,
    build_hair_bright_trimap,
    fade_bright_outline_fallback,
    pack_vitmatte_input,
    refine_alpha_with_vitmatte_session,
)


def _synthetic_hair_shoulder_scene() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build a synthetic 320x320 scene with dark hair extending to shoulders and a trapped bright cyan pocket."""
    fh, fw = 320, 320
    bg_color = np.array([150, 235, 245], dtype=np.uint8)  # bright cyan backdrop
    rgb = np.broadcast_to(bg_color, (fh, fw, 3)).copy()
    alpha = np.zeros((fh, fw), dtype=np.float32)
    dancer_lab = np.zeros((fh, fw), dtype=np.uint8)
    seg_u8 = np.zeros((fh, fw), dtype=np.uint8)

    # Dark torso / shoulders
    rgb[185:300, 95:225] = (32, 28, 36)
    alpha[185:300, 95:225] = 1.0
    dancer_lab[185:300, 95:225] = 1

    # Face / skin oval
    cv2.ellipse(rgb, (160, 128), (34, 42), 0, 0, 360, (190, 148, 128), -1)
    cv2.ellipse(alpha, (160, 128), (34, 42), 0, 0, 360, 1.0, -1)
    cv2.ellipse(dancer_lab, (160, 128), (34, 42), 0, 0, 360, 4, -1)

    # Dark hair envelope draping down toward both shoulders
    hair_poly = np.array(
        [[112, 85], [208, 85], [224, 185], [195, 185], [190, 130], [130, 130], [125, 185], [96, 185]],
        dtype=np.int32,
    )
    cv2.fillPoly(rgb, [hair_poly], (24, 22, 28))
    cv2.fillPoly(alpha, [hair_poly], 1.0)
    cv2.fillPoly(dancer_lab, [hair_poly], 3)

    # Trapped bright cyan background pocket right between right hair edge and shoulder (alpha erroneously 1.0!)
    rgb[135:185, 200:222] = bg_color
    alpha[135:185, 200:222] = 1.0
    # Plus a bright cyan 2px halo outline around the top of the hair (also at alpha=1.0)
    rgb[82:85, 112:208] = (130, 220, 232)
    alpha[82:85, 112:208] = 1.0

    # Bright LED hoop arc off to the left (must stay protected in full mode!)
    cv2.line(rgb, (40, 210), (96, 210), (70, 245, 235), 8)
    cv2.line(alpha, (40, 210), (96, 210), 1.0, 8)
    cv2.line(seg_u8, (40, 210), (96, 210), 255, 8)

    return rgb, alpha, dancer_lab, seg_u8


class BrightOutlineConfigTests(unittest.TestCase):
    def test_parse_rgb_color_variants(self) -> None:
        self.assertEqual(parse_rgb_color("#ffffff"), (255, 255, 255))
        self.assertEqual(parse_rgb_color("#0f8"), (0, 255, 136))
        self.assertEqual(parse_rgb_color("245, 240, 230"), (245, 240, 230))
        self.assertEqual(parse_rgb_color((10, 20, 30)), (10, 20, 30))
        with self.assertRaises(ValueError):
            parse_rgb_color("#12345")
        with self.assertRaises(ValueError):
            parse_rgb_color("300,0,0")

    def test_cli_flags_defaults_and_clip_config(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            fdir = root / "frames"
            fdir.mkdir()
            (fdir / "f0001.png").write_bytes(b"x")

            # Enabled by default in cutout mode
            cfg_def = config_from_args(build_parser().parse_args(["--frames-dir", str(fdir)]))
            self.assertEqual(cfg_def.outline, "cutout")
            self.assertEqual(cfg_def.matting_model, "auto")
            self.assertAlmostEqual(cfg_def.outline_fade, 1.0)

            # --no-bright-outline disables it
            cfg_off = config_from_args(build_parser().parse_args(["--frames-dir", str(fdir), "--no-bright-outline"]))
            self.assertEqual(cfg_off.outline, "off")

            # Border mode with tuned flags
            cfg_b = config_from_args(
                build_parser().parse_args(
                    [
                        "--frames-dir", str(fdir),
                        "--bright-outline", "border",
                        "--border-width", "4.5",
                        "--border-fade", "0.6",
                        "--border-color", "#ffeecc",
                        "--border-opacity", "0.9",
                        "--refine-model", "fallback",
                    ]
                )
            )
            self.assertEqual(cfg_b.outline, "border")
            self.assertAlmostEqual(cfg_b.border_width, 4.5)
            self.assertAlmostEqual(cfg_b.border_fade, 0.6)
            self.assertEqual(cfg_b.border_color, (255, 238, 204))
            self.assertAlmostEqual(cfg_b.border_opacity, 0.9)
            self.assertEqual(cfg_b.matting_model, "fallback")

            # Invalid border fade rejected
            with self.assertRaises(ValueError):
                config_from_args(build_parser().parse_args(["--frames-dir", str(fdir), "--border-fade", "1.5"]))

            # Clip config .py overrides
            cfg_py = root / "clip.py"
            cfg_py.write_text(
                '\n'.join(
                    [
                        'BRIGHT_OUTLINE = "border"',
                        "BRIGHT_OUTLINE_FADE = 0.8",
                        "BORDER_WIDTH = 5.0",
                        "BORDER_FADE = 0.5",
                        'BORDER_COLOR = "#ffffff"',
                        "BORDER_OPACITY = 0.75",
                    ]
                ),
                encoding="utf-8",
            )
            loaded = load_clip_config(cfg_py)
            self.assertEqual(loaded["outline"], "border")
            self.assertAlmostEqual(loaded["outline_fade"], 0.8)
            self.assertEqual(loaded["border_color"], (255, 255, 255))
            self.assertAlmostEqual(loaded["border_width"], 5.0)

    def test_resolve_refine_model_modes(self) -> None:
        self.assertIsNone(resolve_refine_model(mode="off"))
        self.assertIsNone(resolve_refine_model(mode="fallback"))
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # Offline bad URL -> auto falls back to None, vitmatte raises
            self.assertIsNone(
                resolve_refine_model(
                    mode="auto",
                    models_dir=root / "empty",
                    url="file:///nonexistent/vitmatte.onnx",
                )
            )
            with self.assertRaises(Exception):
                resolve_refine_model(
                    mode="vitmatte",
                    models_dir=root / "empty",
                    url="file:///nonexistent/vitmatte.onnx",
                )
            # Custom local file path succeeds directly
            fake_onnx = root / "custom.onnx"
            fake_onnx.write_bytes(b"fake")
            self.assertEqual(resolve_refine_model(mode="vitmatte", refine_onnx=fake_onnx), fake_onnx.resolve())
            self.assertFalse(verify_refine_model(fake_onnx))


class BrightOutlineAlgorithmTests(unittest.TestCase):
    def test_trimap_marks_hair_shoulder_pocket_unknown_and_protects_core_and_hoop(self) -> None:
        rgb, alpha, dancer_lab, seg_u8 = _synthetic_hair_shoulder_scene()
        trimap, unknown, protected = build_hair_bright_trimap(
            rgb_u8=rgb,
            alpha_f=alpha,
            dancer_lab=dancer_lab,
            seg_u8=seg_u8,
            cutout_mode="full",
        )
        # Trapped bright cyan pocket between hair & shoulder must be marked unknown (0.5)
        self.assertTrue(bool(unknown[160, 212]))
        self.assertAlmostEqual(float(trimap[160, 212]), 0.5)
        # Deep face & torso core must stay protected definite foreground (1.0)
        self.assertTrue(bool(protected[128, 160]))
        self.assertAlmostEqual(float(trimap[128, 160]), 1.0)
        self.assertTrue(bool(protected[245, 160]))
        # LED hoop arc must remain protected in full mode
        self.assertTrue(bool(protected[210, 65]))
        self.assertAlmostEqual(float(trimap[210, 65]), 1.0)
        # Far exterior background must be 0.0
        self.assertAlmostEqual(float(trimap[20, 20]), 0.0)

    def test_fallback_and_bright_outline_fade_carve_pocket_and_calm_rim(self) -> None:
        rgb, alpha, dancer_lab, seg_u8 = _synthetic_hair_shoulder_scene()
        a_fb = fade_bright_outline_fallback(
            rgb_f32=rgb.astype(np.float32),
            alpha_f=alpha,
            strength=1.0,
            dancer_lab=dancer_lab,
            seg_u8=seg_u8,
            cutout_mode="full",
        )
        # Trapped bright pocket near outer edge must be strongly suppressed
        self.assertLess(float(a_fb[160, 218]), 0.45)
        # Dark hair interior, face, torso, and LED hoop must remain intact
        self.assertGreater(float(a_fb[110, 120]), 0.95)
        self.assertGreater(float(a_fb[128, 160]), 0.99)
        self.assertGreater(float(a_fb[210, 65]), 0.99)

        # Rim calming + bright-outline fade on high-alpha cyan rim at top of hair
        out_rgb, out_a = apply_bright_outline_fade(
            rgb_f32=rgb.astype(np.float32),
            alpha_f=alpha,
            strength=1.0,
            seg_u8=seg_u8,
            cutout_mode="full",
        )
        # Cyan top rim luminance must drop sharply and alpha must fade
        orig_luma = float(rgb[83, 160].mean())
        new_luma = float(out_rgb[83, 160].mean())
        self.assertLess(new_luma, orig_luma - 50.0)
        self.assertLess(float(out_a[83, 160]), 0.85)
        # Interior face pixel untouched
        np.testing.assert_allclose(out_rgb[128, 160], rgb[128, 160].astype(np.float32), atol=1e-4)
        # LED hoop pixel untouched
        np.testing.assert_allclose(out_rgb[210, 65], rgb[210, 65].astype(np.float32), atol=1e-4)

    def test_apply_fading_border_monotonic_and_preserves_interior(self) -> None:
        fh, fw = 200, 200
        rgb = np.zeros((fh, fw, 3), dtype=np.float32)
        alpha = np.zeros((fh, fw), dtype=np.float32)
        rgb[70:130, 70:130] = (40.0, 30.0, 50.0)
        alpha[70:130, 70:130] = 1.0

        # view_size=512 -> width_px=10.0 maps to 10 source px
        b_rgb, b_a = apply_fading_border(
            rgb_f32=rgb,
            alpha_f=alpha,
            view_size=512,
            width_px=10.0,
            fade=0.8,
            color=(250, 240, 230),
            opacity=0.9,
        )
        # Interior completely unchanged
        np.testing.assert_allclose(b_rgb[100, 100], (40.0, 30.0, 50.0), atol=1e-4)
        self.assertAlmostEqual(float(b_a[100, 100]), 1.0)
        # Border fades monotonically outward from row 69 -> 65 -> 61 -> 55
        self.assertGreater(float(b_a[69, 100]), 0.80)
        self.assertGreater(float(b_a[69, 100]), float(b_a[65, 100]))
        self.assertGreater(float(b_a[65, 100]), float(b_a[61, 100]))
        self.assertEqual(float(b_a[55, 100]), 0.0)
        # Border RGB matches requested border color outside subject
        np.testing.assert_allclose(b_rgb[68, 100], (250.0, 240.0, 230.0), atol=1.0)

        # Crisp border (fade=0.0) keeps full opacity right up to width
        _, crisp_a = apply_fading_border(
            rgb_f32=rgb,
            alpha_f=alpha,
            view_size=512,
            width_px=8.0,
            fade=0.0,
            color=(255, 255, 255),
            opacity=1.0,
        )
        self.assertGreater(float(crisp_a[64, 100]), 0.95)
        self.assertEqual(float(crisp_a[58, 100]), 0.0)

    def test_pack_vitmatte_input_divisibility(self) -> None:
        rgb = np.full((100, 130, 3), 255, dtype=np.uint8)
        tri = np.full((100, 130), 0.5, dtype=np.float32)
        tensor, h, w = pack_vitmatte_input(rgb, tri)
        self.assertEqual((h, w), (100, 130))
        self.assertEqual(tensor.shape[0], 1)
        self.assertEqual(tensor.shape[1], 4)
        self.assertEqual(tensor.shape[2] % VITMATTE_DIVISIBILITY, 0)
        self.assertEqual(tensor.shape[3] % VITMATTE_DIVISIBILITY, 0)
        self.assertAlmostEqual(float(tensor[0, 0, 0, 0]), 1.0, places=5)
        self.assertAlmostEqual(float(tensor[0, 3, 0, 0]), 0.5, places=5)
        # Padded region is zero
        self.assertEqual(float(tensor[0, 3, 105, 135]), 0.0)


class RealViTMatteSmokeTest(unittest.TestCase):
    def test_real_vitmatte_onnx_refines_synthetic_pocket(self) -> None:
        from emote_cutout.models import default_matting_models_dir

        candidates = [
            default_matting_models_dir() / VITMATTE_MODEL_NAME,
            default_models_dir() / VITMATTE_MODEL_NAME,
            default_models_dir().parent / "v1" / VITMATTE_MODEL_NAME,
        ]
        model_path = next((p for p in candidates if verify_refine_model(p)), None)
        if model_path is None:
            self.skipTest(f"ViTMatte ONNX model not cached in {candidates}")

        import onnxruntime as ort

        sess = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
        rgb, alpha, dancer_lab, seg_u8 = _synthetic_hair_shoulder_scene()
        refined = refine_alpha_with_vitmatte_session(
            sess=sess,
            rgb_u8=rgb,
            alpha_f=alpha,
            dancer_lab=dancer_lab,
            seg_u8=seg_u8,
            cutout_mode="full",
        )
        self.assertEqual(refined.shape, alpha.shape)
        # Trapped bright cyan background pocket must be carved down cleanly by ViTMatte
        self.assertLess(float(refined[160, 212]), 0.25)
        # Face interior and protected LED hoop must remain solid
        self.assertGreater(float(refined[128, 160]), 0.99)
        self.assertGreater(float(refined[210, 65]), 0.99)

    def test_end_to_end_cutout_border_and_off_modes(self) -> None:
        from PIL import Image
        from emote_cutout.config import CutoutConfig
        from emote_cutout.cutout import run_pipeline

        rgb, alpha, _, _ = _synthetic_hair_shoulder_scene()
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            fdir = root / "frames"
            mdir = root / "mattes"
            fdir.mkdir()
            mdir.mkdir()
            cv2.imwrite(str(fdir / "f0001.png"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
            cv2.imwrite(str(mdir / "m000.png"), np.clip(np.rint(alpha * 255.0), 0, 255).astype(np.uint8))

            results = {}
            for mode in ("off", "cutout", "border"):
                out_dir = root / f"out_{mode}"
                cfg = CutoutConfig(
                    frames_dir=fdir,
                    mattes_dir=mdir,
                    out_dir=out_dir,
                    work_dir=root / f"work_{mode}",
                    name=f"demo_{mode}",
                    sizes=(256,),
                    view=320,
                    view_x0=0.0,
                    view_y0=0.0,
                    assist="off",
                    outline=mode,
                    matting_model="fallback",
                    edge_matte="off",
                    border_width=6.0,
                    border_fade=0.7,
                    border_color=(255, 255, 255),
                    border_opacity=0.9,
                    gif=False,
                    preview=False,
                    workers=1,
                )
                res = run_pipeline(cfg)
                self.assertEqual(res.nf, 1)
                frame_png = out_dir / f"demo_{mode}-frames" / "frame-01.png"
                self.assertTrue(frame_png.is_file())
                results[mode] = np.asarray(Image.open(frame_png).convert("RGBA"))

            # Border mode must expand translucent alpha halo further outward than cutout mode
            nz_cut = int((results["cutout"][..., 3] > 5).sum())
            nz_brd = int((results["border"][..., 3] > 5).sum())
            self.assertGreater(nz_brd, nz_cut + 200)
            # Cutout mode must carve down the trapped bright pocket compared to off mode
            off_sum = int((results["off"][..., 3] > 200).sum())
            cut_sum = int((results["cutout"][..., 3] > 200).sum())
            self.assertLess(cut_sum, off_sum)


if __name__ == "__main__":
    unittest.main()
