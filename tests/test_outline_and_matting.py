"""Unit tests for Stage-2 adaptive trimap/ViTMatte refinement, ML foreground decontamination, and outline borders."""

from __future__ import annotations

import hashlib
from pathlib import Path
import sys
import tempfile
import unittest

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from emote_cutout.assist import AssistArtifacts
from emote_cutout.cli import build_parser, config_from_args
from emote_cutout.config import CutoutConfig, load_clip_config, parse_border_color
from emote_cutout.cutout import (
    apply_outline_border,
    decontaminate_foreground_ml,
    decontaminate_hoop_edges,
    remove_floating_artifacts,
    render_premultiplied_sizes,
    run_pipeline,
)
from emote_cutout.refine import apply_bright_outline_fade
from emote_cutout.export import prepare_gif_frames
from emote_cutout.framing import build_framing_plan
from emote_cutout.matting import (
    EDGE_MATTE_DIVISOR,
    VITMATTE_SIZE_DIVISOR,
    build_adaptive_trimap,
    match_background_lighting,
    pack_edge_matte_input,
    prepare_vitmatte_input,
    refine_alpha_with_vitmatte,
    refine_with_edge_matte,
    run_edge_matte_stage,
    run_matte_refinement_stage,
)
from emote_cutout.models import resolve_matting_model


class _MockViTMatteSession:
    """Deterministic mock ViTMatte session that carves bright cyan background pixels inside unknown regions."""

    provider = "MockCPU"

    def __init__(self) -> None:
        self.calls = 0

    def predict_alpha_tensor(self, pixel_values: np.ndarray) -> np.ndarray:
        self.calls += 1
        assert pixel_values.ndim == 4 and pixel_values.shape[1] == 4
        assert pixel_values.shape[2] % VITMATTE_SIZE_DIVISOR == 0
        assert pixel_values.shape[3] % VITMATTE_SIZE_DIVISOR == 0
        # Decode RGB back from [-1, 1] -> [0, 255]
        rgb = (pixel_values[0, 0:3].transpose(1, 2, 0) + 1.0) * 127.5
        # Cyan/bright wall (high B & G, low R or bright neutral) -> alpha 0; warm/dark subject -> alpha 1
        is_cyan_bg = (rgb[..., 2] > 175.0) & (rgb[..., 1] > 160.0)
        return (~is_cyan_bg).astype(np.float32)


class OutlineConfigAndModelTests(unittest.TestCase):
    def test_parse_border_color_variants(self) -> None:
        self.assertEqual(parse_border_color("white"), (255, 255, 255))
        self.assertEqual(parse_border_color("dark"), (24, 24, 27))
        self.assertEqual(parse_border_color("#fff"), (255, 255, 255))
        self.assertEqual(parse_border_color("#18181b"), (24, 24, 27))
        self.assertEqual(parse_border_color("10, 20, 30"), (10, 20, 30))
        self.assertEqual(parse_border_color((1, 2, 3)), (1, 2, 3))
        with self.assertRaises(ValueError):
            parse_border_color("not-a-color")
        with self.assertRaises(ValueError):
            parse_border_color("#12345")

    def test_cli_and_py_config_outline_options(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            fdir = root / "frames"
            fdir.mkdir()
            (fdir / "f0001.png").write_bytes(b"x")

            # Defaults
            args_def = build_parser().parse_args(["--frames-dir", str(fdir)])
            cfg_def = config_from_args(args_def)
            self.assertEqual(cfg_def.outline, "cutout")
            self.assertEqual(cfg_def.matting_model, "auto")
            self.assertEqual(cfg_def.decontam_method, "ml")
            self.assertEqual(cfg_def.border_color, (255, 255, 255))
            self.assertAlmostEqual(cfg_def.border_fade, 0.7)
            self.assertAlmostEqual(cfg_def.border_opacity, 0.90)

            # Border mode + custom color + --no-decontaminate
            args_b = build_parser().parse_args(
                [
                    "--frames-dir", str(fdir),
                    "--outline", "border",
                    "--border-color", "#18181b",
                    "--border-width", "8",
                    "--border-inset", "2.0",
                    "--matting-model", "off",
                    "--no-decontaminate",
                ]
            )
            cfg_b = config_from_args(args_b)
            self.assertEqual(cfg_b.outline, "border")
            self.assertEqual(cfg_b.border_color, (24, 24, 27))
            self.assertEqual(cfg_b.border_width, 8.0)
            self.assertEqual(cfg_b.border_inset, 2.0)
            self.assertEqual(cfg_b.matting_model, "off")
            self.assertEqual(cfg_b.decontam_method, "off")
            self.assertFalse(cfg_b.decontaminate)

            # .py clip config loading
            vid = root / "demo.mp4"
            vid.write_bytes(b"")
            cfg_py = root / "clip.py"
            cfg_py.write_text(
                "\n".join(
                    [
                        'VIDEO = "demo.mp4"',
                        'OUTLINE_MODE = "border"',
                        'MATTING_MODEL = "vitmatte-base"',
                        'DECONTAM_METHOD = "local"',
                        'BORDER_COLOR = "dark"',
                        "BORDER_WIDTH = 7.5",
                        "BORDER_INSET = 1.0",
                    ]
                ),
                encoding="utf-8",
            )
            loaded = load_clip_config(cfg_py)
            self.assertEqual(loaded["outline"], "border")
            self.assertEqual(loaded["matting_model"], "vitmatte-base")
            self.assertEqual(loaded["decontam_method"], "local")
            self.assertEqual(loaded["border_color"], (24, 24, 27))
            self.assertEqual(loaded["border_width"], 7.5)
            self.assertEqual(loaded["border_inset"], 1.0)

    def test_resolve_matting_model_cache_and_override(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            payload = b"dummy-vitmatte-onnx-bytes"
            sha = hashlib.sha256(payload).hexdigest()
            specs = {
                "vitmatte-small": {
                    "filename": "vitmatte.onnx",
                    "url": "file:///nonexistent/unreachable.onnx",
                    "size": len(payload),
                    "sha256": sha,
                }
            }
            cache_dir = root / "models"
            matting_dir = cache_dir / "matting"
            matting_dir.mkdir(parents=True)
            cached = matting_dir / "vitmatte.onnx"
            cached.write_bytes(payload)

            got = resolve_matting_model("vitmatte-small", models_dir=cache_dir, specs=specs)
            self.assertEqual(got, cached)
            self.assertIsNone(resolve_matting_model("off", models_dir=cache_dir, specs=specs))

            # Corrupted file + unreachable download -> graceful None when not required, raises when required
            cached.write_bytes(b"corrupted")
            self.assertIsNone(resolve_matting_model("vitmatte-small", models_dir=cache_dir, required=False, specs=specs))
            with self.assertRaises(RuntimeError):
                resolve_matting_model("vitmatte-small", models_dir=cache_dir, required=True, specs=specs)

            # Explicit override
            custom = root / "custom.onnx"
            custom.write_bytes(payload)
            self.assertEqual(resolve_matting_model("vitmatte-small", onnx_override=custom), custom.resolve())
            with self.assertRaises(FileNotFoundError):
                resolve_matting_model("vitmatte-small", onnx_override=root / "missing.onnx")


class AdaptiveTrimapAndViTMatteTests(unittest.TestCase):
    def _make_hair_shoulder_scene(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Build synthetic 480x480 backlit scene with hair draping to shoulder & 28px trapped bright cyan pocket."""
        fh, fw = 480, 480
        bg_col = np.array([150, 225, 245], dtype=np.uint8)  # bright cyan LED wall
        rgb = np.full((fh, fw, 3), bg_col, dtype=np.uint8)
        clean_bg = rgb.copy()
        alpha = np.zeros((fh, fw), dtype=np.float32)
        dancer_lab = np.zeros((fh, fw), dtype=np.uint8)

        # Torso & shoulders (dark top)
        rgb[230:440, 150:330] = (32, 28, 34)
        alpha[230:440, 150:330] = 1.0
        dancer_lab[230:440, 150:330] = 1

        # Neck & face (warm skin)
        rgb[100:235, 195:285] = (195, 145, 120)
        alpha[100:235, 195:285] = 1.0
        dancer_lab[100:235, 195:285] = 4

        # Dark hair draping down the right side toward the shoulder
        rgb[75:235, 285:335] = (28, 24, 26)
        rgb[70:115, 185:320] = (28, 24, 26)
        alpha[75:235, 285:335] = 1.0
        alpha[70:115, 185:320] = 1.0
        dancer_lab[75:235, 285:335] = 3
        dancer_lab[70:115, 185:320] = 3

        # Trapped 28px bright cyan background pocket between neck/shoulder and draping hair (x=268..296, y=175..230)
        rgb[175:230, 268:296] = bg_col
        # BiRefNet binary over-expansion mistakenly paints the trapped pocket solid alpha=1.0!
        alpha[175:230, 268:296] = 1.0

        pose = np.zeros((17, 3), dtype=np.float32)
        pose[0] = (240.0, 160.0, 0.95)  # nose
        pose[1] = (225.0, 145.0, 0.95)  # l_eye
        pose[2] = (255.0, 145.0, 0.95)  # r_eye
        pose[3] = (200.0, 155.0, 0.90)  # l_ear
        pose[4] = (280.0, 155.0, 0.90)  # r_ear
        pose[5] = (175.0, 245.0, 0.95)  # l_shoulder
        pose[6] = (305.0, 245.0, 0.95)  # r_shoulder
        return rgb, alpha, dancer_lab, pose, clean_bg

    def test_trimap_promotes_hair_shoulder_pocket_assisted_and_unassisted(self) -> None:
        rgb, alpha, dancer_lab, pose, clean_bg = self._make_hair_shoulder_scene()

        tri_assist = build_adaptive_trimap(rgb, alpha, dancer_lab=dancer_lab, pose_kp=pose, clean_bg_u8=clean_bg)
        # Trapped bright cyan pocket center (y=202, x=282) MUST be promoted to unknown (128)
        self.assertEqual(int(tri_assist[202, 282]), 128)
        # Deep face (y=160, x=240) and deep torso (y=340, x=240) MUST stay definite foreground (255)
        self.assertEqual(int(tri_assist[160, 240]), 255)
        self.assertEqual(int(tri_assist[340, 240]), 255)
        # Far exterior background MUST stay definite background (0)
        self.assertEqual(int(tri_assist[10, 10]), 0)

        # Unassisted (--assist off) should also detect and promote the trapped pocket
        tri_no_assist = build_adaptive_trimap(rgb, alpha)
        self.assertEqual(int(tri_no_assist[202, 282]), 128)
        self.assertEqual(int(tri_no_assist[340, 240]), 255)
        self.assertEqual(int(tri_no_assist[10, 10]), 0)

    def test_trimap_protects_dark_hair_core_from_semi_transparent_erosion(self) -> None:
        rgb, alpha, dancer_lab, pose, clean_bg = self._make_hair_shoulder_scene()
        tri = build_adaptive_trimap(rgb, alpha, dancer_lab=dancer_lab, pose_kp=pose, clean_bg_u8=clean_bg)
        # Deep dark hair drape interior (y=140, x=310) MUST remain definite foreground (255), never 128
        self.assertEqual(int(tri[140, 310]), 255)
        self.assertEqual(int(tri[95, 250]), 255)
        # Meanwhile the trapped bright cyan pocket center still becomes unknown (128)
        self.assertEqual(int(tri[202, 282]), 128)

    def test_vitmatte_input_prep_and_pocket_carve(self) -> None:
        rgb, alpha, dancer_lab, pose, clean_bg = self._make_hair_shoulder_scene()
        tri = build_adaptive_trimap(rgb, alpha, dancer_lab=dancer_lab, pose_kp=pose, clean_bg_u8=clean_bg)

        x, ih, iw = prepare_vitmatte_input(rgb[:100, :110], tri[:100, :110])
        self.assertEqual(x.shape, (1, 4, 128, 128))
        self.assertEqual((ih, iw), (100, 110))
        self.assertGreaterEqual(float(x[0, 0:3, :100, :110].min()), -1.01)
        self.assertLessEqual(float(x[0, 0:3, :100, :110].max()), 1.01)

        sess = _MockViTMatteSession()
        refined = refine_alpha_with_vitmatte(rgb, tri, sess)
        # Trapped cyan background pocket carved cleanly out!
        self.assertLess(float(refined[202, 282]), 0.1)
        # Subject torso and face intact
        self.assertGreater(float(refined[160, 240]), 0.95)
        self.assertGreater(float(refined[340, 240]), 0.95)

    def test_refinement_stage_caching_and_hoop_preservation(self) -> None:
        rgb, alpha, dancer_lab, _, clean_bg = self._make_hair_shoulder_scene()
        # Add an off-body bright cyan LED hoop arc far to the left (x=50..110, y=150..250)
        cv2.line(rgb, (60, 160), (110, 240), (120, 250, 245), 10)
        seg_u8 = np.zeros(alpha.shape, dtype=np.uint8)
        cv2.line(seg_u8, (60, 160), (110, 240), 255, 10)
        # Make hoop pixels also present in alpha so fuse preserves them
        alpha[seg_u8 > 0] = 1.0

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            fp = root / "f0001.png"
            mp = root / "m000.png"
            bg_p = root / "clean_bg.png"
            seg_p = root / "seg000.png"
            prob_p = root / "prob000.png"
            dan_p = root / "dancer000.png"
            cv2.imwrite(str(fp), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
            cv2.imwrite(str(mp), (alpha * 255).astype(np.uint8))
            cv2.imwrite(str(bg_p), cv2.cvtColor(clean_bg, cv2.COLOR_RGB2BGR))
            cv2.imwrite(str(seg_p), seg_u8)
            cv2.imwrite(str(prob_p), seg_u8)
            cv2.imwrite(str(dan_p), dancer_lab)
            dummy_onnx = root / "vitmatte.onnx"
            dummy_onnx.write_bytes(b"mock")

            assist = AssistArtifacts(
                assist_dir=root,
                clean_bg_path=bg_p,
                seg_paths=(seg_p,),
                prob_paths=(prob_p,),
                dancer_paths=(dan_p,),
                hand_boxes={},
            )

            sess = _MockViTMatteSession()
            # Full mode: hoop arc preserved AND trapped cyan pocket carved out!
            ref_full = run_matte_refinement_stage(
                frame_paths=[fp],
                matte_paths=[mp],
                matting_onnx=dummy_onnx,
                work_dir=root / "work_full",
                assist_artifacts=assist,
                cutout_mode="full",
                session_factory=lambda: sess,
            )
            self.assertEqual(sess.calls, 1)
            out_full = cv2.imread(str(ref_full[0]), cv2.IMREAD_GRAYSCALE)
            self.assertLess(int(out_full[202, 282]), 25)     # trapped pocket carved
            self.assertGreater(int(out_full[200, 85]), 200)  # off-body hoop preserved!

            # Second call hits stamp cache (no extra inference call)
            run_matte_refinement_stage(
                frame_paths=[fp],
                matte_paths=[mp],
                matting_onnx=dummy_onnx,
                work_dir=root / "work_full",
                assist_artifacts=assist,
                cutout_mode="full",
                session_factory=lambda: sess,
            )
            self.assertEqual(sess.calls, 1)

            # Dancer-only mode: off-body hoop arc erased!
            ref_do = run_matte_refinement_stage(
                frame_paths=[fp],
                matte_paths=[mp],
                matting_onnx=dummy_onnx,
                work_dir=root / "work_do",
                assist_artifacts=assist,
                cutout_mode="dancer-only",
                session_factory=lambda: sess,
            )
            out_do = cv2.imread(str(ref_do[0]), cv2.IMREAD_GRAYSCALE)
            self.assertLess(int(out_do[200, 85]), 25)


class DecontaminationAndBorderTests(unittest.TestCase):
    def test_ml_decontamination_strips_backlit_rim_and_preserves_interior(self) -> None:
        fh, fw = 140, 140
        bg = np.array([120.0, 235.0, 250.0], dtype=np.float32)  # bright cyan backlit wall
        hair = np.array([34.0, 28.0, 30.0], dtype=np.float32)   # dark brown hair
        rgb = np.broadcast_to(bg, (fh, fw, 3)).copy()
        alpha = np.zeros((fh, fw), dtype=np.float32)

        # Solid dark hair block
        rgb[35:105, 35:105] = hair
        alpha[35:105, 35:105] = 1.0
        # Optical light-wrap on outer 2px opaque rim (alpha = 0.98)
        alpha[35:37, 35:105] = 0.98
        rgb[35:37, 35:105] = 0.35 * hair + 0.65 * bg
        # Semi-transparent edge (alpha = 0.5)
        alpha[34, 35:105] = 0.5
        rgb[34, 35:105] = 0.5 * hair + 0.5 * bg

        clean_rgb, _ = decontaminate_foreground_ml(rgb, alpha, backlit_trim=True)
        # Cyan glow on both semi-transparent edge AND backlit opaque rim must drop dramatically
        self.assertLess(float(clean_rgb[34, 70, 2]), float(rgb[34, 70, 2]) - 55.0)
        self.assertLess(float(clean_rgb[35, 70, 2]), float(rgb[35, 70, 2]) - 40.0)
        # Deep interior hair color must remain unchanged
        np.testing.assert_allclose(clean_rgb[70, 70], hair, atol=1.0)

    def test_ml_decontamination_does_not_dim_bright_hoop_on_dark_bg(self) -> None:
        fh, fw = 120, 120
        dark_bg = np.array([18.0, 20.0, 24.0], dtype=np.float32)
        neon = np.array([90.0, 245.0, 220.0], dtype=np.float32)
        rgb = np.broadcast_to(dark_bg, (fh, fw, 3)).copy()
        alpha = np.zeros((fh, fw), dtype=np.float32)
        rgb[40:80, 40:80] = neon
        alpha[40:80, 40:80] = 1.0

        clean_rgb, _ = decontaminate_foreground_ml(rgb, alpha, backlit_trim=True)
        # Bright subject edge on dark background must NOT be dimmed
        np.testing.assert_allclose(clean_rgb[40, 60], neon, atol=5.0)

    def test_decontaminate_hoop_edges_pulls_centerline_rgb(self) -> None:
        fh, fw = 120, 120
        rgb = np.full((fh, fw, 3), (120.0, 20.0, 210.0), dtype=np.float32)  # bright magenta/blue wall
        alpha = np.zeros((fh, fw), dtype=np.float32)
        seg = np.zeros((fh, fw), dtype=np.uint8)
        dancer = np.zeros((fh, fw), dtype=np.uint8)
        # Off-body lime-green hoop band (y=50..60, x=20..100)
        seg[47:63, 18:102] = 255
        alpha[52:58, 20:100] = 1.0
        rgb[52:58, 20:100] = (90.0, 245.0, 75.0)
        # Outer semi-transparent rim contaminated with magenta/blue wall bleed
        alpha[50:52, 20:100] = 0.45
        rgb[50:52, 20:100] = 0.45 * np.array([90.0, 245.0, 75.0]) + 0.55 * np.array([120.0, 20.0, 210.0])

        cleaned = decontaminate_hoop_edges(rgb, alpha, seg, dancer)
        # Rim green channel should be restored up and blue wall bleed suppressed!
        self.assertGreater(float(cleaned[51, 60, 1]), float(rgb[51, 60, 1]) + 60.0)
        self.assertLess(float(cleaned[51, 60, 2]), float(rgb[51, 60, 2]) - 40.0)

    def test_edge_matte_lighting_match_and_dual_head_refiner(self) -> None:
        fh, fw = 128, 128
        # Clean plate is dim blue; current frame shifted 1.8x brighter cyan
        clean_bg = np.full((fh, fw, 3), (40, 80, 100), dtype=np.uint8)
        curr_bg = np.full((fh, fw, 3), (72, 144, 180), dtype=np.uint8)
        curr = curr_bg.copy()
        alpha = np.zeros((fh, fw), dtype=np.float32)
        cv2.circle(curr, (64, 64), 30, (36, 28, 32), -1)
        cv2.circle(alpha, (64, 64), 30, 1.0, -1)

        matched = match_background_lighting(curr, clean_bg, alpha)
        # Matched background should closely track curr_bg's shifted LED color!
        self.assertLess(float(np.abs(matched[10, 10].astype(np.float32) - curr_bg[10, 10]).mean()), 6.0)

        x14, ih, iw = pack_edge_matte_input(curr[:50, :54], curr[:50, :54], curr[:50, :54], matched[:50, :54], alpha[:50, :54])
        self.assertEqual(x14.shape[1], 14)
        self.assertEqual(x14.shape[2] % EDGE_MATTE_DIVISOR, 0)
        self.assertEqual(x14.shape[3] % EDGE_MATTE_DIVISOR, 0)
        self.assertEqual((ih, iw), (50, 54))

        class _MockEdgeMatte:
            provider = "MockCPU"

            def predict_alpha_fg(self, x_in: np.ndarray) -> np.ndarray:
                _, _, hh, ww = x_in.shape
                out = np.zeros((4, hh, ww), dtype=np.float32)
                out[0] = x_in[0, 13]
                # Predict clean dark hair RGB (36, 28, 32) everywhere
                out[1] = 36.0 / 255.0
                out[2] = 28.0 / 255.0
                out[3] = 32.0 / 255.0
                return out

        # Paint cyan light-wrap onto outer 2px rim of subject
        curr_wrap = curr.copy()
        cv2.circle(curr_wrap, (64, 64), 30, (90, 220, 245), 2)
        a_ref, fg_ref = refine_with_edge_matte(curr_wrap, curr_wrap, curr_wrap, matched, alpha, _MockEdgeMatte())
        # Outer rim cyan wrap stripped cleanly while interior stays untouched
        self.assertLess(float(fg_ref[64, 93, 2]), 80.0)
        self.assertGreater(float(a_ref[64, 64]), 0.95)

        # Even if EdgeMatteNet outputs low alpha (0.35) across the solid interior,
        # the solid core gate must protect deep interior pixels from being eaten.
        class _AggressiveMockEdgeMatte:
            provider = "MockCPU"

            def predict_alpha_fg(self, x_in: np.ndarray) -> np.ndarray:
                _, _, hh, ww = x_in.shape
                out = np.zeros((4, hh, ww), dtype=np.float32)
                out[0] = 0.35
                out[1:] = 0.15
                return out

        a_guard, fg_guard = refine_with_edge_matte(curr_wrap, curr_wrap, curr_wrap, matched, alpha, _AggressiveMockEdgeMatte())
        self.assertGreater(float(a_guard[64, 64]), 0.98)
        # Exterior background (a == 0) must stay untouched (never overwritten with hallucinated pred_fg)
        self.assertTrue(np.allclose(fg_guard[5, 5], curr_wrap[5, 5], atol=1.0))

        # Face protection via pose_kp must protect eyes near cheek edge from both alpha and RGB edits
        pose = np.zeros((17, 3), dtype=np.float32)
        pose[0] = (80.0, 64.0, 0.95)  # nose near right edge of circle (x=94)
        pose[1] = (76.0, 60.0, 0.95)  # l_eye
        pose[2] = (86.0, 60.0, 0.95)  # r_eye only 8px from right edge
        curr_face = curr_wrap.copy()
        curr_face[54:72, 74:92] = (195, 145, 120)
        a_face, fg_face = refine_with_edge_matte(
            curr_face, curr_face, curr_face, matched, alpha, _AggressiveMockEdgeMatte(), pose_kp=pose
        )
        self.assertGreater(float(a_face[60, 86]), 0.98)
        self.assertGreater(float(fg_face[60, 86, 0]), 180.0)

    def test_bright_outline_fade_preserves_warm_skin_near_dark_top(self) -> None:
        fh, fw = 240, 240
        # Bright green wall backdrop
        rgb = np.full((fh, fw, 3), (40, 195, 130), dtype=np.float32)
        alpha = np.zeros((fh, fw), dtype=np.float32)
        dancer = np.zeros((fh, fw), dtype=np.uint8)
        # Dark black torso
        rgb[90:200, 70:150] = (24.0, 20.0, 22.0)
        alpha[90:200, 70:150] = 1.0
        dancer[90:200, 70:150] = 1
        # Warm armpit / shoulder skin strip right at the silhouette edge next to dark torso
        rgb[90:130, 146:162] = (185.0, 132.0, 115.0)
        alpha[90:130, 146:162] = 1.0
        dancer[90:130, 146:162] = 4

        out_rgb, out_a = apply_bright_outline_fade(
            rgb, alpha, strength=1.0, dancer_lab=dancer, orig_rgb_f32=rgb
        )
        # Warm skin under the arm must NOT be darkened to torso color or faded in alpha!
        self.assertGreater(float(out_rgb[110, 154, 0]), 175.0)
        self.assertGreater(float(out_a[110, 154]), 0.98)

    def test_remove_floating_artifacts_drops_bg_blobs_and_keeps_hoop_and_limb(self) -> None:
        fh, fw = 400, 400
        alpha = np.zeros((fh, fw), dtype=np.float32)
        seg = np.zeros((fh, fw), dtype=np.uint8)
        dancer = np.zeros((fh, fw), dtype=np.uint8)

        # Main body (40,000 px)
        alpha[100:300, 100:300] = 1.0
        dancer[100:300, 100:300] = 1

        # 1. Floating garbage wall blob (1,600 px, 0% hoop, 0% dancer) -> MUST BE DROPPED
        alpha[20:60, 20:60] = 1.0
        # 2. Tiny faint floating haze speck (alpha=0.10, 16px) -> MUST BE DROPPED
        alpha[340:344, 340:344] = 0.10
        # 3. Genuine off-body hoop arc (600 px, overlaps seg_u8) -> MUST BE KEPT
        alpha[20:40, 320:350] = 1.0
        seg[20:40, 320:350] = 255
        # 4. Genuine border-split hand (800 px, overlaps dancer_lab) -> MUST BE KEPT
        alpha[180:220, 380:400] = 1.0
        dancer[180:220, 380:400] = 4

        cleaned = remove_floating_artifacts(alpha, min_speck_area=350, seg_u8=seg, dancer_lab=dancer, cutout_mode="full")
        self.assertEqual(float(cleaned[40, 40]), 0.0)      # floating garbage blob removed
        self.assertEqual(float(cleaned[342, 342]), 0.0)    # faint speck removed
        self.assertGreater(float(cleaned[30, 335]), 0.95)  # off-body hoop preserved
        self.assertGreater(float(cleaned[200, 390]), 0.95) # border-split hand preserved
        self.assertGreater(float(cleaned[200, 200]), 0.95) # main body preserved

        # Empty/off-frame pure low-alpha wall ghost haze (max alpha 0.30) must be erased even as the sole component
        ghost = np.zeros((200, 200), dtype=np.float32)
        ghost[30:170, 30:170] = 0.28
        cleaned_ghost = remove_floating_artifacts(ghost, min_speck_area=350)
        self.assertEqual(float(cleaned_ghost.max()), 0.0)

        # Far-away BiRefNet room hallucination (even as largest component) must be dropped when assist sees dancer at edge
        room_a = np.zeros((400, 400), dtype=np.float32)
        room_dan = np.zeros((400, 400), dtype=np.uint8)
        room_a[40:260, 40:220] = 1.0     # huge 39,600px room hallucination (0% dancer overlap)
        room_a[220:320, 360:400] = 1.0   # small 4,000px real shoulder entering from right edge
        room_dan[220:320, 360:400] = 4
        cleaned_room = remove_floating_artifacts(room_a, min_speck_area=350, dancer_lab=room_dan, cutout_mode="full")
        self.assertEqual(float(cleaned_room[120, 120]), 0.0)     # room hallucination erased
        self.assertGreater(float(cleaned_room[270, 380]), 0.95)  # entering shoulder preserved

    def test_outline_border_multi_size_and_inset_rim_seal(self) -> None:
        px = 112
        rgba = np.zeros((px, px, 4), dtype=np.uint8)
        cv2.circle(rgba, (56, 56), 34, (40, 32, 36, 255), -1)
        # Paint a 1px bright cyan backlit rim right on the silhouette perimeter
        cv2.circle(rgba, (56, 56), 34, (110, 245, 255, 255), 1)

        bordered = apply_outline_border(rgba, border_color=(255, 255, 255), border_width_512=8.0, border_inset_512=2.0)
        self.assertEqual(bordered.shape, (px, px, 4))
        # Outside original circle (r=36) should now be opaque white border
        self.assertGreater(int(bordered[56, 56 + 35, 3]), 200)
        self.assertGreater(int(bordered[56, 56 + 35, 0]), 220)
        # Far corner remains fully transparent
        self.assertEqual(int(bordered[2, 2, 3]), 0)
        # Interior remains dark hair color
        self.assertLess(int(bordered[56, 56, 0]), 60)

        # Verify 28px border remains visible (>= 1px opaque stroke) and 1-bit GIF has clean edge
        plan = build_framing_plan(120, 120, 1, [(26, 26, 94, 94)], [60.0], view=120, view_x0=0.0, view_y0=0.0, small_zoom=False)
        rgb_src = np.zeros((120, 120, 3), dtype=np.float32)
        a_src = np.zeros((120, 120), dtype=np.float32)
        cv2.circle(rgb_src, (60, 60), 34, (45.0, 35.0, 40.0), -1)
        cv2.circle(a_src, (60, 60), 34, 1.0, -1)
        rendered = render_premultiplied_sizes(
            rgb_src,
            a_src,
            plan,
            0,
            (512, 112, 56, 28),
            outline="border",
            border_color=(255, 255, 255),
            border_width=6.0,
            border_inset=1.5,
        )
        for sz in (512, 112, 56, 28):
            arr = rendered[sz]
            # Must have bright white border pixels present at every size
            white_border = (arr[..., 3] >= 128) & (arr[..., 0] >= 220) & (arr[..., 1] >= 220) & (arr[..., 2] >= 220)
            self.assertGreater(int(white_border.sum()), sz, f"border missing at {sz}px")
            gif_f = prepare_gif_frames([arr])[0]
            self.assertEqual(int(gif_f[0, 0, 3]), 0)

    def test_end_to_end_pipeline_cutout_and_border_modes(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            fdir = root / "frames"
            mdir = root / "mattes"
            fdir.mkdir()
            mdir.mkdir()

            fh, fw = 240, 240
            rgb = np.full((fh, fw, 3), (140, 225, 245), dtype=np.uint8)
            cv2.circle(rgb, (120, 120), 60, (42, 34, 38), -1)
            m = np.zeros((fh, fw), dtype=np.uint8)
            cv2.circle(m, (120, 120), 64, 255, -1)  # 4px over-expanded matte

            for k in range(2):
                cv2.imwrite(str(fdir / f"f{k+1:04d}.png"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
                cv2.imwrite(str(mdir / f"m{k:03d}.png"), m)

            # 1. Cutout mode with mock ViTMatte
            res_cut = run_pipeline(
                CutoutConfig(
                    frames_dir=fdir,
                    mattes_dir=mdir,
                    out_dir=root / "out_cut",
                    name="cut",
                    work_dir=root / "work_shared",
                    sizes=(112, 28),
                    assist="off",
                    outline="cutout",
                    workers=1,
                    gif=False,
                    preview=False,
                ),
                matting_session_factory=_MockViTMatteSession,
            )
            self.assertTrue(res_cut.matting_refined)
            self.assertEqual(res_cut.outline, "cutout")
            cut_im = np.asarray(Image.open(root / "out_cut" / "cut-frames" / "frame-01.png").convert("RGBA"))
            # No bright cyan pixels should remain on opaque edges
            cyan_px = (cut_im[..., 3] >= 128) & (cut_im[..., 2] > 180) & (cut_im[..., 1] > 180)
            self.assertEqual(int(cyan_px.sum()), 0)

            # 2. Border mode reusing the exact same cached refined mattes
            res_bdr = run_pipeline(
                CutoutConfig(
                    frames_dir=fdir,
                    mattes_dir=mdir,
                    out_dir=root / "out_bdr",
                    name="bdr",
                    work_dir=root / "work_shared",
                    sizes=(112, 28),
                    assist="off",
                    outline="border",
                    border_color=(255, 255, 255),
                    border_width=8.0,
                    workers=1,
                    gif=False,
                    preview=False,
                ),
                matting_session_factory=_MockViTMatteSession,
            )
            self.assertTrue(res_bdr.matting_refined)
            self.assertEqual(res_bdr.outline, "border")
            bdr_im = np.asarray(Image.open(root / "out_bdr" / "bdr-frames" / "frame-01.png").convert("RGBA"))
            white_px = (bdr_im[..., 3] >= 128) & (bdr_im[..., 0] >= 230) & (bdr_im[..., 1] >= 230) & (bdr_im[..., 2] >= 230)
            self.assertGreater(int(white_px.sum()), 120)


if __name__ == "__main__":
    unittest.main()
