"""Tests for assistive ONNX model management, v0.2 alpha fusion, and real ONNX IO smoke check."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
import tarfile
import tempfile
import unittest

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from emote_cutout.assist import (
    HALF_H,
    HALF_W,
    HAND_SIZE,
    compute_clean_background,
    filter_transient_hoop_flashes,
    fuse_assisted_alpha,
    pack_hand_tensor,
    render_pose_priors_crop,
    run_assist_pipeline,
)
from emote_cutout.cli import build_parser, config_from_args
from emote_cutout.models import (
    MODELS_ARCHIVE_NAME,
    import_models_archive,
    resolve_models,
    verify_models_dir,
)


class ModelsArchiveTests(unittest.TestCase):
    def test_import_verify_and_mismatch_rejection(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src = root / "src_models"
            src.mkdir()
            specs: dict[str, dict[str, object]] = {}
            tar_path = root / "bundle.tar.gz"

            for fname, payload in (
                ("hoop_seg.onnx", b"hoop-dummy-bytes"),
                ("dancer_parse.onnx", b"dancer-dummy-bytes"),
                ("hand_refine.onnx", b"hand-dummy-bytes"),
                ("rtmpose_m.onnx", b"pose-dummy-bytes"),
            ):
                p = src / fname
                p.write_bytes(payload)
                specs[fname] = {
                    "size": len(payload),
                    "sha256": hashlib.sha256(payload).hexdigest(),
                }

            with tarfile.open(tar_path, "w:gz") as tf:
                for fname in specs:
                    tf.add(src / fname, arcname=fname)

            target = root / "cache_v1"
            out = import_models_archive(tar_path, target, specs=specs)
            self.assertEqual(set(out.keys()), set(specs.keys()))
            self.assertIsNotNone(verify_models_dir(target, specs=specs))

            # Tamper one file -> verify_models_dir must reject
            (target / "hoop_seg.onnx").write_bytes(b"corrupted")
            self.assertIsNone(verify_models_dir(target, specs=specs))

            # Bad SHA spec -> import must raise ValueError and leave target clean
            bad_specs = dict(specs)
            bad_specs["hoop_seg.onnx"] = {"size": len(b"hoop-dummy-bytes"), "sha256": "0" * 64}
            with self.assertRaises(ValueError):
                import_models_archive(tar_path, root / "bad_cache", specs=bad_specs)

    def test_cli_assist_flags_and_offline_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            fdir = root / "frames"
            fdir.mkdir()
            (fdir / "f0001.png").write_bytes(b"x")

            args_off = build_parser().parse_args(["--frames-dir", str(fdir), "--no-assist", "--cutout-mode", "dancer-only"])
            cfg_off = config_from_args(args_off)
            self.assertEqual(cfg_off.assist, "off")
            self.assertEqual(cfg_off.cutout_mode, "dancer-only")
            self.assertIsNone(resolve_models(assist="off"))

            # Non-existent models dir + blocked/offline download -> auto returns None, on raises
            empty_dir = root / "missing_models"
            # Point archive missing for on-mode error check
            with self.assertRaises(FileNotFoundError):
                resolve_models(assist="on", models_dir=empty_dir, models_archive=root / "nope.tar.gz")


class AssistFusionTests(unittest.TestCase):
    def test_clean_background_plate(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            fpaths = []
            mpaths = []
            for k in range(4):
                rgb = np.full((120, 160, 3), (30, 40, 50), dtype=np.uint8)
                m = np.zeros((120, 160), dtype=np.uint8)
                x0 = 20 + k * 25
                rgb[20:90, x0 : x0 + 30] = (230, 140, 60)
                m[20:90, x0 : x0 + 30] = 255
                fp = root / f"f{k+1:04d}.png"
                mp = root / f"m{k:03d}.png"
                cv2.imwrite(str(fp), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
                cv2.imwrite(str(mp), m)
                fpaths.append(fp)
                mpaths.append(mp)

            bg_path = compute_clean_background(fpaths, mpaths, root / "assist", n_samples=4)
            bg = cv2.cvtColor(cv2.imread(str(bg_path)), cv2.COLOR_BGR2RGB)
            self.assertEqual(bg.shape, (120, 160, 3))
            # Moving foreground must be absent from clean background plate
            self.assertTrue(np.all(np.abs(bg.astype(np.int16) - np.array([30, 40, 50])) <= 2))

    def test_body_dropout_and_anchored_hoop_recovery(self) -> None:
        fh, fw = 240, 320
        bg = np.full((fh, fw, 3), (20, 25, 35), dtype=np.uint8)
        rgb = bg.copy()
        a_pm = np.zeros((fh, fw), dtype=np.float32)
        dancer_lab = np.zeros((fh, fw), dtype=np.uint8)
        seg_u8 = np.zeros((fh, fw), dtype=np.uint8)

        # Subject body (80x80 = 6400 px), but BiRefNet dropped the bottom half (3200 px missing)
        rgb[60:140, 110:190] = (220, 160, 120)
        dancer_lab[60:140, 110:190] = 1
        a_pm[60:100, 110:190] = 1.0

        # Connected hoop arc touching subject body (bright LED hoop)
        cv2.line(rgb, (190, 90), (260, 90), (80, 240, 230), 8)
        cv2.line(seg_u8, (186, 90), (260, 90), 255, 8)

        # Detached background glare speck (12x16 = 192 px, >=120 and <1800, NOT touching pm_touch)
        rgb[20:32, 20:36] = (200, 210, 220)
        seg_u8[20:32, 20:36] = 255

        fused = fuse_assisted_alpha(
            rgb_u8=rgb,
            a_pm=a_pm,
            clean_bg_u8=bg,
            seg_u8=seg_u8,
            dancer_lab=dancer_lab,
            cutout_mode="full",
        )
        # Dropped lower torso must be recovered
        self.assertGreater(float(fused[120, 150]), 0.8)
        # Connected hoop arc must be recovered
        self.assertGreater(float(fused[90, 230]), 0.6)
        # Detached background glare speck must be rejected
        self.assertLess(float(fused[26, 28]), 0.05)

    def test_hand_refine_hoop_preserving_vs_dancer_only(self) -> None:
        fh, fw = 256, 256
        bg = np.full((fh, fw, 3), (30, 30, 36), dtype=np.uint8)
        rgb = bg.copy()
        a_pm = np.zeros((fh, fw), dtype=np.float32)
        dancer_lab = np.zeros((fh, fw), dtype=np.uint8)
        seg_u8 = np.zeros((fh, fw), dtype=np.uint8)
        hoop_prob_u8 = np.zeros((fh, fw), dtype=np.uint8)

        # Hand palm & finger pixels + BiRefNet webbing between fingers
        dancer_lab[90:150, 90:140] = 4
        a_pm[90:150, 90:140] = 1.0
        # Dropped fingertip at (155, 110)
        rgb[105:115, 145:165] = (210, 165, 135)
        # Webbed background bleed inside a_pm at (100, 130) (static background color)
        rgb[98:106, 128:136] = bg[98:106, 128:136]
        # Gripped hoop pixel at (130, 120) inside wrist box
        rgb[118:124, 126:134] = (60, 235, 220)
        seg_u8[118:124, 126:134] = 255
        hoop_prob_u8[118:124, 126:134] = 240

        # Synthetic 256x256 hand probability map
        p_hand = np.zeros((HAND_SIZE, HAND_SIZE), dtype=np.float32)
        p_hand[90:150, 90:140] = 0.95
        p_hand[105:115, 145:165] = 0.92  # fingertip
        p_hand[98:106, 128:136] = 0.05   # webbing background
        p_hand[118:124, 126:134] = 0.05  # hand refiner wants to erase gripped hoop

        full_fused = fuse_assisted_alpha(
            rgb_u8=rgb,
            a_pm=a_pm,
            clean_bg_u8=bg,
            seg_u8=seg_u8,
            dancer_lab=dancer_lab,
            hoop_prob_u8=hoop_prob_u8,
            hand_boxes=((0, 0, HAND_SIZE, p_hand),),
            cutout_mode="full",
        )
        # Dropped fingertip restored
        self.assertGreater(float(full_fused[110, 155]), 0.8)
        # Webbing between fingers carved
        self.assertLess(float(full_fused[102, 132]), 0.25)
        # Gripped hoop preserved in full mode!
        self.assertGreater(float(full_fused[121, 130]), 0.9)

        dancer_only = fuse_assisted_alpha(
            rgb_u8=rgb,
            a_pm=a_pm,
            clean_bg_u8=bg,
            seg_u8=seg_u8,
            dancer_lab=dancer_lab,
            hoop_prob_u8=hoop_prob_u8,
            hand_boxes=((0, 0, HAND_SIZE, p_hand),),
            cutout_mode="dancer-only",
        )
        # Gripped hoop erased in dancer-only mode!
        self.assertLess(float(dancer_only[121, 130]), 0.20)

    def test_filter_transient_hoop_flashes_drops_isolated_and_keeps_persistent(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            seg_paths: list[Path] = []
            for k in range(7):
                m = np.zeros((360, 640), dtype=np.uint8)
                # Real moving hoop arc present across all 7 frames on the right side
                cv2.rectangle(m, (420 + k * 4, 80), (445 + k * 4, 240), 255, -1)
                # 1-frame isolated false-positive wall streak in upper-left on frame 3
                if k == 3:
                    cv2.rectangle(m, (60, 40), (95, 160), 255, -1)
                # 2-frame isolated false-positive flash in lower-left on frames 5..6
                if k in (5, 6):
                    cv2.rectangle(m, (80, 240), (120, 320), 255, -1)
                p = root / f"seg{k:03d}.png"
                cv2.imwrite(str(p), m)
                seg_paths.append(p)

            cleared = filter_transient_hoop_flashes(seg_paths, min_window_frames=3)
            self.assertEqual(cleared, 3)

            m3 = cv2.imread(str(seg_paths[3]), cv2.IMREAD_GRAYSCALE)
            m5 = cv2.imread(str(seg_paths[5]), cv2.IMREAD_GRAYSCALE)
            # Isolated 1-frame & 2-frame flashes erased!
            self.assertEqual(int(m3[100, 75]), 0)
            self.assertEqual(int(m5[280, 100]), 0)
            # Real persistent moving hoop preserved on every frame!
            self.assertEqual(int(m3[160, 440]), 255)
            self.assertEqual(int(m5[160, 448]), 255)


class RealOnnxSmokeTest(unittest.TestCase):
    def test_real_onnx_models_cpu_smoke(self) -> None:
        bundle = Path(__file__).resolve().parents[1] / "dist" / MODELS_ARCHIVE_NAME
        if not bundle.is_file():
            self.skipTest(f"Models archive not built at {bundle}")

        import onnxruntime as ort

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            models_dir = root / "models"
            model_paths = import_models_archive(bundle, models_dir)

            fdir = root / "frames"
            mdir = root / "mattes"
            fdir.mkdir()
            mdir.mkdir()
            fpaths: list[Path] = []
            mpaths: list[Path] = []
            for k in range(2):
                rgb = np.full((360, 640, 3), (24, 28, 36), dtype=np.uint8)
                m = np.zeros((360, 640), dtype=np.uint8)
                cv2.circle(rgb, (320 + k * 8, 120), 28, (220, 175, 145), -1)
                cv2.rectangle(rgb, (280, 150), (360, 290), (210, 80, 160), -1)
                cv2.circle(m, (320 + k * 8, 120), 28, 255, -1)
                cv2.rectangle(m, (280, 150), (360, 290), 255, -1)
                fp = fdir / f"f{k+1:04d}.png"
                mp = mdir / f"m{k:03d}.png"
                cv2.imwrite(str(fp), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
                cv2.imwrite(str(mp), m)
                fpaths.append(fp)
                mpaths.append(mp)

            artifacts = run_assist_pipeline(
                frame_paths=fpaths,
                matte_paths=mpaths,
                model_paths=model_paths,
                work_dir=root / "work",
                device="cpu",
            )
            self.assertEqual(len(artifacts.seg_paths), 2)
            self.assertEqual(len(artifacts.prob_paths), 2)
            self.assertEqual(len(artifacts.dancer_paths), 2)
            self.assertTrue(artifacts.clean_bg_path.is_file())

            # Explicitly exercise HandRefinerNet 14-ch tensor ONNX inference regardless of pose confidence on geometric shapes
            sess = ort.InferenceSession(str(model_paths["hand_refine.onnx"]), providers=["CPUExecutionProvider"])
            in_name = sess.get_inputs()[0].name
            dummy_rgb = np.zeros((HAND_SIZE, HAND_SIZE, 3), dtype=np.uint8)
            dummy_f = np.zeros((HAND_SIZE, HAND_SIZE), dtype=np.float32)
            wg, fg = render_pose_priors_crop((128.0, 128.0), (80.0, 180.0), HAND_SIZE)
            tensor = pack_hand_tensor(dummy_rgb, dummy_rgb, dummy_rgb, dummy_f, dummy_f, dummy_f, wg, fg)
            out = sess.run(None, {in_name: tensor[None]})[0]
            self.assertEqual(out.shape, (1, 1, HAND_SIZE, HAND_SIZE))


if __name__ == "__main__":
    unittest.main()
