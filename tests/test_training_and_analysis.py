"""Tests for dataset session splitting, audio CNN training, vision KD config, FOV calibration, and A/B stats."""

import argparse
import csv
import json
from pathlib import Path
import tempfile
import unittest
import wave

import cv2
import numpy as np
import yaml

from scripts.analyze_ab import analyze_trials, exact_mcnemar_test
from scripts.calibrate_camera import compute_fov_deg, compute_pixel_span
from scripts.test_vision_live import draw_live_overlay, summarize_live_run
from scripts.prepare_dataset import (
    import_coco_annotations,
    import_yolo_directory,
    infer_session_id,
    prepare_audio_manifest,
    prepare_vision_dataset,
    scan_audio_directory,
    verify_no_session_leakage,
)
from scripts.train_audio import (
    apply_cli_overrides as apply_audio_cli_overrides,
    load_mono_wav,
    train_from_config,
)
from scripts.train_vision import (
    aggregate_seed_metrics,
    apply_cli_overrides as apply_vision_cli_overrides,
    build_train_kwargs,
)
from src.audio.classifier import AudioClassifier, LogMelExtractor
from src.experiments.protocol import Phase, load_simulation_protocol
from src.experiments.recording import ExperimentRun
from src.experiments.simulate import PAIRED_SCENARIOS, run_trial
from src.integration.strategies import SearchStrategy


def _write_wav(path: Path, samples: np.ndarray, sr: int = 16000) -> None:
    pcm = (np.clip(samples, -1.0, 1.0) * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


class DatasetAndTrainingTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def test_session_leakage_is_rejected(self):
        rows = [
            {"session_id": "s1", "split": "train"},
            {"session_id": "s1", "split": "val"},
            {"session_id": "s2", "split": "eval"},
        ]
        with self.assertRaisesRegex(ValueError, "Session leakage"):
            verify_no_session_leakage(rows)

    def test_audio_session_split_and_tiny_cnn_training_end_to_end(self):
        raw_dir = self.root / "raw_audio"
        raw_dir.mkdir()
        raw_csv = self.root / "raw_audio.csv"
        t = np.arange(8000) / 16000.0
        rows = []
        # 3 drone sessions + 3 ambient/hard-negative sessions (zero overlap across splits)
        for i in range(3):
            p_drone = raw_dir / f"drone_{i}.wav"
            _write_wav(p_drone, 0.3 * np.sin(2 * np.pi * (420 + 10 * i) * t))
            rows.append({
                "file_path": str(p_drone), "label": "drone", "session_id": f"drone_sess_{i}",
                "source": "synthetic_test", "license": "internal", "channel": "0",
            })
            p_amb = raw_dir / f"amb_{i}.wav"
            rng = np.random.default_rng(100 + i)
            _write_wav(p_amb, 0.05 * rng.standard_normal(8000))
            rows.append({
                "file_path": str(p_amb), "label": "hard_negative" if i == 0 else "ambient",
                "session_id": f"amb_sess_{i}", "source": "synthetic_test", "license": "internal", "channel": "0",
            })
        with raw_csv.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

        manifest = self.root / "splits/manifest.csv"
        split_summary = prepare_audio_manifest(raw_csv, manifest, seed=7)
        self.assertTrue(split_summary["leakage_free"])
        self.assertEqual(split_summary["unique_sessions"], 6)

        model_out = self.root / "models/audio_cnn.pt"
        train_cfg = {
            "manifest": str(manifest),
            "output_dir": str(self.root / "runs/audio_train"),
            "model_output": str(model_out),
            "audio": {"sample_rate": 16000, "window_seconds": 0.5, "hop_seconds": 0.5, "n_mels": 32, "normalize": True},
            "augmentation": {"enable_train_only": True, "noise_prob": 0.2},
            "training": {"seed": 7, "epochs": 2, "batch_size": 2, "learning_rate": 1e-3, "threshold": 0.5, "device": "cpu"},
        }
        report = train_from_config(train_cfg, base_dir=self.root)
        self.assertTrue(model_out.is_file())
        self.assertIsNotNone(report["best_val"])
        self.assertIsNotNone(report["held_out_eval"])
        self.assertIn("synthetic_test", report["val_by_source"])
        self.assertIn("drone", report["val_by_label"])
        self.assertEqual([m["threshold"] for m in report["val_threshold_sweep"]], [0.5, 0.6, 0.7, 0.8, 0.85])

        # Verify saved checkpoint restores normalize=True and loads cleanly into runtime AudioClassifier!
        clf = AudioClassifier(model_out, sample_rate=16000, window_seconds=0.5, device="cpu")
        self.assertTrue(clf.extractor.normalize)
        pred = clf.predict_window(np.zeros(8000, dtype=np.float32), t_start=0.0, t_end=0.5)
        self.assertTrue(0.0 <= pred.drone_prob <= 1.0)

        # Verify per-window Log-Mel standardization is gain-invariant across microphone levels.
        import torch
        ext = LogMelExtractor(sample_rate=16000, n_mels=32, normalize=True)
        wave_a = torch.from_numpy((0.05 * np.sin(2 * np.pi * 440 * t)).astype(np.float32))
        wave_b = wave_a * 20.0
        self.assertTrue(torch.allclose(ext(wave_a), ext(wave_b), atol=1e-3))

    def test_load_mono_wav_auto_resamples_48khz_and_44100hz_to_16khz(self):
        wav48 = self.root / "tone_48k.wav"
        _write_wav(wav48, np.zeros(24000, dtype=np.float32), sr=48000)
        sig48 = load_mono_wav(wav48, expected_sr=16000)
        self.assertEqual(len(sig48), 8000)
        self.assertEqual(sig48.dtype, np.float32)

        wav44 = self.root / "tone_44k.wav"
        _write_wav(wav44, np.zeros(22050, dtype=np.float32), sr=44100)
        sig44 = load_mono_wav(wav44, expected_sr=16000)
        self.assertAlmostEqual(len(sig44), 8000, delta=2)

    def test_infer_session_id_and_audio_directory_scanner_with_balance_and_append(self):
        root = self.root / "audio_ds"
        d1 = root / "dads/drone"
        a1 = root / "dads/no_drone"
        hn = root / "local/servo"
        for d in (d1, a1, hn):
            d.mkdir(parents=True)
        self.assertEqual(infer_session_id(d1 / "vidA_frame_0042.wav", root), "dads__drone__vidA")

        for i in range(4):
            _write_wav(d1 / f"clip_{i}_0001.wav", np.zeros(1600, dtype=np.float32))
            _write_wav(a1 / f"bg_{i}_0001.wav", np.zeros(1600, dtype=np.float32))
            _write_wav(a1 / f"bg_{i}_0002.wav", np.zeros(1600, dtype=np.float32))
        _write_wav(hn / "servo_slew_01.wav", np.zeros(1600, dtype=np.float32))

        out_csv = self.root / "raw_audio.csv"
        res1 = scan_audio_directory(
            drone_dirs=[d1], ambient_dirs=[a1], hard_negative_dirs=[],
            output_csv=out_csv, source="DADS", license_name="academic",
            max_per_class=4, seed=1,
        )
        self.assertEqual(res1["added_counts"], {"drone": 4, "non_drone": 4})

        res2 = scan_audio_directory(
            drone_dirs=[], ambient_dirs=[], hard_negative_dirs=[hn],
            output_csv=out_csv, source="ReSpeaker_local", license_name="internal",
            channel=0, append=True,
        )
        self.assertEqual(res2["total_rows_in_csv"], 9)
        with out_csv.open(newline="") as f:
            rows = list(csv.DictReader(f))
        self.assertTrue(any(r["session_id"].startswith("ReSpeaker_local__hard_negative__") for r in rows))

    def test_import_yolo_and_coco_importers_and_clean_vision_resplit(self):
        # 1) YOLO importer with class remapping (class 2 -> 0 drone; class 1 discarded -> hard negative)
        y_img = self.root / "open_yolo/images"
        y_lbl = self.root / "open_yolo/labels"
        y_img.mkdir(parents=True)
        y_lbl.mkdir(parents=True)
        for name, txt in (
            ("flightA_frame_001.jpg", "2 0.5 0.5 0.1 0.1\n1 0.2 0.2 0.1 0.1\n"),
            ("flightA_frame_002.jpg", "2 0.4 0.5 0.1 0.1\n"),
            ("bird_frame_001.jpg", "1 0.5 0.5 0.2 0.2\n"),
        ):
            cv2.imwrite(str(y_img / name), np.zeros((32, 32, 3), dtype=np.uint8))
            (y_lbl / f"{Path(name).stem}.txt").write_text(txt)

        raw_csv = self.root / "raw_vision.csv"
        norm_dir = self.root / "norm_labels"
        y_res = import_yolo_directory(
            y_img, y_lbl, raw_csv, source="OpenYOLO", license_name="MIT",
            drone_class_ids={2}, normalized_labels_dir=norm_dir,
        )
        self.assertEqual(y_res["positive_images"], 2)
        self.assertEqual(y_res["negative_images"], 1)
        self.assertEqual(y_res["unique_sessions"], 2)  # flightA + bird
        with raw_csv.open(newline="") as f:
            y_rows = list(csv.DictReader(f))
        pos_row = next(r for r in y_rows if "flightA_frame_001" in r["image_path"])
        self.assertEqual(Path(pos_row["label_path"]).read_text().strip(), "0 0.5 0.5 0.1 0.1")

        # 2) COCO importer appended to the same raw_metadata.csv
        c_img = self.root / "coco/images"
        c_img.mkdir(parents=True)
        cv2.imwrite(str(c_img / "drone_seq_001.jpg"), np.zeros((100, 200, 3), dtype=np.uint8))
        cv2.imwrite(str(c_img / "sky_only_001.jpg"), np.zeros((100, 200, 3), dtype=np.uint8))
        coco_json = self.root / "coco/ann.json"
        coco_json.write_text(json.dumps({
            "categories": [{"id": 7, "name": "Drone"}, {"id": 8, "name": "bird"}],
            "images": [
                {"id": 1, "file_name": "drone_seq_001.jpg", "width": 200, "height": 100},
                {"id": 2, "file_name": "sky_only_001.jpg", "width": 200, "height": 100},
            ],
            "annotations": [
                {"id": 10, "image_id": 1, "category_id": 7, "bbox": [50, 25, 40, 20], "iscrowd": 0},
                {"id": 11, "image_id": 2, "category_id": 8, "bbox": [10, 10, 10, 10], "iscrowd": 0},
            ],
        }))
        c_res = import_coco_annotations(
            coco_json, c_img, self.root / "coco_labels", raw_csv,
            source="COCO_Drone", license_name="MIT", append=True,
        )
        self.assertEqual(c_res["positive_images"], 1)
        self.assertEqual(c_res["negative_images"], 1)
        self.assertEqual(c_res["total_rows_in_csv"], 5)

        # 3) Re-running prepare_vision_dataset into the same folder clears stale split files
        out_yolo = self.root / "yolo_out"
        stale = out_yolo / "images/train/stale_old.jpg"
        stale.parent.mkdir(parents=True)
        stale.write_bytes(b"stale")
        summary = prepare_vision_dataset(raw_csv, out_yolo, seed=5, copy_files=True)
        self.assertTrue(summary["leakage_free"])
        self.assertFalse(stale.exists())

    def test_vision_session_split_handles_hard_negatives_and_writes_dataset_yaml(self):
        img_dir = self.root / "imgs"
        img_dir.mkdir()
        raw_csv = self.root / "raw_vision.csv"
        rows = []
        for idx, sess in enumerate(("flight_a", "flight_b", "flight_c", "neg_birds")):
            img = img_dir / f"{sess}.jpg"
            cv2.imwrite(str(img), np.zeros((64, 64, 3), dtype=np.uint8))
            if sess != "neg_birds":
                lbl = img_dir / f"{sess}.txt"
                lbl.write_text("0 0.5 0.5 0.1 0.1\n")
                lbl_str = str(lbl)
            else:
                lbl_str = ""  # Hard negative background image -> empty label file
            rows.append({
                "image_path": str(img), "label_path": lbl_str, "session_id": sess,
                "source": "test", "license": "MIT",
            })
        with raw_csv.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

        out = self.root / "yolo_ds"
        summary = prepare_vision_dataset(raw_csv, out, seed=3, copy_files=True)
        self.assertTrue(summary["leakage_free"])
        self.assertEqual(summary["hard_negative_images"], 1)
        ds_yaml = yaml.safe_load((out / "dataset.yaml").read_text())
        self.assertEqual(ds_yaml["nc"], 1)
        self.assertEqual(ds_yaml["names"][0], "drone")

    def test_vision_training_kwargs_and_three_seed_aggregation(self):
        cfg = yaml.safe_load((Path(__file__).resolve().parents[1] / "configs/drone_train.yaml").read_text())
        w_base, kw_base = build_train_kwargs(cfg, mode="baseline", seed=0)
        self.assertEqual(w_base.name, "yolo11n.pt")
        self.assertEqual(kw_base["imgsz"], 960)
        self.assertEqual(kw_base["batch"], 8)
        self.assertTrue(kw_base["amp"])
        self.assertFalse(kw_base["cache"])
        self.assertEqual(kw_base["patience"], 20)
        self.assertNotIn("distill_model", kw_base)

        override_args = argparse.Namespace(
            data=Path("custom_ds.yaml"), weights=None, epochs=25, batch=4,
            imgsz=640, workers=2, device="cpu", name="v1_open", teacher=Path("t_best.pt"),
        )
        cfg_ov = apply_vision_cli_overrides(cfg, override_args, mode="student")
        w_stu, kw_stu = build_train_kwargs(cfg_ov, mode="student", seed=2)
        self.assertEqual(w_stu.name, "yolo11n.pt")
        self.assertIn("distill_model", kw_stu)
        self.assertEqual(kw_stu["dis"], 6.0)
        self.assertEqual(kw_stu["batch"], 4)
        self.assertEqual(kw_stu["epochs"], 25)
        self.assertEqual(kw_stu["name"], "v1_open_student_seed2")
        self.assertEqual(kw_stu["device"], "cpu")

        audio_cfg = yaml.safe_load((Path(__file__).resolve().parents[1] / "configs/audio_train.yaml").read_text())
        audio_ov = apply_audio_cli_overrides(
            audio_cfg,
            argparse.Namespace(manifest=Path("m.csv"), model_output=Path("out.pt"), epochs=12, batch_size=64, device="cpu", threshold=0.75),
        )
        self.assertEqual((audio_ov["training"]["epochs"], audio_ov["training"]["batch_size"], audio_ov["training"]["threshold"]), (12, 64, 0.75))

        agg = aggregate_seed_metrics([
            {"mAP50_95": 0.50, "mAP50": 0.80, "precision": 0.85, "recall": 0.75},
            {"mAP50_95": 0.54, "mAP50": 0.82, "precision": 0.87, "recall": 0.77},
            {"mAP50_95": 0.52, "mAP50": 0.81, "precision": 0.86, "recall": 0.76},
        ])
        self.assertAlmostEqual(agg["mAP50_95"]["mean"], 0.52, places=6)
        self.assertAlmostEqual(agg["mAP50_95"]["std"], 0.02, places=6)

    def test_camera_fov_pinhole_calculation(self):
        # Object 2 m wide at 1 m distance filling full frame -> 2 * atan(1) = 90 deg!
        fov = compute_fov_deg(object_size_m=2.0, distance_m=1.0, pixel_span=1920, frame_span=1920)
        self.assertAlmostEqual(fov, 90.0, places=6)
        # Half the frame width -> full scene 4 m at 1 m -> 2 * atan(2) ~= 126.87 deg
        wide = compute_fov_deg(object_size_m=2.0, distance_m=1.0, pixel_span=960, frame_span=1920)
        self.assertAlmostEqual(wide, 126.8698976, places=4)
        self.assertAlmostEqual(compute_pixel_span((100, 200), (400, 600)), 500.0, places=6)
        with self.assertRaises(ValueError):
            compute_pixel_span((50, 50), (50, 50))

    def test_live_vision_overlay_and_summary_helpers(self):
        from src.vision.processor import FrameResult
        from src.vision.target import Detection, TargetObservation

        frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
        det = Detection(bbox=(860.0, 440.0, 1060.0, 640.0), confidence=0.88, class_id=0, track_id=1)
        obs = TargetObservation(
            frame_id=3, t_frame=1.0, t_result=1.01,
            pan_at_frame_deg=0.0, tilt_at_frame_deg=0.0,
            target_bearing_deg=0.0, target_elevation_deg=0.0,
            target_id=1, bbox=det.bbox, confidence=0.88, valid=True,
        )
        res = FrameResult(frame_id=3, detections=(det,), target=obs, processing_ms=11.0, inference_ms=8.5)
        canvas = draw_live_overlay(
            frame, res,
            device_label="0", compute_label="cuda:0",
            capture_fps=30.0, inference_fps=85.0, frame_age_ms=12.4,
            conf_threshold=0.35, label="drone", recording=True, status_flash="Saved",
        )
        self.assertEqual(canvas.shape, frame.shape)
        self.assertEqual(int(frame.sum()), 0)  # Input frame must never be mutated
        self.assertGreater(int(canvas.sum()), 0)

        summary = summarize_live_run(
            frames=10, elapsed_s=2.0, capture_fps=30.0, dropped_frames=1,
            inference_ms_values=[8.0, 10.0, 12.0], frame_age_ms_values=[10.0, 15.0, 20.0],
            detected_frames=8, locked_frames=6, snapshots=["a.jpg"], recordings=[],
            device_label="0", frame_size=(1920, 1080),
        )
        self.assertEqual(summary["detection_rate_pct"], 80.0)
        self.assertEqual(summary["lock_rate_pct"], 60.0)
        self.assertAlmostEqual(summary["mean_inference_ms"], 10.0, places=2)

    def test_paired_ab_wilcoxon_bootstrap_and_mcnemar_analysis(self):
        run_dir = self.root / "ab_run"
        protocol = load_simulation_protocol()
        with ExperimentRun(run_dir, protocol, phase=Phase.DEVELOPMENT) as run:
            for scene in PAIRED_SCENARIOS:
                for mode in SearchStrategy:
                    run_trial(run, scene, mode)
        stats = analyze_trials(run_dir / "trials.csv")
        self.assertEqual(stats["paired_conditions"], 15)
        self.assertLess(stats["paired_acquisition_time_b_minus_a"]["median_diff_b_minus_a"], 0.0)
        self.assertTrue(stats["paired_acquisition_time_b_minus_a"]["significant_alpha_0_05"])
        self.assertEqual(stats["mode_b_audio_guided"]["cue_hit_count"], 15)
        self.assertEqual(exact_mcnemar_test(0, 6)["p_value"], 2.0 / 64.0)


if __name__ == "__main__":
    unittest.main()
