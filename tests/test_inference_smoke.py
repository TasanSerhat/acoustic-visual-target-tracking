"""Opt-in functional smoke on local person fixture (full-frame YOLO11 + AngleSpaceTracker).

Run VISION_SMOKE=1 .venv/bin/python -m unittest discover -s tests -p test_inference_smoke.py -v.
Never downloads weights or media; skipped in normal CI.
"""

import os
import unittest
from pathlib import Path

import cv2
import numpy as np

from src.vision.config import load_config
from src.vision.processor import VisionProcessor


ROOT = Path(__file__).resolve().parents[1]


@unittest.skipUnless(os.environ.get("VISION_SMOKE") == "1", "set VISION_SMOKE=1 for local inference")
class LocalInferenceSmokeTests(unittest.TestCase):
    def test_person_full_frame_angle_space_tracking_loss_and_reset(self) -> None:
        model_path = ROOT / "models/yolo11n.pt"
        image_path = ROOT / "data/test.jpg"
        for path in (model_path, image_path):
            if not path.is_file():
                self.fail(f"Requested smoke fixture is absent: {path}; no download attempted")

        frame = cv2.imread(str(image_path))
        self.assertIsNotNone(frame, f"Cannot decode person fixture: {image_path}")
        config = load_config(ROOT / "configs/person.yaml")
        self.assertEqual(config.model, model_path)
        self.assertEqual(config.imgsz, 960)
        self.assertEqual(config.lock_frames, 3)
        processor = VisionProcessor(config, device=os.environ.get("VISION_DEVICE", "cpu"), tracking=True)
        processor.warmup(frame)

        for frame_id in range(3):
            result = processor.process(frame, frame_id=frame_id, pan_at_frame_deg=10.0, tilt_at_frame_deg=0.0)
            self.assertTrue(result.detections, "The local fixture must contain a detectable person")
            self.assertEqual(result.target.valid, frame_id == 2)

        locked_id = result.target.target_id
        self.assertIsNotNone(locked_id)
        self.assertIsNotNone(result.target.target_bearing_deg)
        self.assertIsNotNone(result.target.bbox)

        blank = np.zeros_like(frame)
        for frame_id in range(3, 8):
            missed = processor.process(blank, frame_id=frame_id, pan_at_frame_deg=10.0, tilt_at_frame_deg=0.0)
            self.assertFalse(missed.target.valid)
            self.assertEqual(missed.target.target_id, locked_id)
            self.assertIsNone(missed.target.bbox)

        processor.reset()
        restarted = processor.process(frame, frame_id=0)
        self.assertTrue(restarted.detections)
        self.assertFalse(restarted.target.valid)
        self.assertIsNone(restarted.target.target_id)


if __name__ == "__main__":
    unittest.main()
