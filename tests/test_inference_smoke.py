"""Opt-in functional smoke on the local person fixture, not an accuracy evaluation.

Run VISION_SMOKE=1 .venv/bin/python -m unittest discover -s tests -v.
VISION_DEVICE defaults to cpu; set it to cuda:0 to exercise an available GPU.
This reuses one image and then blank frames. It measures neither realistic motion
tracking quality nor hardware performance, and never downloads weights or media.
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
    def test_person_tracking_loss_aging_and_reset(self) -> None:
        model_path = ROOT / "models/yolo11n.pt"
        image_path = ROOT / "data/test.jpg"
        for path in (model_path, image_path):
            if not path.is_file():
                self.fail(f"Requested smoke fixture is absent: {path}; no download attempted")

        frame = cv2.imread(str(image_path))
        self.assertIsNotNone(frame, f"Cannot decode person fixture: {image_path}")
        config = load_config(ROOT / "configs/person.yaml")
        self.assertEqual(config.model, model_path)
        self.assertEqual(config.lock_frames, 3)
        processor = VisionProcessor(
            config, device=os.environ.get("VISION_DEVICE", "cpu"), tracking=True
        )
        processor.warmup(frame)

        observed_ids = []
        for frame_id in range(3):
            result = processor.process(frame, frame_id=frame_id)
            self.assertTrue(result.detections, "The local fixture must contain a detectable person")
            self.assertTrue(all(item.class_id == processor.class_id for item in result.detections))
            ids = {item.track_id for item in result.detections if item.track_id is not None}
            self.assertTrue(ids, "Repeated person fixture must produce confirmed tracker IDs")
            observed_ids.append(ids)
            self.assertEqual(result.target.valid, frame_id == 2)

        locked_id = result.target.target_id
        self.assertIsNotNone(locked_id)
        self.assertTrue(all(locked_id in ids for ids in observed_ids))
        self.assertIsNotNone(result.target.bbox)

        # Empty detections must advance BoT-SORT rather than preserve stale tracks.
        blank = np.zeros_like(frame)
        for frame_id in range(3, 38):
            result = processor.process(blank, frame_id=frame_id)
            self.assertFalse(result.target.valid)
            self.assertEqual(result.target.target_id, locked_id)
            self.assertIsNone(result.target.bbox)
            self.assertIsNone(result.target.confidence)

        tracker = processor._model.predictor.trackers[0]
        self.assertEqual(tracker.frame_id, 38)
        self.assertLess(tracker.args.track_buffer, 35)
        self.assertFalse(any(item.track_id == locked_id for item in tracker.tracked_stracks))
        self.assertFalse(any(item.track_id == locked_id for item in tracker.lost_stracks))
        self.assertTrue(any(item.track_id == locked_id for item in tracker.removed_stracks))

        processor.reset()
        self.assertEqual(tracker.frame_id, 0)
        self.assertFalse(tracker.tracked_stracks)
        self.assertFalse(tracker.lost_stracks)
        self.assertFalse(tracker.removed_stracks)
        restarted = processor.process(frame, frame_id=0)
        self.assertTrue(restarted.detections)
        self.assertFalse(restarted.target.valid)
        self.assertIsNone(restarted.target.target_id)


if __name__ == "__main__":
    unittest.main()
