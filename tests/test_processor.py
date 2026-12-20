"""Exercise full-frame VisionProcessor (no BoT-SORT / lap) and LatestFrameSlot."""

import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import cv2
import numpy as np

from src.vision.camera import LatestFrameSlot, select_camera_backend
from src.vision.config import VisionConfig, load_config
from src.vision.processor import VisionProcessor, select_device


class ConfigTests(unittest.TestCase):
    def test_profile_paths_are_relative_to_profile_and_default_imgsz_is_960(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            profile = Path(directory) / "drone.yaml"
            profile.write_text("model: weights/drone_student.pt\ntarget_class: drone\n")
            config = load_config(profile)
            self.assertEqual(config.model, Path(directory) / "weights/drone_student.pt")
            self.assertEqual((config.imgsz, config.confidence, config.lock_frames), (960, 0.35, 3))
            self.assertEqual(config.target_class, "drone")

    def test_malformed_profiles_are_rejected(self) -> None:
        profiles = ("[]", "", "model: person.pt\ntypo: 1", "target_class: person", "model: 1", "model: ' '")
        with tempfile.TemporaryDirectory() as directory:
            profile = Path(directory) / "person.yaml"
            for contents in profiles:
                with self.subTest(contents=contents):
                    profile.write_text(contents)
                    with self.assertRaises(ValueError):
                        load_config(profile)

    def test_invalid_runtime_values_are_rejected(self) -> None:
        for field, values in (
            ("confidence", (0, -0.1, 1.1, float("nan"), True, "0.35")),
            ("imgsz", (0, -1, 960.0, True)),
            ("lock_frames", (0, -1, 3.0, True)),
            ("target_class", ("", " ", None, 0)),
            ("hfov_deg", (0, 180, -10)),
            ("camera_sign", (0, 2)),
        ):
            for value in values:
                with self.subTest(field=field, value=value):
                    with self.assertRaises(ValueError):
                        VisionConfig(Path("model.pt"), **{field: value})


class DeviceTests(unittest.TestCase):
    def test_auto_and_explicit_device_selection(self) -> None:
        with patch("src.vision.processor.torch.cuda.is_available", return_value=True):
            self.assertEqual(select_device(), "cuda:0")
        with patch("src.vision.processor.torch.cuda.is_available", return_value=False):
            self.assertEqual(select_device(), "cpu")
            with self.assertRaisesRegex(ValueError, "unavailable"):
                select_device("cuda")
        with patch("src.vision.processor.torch.cuda.is_available") as available:
            self.assertEqual(select_device("cpu"), "cpu")
            available.assert_not_called()
        for bad in ("0", "mps", "cuda:-1", "cuda:", "cpu:0"):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "device must"):
                select_device(bad)


class FakeBoxes:
    def __init__(self, *, count=1):
        self.xyxy = np.array([[22.0, 14.0, 42.0, 34.0]] * count, dtype=float).reshape(count, 4)
        self.conf = np.array([0.8] * count)
        self.cls = np.array([0] * count)

    def cpu(self):
        return self

    def __len__(self):
        return len(self.conf)


def prediction(*, count=1):
    return [SimpleNamespace(boxes=FakeBoxes(count=count), speed={"inference": 5.25})]


class ProcessorTests(unittest.TestCase):
    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        directory = Path(temporary.name)
        model_path = directory / "drone_student.pt"
        model_path.write_bytes(b"placeholder")
        self.config = VisionConfig(model=model_path, target_class="drone", imgsz=960)
        self.model = Mock(task="detect", names={0: "drone"})
        self.model.predict.return_value = prediction()
        self.yolo = Mock(return_value=self.model)
        modules = patch.dict(sys.modules, {"ultralytics": SimpleNamespace(YOLO=self.yolo)})
        modules.start()
        self.addCleanup(modules.stop)
        self.frame = np.zeros((48, 64, 3), dtype=np.uint8)

    def processor(self, **kwargs):
        return VisionProcessor(self.config, device="cpu", **kwargs)

    def test_missing_weights_fail_before_yolo_construction(self) -> None:
        missing = VisionConfig(self.config.model.parent / "missing.pt", target_class="drone")
        with self.assertRaisesRegex(FileNotFoundError, "Local model weights not found"):
            VisionProcessor(missing, device="cpu")
        self.yolo.assert_not_called()

    def test_target_class_matching_is_case_insensitive_and_lists_available_classes(self) -> None:
        self.model.names = {0: "Drone"}
        processor = self.processor()
        self.assertEqual(processor.class_id, 0)

        self.model.names = {0: "UAV"}
        with self.assertRaisesRegex(ValueError, "available: \\['UAV'\\]"):
            self.processor()

    def test_full_frame_predict_and_angle_space_tracking_without_botsort(self) -> None:
        processor = self.processor()
        for frame_id in range(3):
            result = processor.process(self.frame, frame_id=frame_id, pan_at_frame_deg=15.0, tilt_at_frame_deg=2.0)
        args = self.model.predict.call_args.kwargs
        self.assertEqual((args["classes"], args["conf"], args["imgsz"], args["device"]), ([0], 0.35, 960, "cpu"))
        self.model.track.assert_not_called()
        self.assertTrue(result.target.valid)
        self.assertEqual(result.target.target_id, 1)
        self.assertEqual(result.target.pan_at_frame_deg, 15.0)
        self.assertAlmostEqual(result.target.target_bearing_deg, 15.0, places=4)
        self.assertEqual(result.inference_ms, 5.25)

    def test_still_images_skip_tracking_lock(self) -> None:
        processor = self.processor(tracking=False)
        result = processor.process(self.frame, frame_id=0)
        self.model.predict.assert_called_once()
        self.assertIsNone(result.detections[0].track_id)
        self.assertFalse(result.target.valid)

    def test_invalid_frames_timestamps_and_reset(self) -> None:
        processor = self.processor()
        with self.assertRaisesRegex(ValueError, "frame must"):
            processor.process(np.zeros((2, 2), dtype=np.uint8), frame_id=0)
        for fid in range(3):
            res = processor.process(self.frame, frame_id=fid)
        self.assertTrue(res.target.valid)
        processor.reset()
        restarted = processor.process(self.frame, frame_id=0)
        self.assertFalse(restarted.target.valid)

    def test_latest_frame_slot_overwrites_stale_frames(self) -> None:
        slot = LatestFrameSlot()
        slot.put(self.frame, 1.0, 0)
        slot.put(self.frame, 1.033, 1)
        slot.put(self.frame, 1.066, 2)
        self.assertEqual(slot.dropped_frames, 2)
        latest = slot.take_latest()
        self.assertIsNotNone(latest)
        self.assertEqual(latest.frame_id, 2)
        self.assertIsNone(slot.take_latest())
        self.assertGreater(slot.capture_fps, 20.0)

    def test_select_camera_backend_per_platform(self) -> None:
        with patch("src.vision.camera.sys.platform", "linux"):
            expected = int(cv2.CAP_V4L2) if hasattr(cv2, "CAP_V4L2") else int(cv2.CAP_ANY)
            self.assertEqual(select_camera_backend(), expected)
        with patch("src.vision.camera.sys.platform", "win32"):
            expected = (
                int(cv2.CAP_MSMF) if hasattr(cv2, "CAP_MSMF")
                else int(cv2.CAP_DSHOW) if hasattr(cv2, "CAP_DSHOW")
                else int(cv2.CAP_ANY)
            )
            self.assertEqual(select_camera_backend(), expected)
        with patch("src.vision.camera.sys.platform", "darwin"):
            self.assertEqual(select_camera_backend(), int(cv2.CAP_ANY))


if __name__ == "__main__":
    unittest.main()
