"""Exercise configuration and frame contracts without inference or network access."""

import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from src.vision.config import VisionConfig, load_config
from src.vision.processor import VisionProcessor, select_device


class ConfigTests(unittest.TestCase):
    def test_profile_paths_are_relative_to_profile(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            profile = Path(directory) / "person.yaml"
            profile.write_text("model: weights/person.pt\ntracker: tracking/botsort.yaml\n")
            config = load_config(profile)
            self.assertEqual(config.model, Path(directory) / "weights/person.pt")
            self.assertEqual(config.tracker, Path(directory) / "tracking/botsort.yaml")
            self.assertEqual((config.imgsz, config.confidence, config.lock_frames), (640, 0.35, 3))
            self.assertEqual(config.target_class, "person")

    def test_malformed_profiles_are_rejected(self) -> None:
        profiles = (
            "[]",
            "",
            "model: person.pt\ntracker: botsort.yaml\ntypo: 1",
            "tracker: botsort.yaml",
            "model: person.pt",
            "model: 1\ntracker: botsort.yaml",
            "model: person.pt\ntracker: ' '",
        )
        with tempfile.TemporaryDirectory() as directory:
            profile = Path(directory) / "person.yaml"
            for contents in profiles:
                with self.subTest(contents=contents):
                    profile.write_text(contents)
                    with self.assertRaises(ValueError):
                        load_config(profile)

    def test_invalid_runtime_values_are_rejected(self) -> None:
        for field, values in (
            ("confidence", (0, -0.1, 1.1, float("nan"), float("inf"), True, "0.35")),
            ("imgsz", (0, -1, 640.0, True)),
            ("lock_frames", (0, -1, 3.0, True)),
            ("target_class", ("", " ", None, 0)),
        ):
            for value in values:
                with self.subTest(field=field, value=value):
                    with self.assertRaises(ValueError):
                        VisionConfig(Path("model.pt"), Path("tracker.yaml"), **{field: value})


class DeviceTests(unittest.TestCase):
    def test_auto_uses_cuda_when_available_and_cpu_otherwise(self) -> None:
        for available, expected in ((True, "cuda:0"), (False, "cpu")):
            with self.subTest(available=available), patch(
                "src.vision.processor.torch.cuda.is_available", return_value=available
            ):
                self.assertEqual(select_device(), expected)

    def test_explicit_cpu_does_not_query_cuda(self) -> None:
        with patch("src.vision.processor.torch.cuda.is_available") as available:
            self.assertEqual(select_device("cpu"), "cpu")
            available.assert_not_called()

    def test_cuda_alias_and_valid_index_are_normalized(self) -> None:
        with patch("src.vision.processor.torch.cuda.is_available", return_value=True), patch(
            "src.vision.processor.torch.cuda.device_count", return_value=2
        ):
            self.assertEqual(select_device("cuda"), "cuda:0")
            self.assertEqual(select_device("cuda:01"), "cuda:1")

    def test_unavailable_explicit_cuda_does_not_fall_back(self) -> None:
        for available, count, requested in ((False, 0, "cuda"), (True, 1, "cuda:1")):
            with self.subTest(requested=requested), patch(
                "src.vision.processor.torch.cuda.is_available", return_value=available
            ), patch("src.vision.processor.torch.cuda.device_count", return_value=count):
                with self.assertRaisesRegex(ValueError, "unavailable"):
                    select_device(requested)

    def test_unsupported_device_syntax_is_rejected(self) -> None:
        for requested in ("0", "mps", "cuda:-1", "cuda:", "cpu:0"):
            with self.subTest(requested=requested):
                with self.assertRaisesRegex(ValueError, "device must"):
                    select_device(requested)


class FakeBoxes:
    """The small CPU box interface returned by Ultralytics detection results."""

    def __init__(self, *, ids=None, count=1):
        self.xyxy = np.array([[1, 2, 11, 22]] * count, dtype=float).reshape(count, 4)
        self.conf = np.array([0.8] * count)
        self.cls = np.array([3] * count)
        self.id = None if ids is None else np.array(ids)
        self.is_track = ids is not None

    def cpu(self):
        return self

    def __len__(self):
        return len(self.conf)


def prediction(*, ids=None, count=1):
    return [SimpleNamespace(boxes=FakeBoxes(ids=ids, count=count), speed={"inference": 5.25})]


class ProcessorTests(unittest.TestCase):
    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        directory = Path(temporary.name)
        model_path = directory / "fixture.pt"
        model_path.write_bytes(b"placeholder; mocked YOLO never reads this")
        tracker_path = directory / "botsort.yaml"
        tracker_path.write_text("tracker_type: botsort\nwith_reid: false\n")
        self.config = VisionConfig(model=model_path, tracker=tracker_path)
        self.tracker = Mock()
        self.model = Mock(task="detect", names={3: "person", 4: "chair"})
        self.model.predictor = SimpleNamespace(trackers=[self.tracker])
        self.model.track.return_value = prediction(ids=[7])
        self.model.predict.return_value = prediction()
        self.yolo = Mock(return_value=self.model)
        fake_ultralytics = SimpleNamespace(YOLO=self.yolo)
        modules = patch.dict(sys.modules, {"ultralytics": fake_ultralytics})
        modules.start()
        self.addCleanup(modules.stop)
        installed_lap = patch("src.vision.processor.find_spec", return_value=object())
        installed_lap.start()
        self.addCleanup(installed_lap.stop)
        self.frame = np.zeros((48, 64, 3), dtype=np.uint8)

    def processor(self, **kwargs):
        return VisionProcessor(self.config, device="cpu", **kwargs)

    def test_missing_weights_fail_before_yolo_construction(self) -> None:
        missing = VisionConfig(self.config.model.parent / "missing.pt", self.config.tracker)
        with self.assertRaisesRegex(FileNotFoundError, "Local model weights not found"):
            VisionProcessor(missing, device="cpu")
        self.yolo.assert_not_called()

    def test_tracker_validation_precedes_model_construction(self) -> None:
        for contents in (
            "tracker_type: bytetrack\nwith_reid: false",
            "tracker_type: botsort\nwith_reid: true",
            "tracker_type: botsort",
        ):
            with self.subTest(contents=contents):
                self.config.tracker.write_text(contents)
                with self.assertRaises(ValueError):
                    self.processor()
        self.yolo.assert_not_called()

    def test_missing_lap_has_clear_setup_error_without_model_construction(self) -> None:
        with patch("src.vision.processor.find_spec", return_value=None):
            with self.assertRaisesRegex(RuntimeError, "requires lap"):
                self.processor()
        self.yolo.assert_not_called()

    def test_model_must_be_detector_with_unique_target_class(self) -> None:
        cases = (("segment", {0: "person"}), ("detect", {0: "chair"}),
                 ("detect", {0: "person", 1: "person"}))
        for task, names in cases:
            with self.subTest(task=task, names=names):
                self.model.task, self.model.names = task, names
                with self.assertRaises(ValueError):
                    self.processor()

    def test_tracking_contract_and_named_class_filter(self) -> None:
        processor = self.processor()
        for frame_id in range(3):
            result = processor.process(self.frame, frame_id=frame_id)
        self.assertEqual(processor.class_id, 3)
        args = self.model.track.call_args.kwargs
        self.assertIs(args["source"], self.frame)
        self.assertEqual(args["classes"], [3])
        self.assertEqual((args["conf"], args["imgsz"], args["device"]), (0.35, 640, "cpu"))
        self.assertTrue(args["persist"])
        self.assertFalse(args["save"])
        self.assertFalse(args["show"])
        self.assertEqual(args["tracker"], str(self.config.tracker))
        self.assertEqual(result.frame_id, 2)
        self.assertEqual(result.detections[0].bbox, (1.0, 2.0, 11.0, 22.0))
        self.assertEqual(result.detections[0].track_id, 7)
        self.assertTrue(result.target.valid)
        self.assertEqual(result.target.target_id, 7)
        self.assertGreaterEqual(result.target.t_result, result.target.t_frame)
        self.assertGreaterEqual(result.processing_ms, 0)
        self.assertEqual(result.inference_ms, 5.25)
        self.model.predict.assert_not_called()

    def test_still_images_use_prediction_without_lock_or_tracker_requirement(self) -> None:
        self.config.tracker.unlink()
        processor = self.processor(tracking=False)
        result = processor.process(self.frame, frame_id=0)
        self.model.predict.assert_called_once()
        self.model.track.assert_not_called()
        self.assertIsNone(result.detections[0].track_id)
        self.assertFalse(result.target.valid)

    def test_unconfirmed_and_empty_detections_are_valid_frame_results(self) -> None:
        processor = self.processor()
        self.model.track.side_effect = [prediction(), prediction(count=0)]
        unconfirmed = processor.process(self.frame, frame_id=0)
        empty = processor.process(self.frame, frame_id=1)
        self.assertIsNone(unconfirmed.detections[0].track_id)
        self.assertFalse(unconfirmed.target.valid)
        self.assertEqual(empty.detections, ())
        self.assertFalse(empty.target.valid)

    def test_invalid_frames_and_frame_order_fail_before_inference(self) -> None:
        processor = self.processor()
        for frame in (None, np.zeros((0, 2, 3), dtype=np.uint8),
                      np.zeros((2, 2), dtype=np.uint8), np.zeros((2, 2, 3), dtype=float)):
            with self.subTest(shape=getattr(frame, "shape", None)):
                with self.assertRaisesRegex(ValueError, "frame must"):
                    processor.process(frame, frame_id=0)
        for frame_id in (-1, True, 0.5):
            with self.subTest(frame_id=frame_id):
                with self.assertRaisesRegex(ValueError, "frame_id"):
                    processor.process(self.frame, frame_id=frame_id)
        self.model.track.assert_not_called()
        processor.process(self.frame, frame_id=5)
        for frame_id in (5, 4):
            with self.subTest(frame_id=frame_id):
                with self.assertRaisesRegex(ValueError, "strictly increasing"):
                    processor.process(self.frame, frame_id=frame_id)
        self.assertEqual(self.model.track.call_count, 1)

    def test_invalid_timestamps_do_not_advance_sequence(self) -> None:
        processor = self.processor()
        with patch("src.vision.processor.monotonic", return_value=100.0):
            for t_frame in (-1.0, float("nan"), float("inf"), 101.0, "99", [99.0], True):
                with self.subTest(t_frame=t_frame):
                    with self.assertRaisesRegex(ValueError, "t_frame"):
                        processor.process(self.frame, frame_id=0, t_frame=t_frame)
            self.model.track.assert_not_called()
            processor.process(self.frame, frame_id=0, t_frame=99.0)
            with self.assertRaisesRegex(ValueError, "t_frame"):
                processor.process(self.frame, frame_id=1, t_frame=98.0)
            self.assertEqual(self.model.track.call_count, 1)
            default_time = processor.process(self.frame, frame_id=1, t_frame=None)
            self.assertEqual(default_time.target.t_frame, 100.0)

    def test_reset_clears_target_tracker_and_frame_order(self) -> None:
        processor = self.processor()
        for frame_id in range(3):
            result = processor.process(self.frame, frame_id=frame_id)
        self.assertTrue(result.target.valid)
        processor.reset()
        self.tracker.reset.assert_called_once()
        restarted = processor.process(self.frame, frame_id=0)
        self.assertFalse(restarted.target.valid)
        self.assertIsNone(restarted.target.target_id)

    def test_warmup_resets_sequence_before_measured_frames(self) -> None:
        processor = self.processor()
        self.assertGreaterEqual(processor.warmup(self.frame), 0)
        self.tracker.reset.assert_called_once()
        first = processor.process(self.frame, frame_id=0)
        self.assertFalse(first.target.valid)
        self.assertIsNone(first.target.target_id)

    def test_cuda_processing_synchronizes_timing_boundaries(self) -> None:
        processor = self.processor()
        processor.device = "cuda:0"
        with patch("src.vision.processor.torch.cuda.synchronize") as synchronize:
            processor.process(self.frame, frame_id=0)
        self.assertEqual(synchronize.call_count, 2)
        synchronize.assert_called_with("cuda:0")
        self.assertEqual(self.model.track.call_args.kwargs["device"], "cuda:0")


if __name__ == "__main__":
    unittest.main()
