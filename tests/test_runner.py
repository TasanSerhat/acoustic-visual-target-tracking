"""Check offline file replay and output contracts without model weights or GPU inference."""

import contextlib
import io
import json
import tempfile
import unittest
from importlib.metadata import PackageNotFoundError
from pathlib import Path
from unittest.mock import Mock, patch

import cv2
import numpy as np

from src.vision.config import VisionConfig
from src.vision.processor import FrameResult
from src.vision.runner import FileInput, annotate, run
from src.vision.target import Detection, TargetObservation


def frame_result(frame_id=0, *, tracked=False):
    detection = Detection((10.0, 30.0, 35.0, 45.0), 0.8, 0, 1 if tracked else None)
    target = TargetObservation(
        frame_id=frame_id, t_frame=1.0, t_result=1.01,
        pan_at_frame_deg=0.0, tilt_at_frame_deg=0.0,
        target_bearing_deg=5.0 if tracked else None,
        target_elevation_deg=1.0 if tracked else None,
        target_id=1 if tracked else None,
        bbox=detection.bbox if tracked else None,
        confidence=0.8 if tracked else None,
        valid=tracked,
    )
    return FrameResult(frame_id, (detection,), target, processing_ms=10.0, inference_ms=4.0)


def capture_for(frames, *, fps=25.0, expected=2.0, opened=True):
    capture = Mock()
    capture.isOpened.return_value = opened
    capture.get.side_effect = lambda prop: fps if prop == cv2.CAP_PROP_FPS else expected
    capture.read.side_effect = [(True, frame) for frame in frames] + [(False, None)]
    return capture


class TemporaryMediaTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)
        self.frame = np.zeros((48, 64, 3), dtype=np.uint8)

    def image(self, name="image.png"):
        path = self.directory / name
        self.assertTrue(cv2.imwrite(str(path), self.frame))
        return path

    def video_path(self):
        path = self.directory / "fixture.avi"
        path.touch()
        return path


class FileInputTests(TemporaryMediaTest):
    def test_missing_file_and_unsupported_extension_fail_without_decoder(self):
        unsupported = self.directory / "input.txt"
        unsupported.write_text("not media")
        with patch("src.vision.runner.cv2.VideoCapture") as capture:
            with self.assertRaises(FileNotFoundError):
                FileInput(self.directory / "missing.mp4")
            with self.assertRaisesRegex(ValueError, "Unsupported media extension"):
                FileInput(unsupported)
        capture.assert_not_called()

    def test_image_is_decoded_once_with_host_timestamp(self):
        media = FileInput(self.image())
        with patch("src.vision.runner.monotonic", return_value=42.0):
            decoded, timestamp = media.read()
        np.testing.assert_array_equal(decoded, self.frame)
        self.assertEqual(timestamp, 42.0)
        self.assertIsNone(media.read())
        media.close()

    def test_early_video_end_is_reported_instead_of_success(self):
        capture = capture_for([self.frame], expected=2.0)
        with patch("src.vision.runner.cv2.VideoCapture", return_value=capture):
            media = FileInput(self.video_path())
            try:
                media.read()
                with self.assertRaisesRegex(ValueError, "decoded 1 of 2"):
                    media.read()
            finally:
                media.close()
        capture.release.assert_called_once()


class RunnerTests(TemporaryMediaTest):
    def setUp(self):
        super().setUp()
        self.config = VisionConfig(self.directory / "model.pt")
        self.output = self.directory / "output"
        self.processor = Mock(device="cpu", device_name="CPU", class_id=0)
        self.processor.warmup.return_value = 0.5
        self.processor.process.return_value = frame_result()
        model_patch = patch("src.vision.runner.VisionProcessor", return_value=self.processor)
        self.processor_class = model_patch.start()
        self.addCleanup(model_patch.stop)
        versions = patch("src.vision.runner.version", return_value="fixture")
        versions.start()
        self.addCleanup(versions.stop)
        stdout = contextlib.redirect_stdout(io.StringIO())
        stderr = contextlib.redirect_stderr(io.StringIO())
        stdout.__enter__()
        stderr.__enter__()
        self.addCleanup(stdout.__exit__, None, None, None)
        self.addCleanup(stderr.__exit__, None, None, None)

    def test_existing_output_is_never_overwritten(self):
        self.output.mkdir()
        sentinel = self.output / "keep.txt"
        sentinel.write_text("keep")
        with self.assertRaises(FileExistsError):
            run(source=self.image(), config=self.config, output=self.output)
        self.assertEqual(sentinel.read_text(), "keep")
        self.processor_class.assert_not_called()

    def test_image_summary_separates_warmup_processing_and_loop_timing(self):
        with patch("src.vision.runner.perf_counter", side_effect=[10.0, 12.0, 13.0, 15.0]):
            summary = run(source=self.image(), config=self.config, output=self.output, save_media=False)
        self.assertEqual(summary["status"], "completed")
        self.assertEqual(summary["mode"], "detect")
        self.assertEqual(summary["frames"], 1)
        self.assertNotIn("lap", summary["versions"])
        self.assertEqual(json.loads((self.output / "summary.json").read_text()), summary)

    def test_still_image_summary_tolerates_absent_optional_package_metadata(self):
        def installed(name):
            if name == "opencv-python":
                raise PackageNotFoundError(name)
            return "fixture"

        with patch("src.vision.runner.version", side_effect=installed):
            summary = run(source=self.image(), config=self.config, output=self.output, save_media=False)
        self.assertIsNone(summary["versions"]["opencv-python"])
        self.assertEqual(summary["versions"]["ultralytics"], "fixture")

    def test_video_frame_limit_and_angle_space_mode_recorded(self):
        captures = [capture_for([self.frame]), capture_for([self.frame, self.frame])]
        self.processor.process.side_effect = [frame_result(0, tracked=True), frame_result(1, tracked=True)]
        with patch("src.vision.runner.cv2.VideoCapture", side_effect=captures):
            summary = run(source=self.video_path(), config=self.config, output=self.output,
                          save_media=False, max_frames=2)
        self.assertEqual(summary["status"], "frame_limit")
        self.assertEqual(summary["mode"], "track_angle_space")
        self.assertEqual(summary["frames_with_valid_target"], 2)

    def test_annotation_never_mutates_the_input_frame(self):
        original = self.frame.copy()
        annotated = annotate(self.frame, frame_result(tracked=True), label="drone", device="cpu")
        np.testing.assert_array_equal(self.frame, original)
        self.assertFalse(np.shares_memory(annotated, self.frame))


if __name__ == "__main__":
    unittest.main()
