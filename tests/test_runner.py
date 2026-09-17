"""Check file replay and output contracts without model weights or GPU inference."""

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
    detection = Detection((10.0, 30.0, 35.0, 45.0), 0.8, 0, 7 if tracked else None)
    target = TargetObservation(
        frame_id, 1.0, 1.01, 7 if tracked else None,
        detection.bbox if tracked else None, 0.8 if tracked else None, tracked,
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
        path.touch()  # VideoCapture is mocked in the tests that use this path.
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
        self.assertEqual(media.count, 1)
        media.close()

    def test_corrupt_image_is_a_decode_error(self):
        source = self.directory / "corrupt.png"
        source.write_bytes(b"not an image")
        media = FileInput(source)
        with self.assertRaisesRegex(ValueError, "Could not decode any frames"):
            media.read()

    def test_video_open_failure_releases_decoder(self):
        capture = capture_for([], opened=False)
        with patch("src.vision.runner.cv2.VideoCapture", return_value=capture):
            with self.assertRaisesRegex(ValueError, "Could not open video"):
                FileInput(self.video_path())
        capture.release.assert_called_once()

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

    def test_unknown_video_metadata_is_preserved_as_unknown(self):
        for fps, expected in ((float("nan"), float("inf")), (0.0, 0.0)):
            with self.subTest(fps=fps, expected=expected):
                capture = capture_for([self.frame], fps=fps, expected=expected)
                with patch("src.vision.runner.cv2.VideoCapture", return_value=capture):
                    media = FileInput(self.video_path())
                    try:
                        self.assertIsNone(media.fps)
                        self.assertIsNone(media.expected_frames)
                        self.assertIsNotNone(media.read())
                        self.assertIsNone(media.read())
                    finally:
                        media.close()


class RunnerTests(TemporaryMediaTest):
    def setUp(self):
        super().setUp()
        self.config = VisionConfig(self.directory / "model.pt", self.directory / "botsort.yaml")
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
        # Keep ordinary test output readable; the saved summary is checked directly.
        stdout = contextlib.redirect_stdout(io.StringIO())
        stderr = contextlib.redirect_stderr(io.StringIO())
        stdout.__enter__()
        stderr.__enter__()
        self.addCleanup(stdout.__exit__, None, None, None)
        self.addCleanup(stderr.__exit__, None, None, None)

    def test_existing_output_is_never_overwritten(self):
        self.output.mkdir()
        sentinel = self.output / "keep.txt"
        sentinel.write_text("keep existing results")
        with self.assertRaises(FileExistsError):
            run(source=self.image(), config=self.config, output=self.output)
        self.assertEqual(sentinel.read_text(), "keep existing results")
        self.assertEqual(list(self.output.iterdir()), [sentinel])
        self.processor_class.assert_not_called()

    def test_invalid_frame_limits_fail_before_model_or_outputs(self):
        for value in (0, -1, True, 1.5):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "positive integer"):
                run(source=self.directory / "unused.png", config=self.config,
                    output=self.output, max_frames=value)
        self.processor_class.assert_not_called()
        self.assertFalse(self.output.exists())

    def test_corrupt_input_fails_before_model_or_outputs(self):
        source = self.directory / "corrupt.png"
        source.write_bytes(b"not an image")
        with self.assertRaisesRegex(ValueError, "Could not decode any frames"):
            run(source=source, config=self.config, output=self.output)
        self.processor_class.assert_not_called()
        self.assertFalse(self.output.exists())

    def test_image_summary_separates_warmup_processing_and_loop_timing(self):
        with patch("src.vision.runner.perf_counter", side_effect=[10.0, 12.0, 13.0, 15.0]):
            summary = run(source=self.image(), config=self.config, output=self.output, save_media=False)
        self.assertEqual(summary["status"], "completed")
        self.assertEqual(summary["mode"], "detect")
        self.assertEqual(summary["frames"], 1)
        self.assertEqual(summary["frames_with_detections"], 1)
        self.assertEqual(summary["frames_with_valid_target"], 0)
        self.assertEqual(summary["warmup_seconds"], 0.5)
        self.assertEqual(summary["startup_seconds"], 2.0)
        self.assertEqual(summary["mean_inference_ms"], 4.0)
        self.assertEqual(summary["mean_processing_ms"], 10.0)
        self.assertEqual(summary["processing_fps"], 100.0)
        self.assertEqual(summary["loop_seconds"], 2.0)
        self.assertEqual(summary["loop_fps"], 0.5)
        self.assertEqual(json.loads((self.output / "summary.json").read_text()), summary)
        records = [json.loads(line) for line in (self.output / "frames.jsonl").read_text().splitlines()]
        self.assertEqual(len(records), 1)
        self.assertIsNone(records[0]["source_time_seconds"])
        self.assertFalse((self.output / "annotated.jpg").exists())
        self.processor_class.assert_called_once_with(self.config, device="auto", tracking=False)
        self.processor.warmup.assert_called_once()
        self.processor.process.assert_called_once()

    def test_annotated_image_is_saved_and_readable(self):
        run(source=self.image(), config=self.config, output=self.output)
        saved = cv2.imread(str(self.output / "annotated.jpg"))
        self.assertIsNotNone(saved)
        self.assertEqual(saved.shape, self.frame.shape)
        self.assertGreater(np.count_nonzero(saved), 0)

    def test_still_image_summary_tolerates_absent_optional_package_metadata(self):
        def installed(name):
            if name in ("lap", "opencv-python"):
                raise PackageNotFoundError(name)
            return "fixture"

        with patch("src.vision.runner.version", side_effect=installed):
            summary = run(source=self.image(), config=self.config, output=self.output, save_media=False)
        self.assertEqual(summary["status"], "completed")
        self.assertIsNone(summary["versions"]["lap"])
        self.assertIsNone(summary["versions"]["opencv-python"])
        self.assertEqual(summary["versions"]["ultralytics"], "fixture")

    def test_still_image_preview_wait_is_excluded_from_runtime(self):
        with contextlib.ExitStack() as stack:
            stack.enter_context(patch("src.vision.runner.ensure_display"))
            for name in ("namedWindow", "imshow", "destroyWindow"):
                stack.enter_context(patch(f"src.vision.runner.cv2.{name}"))
            key = stack.enter_context(patch("src.vision.runner.cv2.waitKey", return_value=32))
            stack.enter_context(patch("src.vision.runner.cv2.getWindowProperty", return_value=1.0))
            stack.enter_context(patch("src.vision.runner.perf_counter", side_effect=[10., 12., 13., 14., 18., 20.]))
            summary = run(source=self.image(), config=self.config, output=self.output,
                          save_media=False, show=True)
        key.assert_called_once_with(0)
        self.assertEqual(summary["preview_wait_seconds"], 4.0)
        self.assertEqual(summary["loop_seconds"], 3.0)
        self.assertAlmostEqual(summary["loop_fps"], 1.0 / 3.0)

    def test_video_decode_failure_saves_partial_summary_and_releases_resources(self):
        captures = [capture_for([self.frame]), capture_for([self.frame])]
        writer = Mock()
        writer.isOpened.return_value = True
        with patch("src.vision.runner.cv2.VideoCapture", side_effect=captures), patch(
            "src.vision.runner.cv2.VideoWriter", return_value=writer
        ):
            with self.assertRaisesRegex(ValueError, "Video ended early"):
                run(source=self.video_path(), config=self.config, output=self.output)
        for capture in captures:
            capture.release.assert_called_once()
        writer.release.assert_called_once()
        writer.write.assert_called_once()
        summary = json.loads((self.output / "summary.json").read_text())
        self.assertEqual(summary["status"], "failed")
        self.assertEqual(summary["frames"], 1)
        self.assertIn("Video ended early", summary["error"])
        self.assertEqual(len((self.output / "frames.jsonl").read_text().splitlines()), 1)

    def test_writer_startup_failure_leaves_failed_summary_and_closes_all_resources(self):
        captures = [capture_for([self.frame]), capture_for([self.frame])]
        writer = Mock()
        writer.isOpened.return_value = False
        writer.release.side_effect = OSError("release failed")
        with patch("src.vision.runner.cv2.VideoCapture", side_effect=captures), patch(
            "src.vision.runner.cv2.VideoWriter", return_value=writer
        ), self.assertRaisesRegex(RuntimeError, "MJPG video writer") as raised:
            run(source=self.video_path(), config=self.config, output=self.output)
        for capture in captures:
            capture.release.assert_called_once()
        summary = json.loads((self.output / "summary.json").read_text())
        self.assertEqual(summary["status"], "failed")
        self.assertEqual(summary["frames"], 0)
        self.assertIsNone(summary["loop_seconds"])
        self.assertEqual(summary["cleanup_errors"], ["release failed"])
        self.assertIn("release failed", raised.exception.__notes__[0])

    def test_unknown_video_fps_requires_explicit_no_save_media(self):
        capture = capture_for([self.frame], fps=0.0)
        with patch("src.vision.runner.cv2.VideoCapture", return_value=capture):
            with self.assertRaisesRegex(ValueError, "no valid FPS"):
                run(source=self.video_path(), config=self.config, output=self.output)
        capture.release.assert_called_once()
        self.processor_class.assert_not_called()
        self.assertFalse(self.output.exists())

    def test_video_frame_limit_and_source_time_are_recorded(self):
        captures = [capture_for([self.frame]), capture_for([self.frame, self.frame])]
        self.processor.process.side_effect = [frame_result(0, tracked=True), frame_result(1, tracked=True)]
        with patch("src.vision.runner.cv2.VideoCapture", side_effect=captures):
            summary = run(source=self.video_path(), config=self.config, output=self.output,
                          save_media=False, max_frames=2)
        self.assertEqual(summary["status"], "frame_limit")
        self.assertEqual(summary["mode"], "track")
        self.assertEqual(summary["frames"], 2)
        self.assertEqual(summary["frames_with_valid_target"], 2)
        records = [json.loads(line) for line in (self.output / "frames.jsonl").read_text().splitlines()]
        self.assertEqual([record["source_time_seconds"] for record in records], [0.0, 0.04])
        self.assertEqual([call.kwargs["frame_id"] for call in self.processor.process.call_args_list], [0, 1])
        for capture in captures:
            capture.release.assert_called_once()

    def test_annotation_never_mutates_the_input_frame(self):
        original = self.frame.copy()
        annotated = annotate(self.frame, frame_result(tracked=True), label="person", device="cpu")
        np.testing.assert_array_equal(self.frame, original)
        self.assertFalse(np.shares_memory(annotated, self.frame))
        self.assertGreater(np.count_nonzero(annotated), 0)


if __name__ == "__main__":
    unittest.main()
