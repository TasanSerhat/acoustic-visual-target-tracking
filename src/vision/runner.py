"""Sequential file replay, OpenCV rendering, and small local run records."""

import json
import math
import sys
from dataclasses import asdict
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from time import monotonic, perf_counter

import cv2
import numpy as np

from src.ui.display import ensure_display

from .config import VisionConfig
from .processor import FrameResult, VisionProcessor


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
VIDEO_SUFFIXES = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v", ".mpg", ".mpeg"}
WINDOW = "Person detection and tracking"


def installed_version(name: str) -> str | None:
    try:
        return version(name)
    except PackageNotFoundError:
        return None


class FileInput:
    """Own one decoder; never buffer a video in memory or open a camera/URL."""

    def __init__(self, source: Path):
        self.source = source.expanduser().resolve()
        if not self.source.is_file():
            raise FileNotFoundError(f"Input file not found: {self.source}")
        suffix = self.source.suffix.lower()
        if suffix not in IMAGE_SUFFIXES | VIDEO_SUFFIXES:
            raise ValueError(f"Unsupported media extension: {suffix}")
        self.is_image = suffix in IMAGE_SUFFIXES
        self.capture = None
        self.fps = None
        self.expected_frames = None
        self.count = 0
        if not self.is_image:
            self.capture = cv2.VideoCapture(str(self.source))
            if not self.capture.isOpened():
                self.close()
                raise ValueError(f"Could not open video: {self.source}")
            fps = self.capture.get(cv2.CAP_PROP_FPS)
            self.fps = fps if math.isfinite(fps) and fps > 0 else None
            count = self.capture.get(cv2.CAP_PROP_FRAME_COUNT)
            self.expected_frames = int(count) if math.isfinite(count) and count > 0 else None

    def read(self) -> tuple[np.ndarray, float] | None:
        if self.is_image:
            if self.count:
                return None
            frame = cv2.imread(str(self.source))
        else:
            ok, frame = self.capture.read()
            if not ok:
                frame = None
        timestamp = monotonic()
        if frame is None:
            if self.count == 0:
                raise ValueError(f"Could not decode any frames: {self.source}")
            if self.expected_frames and self.count < self.expected_frames:
                raise ValueError(f"Video ended early: decoded {self.count} of {self.expected_frames} reported frames")
            return None
        self.count += 1
        return frame, timestamp

    def close(self) -> None:
        if self.capture is not None:
            self.capture.release()


def annotate(frame: np.ndarray, result: FrameResult, *, label: str, device: str) -> np.ndarray:
    """Draw only this frame's boxes, without mutating the caller's input."""
    canvas = frame.copy()
    for detection in result.detections:
        locked = result.target.valid and detection.track_id == result.target.target_id
        color = (0, 220, 255) if locked else (70, 220, 70)
        x1, y1, x2, y2 = (int(round(v)) for v in detection.bbox)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
        identity = f" ID {detection.track_id}" if detection.track_id is not None else ""
        text = f"{label}{identity} {detection.confidence:.2f}" + (" TARGET" if locked else "")
        cv2.putText(canvas, text, (max(0, x1), max(18, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
    status = f"frame {result.frame_id} | {device} | {result.processing_ms:.1f} ms processing"
    cv2.rectangle(canvas, (0, 0), (canvas.shape[1], 27), (25, 25, 25), -1)
    cv2.putText(canvas, status, (7, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    return canvas


def run(*, source: Path, config: VisionConfig, device: str = "auto", output: Path | None = None,
        show: bool = False, save_media: bool = True, max_frames: int | None = None) -> dict:
    """Replay every frame; report inference, processing and complete loop time separately."""
    started = perf_counter()
    if max_frames is not None and (type(max_frames) is not int or max_frames < 1):
        raise ValueError("max_frames must be a positive integer")
    if show:
        ensure_display()
    output = (output or Path("runs/vision") / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")).resolve()
    if output.exists():
        raise FileExistsError(f"Output directory already exists; choose a new path: {output}")

    media = FileInput(source)
    writer = None
    records = None
    window_open = False
    frames = detected_frames = valid_target_frames = 0
    inference_ms = processing_ms = 0.0
    loop_start = None
    output_created = False
    status = "completed"
    failure = None
    preview_wait_seconds = 0.0
    try:
        preview, _ = media.read()  # Validate the media before loading the model or creating outputs.
        height, width = preview.shape[:2]
        output_size = (width + width % 2, height + height % 2)
        if not media.is_image and save_media and media.fps is None:
            raise ValueError("Video has no valid FPS metadata; use --no-save-media to process it without encoding")
        processor = VisionProcessor(config, device=device, tracking=not media.is_image)
        warmup_seconds = processor.warmup(preview)
        # Reopen after warmup: the first measured frame gets a real read-completion timestamp.
        media.close()
        media = FileInput(source)
        startup_seconds = perf_counter() - started
        print(f"Using {processor.device}: {processor.device_name}", file=sys.stderr)

        if show:
            cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
            window_open = True
        output.mkdir(parents=True, exist_ok=False)
        output_created = True
        records = (output / "frames.jsonl").open("w")
        if save_media and not media.is_image:
            writer = cv2.VideoWriter(str(output / "annotated.avi"), cv2.VideoWriter_fourcc(*"MJPG"), media.fps, output_size)
            if not writer.isOpened():
                raise RuntimeError("Could not create the MJPG video writer")
        loop_start = perf_counter()
        while True:
            item = media.read()
            if item is None:
                break
            frame, t_frame = item
            if frame.shape[:2] != (height, width):
                raise ValueError("Video frame dimensions changed within the input")
            result = processor.process(frame, frame_id=frames, t_frame=t_frame)
            record = asdict(result)
            record["source_time_seconds"] = frames / media.fps if media.fps else None
            records.write(json.dumps(record, allow_nan=False) + "\n")
            inference_ms += result.inference_ms
            processing_ms += result.processing_ms
            detected_frames += bool(result.detections)
            valid_target_frames += result.target.valid
            frames += 1
            if save_media or show:
                canvas = annotate(frame, result, label=config.target_class, device=processor.device)
                if save_media:
                    if media.is_image:
                        if not cv2.imwrite(str(output / "annotated.jpg"), canvas):
                            raise OSError("Could not save annotated image")
                    else:
                        canvas = cv2.copyMakeBorder(canvas, 0, height % 2, 0, width % 2, cv2.BORDER_CONSTANT)
                        writer.write(canvas)
                if show:
                    cv2.imshow(WINDOW, canvas)
                    if media.is_image:
                        print("Image preview: press any key to close.", file=sys.stderr)
                        waiting = perf_counter()
                        try:
                            key = cv2.waitKey(0)
                        finally:
                            preview_wait_seconds += perf_counter() - waiting
                    else:
                        key = cv2.waitKey(1)
                    if key & 0xFF in (ord("q"), 27) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                        status = "user_stopped"
                        break
            if max_frames is not None and frames >= max_frames:
                status = "frame_limit"
                break
    except KeyboardInterrupt:
        status = "interrupted"
        raise
    except Exception as error:
        status, failure = "failed", str(error)
        raise
    finally:
        original_error = sys.exc_info()[1]
        cleanup_errors = []
        cleanup = [media.close]
        if writer is not None:
            cleanup.append(writer.release)
        if records is not None:
            cleanup.append(records.close)
        if window_open:
            cleanup.append(lambda: cv2.destroyWindow(WINDOW))
        for close in cleanup:
            try:
                close()
            except Exception as error:
                cleanup_errors.append(error)
        if cleanup_errors:
            status, failure = "failed", failure or str(cleanup_errors[0])
        if output_created:
            loop_seconds = perf_counter() - loop_start - preview_wait_seconds if loop_start is not None else None
            summary = {
                "status": status, "error": failure, "source": str(media.source),
                "mode": "detect" if media.is_image else "track",
                "device": processor.device, "device_name": processor.device_name,
                "versions": {name: installed_version(name) for name in ("ultralytics", "torch", "opencv-python", "numpy", "lap")},
                "config": {**asdict(config), "model": str(config.model), "tracker": str(config.tracker)},
                "class_id": processor.class_id, "source_fps": media.fps,
                "source_reported_frames": media.expected_frames, "source_size": [width, height],
                "saved_video_size": list(output_size) if writer is not None else None,
                "timestamp_basis": "host monotonic immediately after read; source_time_seconds is frame_index / nominal FPS, not PTS",
                "frames": frames, "frames_with_detections": detected_frames, "frames_with_valid_target": valid_target_frames,
                "warmup_seconds": warmup_seconds, "startup_seconds": startup_seconds,
                "mean_inference_ms": inference_ms / frames if frames else None,
                "mean_processing_ms": processing_ms / frames if frames else None,
                "processing_fps": frames * 1000 / processing_ms if processing_ms else None,
                "loop_seconds": loop_seconds, "loop_fps": frames / loop_seconds if loop_seconds else None,
                "cleanup_errors": [str(error) for error in cleanup_errors],
                "preview_wait_seconds": preview_wait_seconds,
                "timing_scope": "One warmup frame excluded. Processing includes detector, tracker and observation conversion; loop also includes decode, logging, optional drawing/encoding/display and cleanup, excluding time waiting for a key on still images. Startup includes warmup/model loading.",
                "save_media": save_media, "show": show, "output": str(output),
            }
            try:
                (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
            except Exception as error:
                cleanup_errors.append(error)
        if cleanup_errors:
            if original_error is None:
                raise cleanup_errors[0]
            for error in cleanup_errors:
                original_error.add_note(f"Vision cleanup also failed: {error}")
    print(json.dumps(summary, indent=2, allow_nan=False))
    return summary
