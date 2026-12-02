"""Synchronous full-frame YOLO11 detector + angle-space single-target tracker (v1.4.3)."""

import os
from dataclasses import dataclass
from pathlib import Path
from time import monotonic, perf_counter

# Set before Ultralytics is imported. Runtime setup must not install/download assets.
os.environ["YOLO_AUTOINSTALL"] = "false"
os.environ["YOLO_OFFLINE"] = "true"

import numpy as np
import torch

from .config import VisionConfig
from .target import AngleSpaceTracker, Detection, TargetObservation


@dataclass(frozen=True)
class FrameResult:
    frame_id: int
    detections: tuple[Detection, ...]
    target: TargetObservation
    processing_ms: float
    inference_ms: float


def select_device(requested: str = "auto") -> str:
    """Auto chooses CUDA:0 when available; explicit CUDA never silently falls back."""
    if requested == "cpu":
        return "cpu"
    if requested == "auto":
        return "cuda:0" if torch.cuda.is_available() else "cpu"
    if requested == "cuda":
        requested = "cuda:0"
    if not requested.startswith("cuda:") or not requested[5:].isdigit():
        raise ValueError("device must be auto, cpu, cuda, or cuda:N")
    index = int(requested[5:])
    if not torch.cuda.is_available() or index >= torch.cuda.device_count():
        raise ValueError(f"Requested {requested} is unavailable to this Python process")
    return f"cuda:{index}"


class VisionProcessor:
    """Full-frame YOLO11 detector paired with AngleSpaceTracker.

    Preserves the full camera FOV (no center cropping). Requires local .pt weights;
    no BoT-SORT or `lap` dependency is used. Call reset() before a new sequence.
    """

    def __init__(self, config: VisionConfig, *, device: str = "auto", tracking: bool = True):
        self.config = config
        self.tracking = tracking
        self.device = select_device(device)
        self._tracker = AngleSpaceTracker(
            lock_frames=config.lock_frames,
            hfov_deg=config.hfov_deg,
            vfov_deg=config.vfov_deg,
            angle_gate_deg=config.angle_gate_deg,
            camera_sign=config.camera_sign,
            camera_offset_deg=config.camera_offset_deg,
            tilt_sign=config.tilt_sign,
            tilt_offset_deg=config.tilt_offset_deg,
        )
        self._last_frame_id = -1
        self._last_t_frame: float | None = None
        model_path = Path(config.model)
        if not model_path.is_file():
            raise FileNotFoundError(f"Local model weights not found: {model_path}. Place weights there first.")
        if model_path.suffix.lower() != ".pt":
            raise ValueError("Supported detection weights must be local Ultralytics .pt files")

        from ultralytics import YOLO

        try:
            self._model = YOLO(str(model_path), task="detect")
        except Exception as error:
            raise ValueError(f"Could not load local detection weights {model_path}: {error}") from error
        if self._model.task != "detect":
            raise ValueError("The supplied model must be an object detection model")
        names = self._model.names
        target_lower = config.target_class.lower()
        matching = [index for index, name in names.items() if str(name).lower() == target_lower]
        if len(matching) != 1:
            raise ValueError(
                f"Model has no unique class named {config.target_class!r} (available: {list(names.values())})"
            )
        self.class_id = matching[0]

    @property
    def device_name(self) -> str:
        return torch.cuda.get_device_name(self.device) if self.device.startswith("cuda") else "CPU"

    def _synchronize(self) -> None:
        if self.device.startswith("cuda"):
            torch.cuda.synchronize(self.device)

    def reset(self) -> None:
        """Clear single-target angle-space lock and frame ordering; keep weights loaded."""
        self._tracker.reset()
        self._last_frame_id = -1
        self._last_t_frame = None

    def warmup(self, frame: np.ndarray) -> float:
        """Run one unmeasured frame, then discard tracker state."""
        started = perf_counter()
        self.process(frame, frame_id=0)
        self.reset()
        return perf_counter() - started

    def process(
        self,
        frame: np.ndarray,
        *,
        frame_id: int,
        t_frame: float | None = None,
        pan_at_frame_deg: float = 0.0,
        tilt_at_frame_deg: float = 0.0,
    ) -> FrameResult:
        """Detect on full frame and associate the single target in world angle space."""
        if (not isinstance(frame, np.ndarray) or frame.dtype != np.uint8
                or frame.ndim != 3 or frame.shape[2] != 3 or 0 in frame.shape):
            raise ValueError("frame must be a nonempty HxWx3 BGR uint8 array")
        if type(frame_id) is not int or frame_id < 0 or frame_id <= self._last_frame_id:
            raise ValueError("frame_id must be a nonnegative, strictly increasing integer; reset for a new sequence")
        now = monotonic()
        t_frame = now if t_frame is None else t_frame
        if (not isinstance(t_frame, (int, float)) or isinstance(t_frame, bool)
                or not np.isfinite(t_frame) or t_frame < 0 or t_frame > now
                or (self._last_t_frame is not None and t_frame < self._last_t_frame)):
            raise ValueError("t_frame must be an increasing host monotonic timestamp no later than now")
        self._synchronize()
        started = perf_counter()
        result = self._model.predict(
            source=frame,
            classes=[self.class_id],
            conf=self.config.confidence,
            imgsz=self.config.imgsz,
            device=self.device,
            verbose=False,
            save=False,
            show=False,
        )[0]
        boxes = result.boxes.cpu()
        detections = tuple(
            Detection(tuple(map(float, box)), float(conf), int(cls), None)
            for box, conf, cls in zip(boxes.xyxy.tolist(), boxes.conf.tolist(), boxes.cls.tolist())
        )
        self._synchronize()
        t_result = monotonic()
        frame_size = (int(frame.shape[1]), int(frame.shape[0]))
        if self.tracking:
            target = self._tracker.update(
                detections,
                frame_id=frame_id,
                t_frame=t_frame,
                t_result=t_result,
                frame_size=frame_size,
                pan_at_frame_deg=pan_at_frame_deg,
                tilt_at_frame_deg=tilt_at_frame_deg,
            )
            if target.valid and target.bbox is not None:
                detections = tuple(
                    Detection(d.bbox, d.confidence, d.class_id, target.target_id if d.bbox == target.bbox else None)
                    for d in detections
                )
        else:
            target = TargetObservation(
                frame_id=frame_id,
                t_frame=t_frame,
                t_result=t_result,
                pan_at_frame_deg=float(pan_at_frame_deg),
                tilt_at_frame_deg=float(tilt_at_frame_deg),
                target_bearing_deg=None,
                target_elevation_deg=None,
                target_id=None,
                bbox=None,
                confidence=None,
                valid=False,
            )
        self._last_frame_id, self._last_t_frame = frame_id, t_frame
        return FrameResult(
            frame_id=frame_id,
            detections=detections,
            target=target,
            processing_ms=(perf_counter() - started) * 1000.0,
            inference_ms=float(result.speed["inference"]),
        )
