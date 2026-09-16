"""A synchronous, one-frame-at-a-time detector/tracker with no media or UI ownership."""

import os
from dataclasses import dataclass
from importlib.util import find_spec
from pathlib import Path
from time import monotonic, perf_counter

# Set before Ultralytics is imported. Runtime setup must not install/download assets.
os.environ["YOLO_AUTOINSTALL"] = "false"
os.environ["YOLO_OFFLINE"] = "true"

import numpy as np
import torch
import yaml

from .config import VisionConfig
from .target import Detection, TargetObservation, TargetSelector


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
    """Use one processor per sequential video; call reset() before another video.

    tracking=False is for independent still images (no IDs/target lock). Instances
    are intentionally not shared across threads. Input is an OpenCV BGR uint8 frame.
    """

    def __init__(self, config: VisionConfig, *, device: str = "auto", tracking: bool = True):
        self.config = config
        self.tracking = tracking
        self.device = select_device(device)
        self._selector = TargetSelector(config.lock_frames)
        self._last_frame_id = -1
        self._last_t_frame = None
        model_path = Path(config.model)
        if not model_path.is_file():
            raise FileNotFoundError(f"Local model weights not found: {model_path}. Place weights there first.")
        if model_path.suffix.lower() != ".pt":
            raise ValueError("This milestone supports local Ultralytics .pt detection weights")
        if tracking:
            if find_spec("lap") is None:
                raise RuntimeError("BoT-SORT requires lap. Install the project requirements first.")
            with Path(config.tracker).open() as stream:
                tracker = yaml.safe_load(stream)
            if not isinstance(tracker, dict) or tracker.get("tracker_type") != "botsort":
                raise ValueError("The approved tracker profile must use tracker_type: botsort")
            if tracker.get("with_reid") is not False:
                raise ValueError("This milestone requires with_reid: false (no extra model downloads)")

        from ultralytics import YOLO

        try:
            self._model = YOLO(str(model_path), task="detect")
        except Exception as error:
            raise ValueError(f"Could not load local detection weights {model_path}: {error}") from error
        if self._model.task != "detect":
            raise ValueError("The supplied model must be an object detection model")
        names = self._model.names
        matching = [index for index, name in names.items() if name == config.target_class]
        if len(matching) != 1:
            raise ValueError(f"Model has no unique class named {config.target_class!r}")
        self.class_id = matching[0]

    @property
    def device_name(self) -> str:
        return torch.cuda.get_device_name(self.device) if self.device.startswith("cuda") else "CPU"

    def _synchronize(self) -> None:
        if self.device.startswith("cuda"):
            torch.cuda.synchronize(self.device)

    def reset(self) -> None:
        """Clear tracker IDs, camera motion history, target lock and frame ordering."""
        predictor = self._model.predictor
        if predictor is not None:
            for tracker in getattr(predictor, "trackers", ()):
                tracker.reset()
        self._selector.reset()
        self._last_frame_id = -1
        self._last_t_frame = None

    def warmup(self, frame: np.ndarray) -> float:
        """Run one unmeasured frame, then discard its complete tracking state."""
        started = perf_counter()
        self.process(frame, frame_id=0)
        self.reset()
        return perf_counter() - started

    def process(self, frame: np.ndarray, *, frame_id: int, t_frame: float | None = None) -> FrameResult:
        """t_frame is host monotonic read-completion time, not video PTS/exposure time.

        Frame IDs must increase within a sequence. Missing/unconfirmed targets have
        valid=False and no box; detections without an assigned ID remain visible.
        """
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
        args = dict(source=frame, classes=[self.class_id], conf=self.config.confidence,
                    imgsz=self.config.imgsz, device=self.device, verbose=False,
                    save=False, show=False)
        if self.tracking:
            result = self._model.track(**args, persist=True, tracker=str(self.config.tracker))[0]
        else:
            result = self._model.predict(**args)[0]
        boxes = result.boxes.cpu()
        ids = boxes.id.tolist() if boxes.is_track else [None] * len(boxes)
        detections = tuple(
            Detection(tuple(map(float, box)), float(conf), int(cls), None if tid is None else int(tid))
            for box, conf, cls, tid in zip(boxes.xyxy.tolist(), boxes.conf.tolist(), boxes.cls.tolist(), ids)
        )
        self._synchronize()
        t_result = monotonic()
        target = self._selector.update(detections, frame_id=frame_id, t_frame=t_frame, t_result=t_result)
        self._last_frame_id, self._last_t_frame = frame_id, t_frame
        return FrameResult(frame_id, detections, target, (perf_counter() - started) * 1000,
                           float(result.speed["inference"]))
