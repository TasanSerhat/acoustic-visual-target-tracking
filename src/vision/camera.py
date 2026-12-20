"""A4Tech PK-925H UVC/MJPEG latest-frame capture interface (v1.4.3).

Maintains a 1-frame latest-frame slot so inference never processes stale queued
video frames. Exposure/gain controls are applied only if explicitly requested
and supported by the V4L2 driver on native Ubuntu 24.04.
"""

from collections import deque
from dataclasses import dataclass
import sys
from threading import Event, Lock, Thread
from time import monotonic

import cv2
import numpy as np


def select_camera_backend() -> int:
    """Return the native OpenCV capture backend for the current OS.

    On Windows, prefer Media Foundation (CAP_MSMF) over DirectShow (CAP_DSHOW):
    hardware testing on A4Tech PK-925H showed DSHOW fell back to 1080p YUY2 (~5 FPS),
    whereas MSMF negotiates 1080p high-FPS streaming (~24-30 FPS).
    """
    if sys.platform.startswith("linux") and hasattr(cv2, "CAP_V4L2"):
        return int(cv2.CAP_V4L2)
    if sys.platform == "win32":
        if hasattr(cv2, "CAP_MSMF"):
            return int(cv2.CAP_MSMF)
        if hasattr(cv2, "CAP_DSHOW"):
            return int(cv2.CAP_DSHOW)
    return int(cv2.CAP_ANY)


@dataclass(frozen=True)
class CapturedFrame:
    frame_id: int
    frame: np.ndarray
    t_frame: float


class LatestFrameSlot:
    """Thread-safe 1-frame latest-frame buffer; newer frames overwrite unread ones."""

    def __init__(self) -> None:
        self._lock = Lock()
        self._latest: CapturedFrame | None = None
        self._consumed_id = -1
        self.dropped_frames = 0
        self._frame_times: deque[float] = deque()

    def put(self, frame: np.ndarray, t_frame: float, frame_id: int) -> None:
        with self._lock:
            if self._latest is not None and self._latest.frame_id > self._consumed_id:
                self.dropped_frames += 1
            self._latest = CapturedFrame(frame_id=frame_id, frame=frame, t_frame=t_frame)
            self._frame_times.append(t_frame)
            cutoff = t_frame - 1.0
            while self._frame_times and self._frame_times[0] < cutoff:
                self._frame_times.popleft()

    def take_latest(self) -> CapturedFrame | None:
        with self._lock:
            if self._latest is None or self._latest.frame_id <= self._consumed_id:
                return None
            self._consumed_id = self._latest.frame_id
            return self._latest

    @property
    def capture_fps(self) -> float:
        with self._lock:
            if len(self._frame_times) < 2:
                return 0.0
            span = self._frame_times[-1] - self._frame_times[0]
            return (len(self._frame_times) - 1) / span if span > 0 else 0.0


class UvcCamera:
    """OpenCV V4L2/UVC capture wrapper targeting A4Tech PK-925H 1080p/30 MJPEG."""

    def __init__(
        self,
        device: int | str = 0,
        *,
        width: int = 1920,
        height: int = 1080,
        fps: float = 30.0,
        fourcc: str = "MJPG",
        auto_exposure: float | None = None,
        exposure: float | None = None,
        gain: float | None = None,
    ) -> None:
        self.device = device
        self.width = width
        self.height = height
        self.fps = fps
        self.fourcc = fourcc
        self.auto_exposure = auto_exposure
        self.exposure = exposure
        self.gain = gain
        self.slot = LatestFrameSlot()
        self._cap: cv2.VideoCapture | None = None
        self._stop = Event()
        self._thread: Thread | None = None
        self._frame_id = 0
        self.last_error: str | None = None

    def start(self) -> None:
        if self._cap is not None:
            return
        dev = int(self.device) if isinstance(self.device, str) and self.device.isdigit() else self.device
        backend = select_camera_backend()
        cap = cv2.VideoCapture(dev, backend)
        if not cap.isOpened() and backend != cv2.CAP_ANY:
            cap.release()
            cap = cv2.VideoCapture(dev, cv2.CAP_ANY)
        if not cap.isOpened():
            cap.release()
            raise OSError(f"Could not open UVC camera device: {self.device}")
        if self.fourcc:
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*self.fourcc))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        cap.set(cv2.CAP_PROP_FPS, self.fps)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if self.auto_exposure is not None:
            cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, self.auto_exposure)
        if self.exposure is not None:
            cap.set(cv2.CAP_PROP_EXPOSURE, self.exposure)
        if self.gain is not None:
            cap.set(cv2.CAP_PROP_GAIN, self.gain)
        self._cap = cap
        self._stop.clear()
        self._thread = Thread(target=self._loop, name="uvc-capture", daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        assert self._cap is not None
        while not self._stop.is_set():
            ok, frame = self._cap.read()
            t_frame = monotonic()
            if not ok or frame is None:
                self.last_error = "UVC camera read failed"
                continue
            self.slot.put(frame, t_frame, self._frame_id)
            self._frame_id += 1

    def read_latest(self) -> CapturedFrame | None:
        return self.slot.take_latest()

    @property
    def capture_fps(self) -> float:
        return self.slot.capture_fps

    @property
    def dropped_frames(self) -> int:
        return self.slot.dropped_frames

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def __enter__(self) -> "UvcCamera":
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.stop()
