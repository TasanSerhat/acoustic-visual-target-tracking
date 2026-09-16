"""Small detection records and single-target observation selection."""

from collections.abc import Iterable
from dataclasses import dataclass


@dataclass(frozen=True)
class Detection:
    """One current-frame box in pixel coordinates, with an optional tracker ID."""

    bbox: tuple[float, float, float, float]
    confidence: float
    class_id: int
    track_id: int | None


@dataclass(frozen=True)
class TargetObservation:
    """Current-frame target result; timestamps use the host monotonic clock."""

    frame_id: int
    t_frame: float
    t_result: float
    target_id: int | None
    bbox: tuple[float, float, float, float] | None
    confidence: float | None
    valid: bool


class TargetSelector:
    """Confirm one tracked ID, then retain it until an explicit reset.

    Confirmation requires consecutive frame IDs. An unavailable target never
    produces a stale box. Timeouts and control state transitions belong to the
    future integration subsystem, not this observation selector.
    """

    def __init__(self, lock_frames: int = 3) -> None:
        if isinstance(lock_frames, bool) or not isinstance(lock_frames, int) or lock_frames < 1:
            raise ValueError("lock_frames must be a positive integer")
        self.lock_frames = lock_frames
        self.reset()

    def reset(self) -> None:
        """Clear candidate and lock state before starting a new sequence."""
        self._candidate_id: int | None = None
        self._candidate_count = 0
        self._locked_id: int | None = None
        self._last_frame_id: int | None = None

    def update(
        self,
        detections: Iterable[Detection],
        *,
        frame_id: int,
        t_frame: float,
        t_result: float,
    ) -> TargetObservation:
        """Select from this frame only, ignoring detections without tracker IDs."""
        tracked = [detection for detection in detections if detection.track_id is not None]
        if self._locked_id is None:
            candidate = next(
                (detection for detection in tracked if detection.track_id == self._candidate_id),
                None,
            )
            consecutive = self._last_frame_id is not None and frame_id == self._last_frame_id + 1
            if candidate is None:
                # A lower ID resolves equal confidence deterministically.
                candidate = max(
                    tracked,
                    key=lambda detection: (detection.confidence, -detection.track_id),
                    default=None,
                )
                self._candidate_count = 0
            elif not consecutive:
                self._candidate_count = 0

            if candidate is None:
                self._candidate_id = None
            else:
                self._candidate_id = candidate.track_id
                self._candidate_count += 1
                if self._candidate_count >= self.lock_frames:
                    self._locked_id = candidate.track_id

        self._last_frame_id = frame_id
        target = next(
            (detection for detection in tracked if detection.track_id == self._locked_id),
            None,
        )
        return TargetObservation(
            frame_id=frame_id,
            t_frame=t_frame,
            t_result=t_result,
            target_id=self._locked_id,
            bbox=target.bbox if target is not None else None,
            confidence=target.confidence if target is not None else None,
            valid=target is not None,
        )
