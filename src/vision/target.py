"""Detection records, world-angle projection, and angle-space single-target tracking (v1.4.3)."""

from collections.abc import Iterable
from dataclasses import dataclass
from math import atan, degrees, hypot, isfinite, radians, tan


def _finite(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and isfinite(value)


def wrap180(angle_deg: float) -> float:
    """Normalize an angle in degrees to [-180, 180)."""
    return float((angle_deg + 180.0) % 360.0 - 180.0)


@dataclass(frozen=True)
class Detection:
    """One current-frame box in pixel coordinates, with optional target ID."""

    bbox: tuple[float, float, float, float]
    confidence: float
    class_id: int
    track_id: int | None = None


@dataclass(frozen=True)
class TargetObservation:
    """Current-frame angle-space target observation (Technical Design v1.4.3 contract)."""

    frame_id: int
    t_frame: float
    t_result: float
    pan_at_frame_deg: float
    tilt_at_frame_deg: float
    target_bearing_deg: float | None
    target_elevation_deg: float | None
    target_id: int | None
    bbox: tuple[float, float, float, float] | None
    confidence: float | None
    valid: bool


def bbox_to_angles(
    bbox: tuple[float, float, float, float],
    frame_size: tuple[int, int],
    *,
    pan_at_frame_deg: float,
    tilt_at_frame_deg: float,
    hfov_deg: float,
    vfov_deg: float,
    camera_sign: int = 1,
    camera_offset_deg: float = 0.0,
    tilt_sign: int = 1,
    tilt_offset_deg: float = 0.0,
) -> tuple[float, float]:
    """Convert pixel bbox center to world (bearing_deg, elevation_deg) using frame-time encoder pose.

    Follows Technical Design v1.4.3 Section 4:
      x_n = (u - W/2) / (W/2),   y_n = (H/2 - v) / (H/2)
      theta_pan_img = atan(x_n * tan(HFOV/2))
      target_bearing = wrap180(pan_at_frame + camera_sign * theta_pan_img + camera_offset)
    """
    if (not isinstance(frame_size, (tuple, list)) or len(frame_size) != 2
            or any(type(v) is not int or v <= 0 for v in frame_size)):
        raise ValueError("frame_size must be positive integer (width, height)")
    if len(bbox) != 4 or not all(_finite(v) for v in bbox):
        raise ValueError("bbox must contain four finite pixel coordinates")
    width, height = frame_size
    x1, y1, x2, y2 = bbox
    if not (0.0 <= x1 < x2 <= width and 0.0 <= y1 < y2 <= height):
        raise ValueError("bbox must have positive area inside frame_size")
    if not all(_finite(v) for v in (pan_at_frame_deg, tilt_at_frame_deg, hfov_deg, vfov_deg,
                                    camera_offset_deg, tilt_offset_deg)):
        raise ValueError("Encoder angles, FOV and offsets must be finite")
    if not (0.0 < hfov_deg < 180.0 and 0.0 < vfov_deg < 180.0):
        raise ValueError("hfov_deg and vfov_deg must be in (0, 180)")

    u = (x1 + x2) / 2.0
    v = (y1 + y2) / 2.0
    x_n = (u - width / 2.0) / (width / 2.0)
    y_n = (height / 2.0 - v) / (height / 2.0)
    theta_pan_img = degrees(atan(x_n * tan(radians(hfov_deg / 2.0))))
    theta_tilt_img = degrees(atan(y_n * tan(radians(vfov_deg / 2.0))))
    bearing = wrap180(pan_at_frame_deg + camera_sign * theta_pan_img + camera_offset_deg)
    elevation = float(tilt_at_frame_deg + tilt_sign * theta_tilt_img + tilt_offset_deg)
    return bearing, elevation


class AngleSpaceTracker:
    """Single-target tracker operating in camera-motion-independent world angle space.

    Replaces IoU/BoT-SORT multi-object tracking per Technical Design v1.4.3.
    Converts YOLO detection box centers to world bearing/elevation using frame-time
    encoder angles and measured HFOV/VFOV, confirms a single candidate after
    `lock_frames` consecutive fresh gated detections, and retains the locked ID
    without silently switching to out-of-gate distractors or emitting stale boxes.
    """

    def __init__(
        self,
        *,
        lock_frames: int = 3,
        hfov_deg: float = 70.0,
        vfov_deg: float = 43.0,
        angle_gate_deg: float = 12.0,
        camera_sign: int = 1,
        camera_offset_deg: float = 0.0,
        tilt_sign: int = 1,
        tilt_offset_deg: float = 0.0,
        max_prediction_dt: float = 0.5,
        max_velocity_deg_s: float = 30.0,
    ) -> None:
        if isinstance(lock_frames, bool) or not isinstance(lock_frames, int) or lock_frames < 1:
            raise ValueError("lock_frames must be a positive integer")
        if not all(_finite(v) and 0 < v < 180 for v in (hfov_deg, vfov_deg, angle_gate_deg)):
            raise ValueError("hfov_deg, vfov_deg and angle_gate_deg must be in (0, 180)")
        if camera_sign not in (-1, 1) or tilt_sign not in (-1, 1):
            raise ValueError("camera_sign and tilt_sign must be -1 or +1")
        self.lock_frames = lock_frames
        self.hfov_deg = float(hfov_deg)
        self.vfov_deg = float(vfov_deg)
        self.angle_gate_deg = float(angle_gate_deg)
        self.camera_sign = camera_sign
        self.camera_offset_deg = float(camera_offset_deg)
        self.tilt_sign = tilt_sign
        self.tilt_offset_deg = float(tilt_offset_deg)
        self.max_prediction_dt = float(max_prediction_dt)
        self.max_velocity_deg_s = float(max_velocity_deg_s)
        self.reset()

    def reset(self) -> None:
        """Clear candidate, velocity estimate, and target lock before a new sequence."""
        self._next_id = 1
        self._candidate_id: int | None = None
        self._candidate_count = 0
        self._candidate_bearing: float | None = None
        self._candidate_elevation: float | None = None
        self._locked_id: int | None = None
        self._locked_bearing: float | None = None
        self._locked_elevation: float | None = None
        self._vel_bearing = 0.0
        self._vel_elevation = 0.0
        self._last_locked_t: float | None = None
        self._last_frame_id: int | None = None

    def _project(
        self,
        detections: Iterable[Detection],
        frame_size: tuple[int, int],
        pan_at_frame_deg: float,
        tilt_at_frame_deg: float,
    ) -> list[tuple[Detection, float, float]]:
        projected = []
        for det in detections:
            bearing, elevation = bbox_to_angles(
                det.bbox,
                frame_size,
                pan_at_frame_deg=pan_at_frame_deg,
                tilt_at_frame_deg=tilt_at_frame_deg,
                hfov_deg=self.hfov_deg,
                vfov_deg=self.vfov_deg,
                camera_sign=self.camera_sign,
                camera_offset_deg=self.camera_offset_deg,
                tilt_sign=self.tilt_sign,
                tilt_offset_deg=self.tilt_offset_deg,
            )
            projected.append((det, bearing, elevation))
        return projected

    def _nearest_in_gate(
        self,
        projected: list[tuple[Detection, float, float]],
        ref_bearing: float,
        ref_elevation: float,
    ) -> tuple[Detection, float, float] | None:
        best = None
        best_key = None
        for item in projected:
            det, bearing, elevation = item
            dist = hypot(wrap180(bearing - ref_bearing), elevation - ref_elevation)
            if dist <= self.angle_gate_deg + 1e-9:
                key = (dist, -det.confidence)
                if best_key is None or key < best_key:
                    best_key = key
                    best = item
        return best

    def update(
        self,
        detections: Iterable[Detection],
        *,
        frame_id: int,
        t_frame: float,
        t_result: float,
        frame_size: tuple[int, int],
        pan_at_frame_deg: float = 0.0,
        tilt_at_frame_deg: float = 0.0,
    ) -> TargetObservation:
        """Associate detections in angle space and return one current-frame TargetObservation."""
        projected = self._project(detections, frame_size, pan_at_frame_deg, tilt_at_frame_deg)
        consecutive = self._last_frame_id is not None and frame_id == self._last_frame_id + 1
        matched: tuple[Detection, float, float] | None = None

        if self._locked_id is None:
            if self._candidate_id is not None and consecutive and self._candidate_bearing is not None:
                matched = self._nearest_in_gate(projected, self._candidate_bearing, self._candidate_elevation)
            if matched is None:
                self._candidate_count = 0
                if projected:
                    matched = max(projected, key=lambda item: item[0].confidence)
                    self._candidate_id = self._next_id
                    self._next_id += 1
                else:
                    self._candidate_id = None
                    self._candidate_bearing = None
                    self._candidate_elevation = None
            if matched is not None:
                _, bearing, elevation = matched
                self._candidate_bearing = bearing
                self._candidate_elevation = elevation
                self._candidate_count += 1
                if self._candidate_count >= self.lock_frames:
                    self._locked_id = self._candidate_id
                    self._locked_bearing = bearing
                    self._locked_elevation = elevation
                    self._vel_bearing = 0.0
                    self._vel_elevation = 0.0
                    self._last_locked_t = t_frame
        else:
            dt = 0.0 if self._last_locked_t is None else max(0.0, min(t_frame - self._last_locked_t, self.max_prediction_dt))
            pred_bearing = wrap180(self._locked_bearing + self._vel_bearing * dt)
            pred_elevation = self._locked_elevation + self._vel_elevation * dt
            matched = self._nearest_in_gate(projected, pred_bearing, pred_elevation)
            if matched is not None:
                _, bearing, elevation = matched
                if self._last_locked_t is not None and t_frame > self._last_locked_t:
                    raw_dt = t_frame - self._last_locked_t
                    inst_vb = max(-self.max_velocity_deg_s, min(self.max_velocity_deg_s, wrap180(bearing - self._locked_bearing) / raw_dt))
                    inst_ve = max(-self.max_velocity_deg_s, min(self.max_velocity_deg_s, (elevation - self._locked_elevation) / raw_dt))
                    self._vel_bearing = 0.6 * self._vel_bearing + 0.4 * inst_vb
                    self._vel_elevation = 0.6 * self._vel_elevation + 0.4 * inst_ve
                self._locked_bearing = bearing
                self._locked_elevation = elevation
                self._last_locked_t = t_frame
            else:
                # Damp velocity during short misses so prediction does not drift away.
                self._vel_bearing *= 0.5
                self._vel_elevation *= 0.5

        self._last_frame_id = frame_id
        if self._locked_id is not None and matched is not None:
            det, bearing, elevation = matched
            return TargetObservation(
                frame_id=frame_id,
                t_frame=t_frame,
                t_result=t_result,
                pan_at_frame_deg=float(pan_at_frame_deg),
                tilt_at_frame_deg=float(tilt_at_frame_deg),
                target_bearing_deg=bearing,
                target_elevation_deg=elevation,
                target_id=self._locked_id,
                bbox=det.bbox,
                confidence=det.confidence,
                valid=True,
            )
        return TargetObservation(
            frame_id=frame_id,
            t_frame=t_frame,
            t_result=t_result,
            pan_at_frame_deg=float(pan_at_frame_deg),
            tilt_at_frame_deg=float(tilt_at_frame_deg),
            target_bearing_deg=None,
            target_elevation_deg=None,
            target_id=self._locked_id,
            bbox=None,
            confidence=None,
            valid=False,
        )
