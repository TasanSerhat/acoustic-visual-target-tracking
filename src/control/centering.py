"""Measured position and commanded reference stay separate; only this owner writes."""

from src.vision.target import TargetObservation

from .config import ControlConfig, clip, finite
from .pantilt import JointState, PanTilt, PanTiltTarget


def normalized_error(observation: TargetObservation, frame_size: tuple[int, int]) -> tuple[float, float]:
    """Right/up positive errors. Image dimensions are width, height of this frame."""
    if (not isinstance(frame_size, (tuple, list)) or len(frame_size) != 2
            or any(type(x) is not int or x <= 0 for x in frame_size)):
        raise ValueError("frame_size must be positive integer (width, height)")
    box = observation.bbox
    if not observation.valid or box is None or len(box) != 4 or not all(finite(x) for x in box):
        raise ValueError("A valid current box is required for centering")
    width, height = frame_size
    left, top, right, bottom = box
    if not (0 <= left < right <= width and 0 <= top < bottom <= height):
        raise ValueError("Target box must have area and lie within its source frame")
    return ((left + right) / width - 1, 1 - (top + bottom) / height)


class MotionController:
    def __init__(self, adapter: PanTilt, config: ControlConfig):
        self.adapter, self.config = adapter, config
        self.last_command: PanTiltTarget | None = None
        self._reference = None
        self._last_motion_t = None
        self._mode = "hold"

    def read_state(self, now: float) -> JointState:
        return self.adapter.read_state(now)

    def stop(self, now: float) -> None:
        # Clear software references even if a physical stop cannot be delivered.
        self._reference = None
        self._last_motion_t = None
        self._mode = "hold"
        self.last_command = None
        self.adapter.stop(now)

    def _dt(self, now, joints, mode):
        if self._mode != mode or self._reference is None:
            self._reference = (joints.pan_deg, joints.tilt_deg)
            self._last_motion_t = now
            self._mode = mode
            return 0.0
        dt = now - self._last_motion_t
        if dt < 1 / self.config.control_hz - 1e-9:
            return None
        if dt > self.config.max_tick_gap + 1e-9:
            self.stop(now)
            raise ValueError("Control gap too large; refusing a catch-up position step")
        return dt

    def _send(self, now, pan, tilt, mode):
        pan, tilt = clip(pan, self.config.pan_limits), clip(tilt, self.config.tilt_limits)
        target = PanTiltTarget(float(now), float(pan), float(tilt), mode)
        self.adapter.set_angles(target)
        self._reference, self._last_motion_t = (pan, tilt), now
        self.last_command = target
        return target

    def slew(self, now: float, joints: JointState, goal: tuple[float, float]) -> PanTiltTarget | None:
        cfg = self.config
        if (len(goal) != 2 or not all(finite(x) for x in goal)
                or not cfg.pan_limits[0] <= goal[0] <= cfg.pan_limits[1]
                or not cfg.tilt_limits[0] <= goal[1] <= cfg.tilt_limits[1]):
            raise ValueError("Slew goal must be inside software limits")
        dt = self._dt(now, joints, "slew")
        if dt is None:
            return None
        step = cfg.slew_speed * dt
        pan, tilt = self._reference
        return self._send(now, pan + clip(goal[0] - pan, (-step, step)),
                          tilt + clip(goal[1] - tilt, (-step, step)), "slew")

    def track(self, now: float, joints: JointState, observation: TargetObservation,
              frame_size: tuple[int, int]) -> PanTiltTarget | None:
        ex, ey = normalized_error(observation, frame_size)
        dt = self._dt(now, joints, "track")
        if dt is None:
            return None
        cfg = self.config
        ex = 0.0 if abs(ex) < cfg.deadband else ex
        ey = 0.0 if abs(ey) < cfg.deadband else ey
        pan, tilt = self._reference
        pan += clip(cfg.pan_gain * ex, (-cfg.pan_track_speed, cfg.pan_track_speed)) * dt
        tilt += clip(cfg.tilt_gain * ey, (-cfg.tilt_track_speed, cfg.tilt_track_speed)) * dt
        return self._send(now, pan, tilt, "track")
