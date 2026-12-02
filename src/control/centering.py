"""Bearing-space P control, <=1.5 deg incremental slewing, and servo safety checks (v1.4.3)."""

from src.vision.target import TargetObservation, wrap180

from .config import ControlConfig, clip, finite
from .pantilt import JointState, PanTilt, PanTiltTarget


def normalized_error(observation: TargetObservation, frame_size: tuple[int, int]) -> tuple[float, float]:
    """Right/up positive image-plane normalized error (retained for diagnostics/checks)."""
    if (not isinstance(frame_size, (tuple, list)) or len(frame_size) != 2
            or any(type(x) is not int or x <= 0 for x in frame_size)):
        raise ValueError("frame_size must be positive integer (width, height)")
    box = observation.bbox
    if not observation.valid or box is None or len(box) != 4 or not all(finite(x) for x in box):
        raise ValueError("A valid current box is required")
    width, height = frame_size
    left, top, right, bottom = box
    if not (0 <= left < right <= width and 0 <= top < bottom <= height):
        raise ValueError("Target box must have area and lie within its source frame")
    return ((left + right) / width - 1.0, 1.0 - (top + bottom) / height)


def check_servo_safety(joints: JointState, config: ControlConfig) -> list[str]:
    """Return human-readable safety warnings from ST3215 telemetry.

    Note: ST3215 internal current is motor-phase feedback, not total DC rail
    current. External power-supply current metering is still required on bring-up.
    """
    warnings: list[str] = []
    if not joints.connected:
        warnings.append("servo_bus_disconnected")
        return warnings
    for axis_name, axis in (("pan", joints.pan), ("tilt", joints.tilt)):
        if axis.status != 0:
            warnings.append(f"{axis_name}_status_error:{axis.status}")
        if axis.current_mA is not None and axis.current_mA > config.max_axis_current_mA:
            warnings.append(f"{axis_name}_high_current:{axis.current_mA:.0f}mA")
        if axis.voltage_V is not None and not (config.min_voltage_V <= axis.voltage_V <= config.max_voltage_V):
            warnings.append(f"{axis_name}_voltage_out_of_range:{axis.voltage_V:.2f}V")
        if axis.temp_C is not None and axis.temp_C > config.max_temp_C:
            warnings.append(f"{axis_name}_overtemp:{axis.temp_C:.1f}C")
    return warnings


class MotionController:
    """Sole writer to the PanTilt adapter.

    Enforces:
      - <= 20 Hz command cadence and max_tick_gap guard
      - <= max_step_deg (1.5 deg default) step cap on BOTH slew and track
      - angle-space bearing P control referenced from current encoder pose
      - proportional bounded command speed for smooth, low-blur servo motion
    """

    def __init__(self, adapter: PanTilt, config: ControlConfig):
        self.adapter, self.config = adapter, config
        self.last_command: PanTiltTarget | None = None
        self._reference: tuple[float, float] | None = None
        self._last_motion_t: float | None = None
        self._mode = "hold"

    def read_state(self, now: float) -> JointState:
        return self.adapter.read_state(now)

    def stop(self, now: float) -> None:
        self._reference = None
        self._last_motion_t = None
        self._mode = "hold"
        self.last_command = None
        self.adapter.stop(now)

    def _dt(self, now: float, joints: JointState, mode: str) -> float | None:
        if self._mode != mode or self._reference is None:
            self._reference = (joints.pan_deg, joints.tilt_deg)
            self._last_motion_t = now
            self._mode = mode
            return 0.0
        dt = now - self._last_motion_t
        if dt < 1.0 / self.config.control_hz - 1e-9:
            return None
        if dt > self.config.max_tick_gap + 1e-9:
            self.stop(now)
            raise ValueError("Control gap too large; refusing a catch-up position step")
        return dt

    def _command_speed(self, rate_deg_s: float) -> float:
        if abs(rate_deg_s) <= 1e-6:
            return self.config.min_command_speed_deg_s
        return clip(abs(rate_deg_s), (self.config.min_command_speed_deg_s, self.config.max_command_speed_deg_s))

    def _send(
        self,
        now: float,
        pan: float,
        tilt: float,
        mode: str,
        *,
        pan_speed: float,
        tilt_speed: float,
    ) -> PanTiltTarget:
        pan = clip(pan, self.config.pan_limits)
        tilt = clip(tilt, self.config.tilt_limits)
        target = PanTiltTarget(
            t=float(now),
            pan_deg=float(pan),
            tilt_deg=float(tilt),
            mode=mode,  # type: ignore[arg-type]
            pan_speed_deg_s=float(pan_speed),
            tilt_speed_deg_s=float(tilt_speed),
        )
        self.adapter.set_angles(target)
        self._reference, self._last_motion_t = (pan, tilt), now
        self.last_command = target
        return target

    def slew(self, now: float, joints: JointState, goal: tuple[float, float]) -> PanTiltTarget | None:
        """Advance toward goal in bounded <=1.5 deg increments with proportional speed."""
        cfg = self.config
        if (len(goal) != 2 or not all(finite(x) for x in goal)
                or not cfg.pan_limits[0] <= goal[0] <= cfg.pan_limits[1]
                or not cfg.tilt_limits[0] <= goal[1] <= cfg.tilt_limits[1]):
            raise ValueError("Slew goal must be inside software limits")
        dt = self._dt(now, joints, "slew")
        if dt is None:
            return None
        step = min(cfg.slew_speed * dt, cfg.max_step_deg)
        pan_now, tilt_now = joints.pan_deg, joints.tilt_deg
        pan_delta = clip(goal[0] - pan_now, (-step, step))
        tilt_delta = clip(goal[1] - tilt_now, (-step, step))
        pan_speed = self._command_speed(abs(pan_delta) / dt if dt > 0 else cfg.slew_speed)
        tilt_speed = self._command_speed(abs(tilt_delta) / dt if dt > 0 else cfg.slew_speed)
        return self._send(
            now,
            pan_now + pan_delta,
            tilt_now + tilt_delta,
            "slew",
            pan_speed=pan_speed,
            tilt_speed=tilt_speed,
        )

    def track_bearing(
        self,
        now: float,
        joints: JointState,
        target_bearing_deg: float,
        target_elevation_deg: float,
        *,
        hfov_deg: float,
        vfov_deg: float,
    ) -> PanTiltTarget | None:
        """Angle-space bearing P control referenced from current encoder pose (v1.4.3 Section 4).

        e_pan_norm = wrap180(target_bearing - pan_encoder_now) / (HFOV / 2)
        w_pan = clip(pan_gain * e_pan_norm, -pan_track_speed, +pan_track_speed)
        pan_ref_next = pan_encoder_now + clip(w_pan * dt, -max_step_deg, +max_step_deg)
        """
        if not all(finite(v) for v in (target_bearing_deg, target_elevation_deg, hfov_deg, vfov_deg)):
            raise ValueError("Target bearing, elevation, HFOV and VFOV must be finite")
        if not (0.0 < hfov_deg < 180.0 and 0.0 < vfov_deg < 180.0):
            raise ValueError("HFOV and VFOV must be in (0, 180) degrees")
        dt = self._dt(now, joints, "track")
        if dt is None:
            return None
        cfg = self.config
        e_pan = wrap180(target_bearing_deg - joints.pan_deg) / (hfov_deg / 2.0)
        e_tilt = (target_elevation_deg - joints.tilt_deg) / (vfov_deg / 2.0)
        e_pan = 0.0 if abs(e_pan) < cfg.deadband else e_pan
        e_tilt = 0.0 if abs(e_tilt) < cfg.deadband else e_tilt
        w_pan = clip(cfg.pan_gain * e_pan, (-cfg.pan_track_speed, cfg.pan_track_speed))
        w_tilt = clip(cfg.tilt_gain * e_tilt, (-cfg.tilt_track_speed, cfg.tilt_track_speed))
        step_pan = clip(w_pan * dt, (-cfg.max_step_deg, cfg.max_step_deg))
        step_tilt = clip(w_tilt * dt, (-cfg.max_step_deg, cfg.max_step_deg))
        return self._send(
            now,
            joints.pan_deg + step_pan,
            joints.tilt_deg + step_tilt,
            "track",
            pan_speed=self._command_speed(w_pan),
            tilt_speed=self._command_speed(w_tilt),
        )
