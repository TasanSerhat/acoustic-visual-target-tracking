"""Adjustable pan-tilt control and servo safety thresholds (Technical Design v1.4.3)."""

from dataclasses import dataclass
from math import isfinite


def finite(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and isfinite(value)


@dataclass(frozen=True)
class ControlConfig:
    """Initial low-speed laboratory settings; retune during real ST3215 and drone pilots."""

    pan_limits: tuple[float, float] = (-80.0, 80.0)
    tilt_limits: tuple[float, float] = (-20.0, 35.0)
    control_hz: float = 20.0
    max_step_deg: float = 1.5
    slew_speed: float = 30.0
    pan_gain: float = 20.0
    tilt_gain: float = 15.0
    pan_track_speed: float = 10.0
    tilt_track_speed: float = 8.0
    min_command_speed_deg_s: float = 2.0
    max_command_speed_deg_s: float = 45.0
    deadband: float = 0.08
    max_tick_gap: float = 0.3
    max_axis_current_mA: float = 2000.0
    min_voltage_V: float = 10.5
    max_voltage_V: float = 13.5
    max_temp_C: float = 60.0

    def __post_init__(self) -> None:
        for name in ("pan_limits", "tilt_limits"):
            limits = getattr(self, name)
            if (not isinstance(limits, (tuple, list)) or len(limits) != 2
                    or not all(finite(x) for x in limits) or not limits[0] < limits[1]):
                raise ValueError(f"{name} must contain two increasing finite angles")
            object.__setattr__(self, name, tuple(map(float, limits)))
        for name in ("control_hz", "max_step_deg", "slew_speed", "pan_gain", "tilt_gain",
                     "pan_track_speed", "tilt_track_speed", "min_command_speed_deg_s",
                     "max_command_speed_deg_s", "max_tick_gap", "max_axis_current_mA",
                     "min_voltage_V", "max_voltage_V", "max_temp_C"):
            if not finite(getattr(self, name)) or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if self.control_hz > 20.0 or self.max_tick_gap < 1.0 / self.control_hz:
            raise ValueError("Use at most 20 Hz; max_tick_gap must allow a control period")
        if self.min_command_speed_deg_s > self.max_command_speed_deg_s:
            raise ValueError("min_command_speed_deg_s must not exceed max_command_speed_deg_s")
        if self.min_voltage_V >= self.max_voltage_V:
            raise ValueError("min_voltage_V must be strictly below max_voltage_V")
        if not finite(self.deadband) or not 0.0 <= self.deadband < 1.0:
            raise ValueError("deadband must be in [0, 1)")


def clip(value: float, limits: tuple[float, float]) -> float:
    return min(max(value, limits[0]), limits[1])
