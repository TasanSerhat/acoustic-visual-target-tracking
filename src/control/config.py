"""Adjustable person-development control settings from the approved design."""

from dataclasses import dataclass
from math import isfinite


def finite(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and isfinite(value)


@dataclass(frozen=True)
class ControlConfig:
    pan_limits: tuple[float, float] = (-80.0, 80.0)
    tilt_limits: tuple[float, float] = (-20.0, 35.0)
    control_hz: float = 20.0
    slew_speed: float = 30.0
    pan_gain: float = 20.0
    tilt_gain: float = 15.0
    pan_track_speed: float = 10.0
    tilt_track_speed: float = 8.0
    deadband: float = 0.08
    max_tick_gap: float = 0.3

    def __post_init__(self):
        for name in ("pan_limits", "tilt_limits"):
            limits = getattr(self, name)
            if (not isinstance(limits, (tuple, list)) or len(limits) != 2
                    or not all(finite(x) for x in limits) or not limits[0] < limits[1]):
                raise ValueError(f"{name} must contain two increasing finite angles")
            object.__setattr__(self, name, tuple(limits))
        for name in ("control_hz", "slew_speed", "pan_gain", "tilt_gain",
                     "pan_track_speed", "tilt_track_speed", "max_tick_gap"):
            if not finite(getattr(self, name)) or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if self.control_hz > 20 or self.max_tick_gap < 1 / self.control_hz:
            raise ValueError("Use at most 20 Hz; max_tick_gap must allow a control period")
        if not finite(self.deadband) or not 0 <= self.deadband < 1:
            raise ValueError("deadband must be in [0, 1)")


def clip(value: float, limits: tuple[float, float]) -> float:
    return min(max(value, limits[0]), limits[1])
