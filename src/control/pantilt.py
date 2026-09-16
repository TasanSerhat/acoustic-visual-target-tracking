"""Replaceable pan-tilt contract and an explicitly idealized simulation adapter."""

from dataclasses import dataclass
from typing import Literal, Protocol

from .config import ControlConfig, clip, finite


@dataclass(frozen=True)
class PanTiltTarget:
    t: float
    pan_deg: float
    tilt_deg: float
    mode: Literal["slew", "track", "hold"]


@dataclass(frozen=True)
class JointState:
    t: float
    pan_deg: float
    tilt_deg: float
    connected: bool


class PanTilt(Protocol):
    """One control owner; angles in degrees, positive right/up, shared clock.

    read_state returns the measurement's time, not a refreshed cache timestamp.
    stop cancels the previous goal and holds current measured position. I/O
    failure raises OSError; callers must not equate a failed stop with success.
    Real adapters use host-monotonic time; simulation uses explicit virtual time.
    """

    def set_angles(self, target: PanTiltTarget) -> None: ...
    def read_state(self, now: float) -> JointState: ...
    def stop(self, now: float) -> None: ...


class SimulatedPanTilt:
    """Constant per-axis speed, no inertia/latency/backlash or ST3215 claims.

    The assumed local watchdog stops motion after command silence. It does NOT
    establish that the actual Waveshare firmware has a working watchdog.
    connected/stalled are explicit fault-injection switches for tests.
    """

    def __init__(self, config: ControlConfig, *, speed_deg_s: float,
                 watchdog_seconds: float, pan_deg: float = 0.0, tilt_deg: float = 0.0):
        if not finite(speed_deg_s) or speed_deg_s <= 0 or not finite(watchdog_seconds) or watchdog_seconds <= 0:
            raise ValueError("Simulation speed and watchdog must be positive finite assumptions")
        self.config = config
        self.speed = speed_deg_s
        self.watchdog_seconds = watchdog_seconds
        self._validate_angles(pan_deg, tilt_deg)
        self.pan_deg, self.tilt_deg = float(pan_deg), float(tilt_deg)
        self.target = PanTiltTarget(0.0, self.pan_deg, self.tilt_deg, "hold")
        self.connected = True
        self.stalled = False
        self._now = 0.0
        self._last_command_t = None

    def _validate_angles(self, pan, tilt):
        if (not finite(pan) or not finite(tilt)
                or not self.config.pan_limits[0] <= pan <= self.config.pan_limits[1]
                or not self.config.tilt_limits[0] <= tilt <= self.config.tilt_limits[1]):
            raise ValueError("Pan/tilt target is nonfinite or outside software limits")

    def _advance(self, now):
        if not finite(now) or now < self._now:
            raise ValueError("Simulation time must be finite and nondecreasing")
        expires = self._last_command_t + self.watchdog_seconds if self._last_command_t is not None else self._now
        dt = max(0.0, min(now, expires) - self._now)
        if not self.stalled:
            step = self.speed * dt
            self.pan_deg += clip(self.target.pan_deg - self.pan_deg, (-step, step))
            self.tilt_deg += clip(self.target.tilt_deg - self.tilt_deg, (-step, step))
        self._now = float(now)
        if now >= expires:
            self.target = PanTiltTarget(float(now), self.pan_deg, self.tilt_deg, "hold")

    def read_state(self, now: float) -> JointState:
        self._advance(now)
        return JointState(float(now), self.pan_deg, self.tilt_deg, self.connected)

    def set_angles(self, target: PanTiltTarget) -> None:
        self._validate_angles(target.pan_deg, target.tilt_deg)
        if target.mode not in ("slew", "track", "hold"):
            raise ValueError("Unknown command mode")
        self._advance(target.t)
        if not self.connected:
            raise OSError("Simulated pan-tilt disconnected; command not delivered")
        self.target = target
        self._last_command_t = target.t

    def stop(self, now: float) -> None:
        self._advance(now)
        if not self.connected:
            raise OSError("Simulated pan-tilt disconnected; stop not delivered")
        self.target = PanTiltTarget(float(now), self.pan_deg, self.tilt_deg, "hold")
        self._last_command_t = float(now)
