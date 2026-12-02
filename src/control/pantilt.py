"""Pan-tilt hardware contract, servo telemetry dataclasses, encoder history, and simulator (v1.4.3)."""

from collections import deque
from dataclasses import dataclass
from typing import Literal, Protocol

from src.vision.target import wrap180

from .config import ControlConfig, clip, finite


@dataclass(frozen=True)
class PanTiltTarget:
    t: float
    pan_deg: float
    tilt_deg: float
    mode: Literal["slew", "track", "hold"]
    pan_speed_deg_s: float | None = None
    tilt_speed_deg_s: float | None = None


@dataclass(frozen=True)
class ServoAxisState:
    """Per-servo ST3215 telemetry snapshot (Technical Design v1.4.3 Section 6)."""

    angle_deg: float
    current_mA: float | None = None
    voltage_V: float | None = None
    temp_C: float | None = None
    load_pct: float | None = None
    status: int = 0
    moving: bool = False


@dataclass(frozen=True)
class JointState:
    """Combined pan/tilt encoder and servo health feedback."""

    t: float
    pan: ServoAxisState
    tilt: ServoAxisState
    connected: bool

    @property
    def pan_deg(self) -> float:
        return self.pan.angle_deg

    @property
    def tilt_deg(self) -> float:
        return self.tilt.angle_deg

    @classmethod
    def from_angles(
        cls,
        t: float,
        pan_deg: float,
        tilt_deg: float,
        connected: bool = True,
        *,
        moving: bool = False,
    ) -> "JointState":
        return cls(
            t=float(t),
            pan=ServoAxisState(angle_deg=float(pan_deg), moving=moving),
            tilt=ServoAxisState(angle_deg=float(tilt_deg), moving=moving),
            connected=bool(connected),
        )


class PanTilt(Protocol):
    """Single serial/bus control owner; angles in degrees, positive right/up, shared clock.

    read_state returns the measurement's actual timestamp, never a refreshed cache.
    stop cancels distant goals and holds current measured angles while USB is healthy.
    I/O failure raises OSError; Bus Servo Adapter (A) provides no independent stop
    guarantee on USB/OS loss — emergency cutoff is the physical 12 V power switch.
    """

    def set_angles(self, target: PanTiltTarget) -> None: ...
    def read_state(self, now: float) -> JointState: ...
    def stop(self, now: float) -> None: ...
    def ping(self) -> dict[str, bool]: ...


class EncoderHistory:
    """Ring buffer interpolating (pan_deg, tilt_deg) at frame capture timestamp t_frame."""

    def __init__(self, maxlen: int = 200, max_extrapolation_s: float = 0.25) -> None:
        if maxlen < 2 or not finite(max_extrapolation_s) or max_extrapolation_s < 0:
            raise ValueError("Invalid EncoderHistory parameters")
        self._samples: deque[tuple[float, float, float]] = deque(maxlen=maxlen)
        self.max_extrapolation_s = float(max_extrapolation_s)

    def clear(self) -> None:
        self._samples.clear()

    def record(self, joints: JointState) -> None:
        if not joints.connected or not all(finite(v) for v in (joints.t, joints.pan_deg, joints.tilt_deg)):
            return
        if self._samples and joints.t <= self._samples[-1][0]:
            return
        self._samples.append((float(joints.t), float(joints.pan_deg), float(joints.tilt_deg)))

    def interpolate(self, t_frame: float) -> tuple[float, float] | None:
        """Linearly interpolate encoder pose at t_frame; returns None if history is empty or too stale."""
        if not finite(t_frame) or not self._samples:
            return None
        if len(self._samples) == 1:
            t0, p0, e0 = self._samples[0]
            if abs(t_frame - t0) <= self.max_extrapolation_s + 1e-9:
                return p0, e0
            return None
        first_t, first_p, first_e = self._samples[0]
        last_t, last_p, last_e = self._samples[-1]
        if t_frame < first_t - self.max_extrapolation_s - 1e-9 or t_frame > last_t + self.max_extrapolation_s + 1e-9:
            return None
        if t_frame <= first_t:
            return first_p, first_e
        if t_frame >= last_t:
            return last_p, last_e
        prev = self._samples[0]
        for curr in list(self._samples)[1:]:
            if prev[0] <= t_frame <= curr[0]:
                span = curr[0] - prev[0]
                alpha = (t_frame - prev[0]) / span if span > 0 else 0.0
                pan = wrap180(prev[1] + alpha * wrap180(curr[1] - prev[1]))
                tilt = prev[2] + alpha * (curr[2] - prev[2])
                return float(pan), float(tilt)
            prev = curr
        return last_p, last_e


class SimulatedPanTilt:
    """Idealized constant-speed pan-tilt fixture for offline algorithm/state verification.

    Does NOT model real ST3215 dynamics, torque/current, or Bus Servo Adapter (A)
    disconnect behavior. connected/stalled are explicit fault-injection switches.
    """

    def __init__(
        self,
        config: ControlConfig,
        *,
        speed_deg_s: float,
        watchdog_seconds: float,
        pan_deg: float = 0.0,
        tilt_deg: float = 0.0,
    ):
        if not finite(speed_deg_s) or speed_deg_s <= 0 or not finite(watchdog_seconds) or watchdog_seconds <= 0:
            raise ValueError("Simulation speed and watchdog must be positive finite assumptions")
        self.config = config
        self.speed = float(speed_deg_s)
        self.watchdog_seconds = float(watchdog_seconds)
        self._validate_angles(pan_deg, tilt_deg)
        self.pan_deg, self.tilt_deg = float(pan_deg), float(tilt_deg)
        self.target = PanTiltTarget(0.0, self.pan_deg, self.tilt_deg, "hold")
        self.connected = True
        self.stalled = False
        self._now = 0.0
        self._last_command_t: float | None = None

    def _validate_angles(self, pan: float, tilt: float) -> None:
        if (not finite(pan) or not finite(tilt)
                or not self.config.pan_limits[0] <= pan <= self.config.pan_limits[1]
                or not self.config.tilt_limits[0] <= tilt <= self.config.tilt_limits[1]):
            raise ValueError("Pan/tilt target is nonfinite or outside software limits")

    def _advance(self, now: float) -> None:
        if not finite(now) or now < self._now:
            raise ValueError("Simulation time must be finite and nondecreasing")
        expires = self._last_command_t + self.watchdog_seconds if self._last_command_t is not None else self._now
        dt = max(0.0, min(now, expires) - self._now)
        if not self.stalled:
            pan_speed = self.speed if self.target.pan_speed_deg_s is None else min(self.speed, max(self.target.pan_speed_deg_s, 0.0))
            tilt_speed = self.speed if self.target.tilt_speed_deg_s is None else min(self.speed, max(self.target.tilt_speed_deg_s, 0.0))
            self.pan_deg += clip(self.target.pan_deg - self.pan_deg, (-pan_speed * dt, pan_speed * dt))
            self.tilt_deg += clip(self.target.tilt_deg - self.tilt_deg, (-tilt_speed * dt, tilt_speed * dt))
        self._now = float(now)
        if now >= expires:
            self.target = PanTiltTarget(float(now), self.pan_deg, self.tilt_deg, "hold")

    def ping(self) -> dict[str, bool]:
        return {"pan": self.connected, "tilt": self.connected}

    def read_state(self, now: float) -> JointState:
        self._advance(now)
        pan_moving = (not self.stalled) and abs(self.target.pan_deg - self.pan_deg) > 1e-6
        tilt_moving = (not self.stalled) and abs(self.target.tilt_deg - self.tilt_deg) > 1e-6
        return JointState(
            t=float(now),
            pan=ServoAxisState(
                angle_deg=self.pan_deg, current_mA=250.0 if pan_moving else 80.0,
                voltage_V=12.0, temp_C=30.0, load_pct=15.0 if pan_moving else 5.0,
                status=0, moving=pan_moving,
            ),
            tilt=ServoAxisState(
                angle_deg=self.tilt_deg, current_mA=250.0 if tilt_moving else 80.0,
                voltage_V=12.0, temp_C=30.0, load_pct=15.0 if tilt_moving else 5.0,
                status=0, moving=tilt_moving,
            ),
            connected=self.connected,
        )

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
