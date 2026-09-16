"""Development policy plus explicitly hypothetical simulation settings."""

from dataclasses import dataclass, field
from pathlib import Path

import yaml

from src.control.config import ControlConfig, finite


SIMULATION_CONFIG = Path(__file__).resolve().parents[2] / "configs/control_simulation.yaml"


@dataclass(frozen=True)
class IntegrationConfig:
    initial_tilt_deg: float = 0.0
    search_limits: tuple[float, float] = (-60.0, 60.0)
    cue_half_width_deg: float = 15.0
    audio_sign: int = 1
    audio_offset_deg: float = 0.0
    min_cue_quality: float = 0.5
    cue_consistency_deg: float = 15.0
    cue_max_age: float = 0.3
    observation_max_age: float = 0.3
    feedback_max_age: float = 0.3
    listen_timeout: float = 1.0
    settle_tolerance_deg: float = 3.0
    settle_seconds: float = 0.2
    motion_timeout_slack: float = 1.0
    dwell_seconds: float = 1.0
    acquisition_timeout: float = 15.0
    loss_timeout: float = 1.0

    def __post_init__(self):
        limits = self.search_limits
        if (not isinstance(limits, (tuple, list)) or len(limits) != 2
                or not all(finite(x) for x in limits) or not limits[0] < limits[1]):
            raise ValueError("search_limits must contain two increasing finite angles")
        object.__setattr__(self, "search_limits", tuple(limits))
        if type(self.audio_sign) is not int or self.audio_sign not in (-1, 1):
            raise ValueError("audio_sign must be -1 or +1")
        for name in ("initial_tilt_deg", "audio_offset_deg"):
            if not finite(getattr(self, name)):
                raise ValueError(f"{name} must be finite")
        if not finite(self.min_cue_quality) or not 0 <= self.min_cue_quality <= 1:
            raise ValueError("min_cue_quality must be in [0, 1]")
        for name in ("cue_half_width_deg", "cue_consistency_deg", "cue_max_age", "observation_max_age",
                     "feedback_max_age", "listen_timeout", "settle_tolerance_deg", "settle_seconds",
                     "motion_timeout_slack", "dwell_seconds", "acquisition_timeout", "loss_timeout"):
            if not finite(getattr(self, name)) or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive and finite")
        if self.loss_timeout <= self.observation_max_age or self.acquisition_timeout <= self.listen_timeout:
            raise ValueError("Loss timeout must follow stale-data stop; acquisition must allow listening")


@dataclass(frozen=True)
class SimulationConfig:
    # These are idealized simulation assumptions, not measured device specifications.
    motor_speed_deg_s: float = 60.0
    motor_watchdog_seconds: float = 0.5
    hfov_deg: float = 40.0
    vfov_deg: float = 30.0
    width: int = 640
    height: int = 480
    camera_fps: float = 10.0
    vision_latency_seconds: float = 0.05

    def __post_init__(self):
        for name in ("motor_speed_deg_s", "motor_watchdog_seconds", "camera_fps"):
            if not finite(getattr(self, name)) or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive and finite")
        for name in ("hfov_deg", "vfov_deg"):
            if not finite(getattr(self, name)) or not 0 < getattr(self, name) < 180:
                raise ValueError(f"{name} must be between 0 and 180 degrees")
        for name in ("width", "height"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 2:
                raise ValueError(f"{name} must be an integer of at least 2")
        if not finite(self.vision_latency_seconds) or self.vision_latency_seconds < 0:
            raise ValueError("vision_latency_seconds must be finite and nonnegative")


@dataclass(frozen=True)
class SimulationProfile:
    label: str = "M3 SIMULATION ONLY; no measured hardware dynamics or camera calibration"
    control: ControlConfig = field(default_factory=ControlConfig)
    integration: IntegrationConfig = field(default_factory=IntegrationConfig)
    simulation: SimulationConfig = field(default_factory=SimulationConfig)

    def __post_init__(self):
        if not isinstance(self.label, str) or not self.label.strip():
            raise ValueError("A simulation provenance label is required")
        ratio = self.control.control_hz / self.simulation.camera_fps
        if ratio < 1 or abs(ratio - round(ratio)) > 1e-9:
            raise ValueError("For exact simulation scheduling, camera_fps must divide control_hz")


def load_config(path: Path = SIMULATION_CONFIG) -> SimulationProfile:
    with Path(path).expanduser().open() as stream:
        data = yaml.safe_load(stream)
    if not isinstance(data, dict) or set(data) - {"label", "control", "integration", "simulation"}:
        raise ValueError("Expected label/control/integration/simulation YAML sections")
    if "label" not in data:
        raise ValueError("Simulation configuration must label its assumptions")
    try:
        for name, cls in (("control", ControlConfig), ("integration", IntegrationConfig), ("simulation", SimulationConfig)):
            data[name] = cls(**data.get(name, {}))
        return SimulationProfile(**data)
    except TypeError as error:
        raise ValueError(f"Invalid simulation configuration: {error}") from error
