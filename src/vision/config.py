"""Vision profile shared by offline file replay and live A4Tech PK-925H camera (v1.4.3)."""

from dataclasses import dataclass
from math import isfinite
from pathlib import Path

import yaml


DEFAULT_CONFIG = Path(__file__).resolve().parents[2] / "configs/person.yaml"
DRONE_CONFIG = Path(__file__).resolve().parents[2] / "configs/drone.yaml"


def _finite(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and isfinite(value)


@dataclass(frozen=True)
class VisionConfig:
    """Full-frame YOLO11 detection and angle-space single-target tracker settings."""

    model: Path
    target_class: str = "person"
    imgsz: int = 960
    confidence: float = 0.35
    lock_frames: int = 3
    hfov_deg: float = 70.0
    vfov_deg: float = 43.0
    camera_sign: int = 1
    camera_offset_deg: float = 0.0
    tilt_sign: int = 1
    tilt_offset_deg: float = 0.0
    angle_gate_deg: float = 12.0

    def __post_init__(self) -> None:
        if not isinstance(self.target_class, str) or not self.target_class.strip():
            raise ValueError("target_class must be a nonempty model class name")
        for name in ("imgsz", "lock_frames"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if not _finite(self.confidence) or not 0 < self.confidence <= 1:
            raise ValueError("confidence must be in (0, 1]")
        for name in ("hfov_deg", "vfov_deg", "angle_gate_deg"):
            value = getattr(self, name)
            if not _finite(value) or not 0 < value < 180:
                raise ValueError(f"{name} must be finite and in (0, 180) degrees")
        for name in ("camera_sign", "tilt_sign"):
            value = getattr(self, name)
            if type(value) is not int or value not in (-1, 1):
                raise ValueError(f"{name} must be -1 or +1")
        for name in ("camera_offset_deg", "tilt_offset_deg"):
            if not _finite(getattr(self, name)):
                raise ValueError(f"{name} must be finite")


def load_config(path: Path = DEFAULT_CONFIG) -> VisionConfig:
    """Resolve model weights against the profile file, never the working directory."""
    path = Path(path).expanduser().resolve()
    with path.open() as stream:
        data = yaml.safe_load(stream)
    if not isinstance(data, dict):
        raise ValueError("Vision config must be a YAML mapping")
    unknown = set(data) - VisionConfig.__dataclass_fields__.keys()
    if unknown:
        raise ValueError(f"Unknown vision settings: {', '.join(map(str, unknown))}")
    model_value = data.get("model")
    if not isinstance(model_value, str) or not model_value.strip():
        raise ValueError("model must name a local weights file")
    data["model"] = (path.parent / Path(model_value).expanduser()).resolve()
    return VisionConfig(**data)
