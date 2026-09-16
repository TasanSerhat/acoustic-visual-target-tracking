"""The small profile shared by file replay and future camera integration."""

from dataclasses import dataclass
from pathlib import Path

import yaml


DEFAULT_CONFIG = Path(__file__).resolve().parents[2] / "configs/person.yaml"


@dataclass(frozen=True)
class VisionConfig:
    model: Path
    tracker: Path
    target_class: str = "person"
    imgsz: int = 640
    confidence: float = 0.35
    lock_frames: int = 3

    def __post_init__(self) -> None:
        if not isinstance(self.target_class, str) or not self.target_class.strip():
            raise ValueError("target_class must be a nonempty model class name")
        for name in ("imgsz", "lock_frames"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if (type(self.confidence) not in (int, float)
                or not 0 < self.confidence <= 1):
            raise ValueError("confidence must be in (0, 1]")


def load_config(path: Path = DEFAULT_CONFIG) -> VisionConfig:
    """Resolve model/tracker paths against the profile, never the working directory."""
    path = Path(path).expanduser().resolve()
    with path.open() as stream:
        data = yaml.safe_load(stream)
    if not isinstance(data, dict):
        raise ValueError("Vision config must be a YAML mapping")
    unknown = set(data) - VisionConfig.__dataclass_fields__.keys()
    if unknown:
        raise ValueError(f"Unknown vision settings: {', '.join(map(str, unknown))}")
    for name in ("model", "tracker"):
        value = data.get(name)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{name} must name a local file")
        data[name] = (path.parent / Path(value).expanduser()).resolve()
    return VisionConfig(**data)
