"""Explicit six-microphone geometry and experimental signal-processing settings."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml


SYNTHETIC_CONFIG = Path(__file__).resolve().parents[2] / "configs/audio_synthetic.yaml"


@dataclass(frozen=True)
class AudioConfig:
    # Positions and their matching input columns are required, never inferred from a board diameter.
    positions_m: tuple[tuple[float, float], ...]
    channel_indices: tuple[int, ...]
    geometry_label: str = "User-supplied geometry; physical calibration status unspecified"
    sample_rate: int = 48000
    window_size: int = 2048
    hop_size: int = 1024
    sound_speed: float = 343.0
    band_hz: tuple[float, float] = (300.0, 3000.0)
    interpolation: int = 8
    min_peak_separation: float = 0.05
    residual_threshold_samples: float = 1.0
    min_pairs: int = 6
    min_horizontal_norm: float = 0.2
    max_horizontal_norm: float = 1.2
    max_geometry_condition: float = 100.0
    rms_floor: float = 1e-8
    residual_scale_samples: float = 1.0
    history_size: int = 3
    max_output_hz: float = 10.0
    max_history_gap_seconds: float = 0.1

    def __post_init__(self) -> None:
        positions = np.asarray(self.positions_m, dtype=float)
        if positions.shape != (6, 2) or not np.isfinite(positions).all():
            raise ValueError("positions_m must contain six finite (x forward, y right) positions in metres")
        if len(np.unique(positions, axis=0)) != 6 or np.linalg.matrix_rank(positions - positions.mean(axis=0)) != 2:
            raise ValueError("Microphones must be distinct and span two horizontal directions")
        try:
            channels = tuple(self.channel_indices)
        except TypeError as error:
            raise ValueError("channel_indices must contain six input-column indices") from error
        if len(channels) != 6 or any(type(i) is not int or i < 0 for i in channels) or len(set(channels)) != 6:
            raise ValueError("channel_indices must contain six distinct nonnegative input-column indices")
        object.__setattr__(self, "positions_m", tuple(tuple(map(float, p)) for p in positions))
        object.__setattr__(self, "channel_indices", channels)
        for field in ("sample_rate", "window_size", "hop_size", "interpolation", "history_size", "min_pairs"):
            if type(getattr(self, field)) is not int or getattr(self, field) < 1:
                raise ValueError(f"{field} must be a positive integer")
        if self.window_size < 32 or self.hop_size > self.window_size:
            raise ValueError("window_size must be at least 32; hop_size must not exceed it")
        if not 6 <= self.min_pairs <= 15:
            raise ValueError("min_pairs must be between 6 and 15")
        for field in ("sound_speed", "residual_threshold_samples", "min_horizontal_norm", "max_horizontal_norm",
                      "max_geometry_condition", "rms_floor", "residual_scale_samples", "max_output_hz", "max_history_gap_seconds"):
            value = getattr(self, field)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value) or value <= 0:
                raise ValueError(f"{field} must be finite and positive")
        if self.max_horizontal_norm <= self.min_horizontal_norm or self.max_geometry_condition < 1:
            raise ValueError("Invalid norm or geometry-condition limits")
        if self.max_output_hz > 10:
            raise ValueError("AcousticCue publication must not exceed the design's 10 Hz limit")
        if (isinstance(self.min_peak_separation, bool) or not isinstance(self.min_peak_separation, (int, float))
                or not 0 <= self.min_peak_separation <= 1):
            raise ValueError("min_peak_separation must be in [0, 1]")
        band = np.asarray(self.band_hz, dtype=float)
        if band.shape != (2,) or not np.isfinite(band).all() or not 0 < band[0] < band[1] < self.sample_rate / 2:
            raise ValueError("band_hz must be an increasing positive band below Nyquist")
        object.__setattr__(self, "band_hz", tuple(map(float, band)))
        aperture = np.max(np.linalg.norm(positions[:, None] - positions[None, :], axis=2))
        if aperture / self.sound_speed * self.sample_rate >= self.window_size / 2:
            raise ValueError("Array delays are too large for this analysis window")
        if not isinstance(self.geometry_label, str) or not self.geometry_label.strip():
            raise ValueError("geometry_label must describe the supplied geometry's provenance")


def load_config(path: Path) -> AudioConfig:
    """No default hardware profile: the caller must deliberately choose geometry."""
    with Path(path).expanduser().open() as stream:
        data = yaml.safe_load(stream)
    if not isinstance(data, dict):
        raise ValueError("Audio config must be a YAML mapping")
    unknown = set(data) - AudioConfig.__dataclass_fields__.keys()
    if unknown:
        raise ValueError(f"Unknown audio settings: {', '.join(map(str, unknown))}")
    if not {"positions_m", "channel_indices"} <= data.keys():
        raise ValueError("Audio config requires positions_m and channel_indices; no hardware geometry is assumed")
    return AudioConfig(**data)
