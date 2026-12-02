"""Explicit four-microphone geometry and signal-processing settings (v1.4.3)."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml


SYNTHETIC_CONFIG = Path(__file__).resolve().parents[2] / "configs/audio_synthetic.yaml"


@dataclass(frozen=True)
class AudioConfig:
    """Configuration for 4-microphone planar GCC-PHAT DOA and audio cueing.

    Capsule positions and raw USB channel indices must be supplied explicitly;
    board diameter is never converted into assumed microphone coordinates.
    """

    positions_m: tuple[tuple[float, float], ...]
    channel_indices: tuple[int, ...]
    geometry_label: str = "User-supplied geometry; physical calibration status unspecified"
    sample_rate: int = 16000
    window_size: int = 1024
    hop_size: int = 512
    sound_speed: float = 343.0
    band_hz: tuple[float, float] = (300.0, 2500.0)
    interpolation: int = 16
    min_peak_separation: float = 0.05
    residual_threshold_samples: float = 0.5
    min_valid_pairs: int = 4
    min_horizontal_norm: float = 0.2
    max_horizontal_norm: float = 1.2
    max_geometry_condition: float = 100.0
    rms_floor: float = 1e-8
    history_size: int = 3
    max_output_hz: float = 10.0
    max_history_gap_seconds: float = 0.15
    classifier_channel: int | None = None
    classifier_window_seconds: float = 0.5
    drone_prob_threshold: float = 0.70
    prob_smoothing_windows: int = 3

    def __post_init__(self) -> None:
        positions = np.asarray(self.positions_m, dtype=float)
        if positions.shape != (4, 2) or not np.isfinite(positions).all():
            raise ValueError("positions_m must contain four finite (x forward, y right) positions in metres")
        if len(np.unique(positions, axis=0)) != 4 or np.linalg.matrix_rank(positions - positions.mean(axis=0)) != 2:
            raise ValueError("Microphones must be distinct and span two horizontal directions")
        try:
            channels = tuple(self.channel_indices)
        except TypeError as error:
            raise ValueError("channel_indices must contain four input-column indices") from error
        if len(channels) != 4 or any(type(i) is not int or i < 0 for i in channels) or len(set(channels)) != 4:
            raise ValueError("channel_indices must contain four distinct nonnegative input-column indices")
        object.__setattr__(self, "positions_m", tuple(tuple(map(float, p)) for p in positions))
        object.__setattr__(self, "channel_indices", channels)
        cls_ch = channels[0] if self.classifier_channel is None else self.classifier_channel
        if type(cls_ch) is not int or cls_ch not in channels:
            raise ValueError("classifier_channel must be one of the configured raw channel_indices")
        object.__setattr__(self, "classifier_channel", cls_ch)

        for field in ("sample_rate", "window_size", "hop_size", "interpolation",
                      "history_size", "min_valid_pairs", "prob_smoothing_windows"):
            if type(getattr(self, field)) is not int or getattr(self, field) < 1:
                raise ValueError(f"{field} must be a positive integer")
        if self.window_size < 32 or self.hop_size > self.window_size:
            raise ValueError("window_size must be at least 32; hop_size must not exceed it")
        if not 3 <= self.min_valid_pairs <= 6:
            raise ValueError("min_valid_pairs must be between 3 and 6 for four microphones")
        for field in ("sound_speed", "residual_threshold_samples", "min_horizontal_norm",
                      "max_horizontal_norm", "max_geometry_condition", "rms_floor",
                      "max_output_hz", "max_history_gap_seconds", "classifier_window_seconds"):
            value = getattr(self, field)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value) or value <= 0:
                raise ValueError(f"{field} must be finite and positive")
        if self.max_horizontal_norm <= self.min_horizontal_norm or self.max_geometry_condition < 1:
            raise ValueError("Invalid norm or geometry-condition limits")
        if self.max_output_hz > 10:
            raise ValueError("AcousticCue publication must not exceed the design's 10 Hz limit")
        for field in ("min_peak_separation", "drone_prob_threshold"):
            value = getattr(self, field)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= value <= 1:
                raise ValueError(f"{field} must be in [0, 1]")
        band = np.asarray(self.band_hz, dtype=float)
        if band.shape != (2,) or not np.isfinite(band).all() or not 0 < band[0] < band[1] < self.sample_rate / 2:
            raise ValueError("band_hz must be an increasing positive band below Nyquist")
        object.__setattr__(self, "band_hz", tuple(map(float, band)))
        aperture = float(np.max(np.linalg.norm(positions[:, None] - positions[None, :], axis=2)))
        if aperture / self.sound_speed * self.sample_rate >= self.window_size / 2:
            raise ValueError("Array delays are too large for this analysis window")
        if not isinstance(self.geometry_label, str) or not self.geometry_label.strip():
            raise ValueError("geometry_label must describe the supplied geometry's provenance")

    @property
    def max_pair_distance_m(self) -> float:
        positions = np.asarray(self.positions_m, dtype=float)
        return float(np.max(np.linalg.norm(positions[:, None] - positions[None, :], axis=2)))

    @property
    def aliasing_frequency_hz(self) -> float:
        """Spatial aliasing limit c / (2 * d_max) for the largest microphone pair."""
        return float(self.sound_speed / (2.0 * self.max_pair_distance_m))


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
