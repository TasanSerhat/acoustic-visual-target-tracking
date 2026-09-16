"""Ideal plane-wave fixtures, not a model or measurement of the UMA-8.

Signals use an arbitrary amplitude scale and rectangular spectral band. There is
one far-field source, no reflections, no channel response mismatch and no clock
error. Geometry and sound speed are supplied by the caller.
"""

from dataclasses import dataclass
from numbers import Real

import numpy as np


@dataclass(frozen=True)
class SyntheticRecording:
    samples: np.ndarray
    arrival_times_seconds: tuple[float, ...]
    measured_snr_db: tuple[float, ...] | None


def _finite_number(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real) or not np.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    return float(value)


def simulate_plane_wave(
    positions_m,
    azimuth_deg: float,
    *,
    n_samples: int,
    sample_rate: int = 48000,
    sound_speed: float = 343.0,
    band_hz: tuple[float, float] = (300.0, 3000.0),
    snr_db: float | None = None,
    seed: int = 0,
    elevation_deg: float = 0.0,
) -> SyntheticRecording:
    """Return ``(samples, 6)`` float32 data for six supplied XY positions.

    x points forward, y right, and positive azimuth points right. Arrival times
    relative to the array origin are ``-dot(position, direction) / sound_speed``.
    Elevation only scales the horizontal direction by cos(elevation); this is not
    an elevation estimator. Positions and speed are assumptions, not calibration.

    A longer Gaussian realization is band limited in the Fourier domain. Each
    channel receives its own continuous fractional Fourier shift, then an interior
    segment is taken with guard space larger than every arrival-time shift. The
    returned segment therefore never crosses the periodic realization boundary.
    No integer-delay rounding or circular shift of the returned frame is used.

    The clean source has combined-channel RMS 0.1 in arbitrary units. If requested,
    independent Gaussian noise in the same spectral band is scaled separately per
    channel to the requested finite-segment signal/noise power ratio. Measured SNR
    includes float32 rounding and is relative to the matching clean call with the
    same seed. None means no added noise. This is neither UAV audio nor UMA-8 data.
    """
    try:
        positions = np.asarray(positions_m, dtype=np.float64)
    except (TypeError, ValueError) as error:
        raise ValueError("positions_m must be six finite XY positions in metres") from error
    if positions.shape != (6, 2) or not np.isfinite(positions).all():
        raise ValueError("positions_m must be six finite XY positions in metres")
    for name, value in (("n_samples", n_samples), ("sample_rate", sample_rate)):
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)) or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    azimuth = _finite_number(azimuth_deg, "azimuth_deg")
    elevation = _finite_number(elevation_deg, "elevation_deg")
    if not -90.0 <= elevation <= 90.0:
        raise ValueError("elevation_deg must be in [-90, 90]")
    speed = _finite_number(sound_speed, "sound_speed")
    if speed <= 0:
        raise ValueError("sound_speed must be positive")
    try:
        low, high = band_hz
    except (TypeError, ValueError) as error:
        raise ValueError("band_hz must contain lower and upper frequencies") from error
    low, high = _finite_number(low, "band lower frequency"), _finite_number(high, "band upper frequency")
    if not 0 <= low < high <= sample_rate / 2:
        raise ValueError("band_hz must satisfy 0 <= low < high <= sample_rate / 2")
    snr = None if snr_db is None else _finite_number(snr_db, "snr_db")

    angle = np.deg2rad(azimuth % 360.0)
    projection = 0.0 if abs(elevation) == 90.0 else np.cos(np.deg2rad(elevation))
    direction = np.array([np.cos(angle), np.sin(angle)]) * projection
    arrival_times = -(positions @ direction) / speed
    if not np.isfinite(arrival_times).all():
        raise ValueError("positions and sound_speed produce nonfinite arrival times")
    guard = int(np.ceil(np.max(np.abs(arrival_times)) * sample_rate)) + 256
    required_length = int(n_samples) + 2 * guard
    fft_length = 1 << (required_length - 1).bit_length()
    frequencies = np.fft.rfftfreq(fft_length, 1.0 / sample_rate)
    band = (frequencies >= low) & (frequencies <= high)
    # Exclude DC and the real-only Nyquist bin, which cannot receive an arbitrary
    # complex fractional-delay phase while retaining a real signal.
    band[0] = band[-1] = False
    if not band.any():
        raise ValueError("band_hz contains no Fourier bins; increase n_samples or widen the band")
    rng = np.random.default_rng(seed)
    source_spectrum = np.fft.rfft(rng.standard_normal(fft_length)) * band
    phases = np.exp(-2j * np.pi * frequencies[:, None] * arrival_times[None, :])
    clean = np.fft.irfft(source_spectrum[:, None] * phases, n=fft_length, axis=0)
    clean = clean[guard:guard + n_samples]
    source_rms = float(np.sqrt(np.mean(clean ** 2)))
    if source_rms == 0 or not np.isfinite(source_rms):
        raise ValueError("synthetic source has no finite energy in the requested segment")
    clean = (clean * (0.1 / source_rms)).astype(np.float32)
    if snr is None:
        return SyntheticRecording(clean, tuple(map(float, arrival_times)), None)

    noise_spectrum = np.fft.rfft(rng.standard_normal((fft_length, 6)), axis=0) * band[:, None]
    noise = np.fft.irfft(noise_spectrum, n=fft_length, axis=0)[guard:guard + n_samples]
    signal_power = np.mean(clean.astype(np.float64) ** 2, axis=0)
    noise_power = np.mean(noise ** 2, axis=0)
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        scale = np.sqrt(signal_power / noise_power) * np.power(10.0, -snr / 20.0)
        samples = (clean.astype(np.float64) + noise * scale).astype(np.float32)
    actual_noise_power = np.mean((samples.astype(np.float64) - clean.astype(np.float64)) ** 2, axis=0)
    if not np.isfinite(samples).all() or np.any(actual_noise_power == 0):
        raise ValueError("requested SNR cannot be represented in float32 samples")
    measured = 10.0 * np.log10(signal_power / actual_noise_power)
    return SyntheticRecording(samples, tuple(map(float, arrival_times)), tuple(map(float, measured)))
