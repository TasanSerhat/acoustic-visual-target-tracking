"""Six-microphone azimuth estimates and uncalibrated, rate-limited acoustic cues."""

from collections import deque
from dataclasses import dataclass, replace
from itertools import combinations

import numpy as np

from .config import AudioConfig
from .gcc_phat import _from_spectra, _spectrum


@dataclass(frozen=True)
class PairDiagnostic:
    first_channel: int
    second_channel: int
    delay_seconds: float | None
    max_delay_seconds: float
    peak_separation: float
    accepted: bool
    residual_samples: float | None = None


@dataclass(frozen=True)
class DirectionEstimate:
    azimuth_deg: float | None
    valid: bool
    reason: str
    pairs: tuple[PairDiagnostic, ...]
    accepted_pairs: int
    residual_rms_samples: float | None
    horizontal_norm: float | None
    peak_separation: float
    consistency: float
    residual_score: float
    rms: tuple[float, ...]


@dataclass(frozen=True)
class AcousticCue:
    t: float
    azimuth_deg: float | None
    quality: float | None
    uncertainty_deg: float | None
    valid: bool


@dataclass(frozen=True)
class AcousticResult:
    estimate: DirectionEstimate
    cue: AcousticCue | None  # None means no new publication at the configured output rate.
    stability: float | None = None  # Circular resultant length S, available after full history.


def angular_error_deg(estimate: float, truth: float) -> float:
    """Smallest absolute circular separation, including the -180/180 boundary."""
    return float(abs((estimate - truth + 180) % 360 - 180))


class AudioProcessor:
    """Sequential window API; no device, background thread, model or file ownership.

    estimate_window() is stateless; process_window() additionally manages history
    and <=10 Hz cue publication. reset() is required for an independent recording.
    Input columns are selected ONLY through the caller's explicit channel map.
    """

    def __init__(self, config: AudioConfig):
        self.config = config
        self._indices = tuple(combinations(range(6), 2))
        positions = np.asarray(config.positions_m)
        self._baselines = np.array([positions[i] - positions[j] for i, j in self._indices])
        self._bounds = np.linalg.norm(self._baselines, axis=1) / config.sound_speed
        if np.linalg.cond(self._baselines) > config.max_geometry_condition:
            raise ValueError("Microphone geometry is too ill-conditioned for horizontal azimuth")
        self.reset()

    def reset(self) -> None:
        self._history = deque(maxlen=self.config.history_size)
        self._last_t = None
        self._last_emitted_t = None

    def estimate_window(self, samples: np.ndarray) -> DirectionEstimate:
        """Estimate one complete window. Geometric vector norm is never forced to 1.

        x is forward, y right. Positive tau means microphone i heard the signal
        later: tau_ij = -(r_i-r_j) dot u / c. Only azimuth is estimated.
        """
        cfg = self.config
        samples = np.asarray(samples)
        if (samples.ndim != 2 or samples.shape[0] != cfg.window_size
                or samples.shape[1] <= max(cfg.channel_indices) or samples.dtype.kind != "f"):
            raise ValueError(f"Expected {cfg.window_size} x channels real floating-point samples covering channel_indices")
        selected = samples[:, cfg.channel_indices].astype(float)
        if not np.isfinite(selected).all():
            raise ValueError("Selected microphone samples must be finite")
        selected -= selected.mean(axis=0)
        rms = np.sqrt(np.mean(selected ** 2, axis=0))
        spectra, mask, nfft = _spectrum(selected, cfg.sample_rate, cfg.band_hz)
        pairs = []
        for pair_index, (i, j) in enumerate(self._indices):
            delay = _from_spectra(spectra[:, i], spectra[:, j], mask, nfft,
                                 cfg.sample_rate, self._bounds[pair_index], cfg.interpolation)
            accepted = (min(rms[i], rms[j]) > cfg.rms_floor and delay.delay_seconds is not None
                        and delay.peak_separation >= cfg.min_peak_separation)
            pairs.append(PairDiagnostic(cfg.channel_indices[i], cfg.channel_indices[j], delay.delay_seconds,
                                        float(self._bounds[pair_index]), delay.peak_separation, bool(accepted)))
        accepted = np.array([p.accepted for p in pairs])

        def result(reason, vector=None, residuals=None):
            used = int(accepted.sum())
            residual_rms = float(np.sqrt(np.mean(residuals[accepted] ** 2))) if residuals is not None and used else None
            norm = float(np.linalg.norm(vector)) if vector is not None else None
            p_score = float(np.median([p.peak_separation for p in pairs]))
            e_score = 1 / (1 + (residual_rms / cfg.residual_scale_samples) ** 2) if residual_rms is not None else 0.0
            azimuth = float((np.degrees(np.arctan2(vector[1], vector[0])) + 180) % 360 - 180) if reason == "ok" else None
            return DirectionEstimate(azimuth, reason == "ok", reason, tuple(pairs), used, residual_rms,
                                     norm, p_score, used / 15, e_score, tuple(map(float, rms)))

        def solvable():
            a = self._baselines[accepted]
            return (accepted.sum() >= cfg.min_pairs and np.linalg.matrix_rank(a) == 2
                    and np.linalg.cond(a) <= cfg.max_geometry_condition)

        if not solvable():
            return result("insufficient_pairs_or_geometry")
        # Missing delays are excluded by accepted; zeros here are placeholders only.
        delays = np.array([p.delay_seconds if p.delay_seconds is not None else 0 for p in pairs])

        def solve():
            vector = np.linalg.lstsq(self._baselines[accepted], -cfg.sound_speed * delays[accepted], rcond=None)[0]
            residuals = (delays + self._baselines @ vector / cfg.sound_speed) * cfg.sample_rate
            return vector, residuals

        vector, residuals = solve()
        accepted &= np.abs(residuals) <= cfg.residual_threshold_samples
        pairs = [replace(p, accepted=bool(accepted[i]),
                         residual_samples=float(residuals[i]) if p.delay_seconds is not None else None)
                 for i, p in enumerate(pairs)]
        if not solvable():
            return result("insufficient_pairs_after_residual_rejection", vector, residuals)
        # One refit, as specified in the design. Do not iteratively fit away disagreements.
        vector, residuals = solve()
        pairs = [replace(p, residual_samples=float(residuals[i]) if p.delay_seconds is not None else None)
                 for i, p in enumerate(pairs)]
        if np.any(np.abs(residuals[accepted]) > cfg.residual_threshold_samples):
            return result("inconsistent_delays_after_refit", vector, residuals)
        norm = float(np.linalg.norm(vector))
        if not cfg.min_horizontal_norm <= norm <= cfg.max_horizontal_norm:
            return result("horizontal_projection_out_of_range", vector, residuals)
        return result("ok", vector, residuals)

    def process_window(self, samples: np.ndarray, *, t_end: float) -> AcousticResult:
        """t_end is audio window-end time, never inference-completion time.

        Live integration must supply host-monotonic audio timestamps. Offline
        replay may use an explicitly labelled sample-time axis. Invalid input,
        invalid estimates, and long gaps clear history, avoiding stale valid cues.
        """
        if (isinstance(t_end, bool) or not isinstance(t_end, (float, int)) or not np.isfinite(t_end)
                or t_end < 0 or (self._last_t is not None and t_end <= self._last_t)):
            self._history.clear()
            raise ValueError("t_end must be finite, nonnegative and strictly increasing; reset for a new sequence")
        if self._last_t is not None and t_end - self._last_t > self.config.max_history_gap_seconds + 1e-12:
            self._history.clear()
        try:
            estimate = self.estimate_window(samples)
        except ValueError:
            self._history.clear()
            raise
        self._last_t = float(t_end)
        if estimate.valid:
            self._history.append(estimate.azimuth_deg)
        else:
            self._history.clear()
        resultant = np.mean(np.exp(1j * np.deg2rad(self._history))) if len(self._history) == self.config.history_size else None
        stability = float(abs(resultant)) if resultant is not None else None
        if self._last_emitted_t is not None and t_end - self._last_emitted_t < 1 / self.config.max_output_hz - 1e-12:
            return AcousticResult(estimate, None, stability)
        self._last_emitted_t = float(t_end)
        if len(self._history) < self.config.history_size:
            return AcousticResult(estimate, AcousticCue(float(t_end), None, None, None, False))
        if stability < 1e-8:  # Circular mean is undefined for cancelling directions.
            return AcousticResult(estimate, AcousticCue(float(t_end), None, None, None, False), stability)
        azimuth = float((np.degrees(np.angle(resultant)) + 180) % 360 - 180)
        quality = (estimate.peak_separation + estimate.consistency + estimate.residual_score + stability) / 4
        return AcousticResult(estimate, AcousticCue(float(t_end), azimuth, float(quality), None, True), stability)
