"""Four-microphone GCC-PHAT azimuth estimator and AcousticCue producer (v1.4.3)."""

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
    valid_pairs: int
    rank: int
    condition: float | None
    residual_samples: float | None
    horizontal_norm: float | None
    rms: tuple[float, ...]


@dataclass(frozen=True)
class AcousticCue:
    """Technical Design v1.4.3 acoustic cue contract (no quality or uncertainty fields)."""

    t_start: float
    t_end: float
    drone_prob: float | None
    azimuth_deg: float | None
    valid_pairs: int
    rank: int
    condition: float | None
    residual_samples: float | None
    valid: bool


@dataclass(frozen=True)
class AcousticResult:
    estimate: DirectionEstimate
    cue: AcousticCue | None  # None means no new publication at the configured output rate.


def angular_error_deg(estimate: float, truth: float) -> float:
    """Smallest absolute circular separation, including the -180/180 boundary."""
    return float(abs((estimate - truth + 180.0) % 360.0 - 180.0))


def windows_overlap(start_a: float, end_a: float, start_b: float, end_b: float) -> bool:
    """Return True when two half-open/closed time intervals share positive duration."""
    return max(start_a, start_b) < min(end_a, end_b)


class AudioProcessor:
    """Sequential window API; no device, background thread, model or file ownership.

    estimate_window() is stateless; process_window() additionally manages circular
    azimuth history, pan-tilt motion suppression, and <=10 Hz cue publication.
    reset() is required before an independent recording.
    Input columns are selected ONLY through the caller's explicit 4-channel map.
    """

    def __init__(self, config: AudioConfig):
        self.config = config
        self._indices = tuple(combinations(range(4), 2))  # 6 microphone pairs
        positions = np.asarray(config.positions_m, dtype=float)
        self._baselines = np.array([positions[i] - positions[j] for i, j in self._indices], dtype=float)
        self._bounds = np.linalg.norm(self._baselines, axis=1) / config.sound_speed
        if np.linalg.cond(self._baselines) > config.max_geometry_condition:
            raise ValueError("Microphone geometry is too ill-conditioned for horizontal azimuth")
        self.reset()

    def reset(self) -> None:
        self._history: deque[float] = deque(maxlen=self.config.history_size)
        self._last_t: float | None = None
        self._last_emitted_t: float | None = None

    def estimate_window(self, samples: np.ndarray) -> DirectionEstimate:
        """Estimate horizontal azimuth for one complete 4-channel window.

        x is forward, y right. Positive tau means microphone i heard the signal
        later: tau_ij = -(r_i - r_j) dot u / c. Least squares solves A u = -c tau.
        Residual is converted from metres to samples: residual_m * sample_rate / c.
        Only horizontal azimuth is estimated (planar 4-mic array).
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
        pairs: list[PairDiagnostic] = []
        for pair_index, (i, j) in enumerate(self._indices):
            delay = _from_spectra(spectra[:, i], spectra[:, j], mask, nfft,
                                  cfg.sample_rate, float(self._bounds[pair_index]), cfg.interpolation)
            accepted = (min(rms[i], rms[j]) > cfg.rms_floor and delay.delay_seconds is not None
                        and delay.peak_separation >= cfg.min_peak_separation)
            pairs.append(PairDiagnostic(cfg.channel_indices[i], cfg.channel_indices[j], delay.delay_seconds,
                                        float(self._bounds[pair_index]), delay.peak_separation, bool(accepted)))
        accepted = np.array([p.accepted for p in pairs], dtype=bool)

        def geometry_stats() -> tuple[int, int, float | None]:
            used = int(accepted.sum())
            if used == 0:
                return 0, 0, None
            a = self._baselines[accepted]
            rank = int(np.linalg.matrix_rank(a))
            cond = float(np.linalg.cond(a)) if rank == 2 else None
            return used, rank, cond

        def result(reason: str, vector=None, residuals=None) -> DirectionEstimate:
            used, rank, cond = geometry_stats()
            residual_rms = (float(np.sqrt(np.mean(residuals[accepted] ** 2)))
                            if residuals is not None and used else None)
            norm = float(np.linalg.norm(vector)) if vector is not None else None
            azimuth = (float((np.degrees(np.arctan2(vector[1], vector[0])) + 180.0) % 360.0 - 180.0)
                       if reason == "ok" else None)
            return DirectionEstimate(
                azimuth_deg=azimuth,
                valid=(reason == "ok"),
                reason=reason,
                pairs=tuple(pairs),
                valid_pairs=used,
                rank=rank,
                condition=cond,
                residual_samples=residual_rms,
                horizontal_norm=norm,
                rms=tuple(map(float, rms)),
            )

        def solvable() -> bool:
            used, rank, cond = geometry_stats()
            return (used >= cfg.min_valid_pairs and rank == 2
                    and cond is not None and cond <= cfg.max_geometry_condition)

        if not solvable():
            return result("insufficient_pairs_or_geometry")
        delays = np.array([p.delay_seconds if p.delay_seconds is not None else 0.0 for p in pairs], dtype=float)

        def solve():
            vector = np.linalg.lstsq(self._baselines[accepted], -cfg.sound_speed * delays[accepted], rcond=None)[0]
            # Vector residual in metres is (A u + c tau); converting to samples gives
            # residual_m * sample_rate / c == (delays + A u / c) * sample_rate.
            residual_m = self._baselines @ vector + cfg.sound_speed * delays
            residuals = residual_m * (cfg.sample_rate / cfg.sound_speed)
            return vector, residuals

        vector, residuals = solve()
        rms_residual = float(np.sqrt(np.mean(residuals[accepted] ** 2)))
        if rms_residual > cfg.residual_threshold_samples:
            # One outlier-rejection pass and one refit (never iteratively fit away disagreement).
            refined = accepted & (np.abs(residuals) <= cfg.residual_threshold_samples)
            if int(refined.sum()) < cfg.min_valid_pairs and int(accepted.sum()) - 1 >= cfg.min_valid_pairs:
                # In a 6-pair array, one gross outlier can bias the initial LS fit; drop the single worst pair.
                active_indices = np.flatnonzero(accepted)
                worst = active_indices[int(np.argmax(np.abs(residuals[active_indices])))]
                refined = accepted.copy()
                refined[worst] = False
            accepted = refined
            pairs = [replace(p, accepted=bool(accepted[i]),
                             residual_samples=float(residuals[i]) if p.delay_seconds is not None else None)
                     for i, p in enumerate(pairs)]
            if not solvable():
                return result("insufficient_pairs_after_residual_rejection", vector, residuals)
            vector, residuals = solve()
            rms_residual = float(np.sqrt(np.mean(residuals[accepted] ** 2)))
        pairs = [replace(p, residual_samples=float(residuals[i]) if p.delay_seconds is not None else None)
                 for i, p in enumerate(pairs)]
        if rms_residual > cfg.residual_threshold_samples:
            return result("residual_exceeds_threshold", vector, residuals)
        norm = float(np.linalg.norm(vector))
        if not cfg.min_horizontal_norm <= norm <= cfg.max_horizontal_norm:
            return result("horizontal_projection_out_of_range", vector, residuals)
        return result("ok", vector, residuals)

    def process_window(
        self,
        samples: np.ndarray,
        *,
        t_end: float,
        t_start: float | None = None,
        drone_prob: float | None = None,
        motion_active: bool = False,
    ) -> AcousticResult:
        """Process one audio window and optionally publish a rate-limited AcousticCue.

        t_end is audio window-end time on the host monotonic clock (or explicit
        offline sample-time axis). During pan-tilt motion or settling, set
        motion_active=True so no DOA cue is emitted and history is cleared.
        """
        if (isinstance(t_end, bool) or not isinstance(t_end, (float, int)) or not np.isfinite(t_end)
                or t_end < 0 or (self._last_t is not None and t_end <= self._last_t)):
            self._history.clear()
            raise ValueError("t_end must be finite, nonnegative and strictly increasing; reset for a new sequence")
        window_duration = self.config.window_size / self.config.sample_rate
        t_start = max(0.0, float(t_end) - window_duration) if t_start is None else float(t_start)
        if isinstance(t_start, bool) or not np.isfinite(t_start) or t_start < 0 or t_start >= t_end:
            self._history.clear()
            raise ValueError("t_start must be finite, nonnegative and strictly earlier than t_end")
        if drone_prob is not None:
            if isinstance(drone_prob, bool) or not isinstance(drone_prob, (int, float)) or not np.isfinite(drone_prob) or not 0.0 <= drone_prob <= 1.0:
                self._history.clear()
                raise ValueError("drone_prob must be in [0, 1] when supplied")
            drone_prob = float(drone_prob)

        if self._last_t is not None and t_end - self._last_t > self.config.max_history_gap_seconds + 1e-12:
            self._history.clear()

        if motion_active:
            # Validate sample dimensions even while suppressed so caller bugs surface early.
            samples_arr = np.asarray(samples)
            if (samples_arr.ndim != 2 or samples_arr.shape[0] != self.config.window_size
                    or samples_arr.shape[1] <= max(self.config.channel_indices) or samples_arr.dtype.kind != "f"):
                self._history.clear()
                raise ValueError(f"Expected {self.config.window_size} x channels real floating-point samples covering channel_indices")
            self._last_t = float(t_end)
            self._history.clear()
            estimate = DirectionEstimate(
                azimuth_deg=None, valid=False, reason="pan_tilt_moving",
                pairs=(), valid_pairs=0, rank=0, condition=None,
                residual_samples=None, horizontal_norm=None, rms=(),
            )
            if self._last_emitted_t is not None and t_end - self._last_emitted_t < 1.0 / self.config.max_output_hz - 1e-12:
                return AcousticResult(estimate, None)
            self._last_emitted_t = float(t_end)
            cue = AcousticCue(t_start, float(t_end), drone_prob, None, 0, 0, None, None, False)
            return AcousticResult(estimate, cue)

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

        resultant = (np.mean(np.exp(1j * np.deg2rad(self._history)))
                     if len(self._history) == self.config.history_size else None)
        if self._last_emitted_t is not None and t_end - self._last_emitted_t < 1.0 / self.config.max_output_hz - 1e-12:
            return AcousticResult(estimate, None)
        self._last_emitted_t = float(t_end)

        if len(self._history) < self.config.history_size or resultant is None or float(abs(resultant)) < 1e-8:
            cue = AcousticCue(
                t_start=t_start, t_end=float(t_end), drone_prob=drone_prob,
                azimuth_deg=None, valid_pairs=estimate.valid_pairs, rank=estimate.rank,
                condition=estimate.condition, residual_samples=estimate.residual_samples,
                valid=False,
            )
            return AcousticResult(estimate, cue)

        azimuth = float((np.degrees(np.angle(resultant)) + 180.0) % 360.0 - 180.0)
        cue = AcousticCue(
            t_start=t_start, t_end=float(t_end), drone_prob=drone_prob,
            azimuth_deg=azimuth, valid_pairs=estimate.valid_pairs, rank=estimate.rank,
            condition=estimate.condition, residual_samples=estimate.residual_samples,
            valid=True,
        )
        return AcousticResult(estimate, cue)
