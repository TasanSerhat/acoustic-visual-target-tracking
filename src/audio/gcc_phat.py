"""Physically bounded GCC-PHAT; tau(i, j) = arrival_i - arrival_j."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class PairDelay:
    delay_seconds: float | None
    peak_separation: float
    peak: float
    secondary_peak: float


def _spectrum(samples: np.ndarray, sample_rate: int, band_hz: tuple[float, float] | None):
    """Mean removal, Hann taper and identical rectangular frequency mask per channel.

    NFFT >= 2N avoids circular correlation of window ends. PHAT is applied only
    inside the chosen band, so whitening does not undo the band restriction.
    """
    n = samples.shape[0]
    nfft = 1 << (2 * n - 1).bit_length()
    centered = samples - samples.mean(axis=0)
    spectra = np.fft.rfft(centered * np.hanning(n)[:, None], n=nfft, axis=0)
    frequencies = np.fft.rfftfreq(nfft, 1 / sample_rate)
    mask = frequencies > 0  # DC contains no delay information after centering.
    if band_hz is not None:
        mask &= (frequencies >= band_hz[0]) & (frequencies <= band_hz[1])
    return spectra, mask, nfft


def _from_spectra(first, second, mask, nfft: int, sample_rate: int,
                  max_delay_seconds: float, interpolation: int) -> PairDelay:
    cross = first * np.conj(second)
    magnitude = np.abs(cross)
    scale = float(np.max(magnitude[mask], initial=0.0))
    if scale <= np.finfo(float).tiny:
        return PairDelay(None, 0.0, 0.0, 0.0)
    good = mask & (magnitude > scale * 1e-12)
    phat = np.zeros_like(cross)
    phat[good] = cross[good] / magnitude[good]
    # The original Nyquist bin must be split when it becomes an interior bin.
    if interpolation > 1:
        phat[-1] *= 0.5
    correlation = np.fft.irfft(phat, n=nfft * interpolation) * interpolation
    bound = int(np.floor(np.nextafter(max_delay_seconds * sample_rate * interpolation, np.inf)))
    shifts = np.arange(-bound, bound + 1)
    absolute = np.abs(correlation[shifts % len(correlation)])
    winner = int(np.argmax(absolute))
    peak = float(absolute[winner])
    # Compare distinct local maxima, not adjacent samples on the same main lobe.
    # Endpoints count as candidates when higher than their one available neighbor.
    padded = np.pad(absolute, 1, constant_values=-np.inf)
    maxima = np.flatnonzero((absolute > padded[:-2]) & (absolute >= padded[2:]))
    competitors = maxima[maxima != winner]
    secondary = float(np.max(absolute[competitors], initial=0.0))
    separation = float(np.clip((peak - secondary) / max(peak, np.finfo(float).tiny), 0, 1))
    return PairDelay(float(shifts[winner] / (sample_rate * interpolation)), separation, peak, secondary)


def gcc_phat(first: np.ndarray, second: np.ndarray, *, sample_rate: int,
             max_delay_seconds: float, interpolation: int = 16,
             band_hz: tuple[float, float] | None = None) -> PairDelay:
    """Positive delay means first arrived later. No signal returns delay=None.

    max_delay_seconds should be pair spacing / sound speed. The search grid stays
    inside that bound; interpolation refines the grid without adding information.
    """
    first, second = np.asarray(first), np.asarray(second)
    if first.ndim != 1 or first.shape != second.shape or len(first) < 32:
        raise ValueError("GCC-PHAT requires equal one-dimensional signals of at least 32 samples")
    if any(x.dtype.kind not in "fi" or not np.isfinite(x).all() for x in (first, second)):
        raise ValueError("Signals must contain finite real samples")
    if type(sample_rate) is not int or sample_rate <= 0 or type(interpolation) is not int or interpolation < 1:
        raise ValueError("sample_rate and interpolation must be positive integers")
    if not np.isfinite(max_delay_seconds) or not 0 <= max_delay_seconds < len(first) / sample_rate:
        raise ValueError("max_delay_seconds must be finite, nonnegative and shorter than the signal")
    if band_hz is not None:
        band = np.asarray(band_hz, dtype=float)
        if band.shape != (2,) or not np.isfinite(band).all() or not 0 < band[0] < band[1] < sample_rate / 2:
            raise ValueError("band_hz must contain two increasing frequencies strictly between DC and Nyquist")
    spectra, mask, nfft = _spectrum(np.column_stack((first, second)).astype(float), sample_rate, band_hz)
    return _from_spectra(spectra[:, 0], spectra[:, 1], mask, nfft, sample_rate, max_delay_seconds, interpolation)
