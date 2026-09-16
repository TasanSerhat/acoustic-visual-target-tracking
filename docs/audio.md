# Acoustic subsystem v0

M2 implements the hardware-independent path from known synthetic direction through
multichannel signals and pairwise GCC-PHAT TDOA to azimuth and quantitative error.
The architecture source remains the [approved v1.2 design](akustik_gorsel_takip_teknik_tasarim_v1_2.docx).
No result here is a UMA-8 measurement, drone acoustic model, or physical accuracy claim.

## Geometry and conventions

`AudioConfig` requires six outer-microphone XY positions in metres and six matching
input-column indices. There is no implicit hardware profile. Coordinates use
**x forward, y right**, with azimuth 0° forward, +90° right, normalized to
[-180°, 180°). These are array/base coordinates; camera mounting sign/offset and
mechanical limits belong to later integration, not this estimator.

For pair (i, j), `tau_ij = arrival_i - arrival_j`. A positive delay means microphone
i heard the signal later. With baseline `A_ij = position_i - position_j`, the
far-field model is `tau_ij = -A_ij dot u / c`. Least squares solves `A u = -c tau`,
then `atan2(u_y, u_x)` gives azimuth. The horizontal vector is **not forced to unit
length**: an elevated source has a smaller projection. This is not a range or
elevation estimator. Near-vertical projections are rejected.

[audio_synthetic.yaml](../configs/audio_synthetic.yaml) deliberately uses a
hypothetical regular hexagon of radius 0.040 m and synthetic column labels 0–5.
Neither is established for the real UMA-8. The design's 90 mm board diameter and
0.06 m example baseline do not establish capsule coordinates. Real input can have
eight columns: the explicit map selects six outer microphones and ignores the
others. Capture, RAW firmware behavior, channel ordering, and microphone positions
remain unverified.

## Processing and experimental settings

The implementation uses existing NumPy and PyYAML dependencies only. The default
profile makes the following starting settings explicit, not calibrated facts:

| Setting | Initial value | Role |
| --- | --- | --- |
| Sample rate / window / hop | 48,000 Hz / 2,048 / 1,024 samples | 42.667 ms windows, 21.333 ms hop |
| Speed / analysis band | 343 m/s / 300–3,000 Hz | Supplied sound speed and initial person band |
| GCC interpolation | 8 | 1/8 sample delay grid; no new physical information |
| Peak separation / residual limit | 0.05 / 1 sample | Experimental pair rejection thresholds |
| Minimum retained pairs | 6 of 15 | Also require rank 2 and condition number ≤100 |
| Horizontal vector norm | 0.2–1.2 | Reject weak horizontal projections or implausible fits |
| RMS numerical floor | 1e-8 | Reject silence/dead channels in supplied amplitude units |
| Residual scale r0 | 1 sample | Uncalibrated E score scaling |
| History / output rate / gap limit | 3 / ≤10 Hz / 0.1 s | Circular smoothing and history freshness |

Each window is mean-centered and Hann-tapered. Identical rectangular frequency
masks restrict all channels to the selected band before PHAT normalization; bins
outside the band remain zero. This small offline implementation uses FFT band
selection, not a stateful streaming filter. It needs no additional DSP dependency.
FFT padding is at least twice the window length. Each pair's absolute GCC peak
search stays inside `distance / sound_speed`, on the interpolated lag grid.
Spectral normalization excludes bins below 1e-12 of the maximum pair magnitude.

Ambiguous peaks and channels below the numerical RMS floor are excluded. A first
least-squares fit rejects inconsistent delays once, then refits once. Too few
pairs, degenerate geometry, remaining excessive residuals, or an out-of-range
horizontal norm produce an invalid estimate with a reason. Missing delays and
unavailable residuals are `None`, not fabricated zero observations.

The design's operational **3 s ambient baseline and +6 dB band-energy trigger** are
deferred to capture/real-recording work. The numerical RMS floor does not implement
that trigger or distinguish a target from background sound. No drone frequency
band is claimed; it must follow real RAW recordings. No decision threshold here
was tuned into an empirical uncertainty calibration.

## Reusable window API

`AudioProcessor` owns only geometry and sequential cue history, with no device,
thread, file writer, GPU, or visual subsystem dependency. `estimate_window()` is
stateless; `process_window()` adds circular history and cue publication.
Input must be one complete `(window_size, input_channels)` floating-point array.
Selected channels must be finite. A future capture/replay adapter assembles windows
and converts PCM to the chosen floating-point amplitude scale; the processor does
not silently resample, reorder, or buffer chunks.

Runnable synthetic example from the repository root:

```python
from src.audio.config import SYNTHETIC_CONFIG, load_config
from src.audio.processor import AudioProcessor
from src.audio.synthetic import simulate_plane_wave

cfg = load_config(SYNTHETIC_CONFIG)  # Synthetic assumptions, not hardware calibration.
processor = AudioProcessor(cfg)
n = cfg.window_size + 7 * cfg.hop_size
recording = simulate_plane_wave(
    cfg.positions_m, 30.0, n_samples=n, sample_rate=cfg.sample_rate,
    sound_speed=cfg.sound_speed, band_hz=cfg.band_hz, snr_db=10.0, seed=42,
)
for start in range(0, n - cfg.window_size + 1, cfg.hop_size):
    end = start + cfg.window_size
    result = processor.process_window(recording.samples[start:end],
                                      t_end=end / cfg.sample_rate)
    if result.cue is not None:
        print(result.cue)
processor.reset()  # Required before an independent recording or time-axis restart.
```

This example uses the synthetic profile's contiguous columns. For an explicit
hardware map, supply the full input array in its original channel order.

`t_end` is the **audio window-end time**, never processing completion time. It must
be finite, nonnegative and strictly increasing. The example uses an explicitly
offline sample-time axis. Future live integration must supply timestamps aligned
to the host monotonic clock and account for capture latency/discontinuities.
Invalid input, invalid estimates, and gaps exceeding the configured limit clear
history. Invalid input raises `ValueError`; unusable signals return invalid data.

`AcousticResult.estimate` always describes the current window, including all 15
pair diagnostics, raw azimuth, validity/reason, RMS, fit residual and vector norm.
`AcousticResult.cue` is a new `AcousticCue(t, azimuth_deg, quality, uncertainty_deg,
valid)` only when publication is due; `None` means **no new publication**. An
explicit invalid cue has no azimuth or quality. Three consecutive valid estimates
are required after a reset or interruption. Their circular mean handles ±180°
correctly; a cancelling history is invalid. Consumers must inspect current raw
validity and cue timestamps, and must not relabel a stored older cue as fresh when
`cue is None`. Full integration expiry/fallback policies are outside M2.

## Quality is diagnostic, not calibrated uncertainty

The design's `quality = (P + C + E + S) / 4` is implemented:

- **P:** median of 15 pair peak separations `(p1-p2)/p1`, using absolute GCC peaks.
  Competing peaks are distinct local maxima inside the physical interval;
  interval endpoints can be candidates. With no secondary maximum its amplitude
  is zero, so P can be high even for an uninformative narrow search interval.
- **C:** fraction of the 15 pairs surviving peak and residual rejection.
- **E:** `1 / (1 + (residual_rms_samples / r0)**2)` from the final retained fit.
- **S:** circular resultant length of the last three valid raw directions.

Raw P/C/E are in `DirectionEstimate`; S is `AcousticResult.stability`, or `None`
without a complete history. `uncertainty_deg` is always `None`. A valid estimate
means these experimental numerical/geometric checks passed, not that the source
is identified or the direction is correct. Low-SNR false directions remain
possible; no additional calibrated quality or stability threshold is claimed.

## Validation and real-hardware follow-up

`python -m src.audio.validate` executes deterministic robustness sweeps and writes
small JSON/CSV reports under ignored `runs/audio/`. Its independent generator uses
a long band-limited Gaussian realization, continuous fractional Fourier delays,
and an interior crop with guard space; it does not circularly roll the returned
frame or round arrival times to integer samples. Optional independent noise is
scaled per channel to the requested whole-recording SNR. Exact geometry, sound
speed and synchronization are shared assumptions; there is no reverberation,
near-field curvature, gain/phase mismatch, clock error, wind or UAV model.

Correctness tests independently check delay sign with impulses and fractional
sinc fixtures, asymmetric geometry, channel mapping, degeneracy/dropout,
elevation, circular history, timing and report accounting. Small signals are
generated in memory. Robustness sweeps are separate from CI pass criteria. See
[recorded conditions and results](experiments.md#m2--acoustic-subsystem-synthetic-validation)
for errors, rejection counts, seeds and limitations.

When the UMA-8 arrives, verify RAW firmware and an actual common-clock 8-channel
48 kHz stream; empirically identify the six outer-channel indices and measure
capsule XY coordinates. Check channel polarity, gain/phase mismatch, clipping,
dropouts, actual sample rate and timestamp latency. Verify 0°/±30° sign and camera
mounting offset, then a held-out direction. Record target-absent ambient audio and
known-direction sources to implement the band-energy trigger and assess room
effects, elevation and distance. Drone recordings must determine their own band.
Only later, using real separated calibration/evaluation recordings, build the
quality-to-uncertainty mapping. M2 adds no capture, pan-tilt, A/B/C strategies or
physical calibration.
