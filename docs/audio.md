# Acoustic Subsystem (Technical Design v1.4.3)

The acoustic subsystem processes synchronized four-channel raw microphone data
from the **Seeed ReSpeaker Mic Array v2.0** (6-channel 16 kHz raw firmware,
using raw channels `1–4` only; processed ASR channel `0` and playback channel
`5` are ignored).

No synthetic result here is a physical ReSpeaker v2.0 measurement or real drone
acoustic generalization claim.

## Modules

- `src/audio/config.py` — `AudioConfig` requiring explicit 4-mic XY coordinates
  in metres, 4 raw channel indices, `classifier_channel`, and providing
  `max_pair_distance_m` and `aliasing_frequency_hz = c / (2 * d_max)`.
- `src/audio/gcc_phat.py` — Physically bounded pairwise GCC-PHAT (`|tau| <= d / c`),
  mean removal, Hann window, 300–2500 Hz frequency mask, and 16× FFT interpolation.
- `src/audio/processor.py` — 6-pair 2D least-squares azimuth solver (`A u = -c tau`),
  RMS sample residual (`residual_samples = residual_m * sample_rate / c`), validity
  checks (`min_valid_pairs=4`, `rank=2`, `condition <= max_geometry_condition`,
  `residual_samples <= 0.5`), pan-tilt motion suppression (`motion_active=True`),
  circular azimuth history, and `<= 10 Hz` `AcousticCue` publication.
- `src/audio/classifier.py` — Single-channel 0.5 s (8000 samples @ 16 kHz)
  `LogMelExtractor` (uses `torchaudio.transforms.MelSpectrogram` when installed,
  or an equivalent pure-PyTorch STFT Mel filterbank fallback) + compact 3-block
  `DroneAudioCNN` + temporal probability smoothing + `fuse_cue_with_classification`
  requiring strict temporal window overlap between classifier and DOA windows.
- `src/audio/capture.py` — `ReSpeakerCapture` (`sounddevice.InputStream` with
  explicit `audio_device_id` from `configs/system.yaml`, ~0.5 s bounded queue
  dropping oldest blocks on overflow) and `AudioWindowBuffer`.
- `src/audio/synthetic.py` & `src/audio/validate.py` — Offline 4-mic plane-wave
  generator and deterministic SNR/azimuth sweep preserved for software verification.

## AcousticCue Data Contract (v1.4.3)

```python
AcousticCue(
    t_start,            # overlapping window start (host monotonic or offline sample time)
    t_end,              # overlapping window end
    drone_prob,         # smoothed CNN drone probability in [0, 1] (or None in DOA-only mode)
    azimuth_deg,        # base-frame horizontal azimuth in [-180, 180)
    valid_pairs,        # retained pairs of 6 (initial gate >= 4)
    rank,               # design matrix A rank (must equal 2)
    condition,          # design matrix A condition number
    residual_samples,   # RMS LS residual in samples (initial gate <= 0.5)
    valid,              # True only if all geometric, residual, overlap, and motion checks pass
)
```

Legacy `quality` and `uncertainty_deg` fields have been removed per v1.4.3.

## Spatial Aliasing & Multi-Source Limitation

- Upper GCC-PHAT frequency (`2500 Hz` default) MUST stay below $c / (2 d_{\max})$
  once physical ReSpeaker capsule coordinates are measured via
  `scripts/calibrate_audio.py check-geometry`.
- Overlapping `[t_start, t_end]` ensures classifier and DOA describe the same time
  interval, NOT that they belong to the same physical sound source in multi-source
  scenes. Source separation is out of scope; multi-source conflicts are logged and
  reported separately.
- Pan-tilt motion/settling windows set `motion_active=True` so servo noise never
  triggers false Mode B cues.
