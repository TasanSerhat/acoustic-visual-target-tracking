# Experiment Notes

For each experiment, record the date, purpose, setup and conditions, procedure, measured results, and limitations. Keep planned values separate from actual measurements.

## 2026-09-16 — Visual subsystem functional smoke and file replay

Purpose: verify local person detection, persistent BoT-SORT IDs, target observation validity, reset behavior, saved media, and runtime reporting. These are software checks; no project camera, microphone array, or pan-tilt hardware was involved.

Environment: Ubuntu 24.04 WSL2, Python 3.12.3, Ultralytics 8.4.153, PyTorch 2.14.0+cu130, OpenCV package 5.0.0.93, NumPy 2.5.2, lap 0.5.13. CUDA runs used the NVIDIA GeForce RTX 4060 Laptop GPU. The agent sandbox could not see CUDA; GPU runs were executed outside that sandbox in the same WSL environment. The CPU replay ran inside the sandbox.

Inputs and procedure:

- Existing local `data/test.jpg`, 400×600 pixels, and existing `models/yolo11n.pt`. The still image produced one person detection on CPU. The original media and weights are not included in Git.
- Synthetic `data/vision-smoke.avi`: 90 MJPG frames at nominal 15 FPS, generated from that same image. Horizontal translation was `round(10 * sin(frame_index / 12))` pixels with reflected borders; zero-based frames 40–44 were completely black. This is not independent video evidence of tracking accuracy.
- Profile: target class `person` (resolved to COCO class 0), `imgsz=640`, confidence 0.35, three-frame confirmation. BoT-SORT used `sparseOptFlow`, ReID disabled, and the checked-in tracker settings.
- Each replay used one warmup frame followed by a complete tracker/target reset. All 90 input frames were processed in order. Annotations, MJPG output, and JSONL records were enabled; the GUI was disabled.

Commands for the recorded replay runs (the output directories now exist and are intentionally protected against overwriting):

```bash
.venv/bin/python -m src.vision --source data/vision-smoke.avi --output runs/vision/final-video-cpu --device cpu
.venv/bin/python -m src.vision --source data/vision-smoke.avi --output runs/vision/final-video-cuda --device auto
```

Observed single-run measurements, rounded from each run's `summary.json`:

| Device | Mean inference | Mean frame processing | Processing throughput | Full loop throughput | Startup including warmup |
| --- | ---: | ---: | ---: | ---: | ---: |
| CPU | 30.41 ms | 39.69 ms | 25.19 FPS | 23.01 FPS | 1.34 s |
| RTX 4060 / CUDA:0 | 7.34 ms | 14.65 ms | 68.28 FPS | 53.89 FPS | 3.20 s |

Inference is the model-forward stage. Frame processing also includes preprocessing, postprocessing, tracking and observation conversion. Full loop throughput additionally includes decoding, annotation, output encoding, frame records and cleanup. Startup is excluded from both throughput figures. This short, 400×600 input and uncontrolled system load do not establish a general speedup, sustained performance, camera latency, or final-system guarantee.

Observed functional results on both video runs:

- 90 frames processed and 90 annotated frames successfully decoded afterward, at 400×600 and nominal 15 FPS.
- 85 frames contained a person; all returned detections were class 0 with track ID 1.
- The target became valid at zero-based frame 2. There were 83 valid target frames overall.
- All five blank frames returned `valid=false`, with no stale target box. The same ID resumed on return.
- A separate opt-in real-inference regression passed on both CPU and CUDA: three repeated fixture frames confirmed one ID; 35 blank frames aged the track out of BoT-SORT; explicit reset cleared the tracking/selection state.

The standard automated suite covers configuration, device selection, target confirmation/loss/reset, timestamps, input validation, output preservation, drawing, resource cleanup and timing accounting. The real-inference test is opt-in and requires local weights/media. `compileall` and `git diff --check` also passed.

Ultralytics emitted an expected `not enough matching points` warning when optical-flow compensation encountered black frames; processing continued and missing observations were handled correctly. Saved annotations were visually inspected. Interactive GUI behavior is covered by mocked tests but was not manually exercised on the desktop. No real moving-person/occlusion dataset, detector accuracy evaluation, physical camera, servo control, or acoustic handoff was tested.

Local outputs are under `runs/vision/final-video-cpu/` and `runs/vision/final-video-cuda/`, containing `annotated.avi`, `frames.jsonl`, and `summary.json`. They and the synthetic source are ignored by Git.

## M2 — Acoustic subsystem synthetic validation

Purpose: quantitatively check the complete known direction → multichannel signals
→ 15 GCC-PHAT delays → azimuth → circular ground-truth error path. These are
**synthetic software validation results, not real UMA-8 accuracy, physical-system
performance, drone behavior, or an uncertainty calibration**. Runs were performed
on 2026-09-16 in Ubuntu 24.04 WSL2, Python 3.12.3, NumPy 2.5.2, on CPU. No hardware,
model weights, downloaded audio or new dependencies were used.

### Conditions and procedure

- Geometry: hypothetical six-microphone regular hexagon of radius 0.040 m, in
  [audio_synthetic.yaml](../configs/audio_synthetic.yaml). Its XY coordinates and
  synthetic channel labels 0–5 are assumptions, not UMA-8 calibration.
- Sample rate 48,000 Hz; sound speed 343 m/s; 2,048-sample windows; 1,024-sample
  hop; eight windows per 9,216-sample (0.192 s) recording; 8× GCC interpolation.
  Source elevation 0°. x forward, y right, positive azimuth right.
- One stationary far-field, band-limited Gaussian source, 300–3,000 Hz. Continuous
  fractional Fourier delays in a longer realization, then an interior crop;
  returned frames are not circularly shifted. Combined clean RMS 0.1 in arbitrary
  amplitude units. No reflections, response mismatch, gain/phase calibration
  errors, clock skew, motion, multiple sources or near-field curvature.
- Independent Gaussian noise in the same band per channel, scaled to each entire
  recording's requested signal/noise power ratio. `clean` means no added noise.
  Maximum measured per-channel SNR deviation in the main sweep was below
  0.000001 dB, including float32 rounding. Individual analysis windows need not
  have exactly the full-recording SNR.
- Pair peak-separation threshold 0.05; residual threshold 1 sample; minimum six
  retained pairs; rank 2; geometry condition ≤100; horizontal norm 0.2–1.2;
  numerical RMS floor 1e-8; E scale r0=1 sample. Three-direction circular history,
  ≤10 Hz publication, 0.1 s maximum history gap. These experimental settings are
  recorded in each JSON report and were not calibrated against real audio.
- Main sweep: azimuths `range(-180, 180, 15)` (24 angles), ten realizations per
  angle, clean/20/10/0/−10 dB: **1,200 trials**. Second sweep uses
  `range(-180, 180, 17)` (22 angles, ending at 177°), five realizations,
  clean/10/0 dB: **330 trials**, to check directions off the first angle grid.
- Base seed 20260916. Trial seed = base + angle index × repeat count + repeat
  index. New realization per angle/repeat; same seeds paired across SNRs. The two
  sweeps also reuse some seeds, so they are not independent experimental datasets.
  Overlapping windows are not counted as independent samples.
- Each trial scores its final raw window at sample time **0.192 s** and last
  published cue at **0.149333… s**, separately. Cue history for that publication
  contains windows ending at 0.106667, 0.128 and 0.149333 s. The initial publication
  is invalid while history fills. This is an offline sample-time axis, not measured
  capture or processing latency. P/C/E/S in CSV are from the final raw window;
  `cue_quality` belongs to the earlier `cue_t` and need not equal their average.
- Error is `abs(wrap180(estimate - truth))`. Error statistics are conditional on
  a valid estimate; rejections are reported alongside them. The ≤5° fraction uses
  **all trials** as its denominator, counting invalid trials as unsuccessful.
  Five degrees is a reporting threshold, not a project acceptance requirement.

Reproduction commands (choose fresh output paths because existing reports are
protected against overwriting):

```bash
.venv/bin/python -m src.audio.validate --output runs/audio/m2-main-sweep
.venv/bin/python -m src.audio.validate --azimuth-step 17 --snr clean 10 0 --repeats 5 --output runs/audio/m2-off-grid
```

### Observed results

Main sweep, **final raw window**. All angles in degrees; TDOA MAE is the mean
absolute pair-delay error in samples, averaged over all 15 available pair estimates
and all trials, including those rejected for azimuth:

| SNR | Valid / total | Mean | Median | P90 | Maximum | ≤5° / all trials | TDOA MAE (samples) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Clean | 240/240 | 0.032 | 0.021 | 0.079 | 0.079 | 100% | 0.0330 |
| 20 dB | 240/240 | 0.287 | 0.217 | 0.615 | 1.153 | 100% | 0.0725 |
| 10 dB | 240/240 | 0.748 | 0.579 | 1.628 | 2.972 | 100% | 0.1820 |
| 0 dB | 224/240 | 2.381 | 2.002 | 4.757 | 11.551 | 85.83% | 0.5987 |
| −10 dB | 4/240 | 35.832 | 34.143 | 64.598 | 71.802 | 0.42% | 5.8101 |

Main sweep, **last published circularly smoothed cue**, using its own timestamp:

| SNR | Valid / total | Mean | Median | P90 | Maximum | ≤5° / all trials |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Clean | 240/240 | 0.031 | 0.017 | 0.079 | 0.084 | 100% |
| 20 dB | 240/240 | 0.169 | 0.144 | 0.322 | 0.596 | 100% |
| 10 dB | 240/240 | 0.435 | 0.310 | 0.941 | 1.797 | 100% |
| 0 dB | 175/240 | 1.499 | 1.405 | 3.000 | 5.589 | 72.08% |
| −10 dB | 0/240 | — | — | — | — | 0% |

The 17° grid supplement, final raw window:

| SNR | Valid / total | Mean | Median | P90 | Maximum | ≤5° / all trials | Valid last cues |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Clean | 110/110 | 0.070 | 0.050 | 0.161 | 0.261 | 100% | 110/110 |
| 10 dB | 110/110 | 0.751 | 0.610 | 1.446 | 2.567 | 100% | 110/110 |
| 0 dB | 101/110 | 2.676 | 2.347 | 5.400 | 8.640 | 79.09% | 85/110 |

The local ignored output directories contain `summary.json` (full config,
conditions, error distributions including P95, validity rates and rejection
reasons) and `trials.csv` (seeds, ground truth, both timestamps, errors and raw
diagnostics). No generated WAV/video/model files were added. The commands and
summary tables are kept here so the result remains reviewable without committing
generated reports.

### Investigation, checks and limitations

The 0 dB main sweep rejected 16 raw windows for inconsistent delays after refit;
the 17° sweep rejected nine for the same reason. At −10 dB, 236 raw windows had
too few pairs after rejection. The four accepted raw solutions retained only six
or seven pairs; their angular errors were 47.787°, 71.802°, 3.238° and 20.499°.
Their residual RMS values were still only 0.294–0.513 samples. A small residual
on a noise-selected subset therefore does not prove a correct direction. No last
cue passed history readiness at −10 dB in this sweep; that does not guarantee
rejection of all noise-driven cues in other recordings. Thresholds were not
retuned to hide this failure mode.

Clean errors repeat on the symmetric 15° grid because the geometry and bounded
1/8-sample delay grid repeat equivalent solutions. The 17° supplement and an
asymmetric-array correctness test check that the pipeline does not work only at
those symmetric directions. Clean sub-degree errors under exact matched geometry
and a broadband source must not be extrapolated to real hardware.

Automated checks: **90 discovered, 89 passed, one optional vision real-inference
test skipped**. The acoustic portion has 42 tests, covering independent impulse
and fractional-sinc delay signs, physical lag bounds, full-circle/asymmetric
geometry, translation/permutation and explicit eight-channel maps, silence/DC,
dropout, rank loss, one-pass residual rejection, elevation projection, ±180°
history, publication rate/reset/timestamps, synthetic SNR/reproducibility and
experiment accounting. A floating-point boundary issue that excluded a legal
GCC lag endpoint and a history-gap roundoff edge were fixed and regression-tested.
Unavailable pair residuals remain null. `compileall` and whitespace checks passed.

The full suite also passed in an existing isolated Python 3.12 environment with
CPU-only PyTorch 2.14.0+cpu, NumPy, OpenCV and PyYAML. Only `src/`, `tests/` and
`configs/` were copied into a temporary directory; no models, media or run outputs
were present, and Ultralytics, SciPy, sounddevice and serial packages were absent.
The existing lightweight CI already discovers these tests; no workflow or
dependency changes were needed.

This validates software conventions and ideal controlled noise behavior. It does
not establish source identity, practical SNR/range, real-time deadlines,
reverberant-room performance, target-absent false-cue rate, hardware synchronization,
or the design's future ambient-energy trigger. Quality remains diagnostic and
`uncertainty_deg` remains null. Real channel mapping/geometry, 0°/±30° sign, ambient
recordings, channel response and timing must be verified on arrival; the detailed
[hardware follow-up list](audio.md#validation-and-real-hardware-follow-up) records
these requirements. No empirical uncertainty mapping or A/B/C evaluation was run.
