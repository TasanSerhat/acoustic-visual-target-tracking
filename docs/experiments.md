# Experiment Notes

> **Historical note:** Entries dated 2026-09-16 and 2026-09-17 below were recorded under the earlier v1.2 architecture (6-mic UMA-8 synthetic hexagon, BoT-SORT, and A/B/C simulation) prior to migrating the codebase to **Technical Design v1.4.3** (ReSpeaker v2.0 4-mic + Log-Mel CNN, A4Tech PK-925H full-frame angle-space tracking, Waveshare ST3215 + Bus Servo Adapter (A), and Mode A/B only).

For each experiment, record the date, purpose, setup and conditions, procedure, measured results, and limitations. Keep planned values separate from actual measurements.

## 2026-09-17 — Pre-hardware hardening validation

The [readiness review](pre-hardware-review.md) records the audit, corrections,
exact validation conditions and remaining physical work. The revised suite
discovers 181 tests (180 pass, one normal opt-in skip); separate CPU inference,
strict CPU-only CI, 1,200 synthetic acoustic trials, 12 M3 scenarios and 63 M4
development/timeout/frozen-replay attempts were checked. Generated records remain
under ignored `runs/readiness/prehardware-20260917/`. These results establish
software behavior, not physical accuracy, calibrated uncertainty or C superiority.
The historical milestone results below remain unchanged.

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
[audio guide](audio.md) and [hardware calibration checklist](hardware/calibration.md) record
these requirements. No empirical uncertainty mapping or A/B/C evaluation was run.

## M3 — Active cue-to-camera control simulation

Executed 2026-09-16 (UTC), Ubuntu 24.04 WSL2, Python 3.12.3, NumPy 2.5.2.
Purpose: verify the reusable M2 cue → integration command → simulated motor →
M1 target observation → P centering → loss/stop path. **All times, angles and
errors below describe a deterministic simulation. They are not real-world
acquisition/tracking performance, servo measurements or A/B/C evaluation.**

### Exact conditions

The complete settings are in [control_simulation.yaml](../configs/control_simulation.yaml)
and copied into the generated JSON. Source and behavioral assumptions:

- Shared virtual clock, 20 Hz control (50 ms steps), no wall-clock sleeps.
  Default software limits: pan −80°…+80°, tilt −20°…+35°; start 0°/0°.
  Slew reference 30°/s; P gains 20 pan / 15 tilt; tracking speed caps 10°/s and
  8°/s; normalized image deadband 0.08. Simulation motor capacity 60°/s per axis,
  instant command delivery, no inertia/backlash, and assumed 0.5 s watchdog.
- Hypothetical camera: HFOV 40°, VFOV 30°, 640×480, 10 frames/s, 50 ms result
  delivery latency. Ideal separate tangent projections on each axis; fixture
  boxes have confidence 0.9, stable ID 7 and nominal half-sizes 2.5% of image
  width / 7.5% of height, clipped to the image. The existing M1 selector performs
  three-frame confirmation. No YOLO/BoT-SORT accuracy is simulated.
- Real M2 `AudioProcessor` on 1.3 s (62,400 samples/channel) of in-memory synthetic
  audio; seed **20260916** in every scenario. Six-mic 40 mm radius hypothetical
  geometry, 48 kHz, 300–3,000 Hz, 343 m/s, 2,048/1,024 window/hop and 8×
  interpolation, as in the M2 profile. Single far-field source at +45°, 0°
  elevation; 10 dB independent band-limited noise. The audio fixture is finite;
  integration does not disable a producer while tracking. `invalid_cue` uses
  all-zero samples; `out_of_sector_cue` uses +100°; `stale_cue` delays delivery by
  0.5 s without changing cue timestamps.
- Initial visual target +45° azimuth / +6° elevation; moves at an assumed 3°/s
  during t=2…5 s to +54°, then stays still. `wrong_cue_search` instead puts the
  visual target at −40° throughout, deliberately separate from the +45° source.
  Invalid/stale/out-of-sector cue scenarios have no visible target.
- Development cue gate: three distinct publications within 15°, age ≤300 ms,
  quality ≥0.5, assumed sign +1 and mounting offset 0°. Uncertainty is null and
  is not estimated. Listen timeout 1 s; local sector ±15°; full sector ±60°;
  supplied-HFOV overlapping grid, nearest remaining stop with left tie-break.
- Settle tolerance 3° for 200 ms, 1 s dwell, motion timeout distance / 30°/s +
  1 s. The 15 s development acquisition budget includes initial return-to-zero,
  listening, slew, settling and fallback. The last valid visual frame controls
  the 300 ms freshness and 1 s loss timers. Joint feedback maximum age and control
  tick-gap limit are both 300 ms. All settings remain experimental.

Recorded command (choose a new output directory to repeat):

```bash
.venv/bin/python -m src.integration.simulate --output runs/control/m3-validated
```

### Observed scenario results

**All 12 scenario checks passed.** PASS means the scenario's intended behavior
occurred, including intentional fault/loss cases; it does not mean every scenario
acquired a target. Times in the table are virtual seconds from scenario start.

| Scenario | Duration | First TRACK | Observed behavior |
| --- | ---: | ---: | --- |
| `cue_track` | 9 s | 2.55 s | Cue at 0.50 s, SEARCH at 2.25 s, then centering/tracking |
| `temporary_loss` | 9 s | 2.55 s | Occlusion 4.0–4.5 s; hold from 4.05 s, resume same ID; no LOST |
| `stale_observation` | 7 s | 2.55 s | Repeated old frame from 4.0 s; hold at 4.25 s, LOST at 4.90 s |
| `target_loss` | 7 s | 2.55 s | Missing target from 4.0 s; hold at 4.05 s, LOST at 4.90 s |
| `invalid_cue` | 16 s | — | Silence rejected; full search, then stopped LOST at 11.10 s |
| `stale_cue` | 16 s | — | Delayed cues rejected; full search, then stopped LOST at 11.10 s |
| `wrong_cue_search` | 14 s | 10.05 s | Local sector fails; remaining full-sector search finds visual target |
| `out_of_sector_cue` | 16 s | — | +100° cue rejected, not clamped; search then stopped LOST at 11.10 s |
| `disconnect` | 6 s | 2.55 s | Disconnect at 4.0 s: FAULT; stop delivery explicitly unconfirmed |
| `stalled_motor` | 6 s | — | Motor frozen from 0.25 s: motion-timeout FAULT at 3.05 s |
| `manual_stop` | 7 s | 2.55 s | Stop at 4.0 s; position held, observations cannot restart it |
| `camera_stream_loss` | 4 s | — | No delivered frames from 0.8 s: stopped FAULT at 1.05 s |

In `cue_track`, the accepted M2 cue was **45.4439°**, with window-end timestamp
0.469333… s, consumed at 0.50 s. At first TRACK, the ideal projected error
`max(abs(ex), abs(ey))` was 0.3923; its maximum over the final second was **0.0728**,
below the configured 0.08 deadband. Final simulated feedback was pan 52.4826° and
tilt 4.8905°, against target 54°/6°. Nonzero final angular error is consistent
with the image deadband; this controller does not claim perfect centering.
The moving-target interval also retains the expected proportional-control offset.
Final-second maximum projected errors were 0.0703 for `temporary_loss` and 0.0723
for `wrong_cue_search` under the same assumed camera model.

The frozen-frame case retained a capture timestamp of 3.90 s. Age was exactly
300 ms at t=4.20 s, so the first tick exceeding the threshold was 4.25 s (350 ms
age); LOST occurred at age 1 s. Motor position stayed unchanged from the stop
through the remainder of the scenario. This demonstrates discrete control logic,
not a measured physical stop latency. Disconnect intentionally reports
`stop_confirmed=false`; simulation success must not conceal failed delivery.

### Verification and review

- **136 tests passed**, including the opt-in M1 actual-inference smoke on existing
  local weights/media with CPU selected. The normal CI-equivalent run discovered
  the same 136 tests: 135 passed and that single optional inference test skipped.
  M3 contributes 46 tests, including a group exercising all 12 scenarios.
- CI equivalence was checked in a clean temporary copy containing only `src/`,
  `tests/` and `configs/`, using the existing CPU-only PyTorch 2.14.0+cpu environment.
  No model/media/run fixtures, GPU, Ultralytics, SciPy, sounddevice or serial
  package was present. No installations or workflow/dependency changes were needed.
- Tests cover independent commanded/measured position, actual-dt and rate/angle
  limits, feedback age/nonfinite values, explicit stop and watchdog behavior,
  cue freshness/consistency/sign/offset, duplicate/late frames, wrong IDs, missing
  detections, shared timeout, restart/queue-reset callbacks, and stop on exceptions.
  Exact replay reproducibility and output overwrite protection passed.
- Review added a stale-camera-stream gate during acquisition so missing frames
  cannot mark a search view as observed. Failed stop delivery latches a fault.
  Exception cleanup was checked during both startup and a settled-view reset.
  Nearest-stop tie-breaking uses a numerical tolerance to preserve the left rule.
- A deliberately slower **5°/s assumed motor** fails `cue_track` with a motion
  timeout, rather than silently reporting success. This checks that outcomes
  depend on explicitly chosen dynamics instead of scripting successful states.
- `compileall` and whitespace checks passed. M1/M2 source, approved architecture,
  AGENTS policy and the existing CI workflow were left unchanged. Implementation
  review retained one state machine, one control owner and a three-method adapter
  interface; no new services, task scheduler or generic framework was needed.

Local ignored artifacts: `runs/control/m3-validated/summary.json`, twelve CSV
traces and `overview.png`. The figure was made from those traces using the already
available Matplotlib installation; plotting is not a CLI/CI dependency. The CLI
itself writes only JSON/CSV. The M1 opt-in smoke passed with the existing NVML and
blank-frame optical-flow warnings; no GPU behavior was validated in that run.

Physical follow-up must establish firmware angle/feedback fields, measured
positions, safe loaded limits, real stop/watchdog behavior and motion timing,
camera FOV/timestamps and array-to-camera alignment. The
[control architecture](control.md) and [ST3215 protocol notes](hardware/servo-protocol.md)
separate these unknowns from the verified software behavior. Real serial control,
UMA-8 capture, empirical uncertainty and final A/B/C evaluation remain unimplemented.

## M4 — Experimental Strategy & Pre-Hardware Research Prototype

**Deterministic simulation only. These outcomes verify software mechanics and
logging, not C superiority, real acoustic accuracy, or UAV/servo performance.**
The research protocol is defined in [research-design.md](research-design.md);
the implementation and metric conventions are in
[experimental-prototype.md](experimental-prototype.md).

Reproduction commands (use new output paths if these already exist):

```bash
VISION_SMOKE=0 .venv/bin/python -m unittest discover -s tests
.venv/bin/python -m src.experiments.simulate --output runs/experiments/m4-final \
  --freeze runs/experiments/m4-frozen.json \
  --selection-note "M4 deterministic mechanics only; 30-degree B width and injected uncertainty are not physical calibration or baseline selection."
.venv/bin/python -m src.experiments.simulate --scenario no_target \
  --acquisition-timeout 2 --output runs/experiments/m4-timeout-final
.venv/bin/python -m src.experiments.simulate --phase evaluation \
  --frozen runs/experiments/m4-frozen.json --output runs/experiments/m4-frozen-replay
.venv/bin/python -m src.integration.simulate --output runs/control/m4-regression
```

The normal run uses `configs/experiment_simulation.yaml` and the shared M3
control/simulation profile. Exact assumptions:

- One static target per condition, elevation 0°, initially pan/tilt 0°; target
  azimuth, cue azimuth and supplied uncertainty are listed below.
- Ideal 40° × 30° camera FOV, 640×480, 10 captures/s, 50 ms result delay; fixture
  confidence 0.9 and stable ID 7 feed the real M1 three-frame target selector.
- Ideal motor capacity 60°/s and assumed 0.5 s watchdog; controller slew limit
  30°/s at 20 Hz, with the unchanged M3 gains/limits/loss behavior. No measured
  acceleration, backlash, camera delay, detection accuracy or servo dynamics.
- Full eligible sector −60°…+60°; 3° settle tolerance for 0.2 s; 1 s dwell;
  overlapping grid spacing ≤0.7 HFOV. Nearest uncovered view, left tie-break.
- Scripted cues at 10 Hz starting at 0.1 s, quality 0.9; normally valid and without
  delivery delay. First three consistent cues are accepted at 0.3 s. Both B/C
  require finite supplied uncertainty ≤60°, quality ≥0.5, age ≤0.3 s and three
  directions within 15°. No quality-to-uncertainty mapping is computed.
- B uses one global 30° half-width. C uses supplied uncertainty directly (scale
  1, margin 0°, bounds 0°…60°). Sectors are clipped to the same full limits.
- Common acquisition timeout 15 s from the prepared-pose trigger; cue wait ≤1 s,
  then full-sector fallback. The stress run changes only the common timeout to
  2 s. No retries. No random seed or stochastic detector is used in this suite.

The table gives **acquisition time in virtual seconds / sampled pan travel in
degrees**. `failure` means search exhausted before timeout; its acquisition time
is null in the records. One scripted repetition per condition/mode is used, so
these counts are not estimates of physical success probability.

| Condition: target / cue / supplied uncertainty (degrees) | A | B | C |
| --- | --- | --- | --- |
| Accurate: 45 / 45 / 5 | 9.15 / 120 | 2.35 / 45 | 2.35 / 45 |
| Moderate error: 45 / 25 / 25 | 9.15 / 120 | 5.05 / 55 | 4.55 / 40 |
| Large error, large uncertainty: 50 / 5 / 50 | 9.15 / 120 | 6.35 / 60 | 8.75 / 95 |
| Large error, small uncertainty: 50 / 5 / 5 | 9.15 / 120 | 6.35 / 60 | 10.45 / 146.67 |
| Both succeed: −45 / −42 / 35 | 4.15 / 40 | 2.25 / 42 | 2.25 / 42 |
| Target invisible: 45 / 5 / 50 | failure / 120 | failure / 140 | failure / 180 |
| Narrow, target invisible: 45 / 45 / 5 | failure / 120 | failure / 130 | failure / 130 |
| Invalid cue: 45 / 45 / 10; valid=False | 9.15 / 120 | 10.25 / 120 | 10.25 / 120 |
| Missing uncertainty: −45 / −42 / null | 4.15 / 40 | 5.25 / 40 | 5.25 / 40 |
| Stale cue: 45 / 45 / 10; delivery delay 0.5 s | 9.15 / 120 | 10.25 / 120 | 10.25 / 120 |

Verified mechanics:

- All 30 normal trials remain in CSV and JSONL: 24 acquisitions and 6 explicit
  search failures. All three short-budget trials are timeouts at exactly 2.0 s,
  with null acquisition times and budget-penalized costs of 2.0 s. Their pan
  travel is 13.33° (A), 12.5° (B), 12.5° (C).
- In the large-error/large-uncertainty condition, raw DOA error is 45° for both
  audio modes. B's sector [−25°, 35°] misses truth 50° and uses one fallback;
  C's [−45°, 55°] contains it and uses no fallback. C is slower here despite
  avoiding the initial miss. No requirement or test forces C to outperform B.
- In the invisible-target/narrow-uncertainty condition, C issues one initial
  viewpoint and B issues three, then both fall back. This validates width-driven
  search extent independently of detector success.
- The same input scene and cue schedule are used for all modes. An additional
  equal-extent test proves that complete B/C control snapshots match after
  removing only the strategy label. Invalid/missing/stale cues produce identical
  B/C rejection and fallback behavior.
- A separate calculation from JSONL reconstructed acquisition timestamps,
  accumulated pan travel, failure-at-budget cost and sector membership for all
  63 trials (30 development + 3 timeout + 30 frozen replay). The 30 replay trial
  metrics match development exactly. Its `evaluation` label is still explicitly
  paired with `simulation`; this is not held-out physical evidence.
- All 163 discovered automated tests completed: **162 passed, one opt-in real
  inference smoke test skipped**. New checks include frozen-setting/software
  drift, failed/aborted trials, invalid feedback, real M2 diagnostic recording,
  separate cue-time/plan-time truth, and FOV acquisition despite sector miss.
  All 12 standalone M3 regression scenarios also passed.

Reports, frozen artifacts and raw logs remain under ignored `runs/`. This
milestone does not establish a physically selected B width, a real uncertainty
mapping, or a final physical evaluation protocol.
