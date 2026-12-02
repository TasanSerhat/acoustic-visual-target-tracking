# Experimental Protocol, Recording Schema, and A/B Analysis (v1.4.3)

This guide covers the Mode A vs Mode B trial harness (`src/experiments/`),
live session recorder (`src/logging_io/`), protocol freezing, consistency
verification, and statistical analysis (`scripts/analyze_ab.py`).

## Shared Mode A / Mode B Experiment Mechanics

`ExperimentProtocol` (`src/experiments/protocol.py`) ensures Mode A
(`VISION_ONLY`) and Mode B (`AUDIO_GUIDED`) share identical control limits,
gains, step caps, measured HFOV/VFOV, dwell time, `frame_stale_timeout_s`, and
`acquisition_timeout` (15.0 s). Mode C and supplied uncertainty are removed.

### Protocol Freezing

- `Phase.DEVELOPMENT` and `Phase.CALIBRATION` runs may tune pilot parameters and
  write a frozen protocol JSON (`--freeze path.json --selection-note "..."`),
  recording settings, software versions, and a SHA-256 digest of `src/**/*.py`.
- `Phase.EVALUATION` requires `--frozen`, rejects setting/software drift, and
  for physical data requires a real `calibration_sha256` artifact.

### Simulation Verification Commands

```bash
# Run 15 matched A/B pairs (5 azimuths x 3 repeats) + 5 edge cases
python3 scripts/project.py experiments --output runs/experiments/ab-dev \
  --freeze runs/experiments/ab-frozen.json \
  --selection-note "Synthetic v1.4.3 A/B mechanics verification only"

# Replay frozen protocol in evaluation phase (still explicitly labeled SIMULATION ONLY)
python3 scripts/project.py experiments --phase evaluation \
  --frozen runs/experiments/ab-frozen.json --output runs/experiments/ab-eval

# Cross-check CSV vs JSONL and reconstruct timing/pan metrics (retains failures/timeouts)
python3 scripts/project.py inspect runs/experiments/ab-eval

# Run Wilcoxon signed-rank + 95% bootstrap CI + exact McNemar analysis
python3 scripts/project.py analyze-ab runs/experiments/ab-eval
```

## Recording Schemas (v1.4.3 Section 6)

### Live Session Directory (`src/logging_io/recorder.py`)

```text
runs/YYYY-MM-DD_run-NNN/
  metadata.json      # mode, profile, calibration flags, config, status, drop counts
  telemetry.csv      # pan/tilt cmd + encoder & ST3215 current/voltage/temp/load/status, cue, target
  events.jsonl       # classifier, cue accept/reject, state transitions, fallback, safety warnings
  video_frames.csv   # frame_id, time_source, t_frame, t_result, dropped_frames, FPS
  audio.wav          # optional 6-channel raw 16 kHz ReSpeaker recording
  video.avi          # optional local MJPEG recording
```

### Paired Trial Summary (`trials.csv`)

Every attempted trial (success, timeout, failure, abort, or error) produces one
row containing the exact Technical Design v1.4.3 columns:

- Core: `trial_id`, `condition_id`, `search_strategy`, `outcome`, `failure_reason`
- Acoustic cue (null for Mode A): `t_start`, `t_end`, `drone_prob`, `azimuth_deg`,
  `valid_pairs`, `rank`, `condition`, `residual_samples`, `cue_hit`, `cue_error_deg`
- Acquisition & effort: `acquisition_start`, `acquisition_end`, `acquisition_time`,
  `censored_acquisition_time`, `pan_travel_deg`, `total_pan_travel_deg`,
  `measured_hfov_deg`, `fallback_count`, `search_point_count`, `target_track_coverage`
- Safety/integrity: `timeout`, `acquisition_timeout_seconds`, `rejected_cue_count`,
  `missing_feedback_samples`, `pan_travel_complete`, `terminal_state`,
  `terminal_reason`, `exit_stop_confirmed`

## Statistical Analysis (`scripts/analyze_ab.py`)

`scripts/analyze_ab.py` pairs trials by `condition_id` and computes:
1. Paired `(Mode B − Mode A)` `censored_acquisition_time` median difference,
   95% percentile bootstrap CI, and two-sided **Wilcoxon signed-rank test**.
2. Paired `(Mode B − Mode A)` `pan_travel_deg` median difference, 95% bootstrap
   CI, and Wilcoxon signed-rank test.
3. Paired 15 s success rates via two-sided **exact McNemar test**.
4. Mode B `cue_hit` rate, fallback/timeout counts, conditional success-only
   medians, and diagnostic DOA angular error summary.
