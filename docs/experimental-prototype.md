# M4 — Experimental strategy and pre-hardware research prototype

[Research design](research-design.md) governs methodology and claims; technical
design v1.2 governs hardware/system architecture. This milestone implements
experiment mechanics. No real uncertainty calibration or physical UAV evaluation
has been performed.

## Shared implementation

`src/integration/strategies.py` selects an initial sector:

| Strategy | Initial search |
| --- | --- |
| A / `VISION_ONLY` | Systematic search over the configured full sector; ignores acoustic cues. |
| B / `AUDIO_FIXED` | Accepted DOA center and one global configured half-width. |
| C / `AUDIO_ADAPTIVE` | Same accepted DOA; half-width from the observation's supplied uncertainty. |

All modes run the existing `Coordinator`, `MotionController`, pan-tilt adapter,
FOV scanner and M1 target selector. They share speeds, limits, settle/dwell times,
freshness checks, three-frame acquisition, tracking/loss behavior, acquisition
deadline and logging. A starts scanning immediately; B/C wait for cues. This
cue-wait difference is inherent and consumes the common acquisition budget.

Experimental B/C share the **same uncertainty-validity gate** as well as the
existing quality, freshness and direction-consistency gates. A missing, nonfinite,
negative or excessive supplied uncertainty rejects a cue in both modes. B does
not use its magnitude to choose width. No usable cue within the common wait
budget starts a full-sector fallback. Exhausting either audio sector invokes the
same remaining-full-sector search, without restarting the deadline. There is no
automatic retry; a new trial needs an explicit start.

The example configuration uses B half-width **30°**, solely as a simulation
setting. `--fixed-half-width` changes it globally for a development/calibration
run. This is not a width selected from physical development data. The M3
`cue_half_width_deg` setting remains for its standalone demo and is excluded from
the experimental protocol; M4 uses only `search.fixed_half_width_deg`.

`ExtentRule` explicitly computes `clip(scale * uncertainty + margin, min, max)`.
The example uses scale 1, margin 0°, bounds 0°…60°. It never converts quality into
uncertainty. This small policy boundary can be revised with later calibration
evidence, independently of the state machine. Such a change requires a new
development protocol and freeze; neither this rule nor `uncertainty + 3°` is a
frozen research formula.

Plans record the requested half-width and the sector clipped to the physical
test limits. The shared scanner first observes the current pose (A/fallback) or
cue center (B/C), then visits the nearest uncovered grid viewpoint, with a left
tie-break. A step is an issued viewpoint goal, not proof of a completed dwell.
Raw snapshots distinguish slewing, settled search, and acquisition. Camera FOV
can extend outside the sector: **sector miss does not imply acquisition failure**.

## Phases and freezing

Every run has `development`, `calibration` or `evaluation` phase **and a separate
`simulation` or `physical` data label**. Calling a simulation “evaluation” does
not turn it into held-out physical evidence.

One `ExperimentProtocol` holds the settings for all strategies. The trial API
does not offer separate control or vision settings per mode. Frozen JSON records
the exact protocol, development/calibration run references, selection rationale,
software versions and a source-content hash. Evaluation requires that frozen
artifact and rejects altered settings or software. Existing outputs and frozen
files are never overwritten.

These checks detect accidental drift; they do not prove that data were truly
held out or that a supplied calibration is valid. Later physical work must retain
session/flight identifiers in trial conditions, split independent recording
sessions (not neighboring windows/frames), and document the selection procedure.
Physical freezing requires declared calibrated uncertainty and the calibration
artifact's SHA-256. M4 contains no physical producer or learned mapping that could
satisfy that scientific requirement. Model/calibration contents and sensor
settings must be identified in source metadata by the later integration layer.

## Running the deterministic suite

From the repository root with the existing environment:

```bash
.venv/bin/python -m src.experiments.simulate
# Same short budget for A, B and C; exercises timeout recording.
.venv/bin/python -m src.experiments.simulate --scenario no_target --acquisition-timeout 2
# A development setting can be recorded and frozen explicitly:
.venv/bin/python -m src.experiments.simulate --scenario accurate_small --fixed-half-width 24 \
  --output runs/experiments/width24-dev --freeze runs/experiments/width24-frozen.json \
  --selection-note "Synthetic mechanics check only; not physical baseline selection"
# Exercise the frozen workflow using simulated inputs, still not scientific evidence:
.venv/bin/python -m src.experiments.simulate --phase evaluation \
  --frozen runs/experiments/width24-frozen.json --output runs/experiments/width24-eval
```

The default is ten deterministic conditions × three strategies. Every mode sees
the same scene, cue publications, camera schedule and starting pose. Scripted
DOA errors isolate strategy mechanics. M2 signal processing is already covered
by M2/M3 validation; a new integration test also records actual M2 diagnostics
while injecting uncertainty separately. The suite does not run YOLO/BoT-SORT
inference or model acoustic UAV behavior. No random seed is used in the scripted
A/B/C suite. The normal automated tests need no hardware, weights or media.

## Records and metrics

New run directories under ignored `runs/experiments/` contain:

- `run.json`: run ID, phase, data provenance, full shared settings, versions,
  hashes, frozen artifact, completion status and any incomplete trial IDs.
- `events.jsonl`: trial start/stop/end, every delivered cue and diagnostics,
  original visual observations/frame sizes, truth timestamps, state transitions,
  planned sector/grid, issued viewpoint goals, last motion reference and feedback
  at each tick, and explicit trial stop outcomes.
  Invalid numeric input is represented by an explicit `nonfinite` object.
- `trials.csv`: one row per completed attempt, including success, timeout, early
  search failure, caller abort or exception. An interrupted process may leave a
  start without an end; retain it and the run's incomplete-trial information.

Acquisition time is common-trigger to first M1-confirmed `TRACK`, including cue
waiting, motion, settling and fallback. It is null for failed trials. The trigger
requires the prepared common initial pose; preparation is outside the budget,
unlike the historical M3 demo. Feedback is checked against the configured settle
tolerance. The simulation starts exactly at pan 0° / initial tilt 0°.

`budget_penalized_cost_seconds` is acquisition time on success and the shared
timeout budget for every non-acquisition, including early failure. This explicit
descriptive convention preserves failure visibility; outcome, actual elapsed
time, timeout flag and reason remain available for the later predeclared
analysis. It is not a sophisticated final statistical estimator.

Pan travel sums absolute increments of valid sampled feedback, beginning with
the pre-trigger pose. Acquisition travel and total trial travel are separate.
Invalid/disconnected/stale feedback stays in raw records but does not become
measured motion; missing samples are counted and mark travel incomplete. Real
sampled feedback cannot reveal unobserved motion between measurements.

Raw absolute DOA error compares the cue's aligned base-frame direction with
truth **at cue time**. `sector_miss` compares truth **at plan selection time**
with the first selected sector, including its boundaries. Initial sector metrics
are retained after fallback. With no accepted cue, DOA summary fields are null;
received/rejected packets and available errors still remain in JSONL. A has no
accepted acoustic cue. Ground truth never influences control decisions.

`Trial` accepts existing `AcousticCue` and `TargetObservation` objects plus
optional diagnostic dictionaries and ground truth. Use it as a context manager
to stop on exit and preserve exceptions as trial outcomes. The virtual runner
stops at acquisition or a terminal state; another caller can continue ticking
for tracking validation without changing the first-acquisition measurement.
All timestamps must share one time axis. A later hardware caller must prepare
the pose and flush processor input buffers through the reset callbacks.

The current file sink is synchronous for deterministic offline work. A physical
control loop must put a bounded writer queue behind the `emit(record)` boundary,
surface dropped/write-failed records, and measure recording load equally across
strategies. M4 establishes neither real-time disk timing nor crash-proof storage.

Use `python3 scripts/project.py inspect RUN_DIRECTORY` to cross-check raw records
and CSV metrics without excluding failed/timeout attempts. Write/close failures
propagate; trial cleanup attempts a stop and preserves the original exception.
Run cleanup attempts both stream closes and records incomplete trial IDs/errors
where storage remains writable. Metadata replacement protects the previous
record against a partially written update. See the [handbook](handbook.md) for
replay, output discovery and interruption recovery.

## Evidence and remaining hardware work

Exact assumptions and observed results are recorded in
[the experiment log](experiments.md#m4--experimental-strategy--pre-hardware-research-prototype).
Tests independently reconstruct time and pan metrics from JSONL, check equal
B/C control traces when their extents match, preserve failed/timeout trials,
and reject evaluation drift. A negative synthetic C-versus-B result is allowed.

Still required: actual UMA-8 raw capture/channel geometry and sign; acoustic and
camera base alignment; measured camera FOV/timing; real Waveshare commands,
feedback and stop/watchdog tests; UAV audio/image data and detector validation;
real uncertainty calibration and independent coverage checks; development-based
B width selection; a frozen physical protocol and separate held-out flights.
