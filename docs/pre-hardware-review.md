# Pre-hardware readiness review — 2026-09-17

> **Historical note:** This review was recorded under the earlier v1.2 architecture prior to the Technical Design v1.4.3 migration. See [handbook.md](handbook.md) and [hardware/calibration.md](hardware/calibration.md) for the current v1.4.3 bring-up workflow.

Scope: AGENTS, README, all current documents including technical design v1.2,
all source, profiles, tests, requirements and CI. M1–M4 remain the approved
pre-hardware application. No hardware/system or research-methodology change,
new project dependency, Git commit or push was made.

## Findings and disposition

| Finding | Resolution |
| --- | --- |
| In LISTEN, a failed hold could be overwritten by cue acceptance or fallback; at the tracking-loss deadline it could be overwritten by LOST | Preserve FAULT and block the subsequent transition. Regression tests inject failed stop delivery at all three boundaries. |
| Trial-start logging was outside cleanup protection; failure while reporting another failure could mask the first error | Protect startup, attempt stop before exit logging, retain the original exception with cleanup notes, including interrupts. |
| One failed stream close prevented the other stream and metadata from being finalized | Attempt both closes; record errors/incomplete IDs where writable, propagate failure, protect partial constructor cleanup. Metadata replacement keeps the previous record when an update fails. |
| Caller fields could override authoritative run ID/phase/data-kind in JSONL/CSV | Run-owned provenance wins over supplied record fields. |
| Malformed baseline-selection references/hash types could bypass validation or produce an unrelated type error | Validate reference lists, rationale strings, calibration-hash type and required frozen fields. Existing freeze/data-separation semantics remain unchanged. |
| M1 writer startup could create an output directory without a failure summary; cleanup could mask the original error | Save failed summaries after output creation, represent an unstarted loop with null timing, attempt all cleanup and preserve the first failure. |
| Explicit real-inference smoke could silently skip missing local fixtures | Normal CI still skips it; an explicitly requested smoke fails when prerequisites are missing. |
| Operations required remembering multiple module commands; no recorded-trial inspector or teammate handbook | Add one small dispatcher, read-only raw-record checks and the [handbook](handbook.md). |
| A native OpenCV window plugin can abort Python even when DISPLAY is set | Probe HighGUI in a child before M1 preview/UI startup. This environment lacks libSM/libICE; report the failure and support headless rendering. No system packages were installed. |

The review deliberately retained GCC-PHAT/LS/history/quality calculations, visual
detection/BoT-SORT/ID selection, control gains and rate limits, scan order,
uncertainty gates, fixed/adaptive formulas, time budgets, metrics and all numeric
profiles. Existing tests and deterministic results supported these decisions;
no style-only rewrite was warranted. AGENTS, research design, literature, the
approved DOCX and dependency files were already consistent and stayed unchanged.
Synchronous recording remains suitable for offline experiments; physical-loop
scheduling is documented future work, not preemptively implemented infrastructure.

## Operational additions

`python3 scripts/project.py COMMAND` selects the active venv or `.venv` and
dispatches to existing modules. Commands: `preflight`, `test`, `ci`, `vision`,
`smoke`, `audio`, `control`, `experiments`, `latest`, `inspect`, `ui`, `docs`,
`readiness`. See [command details](handbook.md#common-commands).

The single existing Ubuntu/Python 3.12/CPU-PyTorch workflow now runs the same `ci`
entry point. Dependencies and the opt-in inference policy are unchanged. The
separate `.venv-ci/` path described by the handbook is ignored by Git.

The new OpenCV view replays existing M4 `SystemSnapshot` records without changing
controller decisions or experiment outputs. It shows strategy, state, target age,
accepted cue, uncertainty provenance, sector, command/feedback, acquisition and
travel/outcome. M4 has no video: its box is labeled an observation schematic.
M1 retains its actual annotated frame preview. The renderer also accepts a
matching real frame/ID for later integration, without owning hardware. Play,
pause, restart and quit operate on replay only.

## Verification

Environment: Ubuntu 24.04 WSL2, Python 3.12.3. Application environment used
PyTorch 2.14.0+cu130, Ultralytics 8.4.153, torchvision 0.29.0+cu130,
NumPy 2.5.2, OpenCV 5.0.0.93, PyYAML 6.0.3 and lap 0.5.13. CUDA was not visible
inside the executing sandbox; all actual inference in this review used CPU.

- Baseline before edits: 163 discovered, 162 passed, one opt-in inference skip.
  After hardening: **181 discovered, 180 passed, one opt-in skip**. The separately
  requested actual-inference smoke passed, including lock/loss/aging/reset.
- Strict CI command passed in a new temporary Python 3.12 environment with
  **PyTorch 2.14.0+cpu** and only the workflow's required NumPy/OpenCV/PyYAML plus
  their transitive dependencies. `pip check` passed in both environments. The
  full suite also passed from a temporary copy of only source, scripts, configs
  and tests: no weights, media or run fixtures; no Ultralytics, SciPy, sounddevice
  or serial package. The working CUDA environment was preserved.
- M1 local `data/test.jpg` + `models/yolo11n.pt`: one frame, one person detection.
  Existing translated-image `data/vision-smoke.avi`: 90/90 frames, 85 frames with
  detections, 83 with valid locked target; CPU, person profile, media saving on.
  Annotated outputs decoded successfully; JSONL frame IDs/counts matched summaries.
  This is functional replay, not independent tracking-accuracy evidence. No new
  physical/GPU benchmark was made.
- M2 default sweep: **1,200 synthetic trials**, 24 azimuths (15° steps), ten
  realizations each, clean/20/10/0/−10 dB, seed 20260916, eight overlapping windows
  per realization, unchanged hypothetical 40 mm hexagon and 48 kHz settings.
  Raw valid counts were **240, 240, 240, 224, 4** out of 240; published-cue valid
  counts **240, 240, 240, 175, 0**. Median raw errors were **0.021°, 0.217°,
  0.579°, 2.002°, 34.143°**, conditional on validity. These reproduce the
  [M2 record](experiments.md#m2--acoustic-subsystem-synthetic-validation), including
  its poor low-SNR behavior; thresholds were not tuned to hide failures.
- M3: **12/12 deterministic scenarios passed**, including intentional loss,
  disconnect, stalled motor and camera-stream failure cases. Unchanged assumptions
  are in [the M3 record](experiments.md#m3--active-cue-to-camera-control-simulation).
- M4: **30 development trials = 24 acquisitions + 6 search-exhausted failures**;
  the three short-budget trials all timed out at 2.0 virtual seconds. Thirty
  frozen simulated-evaluation trials matched development CSV rows exactly apart
  from run ID and phase. The inspector reconstructed metrics and checked records
  for all **63 attempts**, retaining failures. Existing C-slower-than-B behavior
  remained valid under the [same synthetic conditions](experiments.md#m4--experimental-strategy--pre-hardware-research-prototype).
- Readiness command completed **14 steps** with CPU CI and actual M1 video enabled.
  `preflight`, direct audio/control/experiment dispatch, smoke, latest, inspect,
  docs and headless UI paths were exercised. Tests cover overwrite protection,
  failed readiness reports, playback restart/quit, stale/mismatched overlays,
  corrupted/incomplete records and a failing native display backend.
- The replay PNG decoded as 1120×720 and was visually inspected. Interactive
  desktop startup could not be completed because the existing WSL system lacked
  `libSM.so.6` and `libICE.so.6`; the final CLI reports this as an error instead of
  aborting. Playback actions were tested with mocked window calls. Rendering was
  tested without invoking any GUI.
- Local Markdown targets/anchors, Python compilation and `git diff --check`
  passed. External websites were not re-audited. New text files were checked for
  trailing whitespace. No non-ignored file exceeds 1 MiB; weights, media and all
  generated reports remain ignored. Synthetic results retain explicit provenance.

Main reproduction command (choose a fresh output path on repetition):

```bash
python3 scripts/project.py readiness --vision-source data/vision-smoke.avi \
  --device cpu --ci-python /tmp/capstone-cpu-ci/bin/python \
  --output runs/readiness/prehardware-20260917
```

`/tmp/capstone-cpu-ci` is an ephemeral review environment, not a repository
requirement. Follow the handbook to create a persistent separate environment.
Local evidence is under the ignored readiness directory above, with extra image
output at `runs/vision/prehardware-image/`. The original media/weights already
existed locally and were not added to Git.

## Readiness and remaining work

The repository is ready to pause pre-hardware feature work and proceed to
procurement/controlled bring-up. Headless software validation and demonstrations
are usable. Interactive presentation still needs the local desktop-library issue
resolved. The [handbook](handbook.md) and [hardware calibration checklist](hardware/calibration.md)
gives the hardware sequence and adapter boundaries.

Still physically unverified: UMA-8 RAW mapping/coordinates/channel response and
signs; ambient/no-target behavior and real UAV acoustics; camera USB mode/FOV/
exposure/buffering/timestamps; firmware command/feedback units, loaded motion,
safe limits, stop and actual watchdog; array-camera alignment; real capture,
serial and bounded recording scheduling under equal A/B/C load. Calibration,
UAV model/data validation, development selection of B width and uncertainty mapping,
freezing and independent balanced held-out UAV trials remain required. No
synthetic result substitutes for these measurements or supports a first-ever or
C-superiority claim.

Changed existing files: `.github/workflows/ci.yml`, `.gitignore`, `README.md`,
`docs/control.md`, `docs/experimental-prototype.md`, `docs/experiments.md`,
`src/integration/coordinator.py`, `src/experiments/{protocol,recording,trial}.py`,
`src/vision/runner.py`, and regression tests in
`tests/test_{integration,experiments,experiment_protocol,runner,inference_smoke}.py`.
Created: this review, `docs/handbook.md`, `scripts/project.py`,
`src/experiments/inspect.py`, `src/ui/{__init__,display,replay}.py`, and
`tests/test_operations.py`.
