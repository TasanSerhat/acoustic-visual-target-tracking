# Project handbook

Use this guide to resume development, run a demonstration, or prepare physical
integration. M1–M4 are feature-complete for the **pre-hardware** phase. The project
is a local acoustic-direction-assisted active-camera system, with person
detection for development and a separately trained/validated UAV detector still
required for the final project. No physical camera, array or pan-tilt has been
validated by these milestones.

## Architecture and document authority

One Python application on an x86 laptop owns audio, vision, integration, control,
local display and recording. M2 produces `AcousticCue`; M1 produces
`TargetObservation`; `Coordinator` selects search/tracking behavior;
`MotionController` alone commands the `PanTilt` adapter. M4 wraps that path in
`Trial` and `ExperimentRun`. The monitoring view only reads snapshots/records.

| Question | Source of truth |
| --- | --- |
| System and hardware architecture | [Approved technical design v1.2](akustik_gorsel_takip_teknik_tasarim_v1_2.docx) |
| Research questions, A/B/C, data separation, metrics, claims | [Research design](research-design.md); overrides conflicting older research details in v1.2 |
| Coding autonomy, review, Git and CI policy | [AGENTS.md](../AGENTS.md) |
| Existing interfaces and assumptions | [Audio](audio.md), [control](control.md), [M4 prototype](experimental-prototype.md) |
| Prior art and recorded evidence | [Literature](literature.md), [experiment log](experiments.md) |
| Daily operation | This handbook; [README](../README.md) remains the project entry point |

The DOCX also describes future files/workflows. `src/main.py`, device check/setup
scripts, firmware and physical calibration profiles do not exist yet. Use the
implemented commands below; do not infer device readiness from the design plan.

## Repository map

| Location | Purpose |
| --- | --- |
| `src/vision/` | Local YOLO detection, BoT-SORT, target selection, file replay |
| `src/audio/` | Six-microphone GCC-PHAT, azimuth/diagnostics, synthetic validation |
| `src/control/`, `src/integration/` | Motion owner, adapter contract, state machine, A/B/C sector policy, M3 fixtures |
| `src/experiments/` | Shared protocol, freeze checks, trial recording, M4 runner and record inspection |
| `src/ui/` | OpenCV snapshot view, read-only M4 replay and display probe |
| `scripts/project.py` | Small command dispatcher; invokes the existing modules |
| `configs/`, `tests/`, `.github/workflows/ci.yml` | Explicit settings, unittest suite, one CPU CI job |
| `models/`, `data/`, `runs/` | Local weights, media and results; ignored by Git |

## Environment and first use

Python **3.12** is required. Native Ubuntu 24.04 is the reference for physical
integration; WSL2 is suitable for the current file/simulation work. The existing
RTX 4060 Laptop GPU is optional for M1. No GPU is needed for M2–M4 or normal tests.
GPU visibility belongs to the executing process; an agent sandbox can hide CUDA.

1. Read AGENTS and the authority table above. Inspect `git status --short` before
   editing; preserve any teammate's work.
2. With Python 3.12 available, create `.venv` using `python3.12 -m venv .venv`.
   Select it in your editor. Do not copy another machine's virtual environment.
3. Install compatible PyTorch/torchvision for CPU or the existing NVIDIA setup,
   following the [PyTorch installation instructions](https://pytorch.org/get-started/locally/).
   Then run `.venv/bin/python -m pip install -r requirements.txt`. Preserve an
   already working CUDA installation. Pins cover direct dependencies, not the
   entire transitive environment. The operational commands never install packages.
4. Run `python3 scripts/project.py preflight`, then `python3 scripts/project.py test`.
5. For actual M1 inference, put local weights in `models/yolo11n.pt` and local
   media under `data/`. See [M1 setup](../README.md#run-the-visual-subsystem).
   `preflight --vision` checks the inference imports and configured model.

The dispatcher uses the active virtual environment, otherwise `.venv`. To select
one explicitly, put `--python /absolute/path/bin/python` **before** the command.
All relative task paths are interpreted from the repository root, even when the
script itself is invoked by an absolute path from another directory. No shell
activation is needed. Missing environments/inputs fail without downloading them.

## Common commands

From the repository root:

```bash
python3 scripts/project.py --help
python3 scripts/project.py preflight
python3 scripts/project.py preflight --vision
python3 scripts/project.py preflight --display   # Optional desktop check
python3 scripts/project.py test                 # Always disables real inference
python3 scripts/project.py docs                 # Local Markdown targets/anchors
python3 scripts/project.py latest --kind experiments
```

`vision`, `audio`, `control`, `experiments`, `inspect` and `ui` forward their
arguments unchanged to their Python modules. Append `--help` for module options.
No command commits, pushes, merges, resets Git, removes results or installs system
packages. Explicit output directories must be new; use defaults for timestamped
runs. Validation failures return a nonzero exit status.

### M1: images and prerecorded video

```bash
python3 scripts/project.py vision --source data/test.jpg --device cpu
python3 scripts/project.py vision --source data/example.mp4 --device auto
python3 scripts/project.py vision --source data/example.mp4 --show
python3 scripts/project.py smoke --device cpu
```

Use your actual local filename in place of `example.mp4`. `smoke` specifically
requires `data/test.jpg` containing a detectable person and the configured local
YOLO11n weights. Explicit opt-in with missing fixtures fails, rather than silently
skipping. The full normal test suite skips this inference check. For GPU testing,
use `--device cuda:0`; it fails clearly if CUDA is unavailable. File throughput is
not physical capture FPS. See [M1 behavior/timing](../README.md#performance-and-validation).

### M2: controlled synthetic acoustics

```bash
python3 scripts/project.py audio
python3 scripts/project.py audio --azimuth-step 17 --snr clean 10 0 --repeats 5
```

The default sweep runs 24 directions × 5 SNR conditions × 10 realizations.
Correctness tests and robustness experiments remain separate: low-SNR failures
are recorded observations, not numbers to tune away just to pass CI. Geometry,
channel labels and signal statistics are hypothetical. Read [audio assumptions](audio.md).

### M3: cue, centering, loss and stop behavior

```bash
python3 scripts/project.py control
python3 scripts/project.py control --scenario cue_track temporary_loss stale_observation
```

The twelve default scenarios use real M2 processing and M1 target selection with
an ideal camera/motor. Intentional faults can constitute a scenario PASS when the
expected fault/stop behavior occurred. There is no model download or inference.

### M4: matched A/B/C mechanics and inspection

```bash
python3 scripts/project.py experiments
python3 scripts/project.py experiments --scenario no_target --acquisition-timeout 2
python3 scripts/project.py latest --kind experiments
python3 scripts/project.py inspect runs/experiments/YOUR_RUN
```

Replace `YOUR_RUN` with the printed directory. `inspect` retains all trials,
cross-checks CSV against JSONL, reconstructs first acquisition time and sampled
feedback pan travel, and checks failure-at-budget cost and stop outcomes. Timeouts
and completed searches without acquisition are valid experiment outcomes. Corrupt
records, incomplete attempts, unconfirmed stops and control faults fail inspection.
This is a consistency check, not a scientific validity or held-out-data certificate.

## Configuration and experiment phases

| Profile | What development edits control |
| --- | --- |
| [person.yaml](../configs/person.yaml) | Local weights/class, image size, detector confidence, confirmation count |
| [botsort.yaml](../configs/botsort.yaml) | Explicit BoT-SORT parameters; approved ReID-disabled configuration |
| [audio_synthetic.yaml](../configs/audio_synthetic.yaml) | Hypothetical geometry/channel map, sample/window/filter/GCC/quality settings |
| [control_simulation.yaml](../configs/control_simulation.yaml) | Separate controller/policy settings and assumed camera/motor timing/limits |
| [experiment_simulation.yaml](../configs/experiment_simulation.yaml) | Shared profile reference, one global B width, supplied-uncertainty extent rule |

Within development, edit documented numeric parameters to investigate behavior
and record the changed profile. Do not treat them as measured device limits. M3's
legacy ±15° demonstration setting does **not** select M4's B baseline. M4's current
30° is also just an example; C's scale/margin/bounds are not a frozen scientific
formula. None of these files supplies real quality-to-uncertainty calibration.

Keep development/calibration sessions separate from final evaluation sessions.
Select B's global width and the real uncertainty mapping using development and
calibration evidence, then freeze before independent held-out UAV evaluation.
The [research design](research-design.md) defines these requirements.

For a **synthetic mechanics exercise only**, using fresh names:

```bash
python3 scripts/project.py experiments --scenario accurate_small --fixed-half-width 24 \
  --output runs/experiments/demo-dev --freeze runs/experiments/demo-frozen.json \
  --selection-note "Synthetic workflow check; not physical baseline selection"
python3 scripts/project.py experiments --phase evaluation \
  --frozen runs/experiments/demo-frozen.json --output runs/experiments/demo-eval
```

Evaluation rejects config/software drift and requires the frozen artifact. The
source hash includes all `src/**/*.py`, including the view: after source edits,
create a new development freeze; never edit old frozen JSON to bypass rejection.
Package/Python versions also matter. Preserve the old source/environment to
reproduce an old freeze. Phase `evaluation` plus data kind `simulation` still
means simulation. It does not establish an independent physical dataset.

## Outputs, logs and replay UI

| Run | Files to inspect |
| --- | --- |
| M1 `runs/vision/…` | `summary.json`, `frames.jsonl`, optional annotated JPG/AVI |
| M2 `runs/audio/…` | `summary.json` with conditions/validity/error distributions, `trials.csv` |
| M3 `runs/control/…` | Labeled `summary.json` and one time-series CSV per scenario |
| M4 `runs/experiments/…` | Provenance/status `run.json`, packets/snapshots `events.jsonl`, all completed attempts in `trials.csv` |
| Readiness `runs/readiness/…` | `readiness.json`, per-step logs, nested M1–M4 reports, frozen protocol and replay PNG |

`latest --kind …` finds the most recently modified metadata in that category; it
does not filter away failed runs. Readiness subruns stay together under the
readiness directory. Results are local and ignored, **not backed up by Git**:
retain complete run folders, referenced media/weights, dataset manifests and
calibration artifacts in the team's chosen storage before switching machines.

```bash
python3 scripts/project.py ui runs/experiments/YOUR_RUN
python3 scripts/project.py ui runs/experiments/YOUR_RUN --trial accurate_small_audio_adaptive --play
python3 scripts/project.py ui runs/experiments/YOUR_RUN --render runs/experiments/YOUR_RUN/view.png
```

The UI defaults to the first recorded trial, paused. SPACE plays/pauses, R restarts
that replay and Q/Escape quits; closing the window also exits. `inspect` lists trial
IDs. Strategy, state/reason, accepted DOA and its age, diagnostic quality, supplied
uncertainty, sector, feedback/command angles, target age, acquisition, pan travel
and final outcome are shown. A retained accepted cue is labeled as a latched plan.

M4 has no recorded camera images. Its rectangle is an explicitly labeled
**observation schematic**, with stale/invalid overlays suppressed. M1's existing
`--show` displays its actual processed frames. The reusable `render_snapshot`
function can accept a matching real BGR frame and frame ID later; it does not own
an adapter or issue commands. Playback rates are display timing, not measured
camera/control performance. No display-dependent check is mandatory in CI.

Logs are synchronous offline files. Write failures propagate, exit attempts stop
the adapter, cleanup preserves the initial exception, and incomplete attempts stay
visible where storage permits. Metadata updates replace a temporary file to avoid
truncating the previous record. This is not crash-proof storage. After disk-full,
process kill or interruption, retain partial files and inspect them; do not count
missing CSV rows as successful or nonexistent attempts.

## Reproduce CI and the readiness check

Keep CPU CI separate from the working CUDA environment. With Python 3.12:

```bash
python3.12 -m venv .venv-ci
.venv-ci/bin/python -m pip install torch==2.14.0 --index-url https://download.pytorch.org/whl/cpu
.venv-ci/bin/python -m pip install -c requirements.txt numpy opencv-python PyYAML
python3 scripts/project.py --python .venv-ci/bin/python ci
python3 scripts/project.py readiness --vision-source data/test.jpg --ci-python .venv-ci/bin/python
```

CI uses the same `ci` command: dependency preflight, CPU-build assertion, all normal
tests, local document links and `git diff --check`. It needs neither Ultralytics,
model/media fixtures nor physical hardware. The readiness command additionally
runs the full default acoustic sweep, all M3 scenarios, all M4 conditions, three
short-budget timeouts, frozen simulated replay, raw-log checks and headless UI
render. It saves logs even when a step fails. Optional M1/CPU-CI checks omitted from
readiness are explicitly listed as limitations; a pass does not imply GUI or
physical verification. Use a video path to exercise M1 tracking as well.

## Troubleshooting

- **Wrong Python/import/pin:** check the interpreter printed by `preflight`.
  Select the intended venv explicitly. `pip check` diagnoses incompatible installed
  packages. Install only through the deliberate setup workflow, not during a run.
- **No weights/media:** use an existing local path; no runtime download occurs.
  COCO person weights do not provide a drone detector.
- **CUDA unavailable:** CPU replay remains useful. An explicit CUDA run fails;
  inspect the actual executing WSL/native/sandbox environment before reinstalling.
- **OpenCV window failure:** use `preflight --display`. A child process probes the
  native backend so a broken plugin becomes a readable error rather than aborting
  the application. `DISPLAY` alone is insufficient. This review's WSL environment
  lacked `libSM.so.6` and `libICE.so.6`; the desktop owner must resolve its system
  libraries/display separately. No Qt application/framework was added. Saved media
  and `ui --render` work without a desktop.
- **Output exists:** choose a fresh path or use the timestamp default; never delete
  a previous experiment merely to rerun a command.
- **Frozen-protocol mismatch:** use the original source/environment, or begin new
  development and freeze again. Never retune a held-out evaluation.
- **No acoustic cue:** inspect invalid reasons and history readiness in M2. Bad SNR,
  missing uncertainty in M4, stale times or inconsistent directions can legitimately
  reject a cue. Do not fabricate uncertainty to make a physical experiment run.
- **FAULT/LOST:** inspect raw events and stop confirmation. Fresh data cannot restart
  a latched fault automatically. M3 intentionally includes failures; M4's inspector
  distinguishes valid search failure/timeout from an operational fault.

## Team workflow, claims and physical bring-up

Use small task branches, tests and teammate review; keep `main` usable. The coding
agent may make routine implementation decisions within a milestone, validate and
fix its work. Architecture, methodology and major dependency changes need discussion.
Agents must not commit, push, merge, rebase or rewrite history without an explicit
request. Review `git diff` and generated-file exclusions before any human commit.

Verified pre-hardware behavior is software behavior: actual file-based person
inference where explicitly exercised, synthetic GCC/DOA, deterministic simulated
motion/selection and experiment recording. Do **not** claim real UMA-8 accuracy,
ST3215 dynamics, camera latency, UAV acquisition/tracking success, calibrated
uncertainty coverage or C superiority from these results. Raw DOA error and sector
miss are different; failed attempts remain in analysis. A negative C-versus-B result
is valid. The novelty boundary is in the research design, not acoustic camera cueing.

Bring-up sequence, keeping procurement and physical measurements explicit:

1. Confirm approved SKU/lens compatibility, complete delivered-price/availability
   checks and arrange access to a UAV/operator. Do not substitute hardware silently.
2. On native Ubuntu, verify Arducam USB 3 mode, actual FPS/drop behavior, timestamp
   source, buffering, FOV, focus/exposure and target pixel size; replay person data.
3. Bring up Waveshare unloaded at small angles, then with camera/cable load. Verify
   firmware/IDs, units, signs, actual feedback, stop, disconnect/watchdog behavior
   and safe limits before centering. Implement the three-method [PanTilt contract](control.md#replacing-the-simulated-adapter).
4. Verify UMA-8 RAW 8-channel access and six outer capsule mapping/coordinates;
   acquire one synchronized stream, verify 0°/±30° signs and array-to-base alignment.
   Feed windowed float audio and real timestamps into `AudioProcessor`; keep raw
   recordings, ambient conditions and dropout counters. See [audio follow-up](audio.md#validation-and-real-hardware-follow-up).
5. Connect actual `VisionProcessor` observations and audio outputs through the
   existing coordinator, preserving frame identity and one monotonic clock. Add
   the design's bounded audio/latest-frame/writer scheduling only when real I/O
   requires it; measure loss, latency and logging load. Never report a commanded
   angle as encoder feedback or retimestamp cached hardware data as fresh.
6. Verify person + speaker control handoff, physical stops and recording. Collect
   early UAV optical/acoustic pilots to choose the usable common operating range.
7. Separate sessions for detector training, development/calibration and held-out
   evaluation. Build the real uncertainty mapping/coverage checks and tune B's
   one global width on development data. Freeze source, models, mapping, settings,
   input/firmware identities and analysis protocol before balanced held-out A/B/C
   UAV trials. Do not split adjacent frames/windows into supposedly independent sets.

## Short demonstration and return checklist

For a presentation: run preflight and tests; demonstrate M1 on local person media;
run M2 and show validity plus errors; run M3 `temporary_loss` to explain hold/resume;
run M4 and replay one B/C trial. Show `large_error_large` as a case where C is slower,
then `no_target` to show retained failures. Display the simulation labels and state
which measurements remain pending. Save run directories used in the presentation.

After several weeks away:

- Read this guide, AGENTS, the research design and the latest experiment entry.
- Inspect Git status and teammate changes; select Python/environment and check pins.
- Confirm local model/media availability and the whereabouts of old run archives.
- Run preflight, normal tests and CPU CI; run readiness and inspect its limitations.
- Recheck freeze/source hashes before reusing protocols; never alter historical runs.
- Before connecting hardware, review the relevant bring-up step and last measured
  calibration/firmware record. Simulated defaults are not device commissioning data.
