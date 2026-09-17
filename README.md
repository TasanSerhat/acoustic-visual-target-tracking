# Acoustic-Visual Target Tracking

Computer Engineering capstone project.

The project aims to develop an acoustic-direction-assisted visual target detection and tracking system.

The system will use acoustic direction estimation to guide an active pan-tilt camera toward an approximate target direction. Visual detection and tracking will then take over.

## Current Status

M1–M4 are feature-complete for the pre-hardware phase. Start with the
[project handbook](docs/handbook.md) for setup, daily commands, run inspection,
demonstrations, protocol freezing and the physical bring-up checklist.
The [readiness review](docs/pre-hardware-review.md) records the hardening findings,
validation evidence and remaining limitations.

```bash
python3 scripts/project.py preflight
python3 scripts/project.py test
python3 scripts/project.py readiness --vision-source data/test.jpg
```

The dispatcher uses the active virtual environment or `.venv`; it never installs
packages. `readiness` explicitly reports omitted CPU-CI/inference checks. A small
OpenCV UI replays M4 logs (`project.py ui RUN_DIRECTORY`); `--render NEW.png`
works headlessly. Simulated observations are labeled schematics, not camera video.

The first visual subsystem supports person detection in local images and person tracking in prerecorded videos. It uses local YOLO11n weights and BoT-SORT, selects CUDA when available, and saves annotated media and runtime measurements.

M2 adds a reusable acoustic subsystem: six-channel synthetic signals, pairwise GCC-PHAT delays, azimuth estimation, diagnostic quality components, and rate-limited `AcousticCue` outputs. Quantitative synthetic validation covers multiple directions and noise levels; it does not establish real UMA-8 accuracy.

M3 connects those output contracts through a reusable control/integration layer:
acoustic cueing, FOV-based search, visual P centering, freshness checks, temporary
loss, terminal loss and stopping. A simulated pan-tilt and ideal camera fixture
exercise the closed loop on a virtual clock; their behavior is not measured
Waveshare/ST3215 or Arducam performance.

Physical camera/microphone capture, the Waveshare serial adapter, and
quality-to-uncertainty calibration are not implemented yet. Person detection is
the development baseline; the final drone detector requires separate training
and validation. The final held-out physical A/B/C evaluation remains future work.

M4 adds A/B/C acquisition strategies using the same control and vision-selection
path, phase-labelled trial records, and a frozen-protocol workflow. Deterministic
comparisons use injected acoustic uncertainty and ideal camera/motor fixtures;
they validate experiment mechanics, not adaptive superiority or physical accuracy.

Research questions, experimental strategies, metrics, and claim boundaries are
defined in the [research design](docs/research-design.md). A concise summary of
the closest prior art is available in the [literature review](docs/literature.md).

## Technical Design

The approved system and hardware architecture is defined in
[technical design v1.2](docs/akustik_gorsel_takip_teknik_tasarim_v1_2.docx).

## Development Environment

- Python 3.12
- x86 laptop as the main compute platform
- Native Ubuntu 24.04 as the reference physical integration environment
- Git / GitHub

Hardware integration will be performed later on a native Ubuntu reference machine.

## Run the visual subsystem

Run commands from the repository root using the existing Python 3.12 virtual environment. PyTorch/torchvision must already be installed for the chosen CPU/CUDA environment; preserve a working CUDA installation. The project dependencies are listed in `requirements.in` and pinned in `requirements.txt`, including `lap`, which BoT-SORT requires. These files are not a complete transitive environment lock.

```bash
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Place the pretrained COCO YOLO11n weights at `models/yolo11n.pt`, and your media under `data/`. These directories and all run outputs are ignored by Git. Obtain weights during setup from the [official YOLO11 model documentation](https://docs.ultralytics.com/models/yolo11/); the application requires an existing local file and disables runtime dependency auto-installation.

```bash
# Detect people in one image; saves an annotated image and measurements.
python -m src.vision --source data/test.jpg

# Track people in a video, automatically selecting CUDA:0 or CPU.
python -m src.vision --source data/example.mp4

# Require a GPU explicitly, limit a benchmark, and omit media encoding.
python -m src.vision --source data/example.mp4 --device cuda:0 --max-frames 300 --no-save-media

# Optional OpenCV preview; requires a working desktop display.
python -m src.vision --source data/example.mp4 --show

# Force CPU and choose a new output directory.
python -m src.vision --source data/test.jpg --device cpu --output runs/vision/my-image-run
```

`--device auto` falls back to CPU when CUDA is unavailable; an explicit CUDA request fails clearly instead. GPU visibility must be checked in the process running the application: an agent sandbox can hide a GPU that is available in the normal WSL shell.

The default output is a new `runs/vision/<UTC timestamp>/` directory. Existing output directories are never overwritten. Each successful run writes:

- `annotated.jpg` for an image, or `annotated.avi` (MJPG) for a video, unless `--no-save-media` is set.
- `frames.jsonl`: frame ID, current boxes/confidences/track IDs, target observation, and timings.
- `summary.json`: device, dependency versions, settings, completion status and performance totals.

On a video preview, press Q or Escape to stop. An image preview waits for a key. Headless operation is the default and still produces viewable saved media. The output video has no audio, uses the input's nominal FPS, and pads odd frame dimensions to even values for encoding. Variable-frame-rate timing is not preserved. Videos without valid FPS metadata can still run with `--no-save-media`.

## Configuration and reusable API

[configs/person.yaml](configs/person.yaml) selects the local model, target class by name, `imgsz=640`, `confidence=0.35`, and three-frame target confirmation. Model and tracker paths are relative to that YAML file. The class name is resolved against the model's labels rather than assuming that class 0 always means person.

[configs/botsort.yaml](configs/botsort.yaml) explicitly selects BoT-SORT with `sparseOptFlow` camera-motion compensation and ReID disabled, as required by the approved design. Tracker parameters are explicit so an upstream default change does not select a different tracker. At the approved detection confidence of 0.35, lower-confidence detections below that value do not reach BoT-SORT's second association stage. See the [Ultralytics tracking documentation](https://docs.ultralytics.com/modes/track/).

`VisionProcessor` owns a model and tracker for one sequential stream. It accepts BGR `uint8` arrays and returns plain dataclasses, with no capture device, file writer, or GUI dependency in its processing interface:

```python
from time import monotonic
import cv2
from src.vision.config import load_config
from src.vision.processor import VisionProcessor

processor = VisionProcessor(load_config(), device="auto", tracking=True)
frame = cv2.imread("data/test.jpg")
result = processor.process(frame, frame_id=0, t_frame=monotonic())
print(result.detections, result.target)
processor.reset()  # Required before an independent sequence; preserves loaded weights.
```

For still images, use `tracking=False`; boxes have no track IDs or locked target. Keep image detection and video tracking in separate processor instances. Processors are for sequential use by one caller.

All tracked people are reported. The first candidate is the tracked person with highest confidence (lowest ID breaks ties). Three consecutive observations of that candidate lock one target. Once locked, another ID never replaces it silently. A missing target has `valid=False` and no box/confidence; its locked ID is retained until `reset()`. Loss timeouts, control decisions, and acoustic handoff belong to the [integration layer](docs/control.md).

`TargetObservation` contains `frame_id`, `t_frame`, `t_result`, `target_id`, `bbox`, `confidence`, and `valid`. Timestamps use the host monotonic clock. For file input, `t_frame` is recorded immediately after decode/read returns; it is not a camera exposure timestamp. The separate `source_time_seconds` field is frame index divided by nominal FPS, not a measured presentation timestamp.

## Performance and validation

One warmup frame is excluded from the measurements and its tracking state is reset. Startup and warmup times are reported separately. CUDA is synchronized around processing for completed-work measurements.

- `mean_inference_ms`: Ultralytics' model-forward time; excludes tracking and file I/O.
- `mean_processing_ms` / `processing_fps`: complete frame processing, including preprocessing, inference, postprocessing, tracking and observation conversion.
- `loop_fps`: offline throughput including decoding, records, optional drawing/encoding/display, and cleanup. Still-image key-wait time is excluded. This is not camera FPS or a real-time deadline guarantee.

File replay processes every frame in order, using bounded memory and no frame queue. Live capture will later need the latest-frame policy from the design. Tracker IDs can change after occlusion; appearance ReID is disabled. A repeated or translated still-image video only verifies functionality, not tracking accuracy. Recorded checks and measurements are in [docs/experiments.md](docs/experiments.md).

```bash
# Fast automated checks; no model, media, network or GPU required.
VISION_SMOKE=0 python -m unittest discover -s tests -v

# Optional actual inference check using local models/yolo11n.pt and data/test.jpg.
VISION_SMOKE=1 VISION_DEVICE=cpu python -m unittest discover -s tests -p test_inference_smoke.py -v
# Replace cpu with cuda:0 to require CUDA.
```

## Run the acoustic subsystem's synthetic validation

The acoustic code uses the existing NumPy and PyYAML dependencies. It needs no GPU,
model, prepared audio, microphone, or additional installation. From the repository root:

```bash
.venv/bin/python -m src.audio.validate
# A smaller, repeatable sweep with a deliberately different angle grid:
.venv/bin/python -m src.audio.validate --azimuth-step 17 --snr clean 10 0 --repeats 5
```

Each run creates `summary.json` and `trials.csv` in a new, ignored `runs/audio/`
directory. `--output` can select another new directory; existing reports are never
overwritten. `--help` lists all options. The default
[synthetic profile](configs/audio_synthetic.yaml) uses a **hypothetical 40 mm radius
hexagon**, not measured UMA-8 geometry or a known USB channel map.

See [the acoustic API and assumptions](docs/audio.md) for integration, sign/time
conventions and diagnostics, and [experiment results](docs/experiments.md) for the
recorded sweeps. Audio correctness tests run in the normal test suite above;
robustness sweeps are separate experiments and are not CI accuracy gates.

## Run the control/integration simulation

```bash
# All deterministic scenarios, without hardware, models, media, GPU or display.
.venv/bin/python -m src.integration.simulate

# Select specific scenarios; output must be a new directory.
.venv/bin/python -m src.integration.simulate --scenario cue_track temporary_loss stale_observation --output runs/control/my-simulation
```

[control_simulation.yaml](configs/control_simulation.yaml) separates initial
control/policy settings from hypothetical motor speed, camera FOV and latency.
The runner uses the real M2 estimator and M1 target selector, with synthetic boxes
and stable IDs in place of detector/tracker inference. It writes a labeled
`summary.json` and one CSV trace per scenario under ignored `runs/control/` and
returns a failure status if a scenario's behavior checks fail.

See [control/integration interfaces and assumptions](docs/control.md) and the
[recorded simulation results](docs/experiments.md#m3--active-cue-to-camera-control-simulation).
All M3 tests join the existing hardware-independent suite; no new dependencies or
CI infrastructure are required.

## Run the A/B/C research prototype

```bash
# Ten identical conditions for A/B/C; no models, media or hardware needed.
.venv/bin/python -m src.experiments.simulate
# Exercise a shared timeout, preserving all three failed trials.
.venv/bin/python -m src.experiments.simulate --scenario no_target --acquisition-timeout 2
```

The [example policy](configs/experiment_simulation.yaml) uses a configurable 30°
fixed half-width and supplied uncertainty for adaptive width. These are simulation
settings, not a calibrated baseline. Each new ignored `runs/experiments/` directory
contains `run.json`, raw `events.jsonl`, and `trials.csv`, including failures.

See [the M4 guide](docs/experimental-prototype.md) for the reusable trial API,
phase labels, development-width selection and freezing, metrics, fairness checks,
and remaining physical-calibration work. New tests run with the normal suite.

## Continuous integration

[CI](.github/workflows/ci.yml) runs one Ubuntu 24.04 / Python 3.12 job on pull requests
targeting `main`. It installs CPU-only PyTorch from the official CPU wheel index,
plus NumPy, OpenCV and PyYAML constrained by `requirements.txt`. Normal tests mock
Ultralytics inference and hardware access, so CI does not install Ultralytics,
torchvision, lap, or audio/serial packages.

The existing `VISION_SMOKE=1` opt-in separates real-inference checks from normal
tests. CI explicitly sets it to `0`, so discovery reports that check as skipped.
Normal tests create their own tiny temporary fixtures; no prepared media, model
weights, display, GPU, hardware or running external service is required. Future
hardware-dependent checks must also be opt-in and skipped by default.

To reproduce CI in a separate Python 3.12 virtual environment:

```bash
python -m pip install torch==2.14.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -c requirements.txt numpy opencv-python PyYAML
python -c "import torch; assert torch.version.cuda is None, 'CI requires CPU-only PyTorch'"
VISION_SMOKE=0 python -m unittest discover -s tests -v
```

Use a separate environment for these CPU-only installation commands to preserve
the application's CUDA environment.

The shared local/CI entry point is now
`python3 scripts/project.py --python /path/to/cpu-env/bin/python ci`; it also checks
dependency compatibility, local documentation links and `git diff --check`. See
the [handbook's complete workflow](docs/handbook.md#reproduce-ci-and-the-readiness-check).
