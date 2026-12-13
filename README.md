# Acoustic-Visual Drone Detection and Tracking System

*Akustik Yön Kestirimi ve Görsel Algılama Tabanlı Drone Tespit ve Takip Sistemi*

Computer Engineering capstone and TÜBİTAK 2209-A research project (Erzurum Teknik Üniversitesi).

A single-laptop local prototype that combines **drone audio classification** and **4-microphone GCC-PHAT direction-of-arrival (DOA)** estimation to orient an active pan-tilt camera toward a drone target, followed by **full-frame YOLO11 detection** and **angle-space single-target tracking**.

## System Overview ([Technical Design v1.4.3](docs/akustik_gorsel_takip_teknik_tasarim_v1_4_3.docx))

| Area | Approved v1.4.3 Architecture |
| --- | --- |
| Compute & OS | Ryzen 5 8645HS + RTX 4060 laptop · Native Ubuntu 24.04 LTS · School lab RTX 5070 for offline training only |
| Audio | Seeed ReSpeaker Mic Array v2.0 · 6-ch 16 kHz raw firmware (raw ch 1–4 only) · Log-Mel 2D CNN + 6-pair GCC-PHAT 2D LS |
| Vision | A4Tech PK-925H USB 2.0 UVC (1080p/30 MJPEG) · Full-frame `imgsz=960` · YOLO11n person (early pipeline) → YOLO11m→YOLO11n distilled drone student (final) · Angle-space single-target tracker |
| Pan-Tilt & Safety | 2 × Waveshare ST3215 12 V bus servos + Bus Servo Adapter (A) (CH343 USB-serial direct) · 12 V 5 A supply + physical cutoff switch + inline fuse · No ESP32/MCU |
| Search Modes | **Mode A (`VISION_ONLY`)** systematic visual scan vs **Mode B (`AUDIO_GUIDED`)** CNN + DOA cue + fixed `h=15°` local search with full-sector fallback |
| UI & Logging | Single OpenCV HighGUI window · Local `metadata.json`, `telemetry.csv`, `events.jsonl`, `trials.csv`, `video_frames.csv`, optional `audio.wav` / `video.avi` |

> **Important boundary:** Person + speaker is only the early pipeline integration scenario; the final target is controlled drone detection and tracking. No physical microphone, camera, or servo hardware has been measured yet — all default values in `configs/calibration.yaml` are uncalibrated placeholders (`calibrated: false`).

## Repository Structure

```text
configs/                 # system, calibration, person, drone, training & simulation YAML profiles
src/
  main.py                # Unified local application entrypoint (live mode + --dry-run)
  audio/                 # ReSpeaker capture, 4-mic GCC-PHAT DOA, Log-Mel 2D CNN classifier, synthetic validation
  vision/                # A4Tech UVC latest-frame capture, full-frame YOLO11, angle-space tracker, file replay
  control/               # Waveshare ST3215 / Adapter (A) driver, servo telemetry, encoder history, bearing P control
  integration/           # Mode A / Mode B state machine, FOV-aware scanner, deterministic scenarios
  logging_io/            # Bounded-queue session recorder (CSV/JSONL/WAV/video)
  experiments/           # Shared Mode A/B protocol, freezing, trial runner, log inspector
  ui/                    # Single-window OpenCV live monitor and read-only replay viewer
scripts/                 # setup.sh, check_devices.py, calibration, dataset prep, audio/vision training, A/B stats
docs/                    # Research design, subsystem docs, training guide, literature, handbook
docs/hardware/           # Wiring & power safety, calibration checklist, ST3215 serial bus protocol
tests/                   # Hardware-independent unit & regression test suite
models/                  # Local model weights (Git-ignored)
data/                    # Local audio/vision datasets and calibration recordings (Git-ignored)
runs/                    # Local experiment & training outputs (Git-ignored)
```

## Quick Start

### 1. Environment Setup (Python 3.12)

On the reference Ubuntu 24.04 machine:

```bash
bash scripts/setup.sh
source .venv/bin/activate
```

Verify the environment and run all hardware-independent tests:

```bash
python3 scripts/project.py preflight
python3 scripts/project.py test
python3 scripts/project.py main --config configs/system.yaml --dry-run
```

### 2. Offline Verification (No Physical Hardware Required)

M1–M4 simulation and replay tools are preserved per v1.4.3 Section 9 to verify algorithms, state transitions, and experimental logging before physical bring-up:

```bash
# 4-mic 16 kHz synthetic GCC-PHAT DOA sweep (not real ReSpeaker accuracy)
python3 scripts/project.py audio

# Deterministic control/integration scenarios (including acquire-during-slew & low drone_prob)
python3 scripts/project.py control

# Matched Mode A vs Mode B 15-pair + edge-case simulation mechanics
python3 scripts/project.py experiments --output runs/experiments/ab-demo
python3 scripts/project.py inspect runs/experiments/ab-demo
python3 scripts/project.py analyze-ab runs/experiments/ab-demo

# Headless replay render of a recorded trial
python3 scripts/project.py ui runs/experiments/ab-demo --render runs/experiments/ab-demo/view.png

# Offline full-frame YOLO11 + angle-space tracking on local media (requires local models/yolo11n.pt)
python3 scripts/project.py vision --source data/test.jpg --device cpu

# Complete pre-hardware readiness check
python3 scripts/project.py readiness
```

### 3. Hardware Bring-Up & Live Application (Native Ubuntu 24.04)

Once hardware arrives, follow [docs/hardware/wiring-and-power.md](docs/hardware/wiring-and-power.md) and [docs/hardware/calibration.md](docs/hardware/calibration.md):

```bash
# 1. Verify ReSpeaker 6ch/16kHz, PK-925H UVC/MJPEG, and ST3215 bus IDs
python scripts/check_devices.py --config configs/system.yaml

# 2. Calibrate microphone geometry/aliasing, camera HFOV/VFOV, and ST3215 zeros + power acceptance
python scripts/calibrate_audio.py check-geometry --config configs/system.yaml
python scripts/calibrate_camera.py fov --object-size-m 0.50 --distance-m 2.0 --pixel-span 480 --frame-span 1920
python scripts/setup_servos.py scan --config configs/system.yaml

# 3. Launch live single-window local application (SPACE start/stop, R record, N new trial, Q quit)
python -m src.main --config configs/system.yaml
```

### 4. Dataset Preparation & Model Training

See [docs/training.md](docs/training.md) for the complete audio CNN and YOLO11 baseline / teacher / student workflow:

```bash
# Session-disjoint dataset splits (enforces zero session leakage)
python scripts/prepare_dataset.py audio data/drone_audio/raw_metadata.csv --output data/drone_audio/splits/manifest.csv
python scripts/prepare_dataset.py vision data/drone_vision/raw_metadata.csv --output data/drone_vision/yolo

# Train single-channel 0.5 s Log-Mel DroneAudioCNN
python scripts/train_audio.py --config configs/audio_train.yaml

# Train YOLO11n baseline, YOLO11m teacher, and YOLO11m->YOLO11n feature-level student (3 seeds on lab RTX 5070)
python scripts/train_vision.py --config configs/drone_train.yaml --mode baseline --check-only
python scripts/train_vision.py --config configs/drone_train.yaml --mode baseline
python scripts/train_vision.py --config configs/drone_train.yaml --mode teacher --seeds 0
python scripts/train_vision.py --config configs/drone_train.yaml --mode student

# Evaluate held-out test mAP50-95 and laptop deployment latency/FPS/size separately
python scripts/eval_vision.py --weights models/drone_student.pt --data configs/drone_dataset.yaml --imgsz 960
```

## Documentation Index

- [Project Status & Roadmap](docs/project-status.md) — Live handoff state, verified v1 audio/vision metrics, dataset splits, hardware status, and Windows 11 transition checklist
- [Research Design & 2209-A Methodology](docs/research-design.md) — RQ1 (Mode A vs B), RQ2 (knowledge distillation), statistical tests, claim boundaries
- [Project Handbook](docs/handbook.md) — Daily commands, environment setup, freezing workflow, troubleshooting
- [Audio Subsystem](docs/audio.md) — 4-mic GCC-PHAT, spatial aliasing, Log-Mel CNN classifier, window overlap matching
- [Control & Integration](docs/control.md) — Angle-space tracking, bearing P control, <=1.5° step cap, Mode A/B state machine
- [Experimental Protocol](docs/experimental-prototype.md) — Paired A/B protocol, freezing, `trials.csv` schema, Wilcoxon/McNemar analysis
- [Model Training & Data Guide](docs/training.md) — Session splits, hard negatives, audio CNN, YOLO11 knowledge distillation
- [Hardware Wiring & Power Safety](docs/hardware/wiring-and-power.md) — USB links, 12 V 5 A supply, cutoff switch, loaded acceptance test
- [Hardware Calibration Checklist](docs/hardware/calibration.md) — ReSpeaker channels/XY, LED-click sync, PK-925H FOV/exposure, ST3215 IDs
- [ST3215 Serial Bus Protocol](docs/hardware/servo-protocol.md) — Bus Servo Adapter (A) limits, register map, disconnect behavior
- [Closest Prior Art](docs/literature.md) — Related work and contribution boundary

## Continuous Integration

[CI](.github/workflows/ci.yml) runs one Ubuntu 24.04 / Python 3.12 / CPU-only PyTorch job on PRs targeting `main`. It checks pins, runs all hardware-independent unit tests (`VISION_SMOKE=0`), validates local Markdown links, and runs `git diff --check`. Real YOLO inference and physical device checks remain explicitly opt-in.
