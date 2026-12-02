# Project Handbook (Technical Design v1.4.3)

Use this guide to set up the environment, run offline software verification,
prepare datasets and models, or perform physical hardware bring-up on the
reference Ubuntu 24.04 laptop.

## Document Authority

| Question | Source of truth |
| --- | --- |
| System & hardware architecture | [Technical Design v1.4.3](akustik_gorsel_takip_teknik_tasarim_v1_4_3.docx) (summarized in [README](../README.md) and [hardware docs](hardware/wiring-and-power.md)) |
| Research questions, Mode A/B protocol, statistics, claims | [Research design](research-design.md) & TÜBİTAK 2209-A proposal |
| Coding rules, autonomy, Git & CI policy | [AGENTS.md](../AGENTS.md) |
| Audio, vision/control, experiments, training | [Audio](audio.md), [Control](control.md), [Experiments](experimental-prototype.md), [Training](training.md) |
| Prior art & historical logs | [Literature](literature.md), [Experiment notes](experiments.md) |

## Environment Setup

Python **3.12** is required. Native **Ubuntu 24.04 LTS** on the Ryzen 5 8645HS +
RTX 4060 laptop is the reference physical integration environment. Team members
may develop code, models, and analysis on Windows/Linux/WSL, but physical USB
audio/camera/serial tests must run on native Ubuntu 24.04.

```bash
bash scripts/setup.sh
source .venv/bin/activate
python3 scripts/project.py preflight
python3 scripts/project.py test
```

## Common Commands

Run from the repository root:

```bash
python3 scripts/project.py preflight                  # Check Python 3.12, pins, pip check
python3 scripts/project.py preflight --vision         # Also verify ultralytics & local weights
python3 scripts/project.py preflight --display        # Probe OpenCV HighGUI safely in a child process
python3 scripts/project.py test                       # All hardware-independent unit tests
python3 scripts/project.py docs                       # Verify local Markdown links and heading anchors
python3 scripts/project.py main --config configs/system.yaml --dry-run
python3 scripts/project.py audio                      # 4-mic 16 kHz synthetic DOA sweep
python3 scripts/project.py control                    # Deterministic v1.4.3 state-machine scenarios
python3 scripts/project.py experiments                # Matched Mode A vs Mode B simulation suite
python3 scripts/project.py inspect runs/experiments/YOUR_RUN
python3 scripts/project.py analyze-ab runs/experiments/YOUR_RUN
python3 scripts/project.py ui runs/experiments/YOUR_RUN --render runs/experiments/YOUR_RUN/view.png
python3 scripts/project.py readiness                  # Full pre-hardware software verification
```

## Two-Person Responsibility Split (v1.4.3 / 2209-A)

Both teammates review and run every module; primary areas for 2209-A tracking:

- **Member A (Acoustic & Analysis):** ReSpeaker raw channels, 4-mic GCC-PHAT DOA,
  audio dataset & Log-Mel CNN classifier, time overlap matching, Mode B cue
  generation, recording schema, and paired A/B statistical analysis.
- **Member B (Vision, Control & Mechanics):** Drone visual dataset, YOLO11m
  teacher / YOLO11n student training, angle-space single-target tracker,
  Waveshare ST3215 / Bus Servo Adapter (A) control, 3D-printed mount, 12 V power
  & cutoff safety.
- **Shared:** Mode A/B state machine, single-window OpenCV UI, system
  integration, controlled proxy A/B experiments, and final report/demo.

## Reproduce CI

Keep CPU CI in a separate virtual environment (`.venv-ci/`):

```bash
python3.12 -m venv .venv-ci
.venv-ci/bin/python -m pip install torch==2.14.0 --index-url https://download.pytorch.org/whl/cpu
.venv-ci/bin/python -m pip install -c requirements.txt numpy scipy opencv-python PyYAML
python3 scripts/project.py --python .venv-ci/bin/python ci
```

## Troubleshooting

- **OpenCV window abort on headless/WSL:** Run `python3 scripts/project.py preflight --display`.
  Use `--render NEW.png` or `--headless` when no X11/Wayland desktop is present.
- **Audio device selection fails:** Run `python scripts/check_devices.py --only audio`
  and set `audio.audio_device_id` explicitly in [configs/system.yaml](../configs/system.yaml)
  to the ReSpeaker 6-channel raw device (never the A4Tech webcam microphone).
- **ST3215 ping fails:** Verify the 12 V 5 A supply and physical cutoff switch,
  confirm `/dev/serial/by-id/...` permissions (`dialout` group), and assign unique
  pan/tilt IDs one servo at a time using `scripts/setup_servos.py set-id`.
- **Frozen protocol mismatch:** Create a new development freeze after source or
  config changes; never edit a frozen JSON file manually.
