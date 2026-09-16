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
