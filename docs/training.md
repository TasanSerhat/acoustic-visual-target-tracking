# Model Training and Dataset Management Guide (v1.4.3 / 2209-A)

Model training is staged so you can start immediately on the local **RTX 4060
(8 GB VRAM)** laptop with open datasets and later run final 3-seed teacher /
student distillation runs on the university lab **RTX 5070 (12 GB VRAM)**
machine. Live runtime always uses local exported weights under `models/`.

## Recommended Training Progression

1. **Phase 1 — Open-data v1 baselines (before hardware arrives):**
   Train a single-seed `YOLO11n` visual baseline (`--seeds 0`) and a v1
   `DroneAudioCNN` on open datasets to verify the full pipeline and measure real
   baseline accuracy and laptop FPS.
2. **Phase 2 — Own-hardware domain fine-tuning (after PK-925H & ReSpeaker arrive):**
   Append your own ReSpeaker (channel 1, plus servo/wind/speech hard negatives)
   and PK-925H drone/background recordings using `--append`, re-split cleanly by
   session, and retrain. **Never include the final A/B proxy evaluation scene or
   recording day in train or val.**
3. **Phase 3 — Final RQ2 3-seed teacher/student comparison:**
   Once the dataset is frozen, run `baseline` (3 seeds), `teacher` (`YOLO11m`),
   and `student` (`YOLO11m -> YOLO11n`, 3 seeds) on identical splits.

## 1. Dataset Import and Session-Based Splitting (`scripts/prepare_dataset.py`)

Recording sessions / flight videos MUST NEVER be split frame-by-frame or
window-by-window across `train`, `val`, and `eval`/`test`. Adjacent frames or
overlapping audio windows in different splits cause severe data leakage.

### 1.1 Audio datasets (`build_open_audio_dataset.py` / `scan-audio-dir` → `audio`)

For the reproducible v1 open-dataset mix (deduplicated Al-Emadi original clips +
Svanström outdoor drone/helicopter/background + source-grouped ESC-50 hard
negatives, under `data/raw/audio/{al_emadi,svanstrom,esc50}`):

```bash
python scripts/build_open_audio_dataset.py
python scripts/prepare_dataset.py audio data/drone_audio/raw_metadata.csv \
  --output data/drone_audio/splits/manifest.csv
```

Or scan arbitrary folders into `raw_metadata.csv` (use `--append` when adding
your own ReSpeaker 6-ch raw recordings with `--channel 1` for mic 1):

```bash
python scripts/prepare_dataset.py scan-audio-dir \
  --drone-dir data/raw/respeaker/drone \
  --hard-neg-dir data/raw/respeaker/servo_and_room \
  --output data/drone_audio/raw_metadata.csv \
  --source ReSpeaker_local --license internal --channel 1 --append

# Rebuild session-disjoint train/val/eval manifest:
python scripts/prepare_dataset.py audio data/drone_audio/raw_metadata.csv \
  --output data/drone_audio/splits/manifest.csv
```

Non-16 kHz WAVs (such as 44.1 kHz or 48 kHz recordings) are automatically
resampled to 16 kHz inside `scripts/train_audio.py`.

### 1.2 Vision datasets (`build_open_vision_dataset.py` / `import-yolo` / `import-coco` → `vision`)

For the reproducible v1 open-dataset mix (Svanström `Video_V` outdoor drones +
bird/airplane/helicopter hard negatives + `pathikg/drone-detection-dataset`
Parquet shards):

```bash
python scripts/build_open_vision_dataset.py
python scripts/prepare_dataset.py vision data/drone_vision/raw_metadata.csv \
  --output data/drone_vision/yolo
```

Or import existing YOLO directories (optionally remapping multi-class IDs to single
class `0 = drone`) or COCO JSON annotations (such as `DroneDetectionDataset`),
and optionally `--append` hard negatives (birds, aircraft, kites, branches/sky):

```bash
# Option A: existing YOLO dataset (e.g. remap class 1 -> 0 drone):
python scripts/prepare_dataset.py import-yolo \
  --images-dir data/raw/open_yolo/images \
  --labels-dir data/raw/open_yolo/labels \
  --drone-class-ids 0 \
  --output data/drone_vision/raw_metadata.csv \
  --source DroneDetectionThesis --license academic

# Option B: COCO JSON annotations:
python scripts/prepare_dataset.py import-coco \
  --coco-json data/raw/coco_drone/annotations.json \
  --images-dir data/raw/coco_drone/images \
  --output data/drone_vision/raw_metadata.csv \
  --source pathikg_coco --license MIT --append

# Option C: append hard-negative background images (no --labels-dir):
python scripts/prepare_dataset.py import-yolo \
  --images-dir data/raw/hard_negatives/birds_sky \
  --output data/drone_vision/raw_metadata.csv \
  --source hard_negatives --license internal --append

# Build clean session-disjoint YOLO train/val/test folders + dataset.yaml:
python scripts/prepare_dataset.py vision data/drone_vision/raw_metadata.csv \
  --output data/drone_vision/yolo
```

`prepare_dataset.py vision` clears old `images/` and `labels/` split directories
before rebuilding so re-running after adding new data never leaves stale files
behind.

### 1.3 Leakage verification

```bash
python scripts/prepare_dataset.py verify data/drone_audio/splits/manifest.csv
python scripts/prepare_dataset.py verify data/drone_vision/yolo/manifest.csv
```

## 2. Audio Drone Classifier Training (`scripts/train_audio.py`)

Trains the single-channel 0.5 s (8000 samples @ 16 kHz) Log-Mel 2D CNN
(`DroneAudioCNN` in `src/audio/classifier.py`):

- Configuration: [configs/audio_train.yaml](../configs/audio_train.yaml)
- Augmentation (time shift, gain jitter, Gaussian noise mixing) is applied ONLY
  to training windows.
- Prints per-epoch loss/F1, logs a validation-only threshold sweep
  (`0.50 .. 0.85`) to calibrate `drone_prob_threshold`, evaluates `held_out_eval`
  strictly at the configured threshold (`0.70` default; 2209-A target F1 $\ge 0.80$),
  and saves runtime weights to `models/audio_cnn.pt`.

```bash
python scripts/train_audio.py --config configs/audio_train.yaml
# Optional quick test overrides:
python scripts/train_audio.py --config configs/audio_train.yaml --epochs 10 --batch-size 64
```

## 3. Visual Drone Detector & Feature-Level Distillation (`scripts/train_vision.py`)

Answers **RQ2** using identical session splits, `imgsz=960`, and 3 seeds
(`[0, 1, 2]`) reported as mean ± std.

### VRAM & batch size guidance

- **Laptop RTX 4060 (8 GB VRAM):** default `batch: 8`, `amp: true`, `cache: false`
  in [configs/drone_train.yaml](../configs/drone_train.yaml) is safe for `YOLO11n`
  at `imgsz=960`. For `teacher` (`YOLO11m`) or `student` (`YOLO11m -> YOLO11n`,
  which holds both models in VRAM), pass `--batch 4`.
- **University lab RTX 5070 (12 GB VRAM):** pass `--batch 16` for `baseline` and
  `--batch 8` (or `16` if VRAM permits) for `teacher` / `student`.

### Commands

1. **Dry compatibility & GPU check** (no training, no downloads):
   ```bash
   python scripts/train_vision.py --config configs/drone_train.yaml --mode baseline --check-only
   ```
2. **Phase 1 single-seed baseline pilot (RTX 4060):**
   ```bash
   python scripts/train_vision.py --config configs/drone_train.yaml \
     --mode baseline --seeds 0 --epochs 50 --batch 8 --name v1_open
   ```
3. **Final RQ2 3-seed baseline, teacher, and distilled student:**
   ```bash
   python scripts/train_vision.py --config configs/drone_train.yaml --mode baseline --seeds 0 1 2
   python scripts/train_vision.py --config configs/drone_train.yaml --mode teacher --seeds 0 --batch 4
   python scripts/train_vision.py --config configs/drone_train.yaml --mode student --seeds 0 1 2 \
     --batch 4 --teacher runs/vision_train/teacher_seed0/weights/best.pt
   ```
   Copy the chosen weights to `models/drone_student.pt` (configured in
   [configs/drone.yaml](../configs/drone.yaml)). If distillation does not improve
   held-out `mAP50-95`, report the negative result honestly and continue A/B
   experiments with the standard fine-tuned YOLO11n baseline.

4. **Quick qualitative replay test on any video or reference `.pt` weights:**
   ```bash
   python -m src.vision --source path/to/drone_video.mp4 \
     --config configs/drone.yaml --model path/to/best.pt --show
   ```

## 4. Separate Accuracy vs Deployment Evaluation (`scripts/eval_vision.py`)

Measures held-out test accuracy (`mAP50-95`, `mAP50`, `precision`, `recall`) and
laptop runtime deployment cost (`model_size_mb`, `mean_latency_ms`, `inference_fps`)
independently:

```bash
python scripts/eval_vision.py \
  --weights models/drone_student.pt \
  --data data/drone_vision/yolo/dataset.yaml \
  --split test --imgsz 960 --device auto
```
