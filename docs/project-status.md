# Project Status, Verified Baseline & Roadmap

- **Last updated:** 2026-12-20
- **Active branch:** `feature/windows-hardware` (safety tag `v0.2-v1-models` at `develop` commit `225b52e`)
- **Repository:** `git@github.com:TasanSerhat/acoustic-visual-target-tracking.git`

This document is the live engineering handoff record so work can resume cleanly on Native Windows 11 with zero context loss.

---

## 1. Team, Advisor & Scope

- **Project:** *Akustik Yön Kestirimi ve Görsel Algılama Tabanlı Drone Tespit ve Takip Sistemi* (Computer Engineering Capstone + TÜBİTAK 2209-A, Erzurum Teknik Üniversitesi).
- **Students:**
  - **Serhat Talha Taşan:** Vision, camera, drone testing, servo/pan-tilt integration, system integration.
  - **Mehmet Akif Çalışkan:** ReSpeaker Mic Array v2.0, audio recording & acoustic tests.
- **Advisor:** Dr. Öğr. Üyesi Latif Akçay.
- **Reference Docs:** [Technical Design v1.4.3](akustik_gorsel_takip_teknik_tasarim_v1_4_3.docx), [Research Design](research-design.md), [Training Guide](training.md), [Hardware Calibration](hardware/calibration.md), [Wiring & Power](hardware/wiring-and-power.md).

---

## 2. Agreed Engineering Decisions

1. **Working prototype first, formal research experiments second:** Build a reliable physical drone detection & tracking system before running RQ2 multi-seed distillation on the university lab RTX 5070 and RQ1 15-pair A/B experiments.
2. **Skip `person` bring-up workflow:** `configs/system.yaml` defaults to `active_profile: drone.yaml` (`models/drone_student.pt`). `configs/person.yaml` stays untouched only for CI's download-free smoke test.
3. **Move active hardware development from WSL2 Ubuntu to Native Windows 11 (Python 3.12):**
   - **Why not WSL2 + `usbipd-win`?** Forwarding 3 simultaneous latency-sensitive USB streams (A4Tech 1080p/30 MJPEG UVC + ReSpeaker 6-ch 16 kHz isochronous audio + CH343 1 Mbps serial) over USB-IP adds jitter/dropouts, breaks real-time GCC-PHAT timing, and complicates OpenCV GUI display.
   - **Verification gate on Windows 11 — PASSED (2026-12-20):** Both A4Tech PK-925H (`CAP_MSMF` 1080p high-FPS, measured `HFOV=59.83°` / `VFOV=36.50°`) and Seeed ReSpeaker Mic Array v2.0 (`Windows WASAPI` 6-ch 16 kHz, 4 independent raw MEMS channels verified via `check_devices.py --only audio`, tap-test ch1–ch4 layout & live `0°/+90°/-90°/180°` GCC-PHAT DOA verified, Windows Audio Enhancements disabled) passed on Native Windows 11. **Dual-boot / Native Ubuntu is no longer required.**
   - **Fallback & Docs:** Keep Linux/Ubuntu 24.04 compatibility and CI intact. Update Technical Design v1.4.3 runtime OS note after servo order & live sensor-fusion check. Leave WSL2 Ubuntu as a passive archive holding `data/raw/` (~3 GB).
4. **Student-level simplicity:** No Docker, databases, cloud, web dashboards, microservices, or extra MCUs (ESP32/STM32/RPi).

---

## 3. Completed Milestones & Verified Metrics

### 3.1 Codebase Migration to Technical Design v1.4.3 (`develop` @ `1e5aef2`)
- Full refactor from v1.2 to v1.4.3: 4-mic (6-pair) GCC-PHAT 2D LS DOA, single-channel 0.5 s Log-Mel `DroneAudioCNN`, full-frame YOLO11 (`imgsz=960`) + angle-space single-target tracker (no BoT-SORT / no `lap`), Waveshare ST3215 + Bus Servo Adapter (A) CH343 host driver, Mode A (`VISION_ONLY`) vs Mode B (`AUDIO_GUIDED`, fixed `h=15°`), bounded-queue session logger, A/B experiment runner & Wilcoxon/McNemar analysis (`scripts/analyze_ab.py`), and 120+ unit tests passing.

### 3.2 Audio Classifier v1.1 (`develop` @ `bac0706`, weight: `models/audio_cnn.pt`)
Built with `scripts/build_open_audio_dataset.py` and trained via `scripts/train_audio.py --config configs/audio_train.yaml`.

- **Dataset (`data/drone_audio/splits/manifest.csv` — `leakage_free: true`):**
  - **Total:** 1,443 WAV files · 523 independent sessions · 17,733 windows (`0.5 s` window, `0.25 s` hop, `16 kHz`).
  - **Splits:** `train` = 1,036 files (71.8%, 12,722 windows: 2,183 drone [17.2%] / 10,539 non-drone [82.8%]), `val` = 207 files (14.3%, 2,641 windows), `eval` = 200 files (13.9%, 2,370 windows).
  - **Extra untouched stress test:** 1,419 ESC-50 clips in `data/drone_audio/unseen_esc50_stress.csv`.
  - **Sources & licenses:**
    - `AlEmadi_DroneAudio` (Academic Research): 662 original Bebop/Mambo drone clips (10,000 duplicate ESC-50 slices & 670 `mixed_*` copies stripped).
    - `AlEmadi_IndoorNoise` (SpeechCommands CC-BY-4.0 / Academic): 64 ambient + 46 hard_negative.
    - `Svanstrom_Outdoor` (CC0-1.0): 30 drone + 30 ambient + 30 hard_negative (helicopter).
    - `ESC50` (CC-BY-NC-3.0, source-grouped): 249 ambient + 332 hard_negative across 50 classes.
  - **File balance:** 692 drone (48.0%) · 408 hard_negative (28.3%) · 343 ambient (23.8%).
- **Model & training:**
  - `f_min=120 Hz`, `f_max=7500 Hz`, 64 Mel bins, per-window unit-RMS + Log-Mel standardization (`normalize=True`), `DroneAudioCNN(freq_bins=4)` (`101.8 KB`), 30 epochs, Cosine LR, train-only `bg_mix_prob=0.5`, `pos_weight=neg/pos`.
- **Verified results (`threshold=0.70`):**
  - `val F1 = 0.9804` (Precision `0.990`, Recall `0.971`, Acc `99.3%`)
  - `eval raw F1 = 0.8986` (Precision `0.896`, Recall `0.901`, Acc `96.9%`)
  - `eval 3-window smoothed F1 = 0.9135` (Precision `0.944`, Recall `0.885`)
  - Svanström outdoor eval `F1 = 0.8200` (`0/234` FP on outdoor helicopter/background)
  - Unseen 500-clip / 9,500-window ESC-50 stress test FPR = **`1.31%`** (`98.69%` TN; top FP class: `vacuum_cleaner` 22.6%)
  - CPU inference latency: **`0.836 ms/window`**
  - Manual external tests (`scripts/test_audio_live.py`): external `Helicopter.wav` -> `0/244` FP (`max_prob=0.052`); external `DroneTest.wav` -> `max_prob=0.999`.

### 3.3 Vision Detector v1 Baseline (`develop` @ `225b52e`, weight: `models/drone_student.pt`)
Built with `scripts/build_open_vision_dataset.py` and trained via `scripts/train_vision.py --config configs/drone_train.yaml --mode baseline --seeds 0`.

- **Dataset (`data/drone_vision/yolo/manifest.csv` — `leakage_free: true`):**
  - **Total:** 8,962 images · 287 independent sessions.
  - **Splits:** `train` = 6,290 (70.2%: 5,346 drone [85.0%] + 944 hard_neg [15.0%]), `val` = 1,181 (13.2%: 973 drone + 208 hard_neg), `test` = 1,491 (16.6%: 1,299 drone + 192 hard_neg).
  - **Sources & licenses:**
    - `Svanstrom_VideoV` (CC0-1.0): all 285 visible videos decoded -> 2,932 drone frames (114 videos) + 1,344 hard negatives (171 videos: 480 helicopter, 472 airplane, 392 bird).
    - `pathikg/drone-detection-dataset` / Maciullo (MIT): 4,686 drone frames from `train-00000`, `train-00004`, and `test-00000` shards (box widths 16–639 px, covers near & mid-range views).
  - **Overall balance:** 7,618 drone (85.0%) · 1,344 hard_negative (15.0%).
- **Model & training:**
  - `YOLO11n`, single class `drone`, `imgsz=960`, `batch=8`, `amp=True`, `40 epochs`, `seed=0`, RTX 4060 Laptop (`2.98 GB` VRAM, ~65 min).
- **Verified results:**
  - `val`: `mAP50 = 0.896`, `mAP50-95 = 0.541` (P `0.863`, R `0.885`)
  - Held-out `test`: `mAP50 = 0.797`, `mAP50-95 = 0.349` (P `0.838`, R `0.764`)
  - Weight size: **`5.26 MB`** (`models/drone_student.pt`)
  - RTX 4060 1080p→960 latency: **`10.37 ms`** (`p95 = 12.44 ms`, **`96.4 FPS`**)
  - Video tracking (`AngleSpaceTracker`, `conf=0.35`, `lock_frames=3`): unseen Svanström videos `99.4%` locked (`83–108 FPS`); external 1080p drone test video `243/245` (`99.2%`) locked (`85.8 FPS`).

---

## 4. Physical Hardware Status (as of 2026-12-13)

| Component | Status | Owner / Location | Notes |
| --- | --- | --- | --- |
| **A4Tech PK-925H Webcam** | Verified on Windows 11 | Serhat | Verified `1920x1080` high-FPS via `CAP_MSMF` (`CAP_DSHOW` fell back to 2–5 FPS `YUY2`); measured `HFOV=59.83°`, `VFOV=36.50°` (diagonal `67.1°`); live v1 `drone_student.pt` test on real drone achieved `92.9%` detection / `90.6%` lock (`15.4 ms` mean inference on RTX 4060) |
| **Budget Test Micro-Drone** | Arrived (unstable flight) | Serhat | Drifts / crashes in free flight; needs trim/gyro calibration. Use safe tethered / mounted / hand-held proxy setup for calibration & dataset recording to avoid breaking it |
| **Seeed ReSpeaker Mic Array v2.0** | Verified on Windows 11 | Serhat / Mehmet Akif | Factory 6-ch 16 kHz raw firmware verified on `Windows WASAPI` (`audio_device_id: "ReSpeaker 4 Mic Array"`, `check_devices.py --only audio` PASS, 4 independent raw channels, Audio Enhancements off). Physical tap-test (`USB=back / XMOS=front`): `ch1=front-right, ch2=front-left, ch3=back-left, ch4=back-right` (`45.7 mm` square, aliasing `2653.6 Hz`). Live DOA `0° / +90° / -90° / 180°` & real drone `drone_prob ≈ 1.0` verified |
| **2× Waveshare ST3215 + Driver Card** | Ordering in progress | Pending | Ordering `2× ST3215 (12 V)` + USB-direct Waveshare Bus Servo driver (`Adapter (A)` or `Driver HAT (A)`) + regulated 12 V 5 A supply + physical cutoff switch + 5 A inline fuse + school 3D-printed pan-tilt bracket |
| **Calibration (`configs/calibration.yaml`)** | `calibrated: false` (partial) | In progress | Camera `HFOV=59.83°` / `VFOV=36.50°` and ReSpeaker ch1–ch4 geometry/DOA signs verified; final servo zeros & camera-mic mount offset pending pan-tilt assembly |

---

## 5. Short-, Mid-, and Long-Term Roadmap

### Phase 1 — Native Windows 11 Bring-Up & Live Sensor Verification (DONE — 2026-12-20)
1. ~~Clone repo on Native Windows 11, checkout `feature/windows-hardware`, create `.venv` (Python 3.12 + CUDA PyTorch + `requirements.txt`), copy trained weights (`models/audio_cnn.pt` and `models/drone_student.pt`) from WSL2.~~ **DONE** (2026-12-13).
2. ~~Run `python scripts/project.py preflight` and `python scripts/project.py test` on Windows 11 to verify RTX 4060 CUDA + all unit tests.~~ **DONE** (`122/122` PASS after disabling Windows Smart App Control).
3. ~~Plug in **A4Tech PK-925H**: verify 1080p high-FPS capture (`CAP_MSMF`), measure actual HFOV/VFOV (`59.83° / 36.50°`), and test live detection on our real drone using `models/drone_student.pt`.~~ **DONE** (`92.9%` det / `90.6%` lock).
4. ~~Plug in **ReSpeaker Mic Array v2.0**: verify 6-ch 16 kHz Windows WASAPI with 4 independent raw channels (`check_devices.py --only audio` PASS), verify ch1–ch4 tap-test geometry & live `0°/+90°/-90°/180°` GCC-PHAT DOA + real drone `AudioCNN` v1.~~ **DONE** (2026-12-20).
5. **NEXT (Pre-servo integration check & merge):** Run combined real A4Tech + real ReSpeaker + real drone live integration test (`python -m src.main --config configs/system.yaml --mode AUDIO_GUIDED --sim-servos`), then merge `feature/windows-hardware` into `develop` / `main`.

### Phase 2 — Own-Hardware Domain Fine-Tuning (v2 Models — NEXT)
1. Record short real-world sessions with A4Tech PK-925H + our real drone (multiple distances, backgrounds, indoor/outdoor lighting) and 15–20% hard-negative room/sky/background frames; fine-tune `YOLO11n` into **v2**.
2. Record real ReSpeaker raw audio sessions of our drone + room/outdoor ambient + hard negatives (speech, fan, clapping, servo noise once available); fine-tune `DroneAudioCNN` into **v2**.

### Phase 3 — Pan-Tilt Mechanical & Control Integration
1. Order & assemble 2× Waveshare ST3215 + Bus Servo Adapter (A) + regulated 12 V 5 A supply + cutoff switch + inline fuse + 3D bracket.
2. Run `scripts/check_devices.py --only servos`, assign IDs (`pan=1`, `tilt=2`), set mechanical zeros & soft limits, and complete the loaded power/thermal acceptance test (`docs/hardware/wiring-and-power.md`).
3. Calibrate camera/mic-to-pan-tilt signs & offsets (`configs/calibration.yaml`, set `calibrated: true`).
4. Verify **Mode A (`VISION_ONLY`)** visual tracking end-to-end, then **Mode B (`AUDIO_GUIDED`)** acoustic cueing + fixed `h=15°` local search + visual lock.

### Phase 4 — Research Experiments & Final Deliverables (RQ2 & RQ1)
1. **RQ2 (University Lab RTX 5070):** Run 3-seed `YOLO11n` baseline vs `YOLO11m` teacher vs `YOLO11m -> YOLO11n` feature-level distilled student on frozen v2 dataset splits (`scripts/train_vision.py`, `scripts/eval_vision.py`).
2. **RQ1 (Paired Mode A vs Mode B):** Freeze protocol (`--freeze`) and execute matched 15-pair trials (`trials.csv`) + statistical analysis (`scripts/analyze_ab.py` — Wilcoxon signed-rank & McNemar tests).
3. Finalize capstone thesis report and TÜBİTAK 2209-A progress/final deliverables (in parallel with awaiting 2209-A evaluation outcome).

---

## 6. Windows 11 Quick-Start Reference

```powershell
# 1. Clone repo & checkout Windows hardware branch
mkdir C:\projects -Force
cd C:\projects
git clone git@github.com:TasanSerhat/acoustic-visual-target-tracking.git
cd acoustic-visual-target-tracking
git checkout feature/windows-hardware

# 2. Create Python 3.12 virtual environment
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip

# 3. Install CUDA-enabled PyTorch FIRST (default PyPI wheel on Windows is CPU-only!)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt

# 4. Copy trained v1 weights from WSL2 (not stored in Git)
mkdir models -Force
Copy-Item \\wsl.localhost\Ubuntu-24.04\home\serhat\projects\acoustic-visual-target-tracking\models\audio_cnn.pt .\models\
Copy-Item \\wsl.localhost\Ubuntu-24.04\home\serhat\projects\acoustic-visual-target-tracking\models\drone_student.pt .\models\

# 5. Verify CUDA + all unit tests + camera
python scripts/project.py preflight
python scripts/project.py test
python scripts/check_devices.py --only camera
```
