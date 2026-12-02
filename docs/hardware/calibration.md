# Hardware Calibration Checklist (Technical Design v1.4.3)

All values in [configs/calibration.yaml](../../configs/calibration.yaml) begin
with `calibrated: false` as unverified placeholders. Complete every step below
on the native Ubuntu 24.04 laptop before running experiments, then update
`configs/calibration.yaml` and set `calibrated: true`.

## 1. ReSpeaker Mic Array v2.0 (Audio & Geometry)

1. Verify 6-channel 16 kHz raw firmware (re-flash with Seeed's Linux utility if
   needed): ch 0 = ASR processed, **ch 1–4 = raw MEMS microphones**, ch 5 = playback.
2. Run `python scripts/check_devices.py --only audio`, identify the ReSpeaker
   device index, and set `audio.audio_device_id` in
   [configs/system.yaml](../../configs/system.yaml). Confirm the A4Tech webcam
   microphone is NOT selected.
3. Physically tap/speak beside each individual capsule while recording all 6
   channels to verify the exact USB channel ordering of raw channels 1–4.
4. Measure the actual `(x forward, y right)` capsule center coordinates in metres
   (do NOT assume the 70 mm board diameter equals capsule spacing) and write them
   to `configs/calibration.yaml`.
5. Run `python scripts/calibrate_audio.py check-geometry` and verify the upper
   GCC-PHAT band (`2500 Hz`) stays strictly below the spatial aliasing limit
   $c / (2 d_{\max})$.
6. With the pan-tilt **stationary**, play a sound from known azimuths (`0°`,
   `+30°`, `-30°`, and at least two additional reference angles), record multi-channel
   WAVs, and run `python scripts/calibrate_audio.py estimate-wav ... --truth-azimuth ...`
   to measure `audio_sign`, `audio_offset_deg`, valid rate, and median error.
7. Measure the audio-video/encoder time offset using an LED flash + speaker
   click/clap recording.

## 2. A4Tech PK-925H Webcam (UVC, Exposure & FOV)

1. Identify the stable `/dev/v4l/by-id/...` device path and set `camera.device`
   in `configs/system.yaml`.
2. Run `v4l2-ctl --list-formats-ext` and `v4l2-ctl --list-ctrls` (or
   `python scripts/check_devices.py --only camera`) to verify real 1920×1080/30
   MJPEG delivery and check whether manual exposure and gain are supported.
3. Remember: PK-925H is a **rolling-shutter** fixed-focus (≥60 cm) USB 2.0
   webcam. If manual exposure works in Linux, test short daytime exposure to
   minimize motion blur during pan-tilt movement.
4. Place a target of known width/height at a measured perpendicular distance,
   measure its pixel span in a full 1920×1080 frame, and compute true HFOV/VFOV:
   ```bash
   python scripts/calibrate_camera.py fov \
     --object-size-m 0.50 --distance-m 2.0 --pixel-span 480 --frame-span 1920
   ```
   Update `camera.hfov_deg` and `camera.vfov_deg` in `configs/calibration.yaml`.
5. Measure capture-only FPS, full-frame `imgsz=960` (and optional `1280`)
   inference FPS, frame age, and target pixel size on stationary/permitted drone
   targets to tune `frame_stale_timeout_s` and `dwell_seconds`.

## 3. Waveshare ST3215 Pan-Tilt Servos

1. Connect **one servo at a time** to Bus Servo Adapter (A) and assign distinct
   IDs (`pan_id=1`, `tilt_id=2`) with `scripts/setup_servos.py set-id`.
2. Connect both servos on the bus, verify with `scripts/setup_servos.py scan`,
   physically center the camera carrier (0° forward, 0° level), and record
   `pan_zero_tick`, `tilt_zero_tick`, `pan_sign`, and `tilt_sign` (+ right / + up)
   in `configs/calibration.yaml`.
3. Verify mechanical limits, cable clearance, and power acceptance test per
   [wiring-and-power.md](wiring-and-power.md).
