# Control, Angle-Space Tracking, and Mode A/B Integration (v1.4.3)

This document describes the visual tracking, pan-tilt control, and Mode A/B
integration boundaries defined in Technical Design v1.4.3 Sections 3–6.

## Architecture Boundaries

- **Single serial bus owner:** Only `MotionController` (`src/control/centering.py`)
  writes commands to the `PanTilt` adapter (`WavesharePanTilt` in
  `src/control/waveshare_servo.py` or `SimulatedPanTilt` in `src/control/pantilt.py`).
  Audio, vision, and UI never write to the servo port.
- **No BoT-SORT / no `lap`:** Full-frame YOLO11 detection (`imgsz=960` default,
  no center 640×640 cropping) feeds `AngleSpaceTracker` (`src/vision/target.py`),
  which converts each detection center `(u, v)` + frame-time interpolated encoder
  angles `(pan_at_frame_deg, tilt_at_frame_deg)` + measured `HFOV/VFOV` into
  camera-motion-independent world angles `(target_bearing_deg, target_elevation_deg)`:
  ```text
  x_n = (u - W/2) / (W/2),   y_n = (H/2 - v) / (H/2)
  theta_img = atan(x_n * tan(HFOV / 2))
  target_bearing = wrap180(pan_at_frame + camera_sign * theta_img + camera_offset)
  ```
- **Encoder interpolation (`EncoderHistory`):** Interpolates pan/tilt encoder
  readings to `t_frame` so delayed YOLO results are never combined with current
  camera angles.

## Bearing-Space P Control & <= 1.5° Step Cap

In `MotionController`:
- **Slew (`slew`)** and **Tracking (`track_bearing`)** BOTH limit every 20 Hz
  position command to **`max_step_deg = 1.5°`** per tick and attach a bounded
  proportional speed (`min_command_speed_deg_s .. max_command_speed_deg_s`) for
  smooth motion and lower rolling-shutter motion blur.
- **Angle-space P tracking law (v1.4.3 Section 4):**
  ```text
  e_pan_norm = wrap180(target_bearing - pan_encoder_now) / (HFOV / 2)
  w_pan      = clip(pan_gain * e_pan_norm, -pan_track_speed, +pan_track_speed)
  pan_next   = pan_encoder_now + clip(w_pan * dt, -max_step_deg, +max_step_deg)
  ```
  `target_bearing` updates ONLY when a new valid camera frame arrives; references
  step from the current measured encoder angle (`pan_encoder_now`).
- **Telemetry safety checks (`check_servo_safety`):** Flags non-zero ST3215 status
  bytes, high motor-phase current, voltage out of range, or over-temperature as
  `servo_warning:` events. Note that ST3215 current is internal motor-phase
  feedback and does not replace external 12 V supply current metering.

## Mode A / Mode B State Machine (`src/integration/coordinator.py`)

```mermaid
stateDiagram-v2
    [*] --> IDLE
    IDLE --> LISTEN: start (Mode B)
    IDLE --> SLEW: start (Mode A)
    LISTEN --> SLEW: valid cue or listen_timeout (fallback)
    SLEW --> TRACK: 3 fresh detections during motion (brake)
    SLEW --> SEARCH: settled (<=3 deg for 200 ms)
    SEARCH --> SLEW: next uncovered stop or full-sector fallback
    SEARCH --> TRACK: 3 fresh detections confirmed
    SEARCH --> LOST: sector exhausted or 15 s timeout
    TRACK --> LOST: frame_stale_timeout (1.0 s) or target missing (1.0 s)
    LOST --> IDLE: manual restart (N / SPACE)
```

Key v1.4.3 rules:
- **Only Mode A (`VISION_ONLY`) and Mode B (`AUDIO_GUIDED`)** exist. Mode C and
  quality-based sector adaptation are removed.
- **Live vision during SLEW:** Detection and angle-space tracking stay active
  while slewing; 3 consecutive fresh detections interrupt motion and enter `TRACK`.
- **Motion-suppressed DOA:** `coordinator.is_moving_or_settling` is `True` during
  `HOMING`/`SLEW`, causing `AudioProcessor` to mark DOA windows invalid.
- **Stale frame vs missing target:** `frame_stale_timeout_s` (1.0 s default) stops
  at the last encoder angle when no new camera frame arrives; `loss_timeout` (1.0 s
  default) handles fresh camera frames in which the locked target disappears.
- **Fixed array base coordinates:** `pan_cue = wrap180(audio_sign * azimuth + audio_offset)`
  NEVER adds current camera pan; out-of-sector cues are rejected and logged rather
  than silently clamped.
- **Safe stop vs emergency stop:** `Q` / `SPACE` sends a soft stop only while USB
  serial is healthy. Emergency cutoff is always the physical 12 V power switch
  (see [hardware wiring and power](hardware/wiring-and-power.md)).
