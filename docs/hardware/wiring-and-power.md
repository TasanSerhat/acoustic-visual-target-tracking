# Hardware Wiring, Power, and Servo Safety (Technical Design v1.4.3)

## Physical Connections

| From | Cable / Interface | To & Notes |
| --- | --- | --- |
| Seeed ReSpeaker Mic Array v2.0 | Micro-USB → USB-A | Laptop USB; UAC 1.0, 6-ch / 16 kHz raw firmware (raw ch 1–4 used). Mount on fixed, vibration-isolated base 20–30 cm away from pan-tilt. Do not cover mic holes. |
| A4Tech PK-925H Webcam | USB-A 2.0 → Laptop | 1920×1080/30 fps UVC MJPEG. Route flexible cable with slack loop and strain relief on the moving carrier; never pull or snag during pan/tilt travel. |
| Laptop → Bus Servo Adapter (A) | USB-C data → Laptop USB | CH343 USB-serial bridge. Servo motor power does NOT come from USB. |
| Bus Servo Adapter (A) → Servos | 3-pin serial bus (D/V/G) | 2 × Waveshare ST3215 (pan + tilt) daisy-chained with distinct IDs (`pan_id=1`, `tilt_id=2`). |
| Regulated 12 V 5 A DC Adapter | DC barrel → **Physical cutoff switch + inline fuse** → Adapter (A) | Dedicated servo power rail only. Verify 12 V polarity before powering on. Laptop and sensors stay unaffected when switch is opened. |
| Laptop | Own AC adapter | Runs all audio, vision, tracking, control, UI, and logging locally. No battery, Raspberry Pi, Jetson, or ESP32. |

## Critical Servo Power & Safety Rules

1. **Adapter (A) 5 A limit is NOT an active current limiter:** Waveshare Bus
   Servo Adapter (A) (SKU 25514) passes external DC power straight to the servo
   bus with no regulation and no automatic 5 A trip. Each 12 V ST3215 has a
   rated stall current of **2.7 A**, so simultaneous stall on both axes (5.4 A)
   can exceed the 5 A board rating!
2. **No independent USB-disconnect watchdog:** Adapter (A) has no MCU firmware
   watchdog. If USB serial disconnects or Python crashes, a software `stop()`
   command cannot be guaranteed to reach the servos.
3. **Physical emergency cutoff:** Keep an accessible DC-rated physical power
   cutoff switch and inline fuse on the positive 12 V servo rail. Emergency stop
   is ALWAYS opening the physical switch; `Q` / `SPACE` in the UI is soft stop
   over healthy USB only.
4. **Incremental <= 1.5° commands & limits:** Both `SLEW` and `TRACK` limit
   every 20 Hz command step to at most `1.5°`, combined with software limits
   (`pan: [-80°, +80°]`, `tilt: [-20°, +35°]`) and physical mechanical stops.
   Continuous rotation mode remains disabled.

## Mandatory Power Acceptance Test (Before Any Autonomous Run)

1. Assign unique IDs one servo at a time (`scripts/setup_servos.py set-id`) and
   verify both respond (`scripts/setup_servos.py scan`).
2. Mount the actual A4Tech PK-925H camera and 3D-printed balanced carrier.
3. Connect a current-metered 12 V laboratory bench supply (with physical switch
   in reach) and run `scripts/setup_servos.py acceptance-test` at low speed:
   first pan only, then tilt only, then both axes together.
4. Log per-servo ST3215 telemetry (`current_mA`, `voltage_V`, `temp_C`,
   `load_pct`, `status`) AND record total supply current from the bench supply
   meter (ST3215 internal current is motor-phase feedback, not total rail current).
5. Test USB disconnect behavior at low speed with one hand on the physical
   cutoff switch. Do not approve the power setup if current spikes, voltage sags,
   cable binding, or thermal/status warnings occur.
