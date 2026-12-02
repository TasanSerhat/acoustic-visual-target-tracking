# Waveshare ST3215 Serial Bus Protocol Notes (v1.4.3)

## Host Architecture

- **Path:** Laptop Python 3.12 (`pyserial` / Waveshare STServo Python SDK) →
  CH343 USB-C serial → **Waveshare Bus Servo Adapter (A)** → 3-pin half-duplex
  TTL serial bus → `2 × ST3215` (IDs `1` and `2`).
- **Removed legacy architecture:** There is NO ESP32 intermediate controller and
  NO JSON-over-115200 serial protocol.
- **Adapter (A) behavior:** Adapter (A) is a passive USB-serial/TTL bus bridge.
  Device checks (`scripts/check_devices.py`) open the serial port and ping each
  ST3215 servo ID directly on the bus rather than querying Adapter (A).

## Driver Interface (`src/control/waveshare_servo.py`)

`WavesharePanTilt` implements the `PanTilt` protocol (`set_angles`, `read_state`,
`stop`, `ping`) plus `set_position` and `read_axis`:

- **Position conversion:** 4096 encoder ticks per 360° (`11.3778 ticks/deg`).
- **Command write:** Writes `ACC` (`0x29`), `GOAL_POSITION` (`0x2A–0x2B`),
  `GOAL_TIME` (`0x2C–0x2D = 0`), and `GOAL_SPEED` (`0x2E–0x2F`) in a single
  atomic STS write instruction (`0x03`), bounded by software limits and `<= 1.5°`
  steps enforced in `MotionController`.
- **Telemetry read:** Reads the 15-byte STS3215 feedback block starting at
  `0x38` (`PRESENT_POSITION`, `PRESENT_SPEED`, `PRESENT_LOAD`, `PRESENT_VOLTAGE`,
  `PRESENT_TEMPERATURE`, `MOVING`, `PRESENT_CURRENT`) into `ServoAxisState`.
  Position is polled every tick; full health telemetry is polled at
  `servo.telemetry_hz` (1–2 Hz default).
- **Physical bring-up verification required:** Confirm exact baudrate
  (1,000,000 bps factory default), register addresses, speed/acceleration units,
  and current scaling (`6.5 mA/unit`) against the physical ST3215 units and
  Waveshare's Python SDK example before loaded operation.
