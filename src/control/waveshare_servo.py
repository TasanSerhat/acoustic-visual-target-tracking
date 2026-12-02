"""Waveshare ST3215 serial bus servo driver via Bus Servo Adapter (A) (CH343 USB-serial).

Technical Design v1.4.3 Sections 4 & 6:
  - Direct Laptop -> USB-C (CH343) -> Bus Servo Adapter (A) -> 2x ST3215 3-pin bus.
  - No ESP32/STM32 intermediate controller and no custom MCU firmware.
  - Adapter (A) is a passive USB-serial/bus interface: it does NOT provide an
    independent USB-disconnect watchdog or an active 5 A current limiter.
  - Software stop() only works while USB-serial is healthy; emergency cutoff is
    the physical 12 V power switch + inline fuse.

Uses Waveshare's official `scservo_sdk` when installed on PYTHONPATH, otherwise
falls back to direct `pyserial` STS3215 half-duplex packet framing. Register
scaling (current/voltage/load/speed/acc) MUST be verified during initial unloaded
hardware bring-up against official Waveshare ST3215 documentation.
"""

from dataclasses import dataclass
from time import monotonic

from .config import ControlConfig, clip
from .pantilt import JointState, PanTiltTarget, ServoAxisState

# Standard Waveshare/Feetech STS3215 serial bus protocol constants.
STS_HEADER = b"\xff\xff"
INST_PING = 0x01
INST_READ = 0x02
INST_WRITE = 0x03

ADDR_ID = 0x05
ADDR_TORQUE_ENABLE = 0x28
ADDR_ACC = 0x29
ADDR_GOAL_POSITION = 0x2A
ADDR_PRESENT_POSITION = 0x38  # 15-byte telemetry block: 0x38..0x46
TELEMETRY_BLOCK_LEN = 15
TICKS_PER_REV = 4096.0
DEG_PER_TICK = 360.0 / TICKS_PER_REV
TICKS_PER_DEG = TICKS_PER_REV / 360.0


@dataclass(frozen=True)
class WaveshareServoConfig:
    port: str = "/dev/serial/by-id/usb-1a86_USB_Single_Serial-if00"
    baudrate: int = 1000000
    pan_id: int = 1
    tilt_id: int = 2
    pan_zero_tick: int = 2048
    tilt_zero_tick: int = 2048
    pan_sign: int = 1
    tilt_sign: int = 1
    acceleration: int = 20
    telemetry_hz: float = 2.0
    timeout_s: float = 0.05

    def __post_init__(self) -> None:
        if not isinstance(self.port, str) or not self.port.strip():
            raise ValueError("Serial port path must be nonempty")
        if self.pan_id == self.tilt_id or not (0 <= self.pan_id <= 253 and 0 <= self.tilt_id <= 253):
            raise ValueError("pan_id and tilt_id must be distinct servo IDs in [0, 253]")
        if self.pan_sign not in (-1, 1) or self.tilt_sign not in (-1, 1):
            raise ValueError("pan_sign and tilt_sign must be -1 or +1")
        if not (0 <= self.pan_zero_tick < 4096 and 0 <= self.tilt_zero_tick < 4096):
            raise ValueError("Zero ticks must lie in [0, 4095]")
        if self.baudrate <= 0 or self.telemetry_hz <= 0 or self.timeout_s <= 0:
            raise ValueError("baudrate, telemetry_hz and timeout_s must be positive")


def sts_checksum(body: bytes) -> int:
    """STS/SCS protocol checksum: bitwise NOT of the low byte of sum(ID..PARAMS)."""
    return (~sum(body)) & 0xFF


def build_packet(servo_id: int, instruction: int, params: bytes = b"") -> bytes:
    if not 0 <= servo_id <= 254:
        raise ValueError("servo_id must be in [0, 254]")
    length = len(params) + 2
    body = bytes([servo_id, length, instruction]) + params
    return STS_HEADER + body + bytes([sts_checksum(body)])


def build_ping_packet(servo_id: int) -> bytes:
    return build_packet(servo_id, INST_PING)


def build_read_packet(servo_id: int, address: int, read_len: int) -> bytes:
    return build_packet(servo_id, INST_READ, bytes([address & 0xFF, read_len & 0xFF]))


def build_write_position_packet(
    servo_id: int,
    position_tick: int,
    speed_ticks_s: int = 300,
    acc: int = 20,
) -> bytes:
    """Write ACC (0x29), GOAL_POSITION (0x2A-2B), GOAL_TIME (0x2C-2D = 0), GOAL_SPEED (0x2E-2F)."""
    pos = max(0, min(4095, int(round(position_tick))))
    spd = max(0, min(4095, int(round(speed_ticks_s))))
    acc_byte = max(0, min(254, int(acc)))
    params = bytes([
        ADDR_ACC,
        acc_byte,
        pos & 0xFF, (pos >> 8) & 0xFF,
        0x00, 0x00,
        spd & 0xFF, (spd >> 8) & 0xFF,
    ])
    return build_packet(servo_id, INST_WRITE, params)


def angle_to_tick(angle_deg: float, zero_tick: int, sign: int) -> int:
    tick = int(round(zero_tick + sign * angle_deg * TICKS_PER_DEG))
    return max(0, min(4095, tick))


def tick_to_angle(tick: int, zero_tick: int, sign: int) -> float:
    return float(sign * (tick - zero_tick) * DEG_PER_TICK)


def parse_status_packet(raw: bytes, expected_id: int) -> tuple[int, bytes]:
    """Validate an STS status reply and return (error_status_byte, params)."""
    if len(raw) < 6 or raw[:2] != STS_HEADER:
        raise OSError(f"Malformed STS status header for servo {expected_id}")
    servo_id, length, status = raw[2], raw[3], raw[4]
    if servo_id != expected_id:
        raise OSError(f"Unexpected servo ID {servo_id}; expected {expected_id}")
    expected_total = length + 4
    if len(raw) < expected_total:
        raise OSError(f"Truncated STS status packet for servo {expected_id}")
    body = raw[2:expected_total - 1]
    if sts_checksum(body) != raw[expected_total - 1]:
        raise OSError(f"STS checksum mismatch for servo {expected_id}")
    return status, raw[5:expected_total - 1]


def parse_telemetry_block(
    params: bytes,
    *,
    status_byte: int,
    zero_tick: int,
    sign: int,
) -> ServoAxisState:
    """Decode the 15-byte STS3215 telemetry block starting at 0x38 (PRESENT_POSITION).

    Register map (verify on physical bring-up):
      0..1 (0x38): Present Position (uint16 LE, 0..4095)
      2..3 (0x3A): Present Speed (sign-magnitude bit 15)
      4..5 (0x3C): Present Load (sign-magnitude bit 10, 0.1% units -> /10)
      6    (0x3E): Present Voltage (0.1 V units)
      7    (0x3F): Present Temperature (1 C units)
      8..9 (0x40..41): Async flag / status
      10   (0x42): Moving flag (0/1)
      13..14 (0x45): Present Current (uint16 LE, 6.5 mA/unit on STS3215)
    """
    if len(params) < TELEMETRY_BLOCK_LEN:
        raise OSError(f"Expected {TELEMETRY_BLOCK_LEN} telemetry bytes, got {len(params)}")
    pos_tick = params[0] | (params[1] << 8)
    raw_load = params[4] | (params[5] << 8)
    load_mag = raw_load & 0x03FF
    load_sign = -1.0 if (raw_load & 0x0400) else 1.0
    load_pct = load_sign * (load_mag / 10.0)
    voltage_v = params[6] * 0.1
    temp_c = float(params[7])
    moving = bool(params[10])
    raw_current = params[13] | (params[14] << 8)
    current_ma = raw_current * 6.5
    return ServoAxisState(
        angle_deg=tick_to_angle(pos_tick, zero_tick, sign),
        current_mA=float(current_ma),
        voltage_V=float(voltage_v),
        temp_C=temp_c,
        load_pct=float(load_pct),
        status=int(status_byte),
        moving=moving,
    )


class WavesharePanTilt:
    """Host USB-serial adapter for two Waveshare ST3215 servos over Bus Servo Adapter (A)."""

    def __init__(self, servo_config: WaveshareServoConfig, control_config: ControlConfig) -> None:
        self.servo_config = servo_config
        self.control_config = control_config
        self._serial = None
        self._last_telemetry_t = -1e9
        self._cached_pan_telemetry: ServoAxisState | None = None
        self._cached_tilt_telemetry: ServoAxisState | None = None

    def open(self) -> None:
        if self._serial is not None:
            return
        import serial

        self._serial = serial.Serial(
            port=self.servo_config.port,
            baudrate=self.servo_config.baudrate,
            timeout=self.servo_config.timeout_s,
            write_timeout=self.servo_config.timeout_s,
        )

    def close(self) -> None:
        if self._serial is not None:
            try:
                self._serial.close()
            finally:
                self._serial = None

    def _transact(self, packet: bytes, expected_id: int, expected_param_len: int) -> tuple[int, bytes]:
        if self._serial is None or not self._serial.is_open:
            raise OSError("Waveshare serial bus is not open")
        self._serial.reset_input_buffer()
        self._serial.write(packet)
        self._serial.flush()
        raw = self._serial.read(6 + expected_param_len)
        return parse_status_packet(raw, expected_id)

    def ping_servo(self, servo_id: int) -> bool:
        try:
            self._transact(build_ping_packet(servo_id), servo_id, 0)
            return True
        except OSError:
            return False

    def ping(self) -> dict[str, bool]:
        """Individually ping pan and tilt ST3215 IDs on the shared bus."""
        return {
            "pan": self.ping_servo(self.servo_config.pan_id),
            "tilt": self.ping_servo(self.servo_config.tilt_id),
        }

    def read_axis(self, servo_id: int, *, zero_tick: int, sign: int, full_telemetry: bool = True) -> ServoAxisState:
        if full_telemetry:
            status, params = self._transact(
                build_read_packet(servo_id, ADDR_PRESENT_POSITION, TELEMETRY_BLOCK_LEN),
                servo_id,
                TELEMETRY_BLOCK_LEN,
            )
            return parse_telemetry_block(params, status_byte=status, zero_tick=zero_tick, sign=sign)
        status, params = self._transact(
            build_read_packet(servo_id, ADDR_PRESENT_POSITION, 2),
            servo_id,
            2,
        )
        pos_tick = params[0] | (params[1] << 8)
        return ServoAxisState(angle_deg=tick_to_angle(pos_tick, zero_tick, sign), status=status)

    def set_position(
        self,
        servo_id: int,
        angle_deg: float,
        *,
        zero_tick: int,
        sign: int,
        limits: tuple[float, float],
        speed_deg_s: float = 30.0,
        acc: int | None = None,
    ) -> None:
        if not limits[0] <= angle_deg <= limits[1]:
            raise ValueError(f"Servo {servo_id} target {angle_deg:.2f} deg outside software limits {limits}")
        tick = angle_to_tick(angle_deg, zero_tick, sign)
        speed_ticks_s = max(1, int(round(abs(speed_deg_s) * TICKS_PER_DEG)))
        packet = build_write_position_packet(
            servo_id,
            tick,
            speed_ticks_s=speed_ticks_s,
            acc=self.servo_config.acceleration if acc is None else acc,
        )
        self._transact(packet, servo_id, 0)

    def set_angles(self, target: PanTiltTarget) -> None:
        cfg = self.servo_config
        ctrl = self.control_config
        pan_spd = ctrl.slew_speed if target.pan_speed_deg_s is None else target.pan_speed_deg_s
        tilt_spd = ctrl.slew_speed if target.tilt_speed_deg_s is None else target.tilt_speed_deg_s
        self.set_position(
            cfg.pan_id, target.pan_deg, zero_tick=cfg.pan_zero_tick,
            sign=cfg.pan_sign, limits=ctrl.pan_limits, speed_deg_s=pan_spd,
        )
        self.set_position(
            cfg.tilt_id, target.tilt_deg, zero_tick=cfg.tilt_zero_tick,
            sign=cfg.tilt_sign, limits=ctrl.tilt_limits, speed_deg_s=tilt_spd,
        )

    def read_state(self, now: float | None = None) -> JointState:
        """Read current encoder angles; poll full health telemetry at configured telemetry_hz."""
        cfg = self.servo_config
        poll_t = monotonic() if now is None else float(now)
        need_full = (poll_t - self._last_telemetry_t) >= (1.0 / cfg.telemetry_hz) - 1e-6
        try:
            pan = self.read_axis(cfg.pan_id, zero_tick=cfg.pan_zero_tick, sign=cfg.pan_sign, full_telemetry=need_full)
            tilt = self.read_axis(cfg.tilt_id, zero_tick=cfg.tilt_zero_tick, sign=cfg.tilt_sign, full_telemetry=need_full)
            measured_t = monotonic() if now is None else float(now)
            if need_full:
                self._cached_pan_telemetry = pan
                self._cached_tilt_telemetry = tilt
                self._last_telemetry_t = measured_t
            else:
                if self._cached_pan_telemetry is not None:
                    pan = ServoAxisState(
                        angle_deg=pan.angle_deg,
                        current_mA=self._cached_pan_telemetry.current_mA,
                        voltage_V=self._cached_pan_telemetry.voltage_V,
                        temp_C=self._cached_pan_telemetry.temp_C,
                        load_pct=self._cached_pan_telemetry.load_pct,
                        status=pan.status,
                        moving=self._cached_pan_telemetry.moving,
                    )
                if self._cached_tilt_telemetry is not None:
                    tilt = ServoAxisState(
                        angle_deg=tilt.angle_deg,
                        current_mA=self._cached_tilt_telemetry.current_mA,
                        voltage_V=self._cached_tilt_telemetry.voltage_V,
                        temp_C=self._cached_tilt_telemetry.temp_C,
                        load_pct=self._cached_tilt_telemetry.load_pct,
                        status=tilt.status,
                        moving=self._cached_tilt_telemetry.moving,
                    )
            return JointState(t=measured_t, pan=pan, tilt=tilt, connected=True)
        except OSError:
            return JointState(
                t=poll_t,
                pan=ServoAxisState(angle_deg=float("nan")),
                tilt=ServoAxisState(angle_deg=float("nan")),
                connected=False,
            )

    def stop(self, now: float) -> None:
        """Hold current measured encoder positions over healthy USB serial.

        Raises OSError if the bus cannot be read or written; callers must NOT treat
        a failed software stop as safe — use the physical 12 V cutoff switch.
        """
        cfg = self.servo_config
        ctrl = self.control_config
        pan = self.read_axis(cfg.pan_id, zero_tick=cfg.pan_zero_tick, sign=cfg.pan_sign, full_telemetry=False)
        tilt = self.read_axis(cfg.tilt_id, zero_tick=cfg.tilt_zero_tick, sign=cfg.tilt_sign, full_telemetry=False)
        pan_hold = clip(pan.angle_deg, ctrl.pan_limits)
        tilt_hold = clip(tilt.angle_deg, ctrl.tilt_limits)
        self.set_position(
            cfg.pan_id, pan_hold, zero_tick=cfg.pan_zero_tick,
            sign=cfg.pan_sign, limits=ctrl.pan_limits, speed_deg_s=ctrl.min_command_speed_deg_s,
        )
        self.set_position(
            cfg.tilt_id, tilt_hold, zero_tick=cfg.tilt_zero_tick,
            sign=cfg.tilt_sign, limits=ctrl.tilt_limits, speed_deg_s=ctrl.min_command_speed_deg_s,
        )

    def __enter__(self) -> "WavesharePanTilt":
        self.open()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()
