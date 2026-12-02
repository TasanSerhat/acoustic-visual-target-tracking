"""Pan-tilt/control, bearing P control, encoder interpolation, and ST3215 packet tests (v1.4.3)."""

from dataclasses import replace
import unittest

from src.control.centering import MotionController, check_servo_safety, normalized_error
from src.control.config import ControlConfig
from src.control.pantilt import EncoderHistory, JointState, PanTiltTarget, ServoAxisState, SimulatedPanTilt
from src.control.waveshare_servo import (
    WaveshareServoConfig,
    angle_to_tick,
    build_ping_packet,
    build_write_position_packet,
    parse_status_packet,
    parse_telemetry_block,
    sts_checksum,
    tick_to_angle,
)
from src.integration.config import IntegrationConfig, SimulationConfig, SimulationProfile, load_config
from src.integration.search import next_scan_position, scan_positions, view_covered
from src.vision.target import TargetObservation


def observation(ex=0.0, ey=0.0):
    cx, cy = 320 * (1 + ex), 240 * (1 - ey)
    return TargetObservation(1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1, (cx - 10, cy - 10, cx + 10, cy + 10), 0.9, True)


def motor(config=None, **kwargs):
    return SimulatedPanTilt(config or ControlConfig(), speed_deg_s=60.0, watchdog_seconds=0.5, **kwargs)


class SimulatedMotorAndTelemetryTests(unittest.TestCase):
    def test_slew_is_time_based_bounded_and_populates_axis_telemetry(self):
        device = motor()
        device.set_angles(PanTiltTarget(0.0, 45.0, -10.0, "slew"))
        state0 = device.read_state(0.0)
        self.assertEqual(state0.pan_deg, 0.0)
        self.assertEqual(state0.pan.voltage_V, 12.0)
        self.assertEqual(device.ping(), {"pan": True, "tilt": True})
        state = device.read_state(0.1)
        self.assertAlmostEqual(state.pan_deg, 6.0)
        self.assertAlmostEqual(state.tilt_deg, -6.0)

    def test_stop_disconnect_and_stall_behavior(self):
        device = motor()
        device.set_angles(PanTiltTarget(0.0, 70.0, 20.0, "slew"))
        device.stop(0.1)
        held = device.read_state(0.1)
        self.assertEqual(device.read_state(2.0).pan_deg, held.pan_deg)
        device.connected = False
        with self.assertRaises(OSError):
            device.stop(2.1)
        self.assertFalse(device.read_state(2.2).connected)

    def test_servo_safety_checker_flags_high_current_voltage_temp_and_status(self):
        cfg = ControlConfig()
        bad = JointState(
            t=1.0,
            pan=ServoAxisState(angle_deg=0.0, current_mA=2600.0, voltage_V=9.5, temp_C=68.0, status=4),
            tilt=ServoAxisState(angle_deg=0.0, current_mA=150.0, voltage_V=12.0, temp_C=30.0, status=0),
            connected=True,
        )
        warnings = check_servo_safety(bad, cfg)
        self.assertTrue(any("pan_high_current" in w for w in warnings))
        self.assertTrue(any("pan_voltage_out_of_range" in w for w in warnings))
        self.assertTrue(any("pan_overtemp" in w for w in warnings))
        self.assertTrue(any("pan_status_error" in w for w in warnings))

    def test_encoder_history_interpolates_frame_time_pose(self):
        hist = EncoderHistory()
        hist.record(JointState.from_angles(1.0, 10.0, 0.0))
        hist.record(JointState.from_angles(1.1, 20.0, 4.0))
        pan, tilt = hist.interpolate(1.05)
        self.assertAlmostEqual(pan, 15.0, places=6)
        self.assertAlmostEqual(tilt, 2.0, places=6)
        self.assertIsNone(hist.interpolate(5.0))


class BearingControlTests(unittest.TestCase):
    def setUp(self):
        self.config = ControlConfig()
        self.device = motor(self.config)
        self.control = MotionController(self.device, self.config)

    def test_right_up_sign_and_frame_dimensions(self):
        ex, ey = normalized_error(observation(0.5, -0.25), (640, 480))
        self.assertAlmostEqual(ex, 0.5)
        self.assertAlmostEqual(ey, -0.25)

    def test_bearing_p_control_steps_from_current_encoder_and_respects_1_5_deg_cap(self):
        # HFOV=40 -> half=20 deg; target bearing +10 deg -> e_pan = +0.5 -> w_pan = +10 deg/s
        self.control.track_bearing(0.0, self.device.read_state(0.0), 10.0, -5.0, hfov_deg=40.0, vfov_deg=25.0)
        cmd = self.control.track_bearing(0.1, self.device.read_state(0.1), 10.0, -5.0, hfov_deg=40.0, vfov_deg=25.0)
        self.assertAlmostEqual(cmd.pan_deg, 1.0, places=5)
        self.assertAlmostEqual(cmd.tilt_deg, -0.6, places=5)
        self.assertLessEqual(abs(cmd.pan_deg - 0.0), self.config.max_step_deg + 1e-9)
        self.assertIsNotNone(cmd.pan_speed_deg_s)

    def test_slew_strictly_caps_each_command_step_to_max_step_deg(self):
        self.control.slew(0.0, self.device.read_state(0.0), (60.0, 20.0))
        # Large dt (0.2s * 30 deg/s = 6 deg) must still be capped at max_step_deg=1.5 deg!
        cmd = self.control.slew(0.2, self.device.read_state(0.2), (60.0, 20.0))
        self.assertAlmostEqual(cmd.pan_deg, 1.5, places=6)
        self.assertAlmostEqual(cmd.tilt_deg, 1.5, places=6)

    def test_deadband_holds_bearing_without_drift(self):
        # e_pan = 1.0 / 20.0 = 0.05 < deadband 0.08 -> zero velocity
        for i in range(10):
            t = i / 20.0
            cmd = self.control.track_bearing(t, self.device.read_state(t), 1.0, -0.5, hfov_deg=40.0, vfov_deg=25.0)
        self.assertEqual((cmd.pan_deg, cmd.tilt_deg), (0.0, 0.0))

    def test_control_gap_stops_instead_of_catching_up(self):
        self.control.track_bearing(0.0, self.device.read_state(0.0), 10.0, 0.0, hfov_deg=40.0, vfov_deg=25.0)
        with self.assertRaises(ValueError):
            self.control.track_bearing(1.0, self.device.read_state(1.0), 10.0, 0.0, hfov_deg=40.0, vfov_deg=25.0)
        self.assertEqual(self.device.target.mode, "hold")


class WaveshareProtocolTests(unittest.TestCase):
    def test_sts3215_packet_framing_checksum_and_angle_tick_conversion(self):
        ping = build_ping_packet(1)
        self.assertEqual(ping[:2], b"\xff\xff")
        self.assertEqual(ping[-1], sts_checksum(ping[2:-1]))
        status, params = parse_status_packet(bytes([0xFF, 0xFF, 1, 2, 0, sts_checksum(bytes([1, 2, 0]))]), 1)
        self.assertEqual((status, params), (0, b""))

        pkt = build_write_position_packet(2, 2048, speed_ticks_s=340, acc=20)
        self.assertEqual(pkt[2], 2)
        self.assertEqual(pkt[-1], sts_checksum(pkt[2:-1]))

        tick = angle_to_tick(45.0, zero_tick=2048, sign=1)
        self.assertAlmostEqual(tick_to_angle(tick, zero_tick=2048, sign=1), 45.0, delta=0.1)
        self.assertAlmostEqual(tick_to_angle(angle_to_tick(-30.0, 2048, -1), 2048, -1), -30.0, delta=0.1)

    def test_parse_telemetry_block_extracts_angle_voltage_temp_current_and_moving(self):
        raw = bytearray(15)
        pos = 2048
        raw[0], raw[1] = pos & 0xFF, (pos >> 8) & 0xFF
        raw[4], raw[5] = 50, 0  # +5.0% load
        raw[6] = 120            # 12.0 V
        raw[7] = 35             # 35 C
        raw[10] = 1             # moving=True
        raw[13], raw[14] = 100, 0  # 650 mA
        axis = parse_telemetry_block(bytes(raw), status_byte=0, zero_tick=2048, sign=1)
        self.assertAlmostEqual(axis.angle_deg, 0.0, places=6)
        self.assertAlmostEqual(axis.voltage_V, 12.0, places=6)
        self.assertEqual(axis.temp_C, 35.0)
        self.assertAlmostEqual(axis.current_mA, 650.0, places=6)
        self.assertAlmostEqual(axis.load_pct, 5.0, places=6)
        self.assertTrue(axis.moving)

    def test_servo_config_rejects_duplicate_ids(self):
        with self.assertRaises(ValueError):
            WaveshareServoConfig(pan_id=1, tilt_id=1)


class ConfigurationAndSearchTests(unittest.TestCase):
    def test_default_profile_and_invalid_configuration_rejected(self):
        self.assertIn("simulation", load_config().label)
        for cls, changes in ((ControlConfig, {"pan_limits": (0, 0)}),
                             (ControlConfig, {"control_hz": 40}),
                             (ControlConfig, {"max_step_deg": 0}),
                             (IntegrationConfig, {"drone_prob_threshold": 1.5}),
                             (IntegrationConfig, {"audio_sign": True}),
                             (SimulationConfig, {"hfov_deg": 180})):
            with self.subTest(cls=cls, changes=changes), self.assertRaises(ValueError):
                cls(**changes)
        with self.assertRaises(ValueError):
            SimulationProfile(simulation=replace(SimulationConfig(), camera_fps=7))

    def test_scan_covers_sector_and_respects_overlap_spacing(self):
        for sector, fov in (((-60, 60), 40), ((30, 60), 40), ((-20, 20), 12)):
            points = scan_positions(sector, fov)
            self.assertLessEqual(points[0] - fov / 2, sector[0])
            self.assertGreaterEqual(points[-1] + fov / 2, sector[1])
            self.assertTrue(all(b - a <= 0.7 * fov + 1e-9 for a, b in zip(points, points[1:])))
        self.assertEqual(scan_positions((30, 60), 40), (45.0,))
        self.assertAlmostEqual(next_scan_position((-60, 60), 40, [], 0), -40 / 3)
        self.assertTrue(view_covered(0, (-60, 60), 40, [(-20, 0), (0, 20)]))


if __name__ == "__main__":
    unittest.main()
