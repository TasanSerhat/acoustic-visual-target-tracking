"""Pan-tilt/control invariants independent of devices, models and wall-clock time."""

from dataclasses import replace
import unittest

from src.control.centering import MotionController, normalized_error
from src.control.config import ControlConfig
from src.control.pantilt import PanTiltTarget, SimulatedPanTilt
from src.integration.config import IntegrationConfig, SimulationConfig, SimulationProfile, load_config
from src.integration.search import next_scan_position, scan_positions, view_covered
from src.vision.target import TargetObservation


def observation(ex=0.0, ey=0.0):
    cx, cy = 320 * (1 + ex), 240 * (1 - ey)
    return TargetObservation(1, 0.0, 0.0, 7, (cx - 10, cy - 10, cx + 10, cy + 10), 0.9, True)


def motor(config=None, **kwargs):
    return SimulatedPanTilt(config or ControlConfig(), speed_deg_s=60.0, watchdog_seconds=0.5, **kwargs)


class SimulatedMotorTests(unittest.TestCase):
    def test_slew_is_time_based_bounded_and_does_not_teleport(self):
        device = motor()
        device.set_angles(PanTiltTarget(0.0, 45.0, -10.0, "slew"))
        self.assertEqual(device.read_state(0.0).pan_deg, 0.0)
        state = device.read_state(0.1)
        self.assertAlmostEqual(state.pan_deg, 6.0)
        self.assertAlmostEqual(state.tilt_deg, -6.0)
        device.set_angles(PanTiltTarget(0.1, 45.0, -10.0, "slew"))
        self.assertEqual(device.read_state(0.3).tilt_deg, -10.0)

    def test_stop_cancels_the_previous_distant_goal(self):
        device = motor()
        device.set_angles(PanTiltTarget(0.0, 70.0, 20.0, "slew"))
        device.stop(0.1)
        held = device.read_state(0.1)
        later = device.read_state(2.0)
        self.assertEqual((held.pan_deg, held.tilt_deg), (later.pan_deg, later.tilt_deg))
        self.assertEqual(device.target.mode, "hold")

    def test_assumed_watchdog_stops_at_expiry_even_with_sparse_polling(self):
        device = motor()
        device.set_angles(PanTiltTarget(0.0, 80.0, 0.0, "slew"))
        self.assertEqual(device.read_state(2.0).pan_deg, 30.0)
        self.assertEqual(device.read_state(3.0).pan_deg, 30.0)

    def test_disconnect_does_not_claim_delivery_and_watchdog_still_runs(self):
        device = motor()
        device.set_angles(PanTiltTarget(0.0, 80.0, 0.0, "slew"))
        device.connected = False
        with self.assertRaises(OSError):
            device.stop(0.1)
        self.assertFalse(device.read_state(0.2).connected)
        self.assertEqual(device.read_state(1.0).pan_deg, 30.0)

    def test_stall_keeps_feedback_fresh_but_position_does_not_move(self):
        device = motor()
        device.stalled = True
        device.set_angles(PanTiltTarget(0.0, 30.0, 0.0, "slew"))
        state = device.read_state(0.2)
        self.assertEqual((state.t, state.pan_deg), (0.2, 0.0))

    def test_invalid_commands_and_backward_time_rejected(self):
        device = motor()
        for pan, tilt in ((81, 0), (0, -21), (float("nan"), 0)):
            with self.subTest(pan=pan, tilt=tilt), self.assertRaises(ValueError):
                device.set_angles(PanTiltTarget(0.0, pan, tilt, "slew"))
        device.read_state(1.0)
        with self.assertRaises(ValueError):
            device.read_state(0.9)


class CenteringTests(unittest.TestCase):
    def setUp(self):
        self.config = ControlConfig()
        self.device = motor(self.config)
        self.control = MotionController(self.device, self.config)

    def test_right_up_sign_and_frame_dimensions(self):
        ex, ey = normalized_error(observation(0.5, -0.25), (640, 480))
        self.assertAlmostEqual(ex, 0.5)
        self.assertAlmostEqual(ey, -0.25)
        for size in (None, (640, 0), (640,), (640.0, 480)):
            with self.subTest(size=size), self.assertRaises(ValueError):
                normalized_error(observation(), size)

    def test_reference_starts_at_feedback_and_tracks_using_actual_dt(self):
        target = observation(0.5, -0.5)
        self.control.track(0.0, self.device.read_state(0.0), target, (640, 480))
        result = self.control.track(0.1, self.device.read_state(0.1), target, (640, 480))
        self.assertAlmostEqual(result.pan_deg, 1.0)
        self.assertAlmostEqual(result.tilt_deg, -0.75)
        self.assertEqual(self.device.read_state(0.1).pan_deg, 0.0)  # Goal is not feedback.

    def test_deadband_holds_reference_without_integral_windup(self):
        target = observation(0.079, -0.079)
        for i in range(20):
            t = i / 20
            result = self.control.track(t, self.device.read_state(t), target, (640, 480))
        self.assertEqual((result.pan_deg, result.tilt_deg), (0.0, 0.0))

    def test_command_rate_and_slew_speed_limits(self):
        sent = []
        for i in range(101):
            t = i / 100
            result = self.control.slew(t, self.device.read_state(t), (60.0, 20.0))
            if result is not None:
                sent.append(result)
        self.assertEqual(len(sent), 21)
        for a, b in zip(sent, sent[1:]):
            self.assertGreaterEqual(b.t - a.t, 0.05 - 1e-9)
            self.assertLessEqual(abs(b.pan_deg - a.pan_deg), 30 * (b.t - a.t) + 1e-9)

    def test_track_entry_and_resume_discard_old_slew_reference(self):
        self.control.slew(0.0, self.device.read_state(0.0), (60.0, 0.0))
        self.control.slew(0.1, self.device.read_state(0.1), (60.0, 0.0))
        self.device.stalled = True
        state = self.device.read_state(0.2)
        first = self.control.track(0.2, state, observation(), (640, 480))
        self.assertEqual(first.pan_deg, state.pan_deg)
        self.control.stop(0.25)
        again = self.control.track(0.3, self.device.read_state(0.3), observation(), (640, 480))
        self.assertEqual(again.pan_deg, state.pan_deg)

    def test_tracking_limits_and_no_catchup_after_gap(self):
        self.device = motor(self.config, pan_deg=79.9, tilt_deg=34.9)
        control = MotionController(self.device, self.config)
        target = observation(0.9, 0.9)
        control.track(0.0, self.device.read_state(0.0), target, (640, 480))
        result = control.track(0.1, self.device.read_state(0.1), target, (640, 480))
        self.assertEqual((result.pan_deg, result.tilt_deg), (80.0, 35.0))
        with self.assertRaises(ValueError):
            control.track(1.0, self.device.read_state(1.0), target, (640, 480))
        self.assertEqual(self.device.target.mode, "hold")


class ConfigurationAndSearchTests(unittest.TestCase):
    def test_default_profile_is_explicitly_simulation(self):
        self.assertIn("simulation", load_config().label)
        self.assertEqual(load_config().control.control_hz, 20)

    def test_invalid_configuration_rejected(self):
        for cls, changes in ((ControlConfig, {"pan_limits": (0, 0)}),
                             (ControlConfig, {"control_hz": 40}),
                             (ControlConfig, {"deadband": float("nan")}),
                             (IntegrationConfig, {"loss_timeout": 0.1}),
                             (IntegrationConfig, {"audio_sign": True}),
                             (SimulationConfig, {"hfov_deg": 180}),
                             (SimulationConfig, {"vision_latency_seconds": -1})):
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

    def test_observed_views_skipped_nearest_remaining_with_left_tie(self):
        self.assertAlmostEqual(next_scan_position((-60, 60), 40, [], 0), -40 / 3)
        self.assertTrue(view_covered(0, (-60, 60), 40, [(-20, 0), (0, 20)]))
        self.assertFalse(view_covered(0, (-60, 60), 40, [(-20, -1), (1, 20)]))
        self.assertIsNone(next_scan_position((30, 60), 40, [(25, 65)], 45))


if __name__ == "__main__":
    unittest.main()
