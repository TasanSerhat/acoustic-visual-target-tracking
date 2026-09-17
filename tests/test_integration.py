"""Deterministic state/timing checks; synthetic observations are M1 contracts."""

from dataclasses import replace
import unittest
from unittest.mock import Mock, patch

from src.audio.processor import AcousticCue
from src.control.centering import MotionController
from src.control.config import ControlConfig
from src.control.pantilt import SimulatedPanTilt
from src.integration.config import IntegrationConfig
from src.integration.coordinator import Coordinator, State
from src.vision.target import Detection, TargetObservation, TargetSelector


class Harness:
    def __init__(self, **policy):
        self.now, self.frame_id = 0.0, 0
        self.motor = SimulatedPanTilt(ControlConfig(), speed_deg_s=60, watchdog_seconds=0.5)
        self.motion = MotionController(self.motor, self.motor.config)
        self.selector = TargetSelector()
        self.reset_audio = Mock()
        self.reset_vision = Mock(side_effect=self.selector.reset)
        self.coordinator = Coordinator(self.motion, IntegrationConfig(**policy), hfov_deg=40,
                                       reset_vision=self.reset_vision, reset_audio=self.reset_audio)
        self.coordinator.start(0.0)
        self.result = self.coordinator.tick(0.0)
        self.until(State.LISTEN)

    def step(self, *, cue=None, obs=None, dt=0.05, camera=True):
        self.now = round(self.now + dt, 10)
        if camera and obs is None and self.coordinator.state != State.TRACK:
            self.frame_id += 1
            obs = TargetObservation(self.frame_id, self.now, self.now, None, None, None, False)
        self.result = self.coordinator.tick(self.now, cue=cue, observation=obs, frame_size=(640, 480))
        return self.result

    def until(self, state, count=320):
        for _ in range(count):
            if self.result.state == state:
                return
            self.step()
        raise AssertionError(f"Did not reach {state}: {self.result}")

    def cue(self, angle=45, **changes):
        return replace(AcousticCue(round(self.now + 0.05, 10), angle, 0.9, None, True), **changes)

    def orient(self, angle=45):
        for _ in range(3):
            self.step(cue=self.cue(angle))
        self.until(State.SEARCH)

    def see(self, *, visible=True, track_id=7, ex=0.4, ey=0.3):
        self.frame_id += 1
        t = round(self.now + 0.05, 10)
        cx, cy = 320 * (1 + ex), 240 * (1 - ey)
        detections = [Detection((cx - 10, cy - 10, cx + 10, cy + 10), 0.9, 0, track_id)] if visible else []
        obs = self.selector.update(detections, frame_id=self.frame_id, t_frame=t, t_result=t)
        return self.step(obs=obs)

    def acquire(self):
        self.orient()
        for _ in range(3):
            self.see()
        assert self.result.state == State.TRACK


class CoordinatorTests(unittest.TestCase):
    def test_three_distinct_cues_move_in_base_coordinates(self):
        h = Harness()
        cue = h.cue(30)
        h.step(cue=cue)
        h.step(cue=cue)
        self.assertEqual(h.result.state, State.LISTEN)
        h.step(cue=h.cue(30))
        self.assertEqual(h.result.state, State.LISTEN)
        h.step(cue=h.cue(30))
        self.assertEqual(h.result.state, State.SLEW)
        h.until(State.SEARCH)
        self.assertAlmostEqual(h.result.joints.pan_deg, 30, delta=3)
        self.assertIsNone(h.result.accepted_cue.uncertainty_deg)

    def test_mount_transform_rejects_outside_sector_instead_of_clamping(self):
        h = Harness(audio_sign=-1, audio_offset_deg=10)
        h.orient(30)
        self.assertAlmostEqual(h.result.joints.pan_deg, -20, delta=3)
        other = Harness()
        for _ in range(3):
            other.step(cue=other.cue(100))
        self.assertEqual(other.result.state, State.LISTEN)
        self.assertIsNone(other.result.accepted_cue)
        self.assertIn("cue_rejected: outside_search_sector", other.result.events)

    def test_invalid_stale_future_and_inconsistent_cues_do_not_orient(self):
        cases = [dict(valid=False), dict(quality=0.1), dict(azimuth_deg=float("nan")),
                 dict(t=0.01), dict(t=10.0)]
        for changes in cases:
            with self.subTest(changes=changes):
                h = Harness()
                for _ in range(3):
                    h.step(cue=h.cue(**changes))
                self.assertEqual(h.result.state, State.LISTEN)
                self.assertEqual(h.motor.pan_deg, 0)
        h = Harness()
        for angle in (10, 40, 10):
            h.step(cue=h.cue(angle))
        self.assertEqual(h.result.state, State.LISTEN)

    def test_invalid_cue_clears_consistency_history(self):
        h = Harness()
        h.step(cue=h.cue())
        h.step(cue=h.cue())
        h.step(cue=h.cue(valid=False))
        h.step(cue=h.cue())
        self.assertEqual(h.result.state, State.LISTEN)

    def test_no_cue_falls_back_then_stops_within_total_budget(self):
        h = Harness()
        events = []
        for _ in range(320):
            events.extend(h.step().events)
            if h.result.state == State.LOST:
                break
        self.assertIn("fallback: no_usable_cue", events)
        self.assertLessEqual(h.now, 15)
        self.assertTrue(h.result.stop_confirmed)
        position = h.motor.pan_deg
        for _ in range(10):
            h.step(cue=h.cue())
        self.assertEqual(h.result.state, State.LOST)
        self.assertEqual(h.motor.pan_deg, position)

    def test_m1_three_frame_acquisition_and_audio_does_not_retarget_tracking(self):
        h = Harness()
        h.orient()
        self.assertEqual(h.see().state, State.SEARCH)
        self.assertEqual(h.see().state, State.SEARCH)
        self.assertEqual(h.see().state, State.TRACK)
        original = h.result.accepted_cue
        for _ in range(3):
            h.step(cue=h.cue(-50))
        self.assertEqual(h.result.state, State.TRACK)
        self.assertEqual(h.result.accepted_cue, original)
        self.assertGreater(h.result.command.pan_deg, 45)
        self.assertGreater(h.result.command.tilt_deg, 0)

    def test_temporary_loss_holds_then_same_id_resumes_without_new_trial(self):
        h = Harness()
        h.acquire()
        h.see()
        lost = h.see(visible=False)
        self.assertEqual(lost.state, State.TRACK)
        self.assertTrue(lost.stop_confirmed)
        held = h.motor.pan_deg
        for _ in range(6):
            h.see(visible=False)
        self.assertEqual(h.motor.pan_deg, held)
        self.assertEqual(h.see().state, State.TRACK)
        self.assertFalse(h.result.stop_confirmed)
        self.assertEqual(h.result.target.target_id, 7)

    def test_observation_age_uses_frame_time_not_result_time_and_cannot_refresh(self):
        h = Harness()
        h.acquire()
        last = h.result.target
        for _ in range(7):
            h.step(obs=replace(last, t_result=h.now + 0.05))
        self.assertEqual(h.result.state, State.TRACK)
        self.assertTrue(h.result.stop_confirmed)
        self.assertGreater(h.result.observation_age, 0.3)
        held = h.motor.pan_deg
        h.until(State.LOST)
        self.assertEqual(h.motor.pan_deg, held)
        self.assertEqual(h.result.reason, "visual_loss_timeout")

    def test_different_target_id_never_replaces_lock(self):
        h = Harness()
        h.acquire()
        new_t = h.now + 0.05
        other = replace(h.result.target, frame_id=99, t_frame=new_t, t_result=new_t, target_id=8)
        h.step(obs=other)
        self.assertTrue(h.result.stop_confirmed)
        h.until(State.LOST)

    def test_old_orientation_frame_cannot_acquire_after_settling(self):
        h = Harness()
        h.orient()
        old = TargetObservation(1, 0.3, h.now + 0.05, 7, (300, 220, 340, 260), 0.9, True)
        self.assertEqual(h.step(obs=old).state, State.SEARCH)

    def test_late_result_from_before_restart_does_not_reuse_old_target(self):
        h = Harness()
        h.acquire()
        old = h.result.target
        h.coordinator.stop(h.now)
        h.coordinator.start(h.now)
        self.assertEqual(h.reset_audio.call_count, 2)
        h.step()
        h.until(State.LISTEN)
        h.orient()
        h.step(obs=replace(old, t_result=h.now + 0.05))
        self.assertEqual(h.result.state, State.SEARCH)
        self.assertEqual(h.see().state, State.SEARCH)
        self.assertEqual(h.see().state, State.SEARCH)
        self.assertEqual(h.see().state, State.TRACK)

    def test_disconnect_is_fault_and_stop_is_not_falsely_confirmed(self):
        h = Harness()
        h.acquire()
        h.motor.connected = False
        self.assertEqual(h.step().state, State.FAULT)
        self.assertFalse(h.result.stop_confirmed)
        h.motor.connected = True
        self.assertEqual(h.step().state, State.FAULT)  # No automatic restart.

    def test_stale_feedback_faults_instead_of_commanding_cached_angle(self):
        for changes in ({"t": 0.0}, {"t": 1e6}, {"pan_deg": float("nan")}, {"tilt_deg": 100}):
            with self.subTest(changes=changes):
                h = Harness()
                h.acquire()
                original = h.motor.read_state
                with patch.object(h.motor, "read_state", side_effect=lambda now: replace(original(now), **changes)):
                    self.assertEqual(h.step().state, State.FAULT)
                self.assertTrue(h.result.stop_confirmed)

    def test_stalled_motor_has_orientation_timeout(self):
        h = Harness()
        h.motor.stalled = True
        for _ in range(3):
            h.step(cue=h.cue())
        h.until(State.FAULT)
        self.assertEqual(h.result.reason, "motion_timeout")
        self.assertTrue(h.result.stop_confirmed)

    def test_control_loop_gap_stops_without_large_catchup_step(self):
        h = Harness()
        h.acquire()
        self.assertEqual(h.step(dt=0.6).state, State.FAULT)
        self.assertEqual(h.result.reason, "control_loop_gap")
        self.assertTrue(h.result.stop_confirmed)

    def test_nonmonotonic_control_time_stops_and_raises(self):
        h = Harness()
        h.acquire()
        with self.assertRaises(ValueError):
            h.coordinator.tick(h.now)
        self.assertEqual(h.coordinator.state, State.FAULT)
        self.assertEqual(h.motor.target.mode, "hold")

    def test_manual_stop_cancels_motion_and_requires_explicit_restart(self):
        h = Harness()
        h.acquire()
        h.coordinator.stop(h.now)
        position = h.motor.pan_deg
        for _ in range(20):
            h.see()
        self.assertEqual(h.result.state, State.STOPPED)
        self.assertEqual(h.motor.pan_deg, position)

    def test_search_without_current_camera_frames_faults_instead_of_marking_view_observed(self):
        h = Harness()
        h.orient()
        for _ in range(7):
            h.step(camera=False)
        self.assertEqual(h.result.state, State.FAULT)
        self.assertEqual(h.result.reason, "camera_stream_stale")
        self.assertTrue(h.result.stop_confirmed)

    def test_common_acquisition_deadline_includes_listening_slew_and_dwell(self):
        h = Harness(dwell_seconds=20)
        h.until(State.LOST)
        self.assertEqual(h.now, 15)
        self.assertEqual(h.result.reason, "acquisition_timeout")

    def test_failed_stop_latches_fault_even_if_feedback_claims_connected(self):
        h = Harness()
        h.acquire()
        with patch.object(h.motor, "stop", side_effect=OSError("delivery failed")):
            h.see(visible=False)
        self.assertEqual(h.result.state, State.FAULT)
        self.assertFalse(h.result.stop_confirmed)

    def test_failed_listen_stop_cannot_be_overridden_by_cue_or_fallback(self):
        for use_cue in (True, False):
            with self.subTest(use_cue=use_cue):
                h = Harness()
                if use_cue:
                    for _ in range(2):
                        h.step(cue=h.cue())
                else:
                    deadline = h.now + h.coordinator.config.listen_timeout
                    while h.now < deadline - 0.05 - 1e-9:
                        h.step()
                with patch.object(h.motor, "stop", side_effect=OSError("stop delivery failed")):
                    h.step(cue=h.cue() if use_cue else None)
                self.assertEqual(h.result.state, State.FAULT)
                self.assertIsNone(h.result.accepted_cue)
                self.assertEqual(h.step().state, State.FAULT)

    def test_failed_stop_at_loss_deadline_remains_fault(self):
        h = Harness()
        h.acquire()
        while h.now - h.coordinator._last_valid_t < 0.95 - 1e-9:
            h.step()
        with patch.object(h.motor, "stop", side_effect=OSError("stop delivery failed")):
            h.step()
        self.assertEqual(h.result.state, State.FAULT)
        self.assertFalse(h.result.stop_confirmed)

    def test_reset_callback_exception_stops_before_propagating(self):
        h = Harness()
        h.coordinator.stop(h.now)
        h.reset_vision.side_effect = RuntimeError("reset failed")
        with self.assertRaises(RuntimeError):
            h.coordinator.start(h.now)
        self.assertEqual(h.coordinator.state, State.FAULT)
        self.assertEqual(h.motor.target.mode, "hold")

    def test_search_reset_exception_stops_active_motion_before_propagating(self):
        h = Harness()
        h.reset_vision.side_effect = RuntimeError("search reset failed")
        with self.assertRaises(RuntimeError):
            h.orient()
        self.assertEqual(h.coordinator.state, State.FAULT)
        self.assertEqual(h.motor.target.mode, "hold")

    def test_malformed_target_stops_without_using_bad_box_or_future_time(self):
        for changes in ({"bbox": (0, 0, float("nan"), 20)}, {"bbox": (0, 0, 0, 10)},
                        {"confidence": 2}, {"t_frame": 1e6, "t_result": 1e6}, {"frame_id": -1}):
            with self.subTest(changes=changes):
                h = Harness()
                h.acquire()
                now = h.now + 0.05
                obs = replace(h.result.target, frame_id=100, t_frame=now, t_result=now)
                h.step(obs=replace(obs, **changes))
                self.assertTrue(h.result.stop_confirmed)
                self.assertIsNone(h.result.command)

    def test_tick_before_restart_epoch_is_rejected_with_confirmed_stop(self):
        h = Harness()
        h.coordinator.stop(10.0)
        h.coordinator.start(10.0)
        with self.assertRaises(ValueError):
            h.coordinator.tick(9.0)
        self.assertEqual(h.coordinator.state, State.FAULT)
        self.assertTrue(h.coordinator.stop_confirmed)


if __name__ == "__main__":
    unittest.main()
