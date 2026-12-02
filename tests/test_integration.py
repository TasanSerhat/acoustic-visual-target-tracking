"""Deterministic Mode A/B coordinator state, cue gate, slew-braking and safety tests (v1.4.3)."""

from dataclasses import replace
from math import radians, tan
import unittest
from unittest.mock import Mock

from src.audio.processor import AcousticCue
from src.control.centering import MotionController
from src.control.config import ControlConfig
from src.control.pantilt import SimulatedPanTilt
from src.integration.config import IntegrationConfig
from src.integration.coordinator import Coordinator, State
from src.integration.strategies import SearchStrategy
from src.vision.target import AngleSpaceTracker, Detection, TargetObservation


class Harness:
    def __init__(self, *, strategy=SearchStrategy.AUDIO_GUIDED, **policy):
        self.now, self.frame_id = 0.0, 0
        self.hfov, self.vfov = 40.0, 25.0
        self.size = (1920, 1080)
        self.motor = SimulatedPanTilt(ControlConfig(), speed_deg_s=60.0, watchdog_seconds=0.5)
        self.motion = MotionController(self.motor, self.motor.config)
        self.tracker = AngleSpaceTracker(lock_frames=3, hfov_deg=self.hfov, vfov_deg=self.vfov)
        self.reset_audio = Mock()
        self.reset_vision = Mock(side_effect=self.tracker.reset)
        self.coordinator = Coordinator(
            self.motion, IntegrationConfig(**policy),
            hfov_deg=self.hfov, vfov_deg=self.vfov,
            reset_vision=self.reset_vision, reset_audio=self.reset_audio,
            strategy=strategy,
        )
        self.coordinator.start(0.0)
        self.result = self.coordinator.tick(0.0)
        if strategy == SearchStrategy.AUDIO_GUIDED:
            self.until(State.LISTEN)

    def step(self, *, cue=None, obs=None, dt=0.05, camera=True):
        self.now = round(self.now + dt, 10)
        if camera and obs is None and self.coordinator.state != State.TRACK:
            self.frame_id += 1
            j = self.motor.read_state(self.now)
            obs = TargetObservation(self.frame_id, self.now, self.now, j.pan_deg, j.tilt_deg, None, None, None, None, None, False)
        self.result = self.coordinator.tick(self.now, cue=cue, observation=obs)
        return self.result

    def until(self, state, count=320):
        for _ in range(count):
            if self.result.state == state:
                return
            self.step()
        raise AssertionError(f"Did not reach {state}: {self.result}")

    def cue(self, angle=45.0, **changes):
        t_end = round(self.now + 0.05, 10)
        t_start = max(0.0, round(t_end - 0.064, 10))
        return replace(AcousticCue(t_start, t_end, 0.85, angle, 6, 2, 1.4, 0.05, True), **changes)

    def orient(self, angle=45.0):
        for _ in range(3):
            self.step(cue=self.cue(angle))
        self.until(State.SEARCH)

    def see(self, *, visible=True, bearing=None, elev=4.0):
        self.frame_id += 1
        t = round(self.now + 0.05, 10)
        j = self.motor.read_state(t)
        target_b = (j.pan_deg + 5.0) if bearing is None else bearing
        dets = []
        if visible and abs(target_b - j.pan_deg) < self.hfov / 2 and abs(elev - j.tilt_deg) < self.vfov / 2:
            ex = tan(radians(target_b - j.pan_deg)) / tan(radians(self.hfov / 2))
            ey = tan(radians(elev - j.tilt_deg)) / tan(radians(self.vfov / 2))
            u = self.size[0] * (1 + ex) / 2
            v = self.size[1] * (1 - ey) / 2
            dets.append(Detection((u - 20, v - 20, u + 20, v + 20), 0.9, 0))
        obs = self.tracker.update(dets, frame_id=self.frame_id, t_frame=t, t_result=t,
                                  frame_size=self.size, pan_at_frame_deg=j.pan_deg, tilt_at_frame_deg=j.tilt_deg)
        return self.step(obs=obs)

    def acquire(self):
        self.orient(45.0)
        for _ in range(3):
            self.see(bearing=48.0, elev=4.0)
        assert self.result.state == State.TRACK


class CoordinatorTests(unittest.TestCase):
    def test_three_consistent_cues_with_high_drone_prob_slew_in_base_coords(self):
        h = Harness()
        cue = h.cue(30.0)
        h.step(cue=cue)
        h.step(cue=cue)  # duplicate ignored
        self.assertEqual(h.result.state, State.LISTEN)
        h.step(cue=h.cue(30.0))
        self.assertEqual(h.result.state, State.LISTEN)
        h.step(cue=h.cue(30.0))
        self.assertEqual(h.result.state, State.SLEW)
        self.assertTrue(h.coordinator.is_moving_or_settling)
        h.until(State.SEARCH)
        self.assertAlmostEqual(h.result.joints.pan_deg, 30.0, delta=3.0)

    def test_mount_transform_rejects_outside_sector_without_clamping(self):
        h = Harness(audio_sign=-1, audio_offset_deg=10.0)
        h.orient(30.0)
        self.assertAlmostEqual(h.result.joints.pan_deg, -20.0, delta=3.0)
        other = Harness()
        for _ in range(3):
            other.step(cue=other.cue(100.0))
        self.assertEqual(other.result.state, State.LISTEN)
        self.assertIn("cue_rejected: outside_search_sector", other.result.events)

    def test_low_drone_prob_invalid_doa_and_inconsistent_cues_are_rejected(self):
        for changes in (dict(valid=False), dict(drone_prob=0.5), dict(drone_prob=None),
                        dict(azimuth_deg=float("nan")), dict(t_end=10.0)):
            with self.subTest(changes=changes):
                h = Harness()
                for _ in range(3):
                    h.step(cue=h.cue(**changes))
                self.assertEqual(h.result.state, State.LISTEN)
                self.assertEqual(h.motor.pan_deg, 0.0)

    def test_target_seen_during_slew_immediately_brakes_into_track_with_cue_hit(self):
        h = Harness()
        for _ in range(3):
            h.step(cue=h.cue(45.0))
        self.assertEqual(h.result.state, State.SLEW)
        # While camera is near pan=0..15 deg slewing toward 45 deg, target at bearing +10 deg is confirmed!
        for _ in range(3):
            h.see(bearing=10.0, elev=2.0)
        self.assertEqual(h.result.state, State.TRACK)
        self.assertEqual(h.result.reason, "target_acquired_during_slew")
        self.assertTrue(h.result.cue_hit)

    def test_audio_does_not_retarget_once_locked_in_track(self):
        h = Harness()
        h.acquire()
        original = h.result.accepted_cue
        for _ in range(3):
            h.step(cue=h.cue(-50.0))
        self.assertEqual(h.result.state, State.TRACK)
        self.assertEqual(h.result.accepted_cue, original)

    def test_separate_frame_stale_timeout_vs_visual_loss_timeout(self):
        # Case 1: Fresh frames continue arriving without target -> visual_loss_timeout after 1.0 s.
        h1 = Harness()
        h1.acquire()
        for _ in range(25):
            h1.see(visible=False)
            if h1.result.state == State.LOST:
                break
        self.assertEqual(h1.result.state, State.LOST)
        self.assertEqual(h1.result.reason, "visual_loss_timeout")
        self.assertTrue(h1.result.stop_confirmed)

        # Case 2: No new camera frames arrive at all -> frame_stale_timeout after 1.0 s.
        h2 = Harness()
        h2.acquire()
        for _ in range(25):
            h2.step(camera=False)
            if h2.result.state == State.LOST:
                break
        self.assertEqual(h2.result.state, State.LOST)
        self.assertEqual(h2.result.reason, "frame_stale_timeout")
        self.assertTrue(h2.result.stop_confirmed)

    def test_mode_a_starts_scanning_without_waiting_for_audio(self):
        h = Harness(strategy=SearchStrategy.VISION_ONLY)
        self.assertEqual(h.result.state, State.HOMING)
        h.until(State.SLEW)
        self.assertIsNone(h.result.cue_hit)
        h.step(cue=h.cue(30.0))
        self.assertIn("cue_ignored: vision_only", h.result.events)

    def test_disconnect_latches_fault_with_unconfirmed_stop(self):
        h = Harness()
        h.acquire()
        h.motor.connected = False
        h.step()
        self.assertEqual(h.result.state, State.FAULT)
        self.assertFalse(h.result.stop_confirmed)


if __name__ == "__main__":
    unittest.main()
