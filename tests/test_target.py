"""Check angle-space world projection and single-target tracking contracts (v1.4.3)."""

import unittest
from dataclasses import FrozenInstanceError
from math import radians, tan

from src.vision.target import AngleSpaceTracker, Detection, bbox_to_angles


FRAME_SIZE = (1920, 1080)
HFOV = 70.0
VFOV = 43.0


def box_at_angles(target_bearing: float, target_elev: float, pan: float = 0.0, tilt: float = 0.0, conf: float = 0.85) -> Detection:
    x_n = tan(radians(target_bearing - pan)) / tan(radians(HFOV / 2.0))
    y_n = tan(radians(target_elev - tilt)) / tan(radians(VFOV / 2.0))
    u = FRAME_SIZE[0] * (1.0 + x_n) / 2.0
    v = FRAME_SIZE[1] * (1.0 - y_n) / 2.0
    return Detection((u - 25.0, v - 25.0, u + 25.0, v + 25.0), conf, 0)


class AngleSpaceTrackerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tracker = AngleSpaceTracker(lock_frames=3, hfov_deg=HFOV, vfov_deg=VFOV, angle_gate_deg=10.0)

    def test_bbox_to_angles_center_and_camera_pan_invariance(self) -> None:
        # Center box at pan=+20, tilt=+5 maps directly to (20, 5).
        b, e = bbox_to_angles((940, 520, 980, 560), FRAME_SIZE, pan_at_frame_deg=20.0, tilt_at_frame_deg=5.0,
                              hfov_deg=HFOV, vfov_deg=VFOV)
        self.assertAlmostEqual(b, 20.0, places=6)
        self.assertAlmostEqual(e, 5.0, places=6)
        # Same world target at bearing=25, elev=4 viewed from two different camera pan angles maps to same world angles!
        d1 = box_at_angles(25.0, 4.0, pan=10.0, tilt=0.0)
        d2 = box_at_angles(25.0, 4.0, pan=30.0, tilt=2.0)
        b1, e1 = bbox_to_angles(d1.bbox, FRAME_SIZE, pan_at_frame_deg=10.0, tilt_at_frame_deg=0.0, hfov_deg=HFOV, vfov_deg=VFOV)
        b2, e2 = bbox_to_angles(d2.bbox, FRAME_SIZE, pan_at_frame_deg=30.0, tilt_at_frame_deg=2.0, hfov_deg=HFOV, vfov_deg=VFOV)
        self.assertAlmostEqual(b1, 25.0, places=5)
        self.assertAlmostEqual(b2, 25.0, places=5)
        self.assertAlmostEqual(e1, 4.0, places=5)
        self.assertAlmostEqual(e2, 4.0, places=5)

    def test_three_consecutive_frames_confirm_even_while_camera_slews(self) -> None:
        # Camera slews 0 -> 10 -> 20 deg while target stays fixed at world bearing +15 deg!
        for frame_id, pan in enumerate((0.0, 10.0, 20.0)):
            det = box_at_angles(15.0, 3.0, pan=pan, tilt=0.0)
            obs = self.tracker.update([det], frame_id=frame_id, t_frame=1.0 + frame_id * 0.1,
                                      t_result=1.02 + frame_id * 0.1, frame_size=FRAME_SIZE,
                                      pan_at_frame_deg=pan, tilt_at_frame_deg=0.0)
            self.assertEqual(obs.valid, frame_id == 2)
        self.assertEqual(obs.target_id, 1)
        self.assertAlmostEqual(obs.target_bearing_deg, 15.0, places=4)
        self.assertAlmostEqual(obs.target_elevation_deg, 3.0, places=4)
        self.assertEqual(obs.pan_at_frame_deg, 20.0)
        with self.assertRaises(FrozenInstanceError):
            obs.valid = False

    def test_empty_frame_or_frame_gap_interrupts_confirmation(self) -> None:
        det = box_at_angles(10.0, 0.0)
        self.tracker.update([det], frame_id=0, t_frame=0.0, t_result=0.02, frame_size=FRAME_SIZE)
        self.tracker.update([det], frame_id=1, t_frame=0.1, t_result=0.12, frame_size=FRAME_SIZE)
        self.assertFalse(self.tracker.update([], frame_id=2, t_frame=0.2, t_result=0.22, frame_size=FRAME_SIZE).valid)
        self.assertFalse(self.tracker.update([det], frame_id=3, t_frame=0.3, t_result=0.32, frame_size=FRAME_SIZE).valid)
        self.assertFalse(self.tracker.update([det], frame_id=4, t_frame=0.4, t_result=0.42, frame_size=FRAME_SIZE).valid)
        self.assertTrue(self.tracker.update([det], frame_id=5, t_frame=0.5, t_result=0.52, frame_size=FRAME_SIZE).valid)

    def test_locked_target_never_switches_to_out_of_gate_distractor_or_emits_stale_box(self) -> None:
        target_det = box_at_angles(10.0, 0.0, conf=0.8)
        for fid in range(3):
            res = self.tracker.update([target_det], frame_id=fid, t_frame=fid * 0.1, t_result=fid * 0.1 + 0.02, frame_size=FRAME_SIZE)
        locked_id = res.target_id
        distractor = box_at_angles(-15.0, 0.0, conf=0.99)
        for fid in range(3, 6):
            missed = self.tracker.update([distractor], frame_id=fid, t_frame=fid * 0.1, t_result=fid * 0.1 + 0.02, frame_size=FRAME_SIZE)
            self.assertFalse(missed.valid)
            self.assertEqual(missed.target_id, locked_id)
            self.assertIsNone(missed.bbox)
            self.assertIsNone(missed.target_bearing_deg)
        recovered = self.tracker.update([target_det, distractor], frame_id=6, t_frame=0.6, t_result=0.62, frame_size=FRAME_SIZE)
        self.assertTrue(recovered.valid)
        self.assertEqual(recovered.target_id, locked_id)
        self.assertAlmostEqual(recovered.target_bearing_deg, 10.0, places=4)

    def test_reset_allows_locking_new_target(self) -> None:
        d1 = box_at_angles(10.0, 0.0)
        for fid in range(3):
            self.tracker.update([d1], frame_id=fid, t_frame=fid * 0.1, t_result=fid * 0.1 + 0.01, frame_size=FRAME_SIZE)
        self.tracker.reset()
        d2 = box_at_angles(-12.0, 2.0)
        for fid in range(3):
            res = self.tracker.update([d2], frame_id=fid, t_frame=fid * 0.1, t_result=fid * 0.1 + 0.01, frame_size=FRAME_SIZE)
        self.assertTrue(res.valid)
        self.assertAlmostEqual(res.target_bearing_deg, -12.0, places=4)

    def test_invalid_init_params_rejected(self) -> None:
        for val in (0, -1, 1.5, True, "3"):
            with self.subTest(val=val), self.assertRaises(ValueError):
                AngleSpaceTracker(lock_frames=val)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
