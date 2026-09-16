"""Check target acquisition and the explicit-reset identity contract."""

import unittest
from dataclasses import FrozenInstanceError

from src.vision.target import Detection, TargetSelector


def detection(track_id: int | None, confidence: float = 0.8) -> Detection:
    return Detection((10.0, 20.0, 30.0, 60.0), confidence, 0, track_id)


class TargetSelectorTests(unittest.TestCase):
    def setUp(self) -> None:
        self.selector = TargetSelector()

    def update(self, frame_id: int, *detections: Detection):
        return self.selector.update(
            detections,
            frame_id=frame_id,
            t_frame=100.0 + frame_id,
            t_result=100.02 + frame_id,
        )

    def test_three_consecutive_observations_confirm_target(self) -> None:
        for frame_id in (0, 1):
            result = self.update(frame_id, detection(7))
            self.assertFalse(result.valid)
            self.assertIsNone(result.target_id)
            self.assertIsNone(result.bbox)
            self.assertIsNone(result.confidence)

        result = self.update(2, detection(7))
        self.assertTrue(result.valid)
        self.assertEqual(result.target_id, 7)
        self.assertEqual(result.bbox, (10.0, 20.0, 30.0, 60.0))
        self.assertEqual(result.confidence, 0.8)
        self.assertEqual((result.frame_id, result.t_frame, result.t_result), (2, 102.0, 102.02))
        with self.assertRaises(FrozenInstanceError):
            result.valid = False

    def test_empty_frame_interrupts_acquisition(self) -> None:
        self.update(0, detection(7))
        self.update(1, detection(7))
        self.assertFalse(self.update(2).valid)
        self.assertFalse(self.update(3, detection(7)).valid)
        self.assertFalse(self.update(4, detection(7)).valid)
        self.assertTrue(self.update(5, detection(7)).valid)

    def test_gaps_and_duplicate_frame_ids_restart_confirmation(self) -> None:
        for interrupted_frame in (1, 8):
            with self.subTest(interrupted_frame=interrupted_frame):
                self.selector.reset()
                self.update(0, detection(7))
                self.update(1, detection(7))
                self.assertFalse(self.update(interrupted_frame, detection(7)).valid)
                self.assertFalse(self.update(interrupted_frame + 1, detection(7)).valid)
                self.assertTrue(self.update(interrupted_frame + 2, detection(7)).valid)

    def test_candidate_persists_while_present_despite_stronger_competitor(self) -> None:
        self.update(0, detection(7, 0.8), detection(2, 0.7))
        self.update(1, detection(7, 0.6), detection(2, 0.99))
        result = self.update(2, detection(7, 0.5), detection(2, 0.99))
        self.assertEqual(result.target_id, 7)

    def test_missing_candidate_restarts_with_another_track(self) -> None:
        self.update(0, detection(7))
        self.update(1, detection(7))
        self.assertFalse(self.update(2, detection(2)).valid)
        self.assertFalse(self.update(3, detection(2)).valid)
        self.assertEqual(self.update(4, detection(2)).target_id, 2)

    def test_equal_confidence_chooses_lowest_id_independent_of_order(self) -> None:
        for ids in ((7, 2), (2, 7)):
            with self.subTest(ids=ids):
                selector = TargetSelector(lock_frames=1)
                result = selector.update(
                    [detection(track_id) for track_id in ids],
                    frame_id=0,
                    t_frame=0.0,
                    t_result=0.02,
                )
                self.assertEqual(result.target_id, 2)

    def test_untracked_boxes_cannot_confirm_a_target(self) -> None:
        for frame_id in range(5):
            result = self.update(frame_id, detection(None, 0.99))
            self.assertFalse(result.valid)
            self.assertIsNone(result.target_id)

    def test_disappearance_retains_id_without_stale_box_or_switch(self) -> None:
        for frame_id in range(3):
            self.update(frame_id, detection(7))
        for frame_id in range(3, 8):
            result = self.update(frame_id, detection(2, 0.99))
            self.assertEqual(result.target_id, 7)
            self.assertFalse(result.valid)
            self.assertIsNone(result.bbox)
            self.assertIsNone(result.confidence)

        current_box = Detection((30.0, 40.0, 50.0, 80.0), 0.7, 0, 7)
        recovered = self.update(8, current_box, detection(2, 0.99))
        self.assertTrue(recovered.valid)
        self.assertEqual(recovered.target_id, 7)
        self.assertEqual(recovered.bbox, current_box.bbox)

    def test_reset_allows_new_target_and_restarts_confirmation(self) -> None:
        for frame_id in range(3):
            self.update(frame_id, detection(7))
        self.selector.reset()
        self.assertFalse(self.update(0, detection(2)).valid)
        self.assertFalse(self.update(1, detection(2)).valid)
        self.assertEqual(self.update(2, detection(2)).target_id, 2)

    def test_invalid_confirmation_counts_are_rejected(self) -> None:
        for value in (0, -1, 1.5, True, None, "3"):
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, "positive integer"):
                    TargetSelector(lock_frames=value)


if __name__ == "__main__":
    unittest.main()
