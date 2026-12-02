"""Two-mode (Mode A: VISION_ONLY, Mode B: AUDIO_GUIDED) search policy tests (v1.4.3)."""

from dataclasses import replace
import unittest

from src.audio.processor import AcousticCue
from src.integration.strategies import SearchPolicy, SearchStrategy, make_plan


class StrategyTests(unittest.TestCase):
    def setUp(self):
        self.policy = SearchPolicy(cue_half_width_deg=15.0)
        self.cue = AcousticCue(0.036, 0.1, 0.85, 25.0, 6, 2, 1.4, 0.05, True)

    def test_only_mode_a_and_mode_b_exist_no_mode_c(self):
        self.assertEqual({s.value for s in SearchStrategy}, {"VISION_ONLY", "AUDIO_GUIDED"})

    def test_mode_b_uses_fixed_half_width_clipped_to_sector(self):
        plan = make_plan(SearchStrategy.AUDIO_GUIDED, self.policy, (-60, 60), 40, cue=self.cue, center_deg=25.0)
        self.assertEqual(plan.kind, "initial")
        self.assertEqual(plan.half_width_deg, 15.0)
        self.assertEqual(plan.sector, (10.0, 40.0))
        # Single 40 deg FOV covers 30 deg local sector -> no redundant stops!
        self.assertEqual(plan.grid_deg, (25.0,))

        boundary = make_plan(SearchStrategy.AUDIO_GUIDED, self.policy, (-60, 60), 40, cue=self.cue, center_deg=55.0)
        self.assertEqual(boundary.sector, (40.0, 60.0))
        self.assertEqual(boundary.half_width_deg, 15.0)

    def test_mode_a_and_fallback_cover_full_sector_and_ignore_bad_cue(self):
        bad = replace(self.cue, azimuth_deg=None, valid=False)
        a = make_plan(SearchStrategy.VISION_ONLY, self.policy, (-60, 60), 40, cue=bad)
        fb = make_plan(SearchStrategy.AUDIO_GUIDED, self.policy, (-60, 60), 40, cue=bad, fallback=True)
        self.assertEqual(a.sector, (-60.0, 60.0))
        self.assertEqual(a.sector, fb.sector)
        self.assertEqual(a.grid_deg, fb.grid_deg)
        self.assertEqual(fb.kind, "fallback")

    def test_invalid_policy_and_invalid_cue_rejected(self):
        for width in (0, -1, 181, True, float("nan")):
            with self.subTest(width=width), self.assertRaises(ValueError):
                SearchPolicy(width)
        bad = replace(self.cue, valid=False)
        with self.assertRaises(ValueError):
            make_plan(SearchStrategy.AUDIO_GUIDED, self.policy, (-60, 60), 40, cue=bad, center_deg=10.0)


if __name__ == "__main__":
    unittest.main()
