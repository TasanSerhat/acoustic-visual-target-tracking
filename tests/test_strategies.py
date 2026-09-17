"""Search mechanics and common cue gate, independent of models and hardware."""

from dataclasses import replace
import unittest

from src.audio.processor import AcousticCue
from src.integration.strategies import ExtentRule, SearchPolicy, SearchStrategy, make_plan
from test_integration import Harness


class StrategyTests(unittest.TestCase):
    def setUp(self):
        self.policy = SearchPolicy(30)
        self.cue = AcousticCue(0.1, 5, 0.9, 50, True)

    def plan(self, mode, cue=None, **kwargs):
        return make_plan(mode, self.policy, (-60, 60), 40,
                         cue=self.cue if cue is None else cue, center_deg=5, **kwargs)

    def test_expansion_avoids_sector_miss_without_changing_doa(self):
        fixed = self.plan(SearchStrategy.AUDIO_FIXED)
        adaptive = self.plan(SearchStrategy.AUDIO_ADAPTIVE)
        self.assertEqual(fixed.sector, (-25, 35))
        self.assertEqual(adaptive.sector, (-45, 55))
        self.assertEqual(fixed.center_deg, adaptive.center_deg)
        self.assertLess(fixed.sector[1], 50)
        self.assertLessEqual(50, adaptive.sector[1])

    def test_narrow_uncertainty_reduces_planned_views_and_extent_is_explicit(self):
        small = replace(self.cue, uncertainty_deg=5)
        self.assertLess(len(self.plan(SearchStrategy.AUDIO_ADAPTIVE, small).grid_deg),
                        len(self.plan(SearchStrategy.AUDIO_FIXED, small).grid_deg))
        self.assertEqual(ExtentRule()(5), 5)  # No hidden +3 degrees.
        rule = ExtentRule(scale=2, margin_deg=1, minimum_deg=4, maximum_deg=40)
        self.assertEqual([rule(x) for x in (0, 10, 50)], [4, 21, 40])

    def test_zero_uncertainty_and_boundary_clipping_are_explicit(self):
        zero = self.plan(SearchStrategy.AUDIO_ADAPTIVE, replace(self.cue, uncertainty_deg=0))
        self.assertEqual(zero.sector, (5, 5))
        self.assertEqual(zero.grid_deg, (5,))
        boundary = make_plan(SearchStrategy.AUDIO_FIXED, self.policy, (-60, 60), 40,
                             cue=self.cue, center_deg=55)
        self.assertEqual(boundary.half_width_deg, 30)
        self.assertEqual(boundary.sector, (25, 60))

    def test_vision_and_fallback_ignore_bad_cue_and_use_same_full_sector(self):
        bad = replace(self.cue, azimuth_deg=float("nan"), uncertainty_deg=None, valid=False)
        a = self.plan(SearchStrategy.VISION_ONLY, bad)
        fallback = self.plan(SearchStrategy.AUDIO_ADAPTIVE, bad, fallback=True)
        self.assertEqual(a.sector, fallback.sector)
        self.assertEqual(a.grid_deg, fallback.grid_deg)

    def test_configuration_and_uncertainty_validation(self):
        for width in (0, -1, 181, True, float("nan")):
            with self.subTest(width=width), self.assertRaises(ValueError):
                SearchPolicy(width)
        for uncertainty in (None, -1, True, float("nan"), 181):
            cue = replace(self.cue, uncertainty_deg=uncertainty)
            self.assertFalse(self.policy.accepts_uncertainty(cue))
            for mode in (SearchStrategy.AUDIO_FIXED, SearchStrategy.AUDIO_ADAPTIVE):
                with self.subTest(mode=mode, uncertainty=uncertainty), self.assertRaises(ValueError):
                    self.plan(mode, cue)

    def test_b_and_c_have_identical_rejection_and_consistency_gates(self):
        results = []
        for mode in (SearchStrategy.AUDIO_FIXED, SearchStrategy.AUDIO_ADAPTIVE):
            h = Harness()
            h.coordinator.strategy = mode
            h.coordinator.search_policy = self.policy
            events = []
            for u in (None, -1, 50, 50, 50):
                events.extend(h.step(cue=h.cue(5, uncertainty_deg=u)).events)
            self.assertEqual(h.result.state, "SLEW")
            results.append((h.now, h.result.accepted_cue, events))
        self.assertEqual(results[0], results[1])


if __name__ == "__main__":
    unittest.main()
