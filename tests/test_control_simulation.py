"""End-to-end deterministic v1.4.3 simulation scenarios using 4-mic DOA & AngleSpaceTracker."""

from dataclasses import replace
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from src.integration.config import load_config
from src.integration.simulate import SCENARIOS, main, run_scenario


class SimulationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.profile = load_config()
        cls.results = {name: run_scenario(name, cls.profile) for name in SCENARIOS}

    def test_all_deterministic_scenarios_pass_their_behavior_checks(self):
        for name, (summary, rows) in self.results.items():
            with self.subTest(scenario=name):
                self.assertTrue(summary["passed"], summary["checks"])
                self.assertEqual(rows[-1]["t"], SCENARIOS[name])
                json.dumps(summary, allow_nan=False)

    def test_acquire_during_slew_interrupts_motion_into_track(self):
        summary, rows = self.results["acquire_during_slew"]
        self.assertTrue(summary["checks"]["braked_during_slew"])
        track_row = next(r for r in rows if r["state"] == "TRACK")
        self.assertTrue(track_row["cue_hit"])

    def test_actual_4mic_cue_moves_camera_then_angle_space_tracker_locks(self):
        summary, rows = self.results["cue_track"]
        accepted = next(r for r in rows if r["accepted_cue_t_end"] is not None)
        self.assertLess(abs(accepted["accepted_cue_azimuth_deg"] - 45), 3)
        self.assertEqual(accepted["accepted_cue_drone_prob"], 0.9)
        self.assertGreater(rows[-1]["pan_deg"], 50)
        self.assertGreater(rows[-1]["tilt_deg"], 2)

    def test_stale_frame_triggers_frame_stale_timeout_and_holds_position(self):
        summary, rows = self.results["stale_observation"]
        lost = next(r for r in rows if r["state"] == "LOST")
        self.assertEqual(lost["reason"], "frame_stale_timeout")
        self.assertGreaterEqual(lost["observation_age"], self.profile.integration.frame_stale_timeout_s)
        self.assertTrue(summary["exit_stop_confirmed"])

    def test_replay_is_exactly_reproducible(self):
        self.assertEqual(run_scenario("cue_track", self.profile), self.results["cue_track"])

    def test_slow_motor_triggers_motion_timeout(self):
        slow = replace(self.profile, simulation=replace(self.profile.simulation, motor_speed_deg_s=5))
        summary, _ = run_scenario("cue_track", slow)
        self.assertFalse(summary["passed"])
        self.assertEqual(summary["final_state"], "FAULT")
        self.assertEqual(summary["final_reason"], "motion_timeout")

    def test_cli_writes_labeled_reports_and_preserves_existing_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "simulation"
            args = ["simulate", "--scenario", "manual_stop", "--output", str(output)]
            with patch("sys.argv", args), patch("builtins.print"):
                self.assertEqual(main(), 0)
            report = json.loads((output / "summary.json").read_text())
            self.assertIn("SIMULATION ONLY", report["label"])
            self.assertEqual(report["scenarios"][0]["final_state"], "STOPPED")
            original = (output / "summary.json").read_bytes()
            with patch("sys.argv", args), patch("sys.stderr"), self.assertRaises(SystemExit) as error:
                main()
            self.assertEqual(error.exception.code, 1)
            self.assertEqual((output / "summary.json").read_bytes(), original)


if __name__ == "__main__":
    unittest.main()
