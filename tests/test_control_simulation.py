"""End-to-end scenarios use real M2 processing and M1 target selection, in memory."""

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

    def test_actual_m2_cue_moves_camera_then_m1_confirms_target(self):
        summary, rows = self.results["cue_track"]
        states = [entry["state"] for entry in summary["transitions"]]
        self.assertEqual(states, ["HOMING", "LISTEN", "SLEW", "SEARCH", "TRACK"])
        accepted = next(r for r in rows if r["accepted_cue_t"] is not None)
        self.assertLess(abs(accepted["accepted_cue_azimuth_deg"] - 45), 2)
        self.assertLessEqual(accepted["t"] - accepted["accepted_cue_t"], 0.3)
        self.assertTrue(all(r["pan_deg"] == 0 for r in rows if r["t"] <= accepted["t"]))
        self.assertGreater(rows[-1]["pan_deg"], 50)
        self.assertGreater(rows[-1]["tilt_deg"], 4)
        self.assertTrue(all(r["locked_target_id"] == 7 for r in rows if r["state"] == "TRACK"))
        for a, b in zip(rows, rows[1:]):
            self.assertLessEqual(abs(b["pan_deg"] - a["pan_deg"]), 30 * (b["t"] - a["t"]) + 1e-8)

    def test_stale_capture_timestamp_stops_before_loss_and_position_holds(self):
        summary, rows = self.results["stale_observation"]
        holds = [r for r in rows if r["t"] > 4 and r["state"] == "TRACK" and r["stop_confirmed"]]
        self.assertTrue(holds)
        first = holds[0]
        self.assertGreater(first["observation_age"], 0.3)
        self.assertLessEqual(first["observation_age"], 0.35 + 1e-9)
        lost = next(r for r in rows if r["state"] == "LOST")
        self.assertAlmostEqual(lost["observation_age"], 1.0)
        self.assertEqual({(r["pan_deg"], r["tilt_deg"]) for r in rows if r["t"] >= first["t"]},
                         {(first["pan_deg"], first["tilt_deg"])})
        self.assertTrue(summary["exit_stop_confirmed"])

    def test_replay_is_exactly_reproducible(self):
        again = run_scenario("cue_track", self.profile)
        self.assertEqual(again, self.results["cue_track"])

    def test_changed_simulation_dynamics_do_not_silently_claim_success(self):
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
            self.assertIn("audio_config", report)
            self.assertEqual(report["scenarios"][0]["final_state"], "STOPPED")
            self.assertTrue((output / "manual_stop.csv").read_text().startswith("t,state,reason"))
            original = (output / "summary.json").read_bytes()
            with patch("sys.argv", args), patch("sys.stderr"), self.assertRaises(SystemExit) as error:
                main()
            self.assertEqual(error.exception.code, 1)
            self.assertEqual((output / "summary.json").read_bytes(), original)


if __name__ == "__main__":
    unittest.main()
