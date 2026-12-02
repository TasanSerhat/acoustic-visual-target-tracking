"""Mode A/B trial recording, v1.4.3 trials.csv schema, failure preservation, and SessionRecorder tests."""

import csv
from dataclasses import replace
import json
from pathlib import Path
import tempfile
import unittest
import wave
from unittest.mock import Mock, patch

import numpy as np

from src.control.pantilt import JointState, SimulatedPanTilt
from src.experiments.protocol import Phase, load_simulation_protocol
from src.experiments.recording import ExperimentRun
from src.experiments.simulate import EDGE_SCENARIOS, PAIRED_SCENARIOS, Scenario, run_trial
from src.experiments.trial import Trial
from src.integration.coordinator import State, SystemSnapshot
from src.integration.strategies import SearchStrategy
from src.logging_io.recorder import SessionRecorder, next_run_directory


class MatchedABSimulationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.path = Path(cls.temp.name) / "run"
        cls.protocol = load_simulation_protocol()
        cls.subset = PAIRED_SCENARIOS[:3] + EDGE_SCENARIOS
        cls.results = {}
        with ExperimentRun(cls.path, cls.protocol, phase=Phase.DEVELOPMENT) as run:
            for scene in cls.subset:
                for mode in SearchStrategy:
                    cls.results[scene.name, mode] = run_trial(run, scene, mode)
        cls.records = [json.loads(line) for line in (cls.path / "events.jsonl").read_text().splitlines()]

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def records_for(self, trial_id, kind):
        return [r for r in self.records if r["trial_id"] == trial_id and r["type"] == kind]

    def test_v143_trials_csv_schema_and_null_mode_a_cue_fields(self):
        required_cols = {
            "search_strategy", "t_start", "t_end", "drone_prob", "azimuth_deg",
            "valid_pairs", "rank", "condition", "residual_samples", "cue_hit",
            "acquisition_start", "acquisition_end", "acquisition_time",
            "pan_travel_deg", "measured_hfov_deg", "outcome", "failure_reason",
            "cue_error_deg", "fallback_count", "search_point_count", "target_track_coverage",
        }
        with (self.path / "trials.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), len(self.subset) * 2)
        self.assertTrue(required_cols <= set(rows[0].keys()))
        self.assertNotIn("acoustic_quality", rows[0])
        self.assertNotIn("supplied_uncertainty_deg", rows[0])
        for row in rows:
            if row["search_strategy"] == "VISION_ONLY":
                for col in ("t_start", "t_end", "drone_prob", "azimuth_deg",
                            "valid_pairs", "rank", "condition", "residual_samples", "cue_hit", "cue_error_deg"):
                    self.assertEqual(row[col], "", f"Mode A should have null {col}")

    def test_mode_b_cue_hit_and_fallback_distinguished_accurately(self):
        hit_row = self.results[PAIRED_SCENARIOS[0].name, SearchStrategy.AUDIO_GUIDED]
        self.assertEqual(hit_row["outcome"], "success")
        self.assertEqual(hit_row["cue_hit"], 1)
        self.assertEqual(hit_row["fallback_count"], 0)

        wrong = self.results["wrong_cue_fallback", SearchStrategy.AUDIO_GUIDED]
        self.assertEqual(wrong["outcome"], "success")
        self.assertEqual(wrong["cue_hit"], 0)
        self.assertGreaterEqual(wrong["fallback_count"], 1)

        low_prob = self.results["low_drone_prob", SearchStrategy.AUDIO_GUIDED]
        self.assertEqual(low_prob["cue_hit"], 0)
        self.assertGreater(low_prob["rejected_cue_count"], 0)
        self.assertEqual(low_prob["fallback_count"], 1)

    def test_independent_raw_tick_reconstruction_matches_summary(self):
        for (scene, mode), row in self.results.items():
            with self.subTest(scene=scene, mode=mode):
                ticks = self.records_for(row["trial_id"], "tick")
                initial = self.records_for(row["trial_id"], "initial_feedback")[0]["joints"]["pan"]["angle_deg"]
                pans = [initial] + [r["snapshot"]["joints"]["pan"]["angle_deg"] for r in ticks]
                travel = sum(abs(b - a) for a, b in zip(pans, pans[1:]))
                first_track = next((r["t"] for r in ticks if r["snapshot"]["state"] == "TRACK"), None)
                self.assertAlmostEqual(travel, row["total_pan_travel_deg"])
                self.assertEqual(first_track, row["acquisition_time"])
                self.assertTrue(row["exit_stop_confirmed"])
                self.assertNotEqual(row["terminal_state"], "FAULT")


class TrialFailureAndSessionRecorderTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / "run"
        self.p = load_simulation_protocol()

    def test_same_timeout_budget_for_mode_a_and_b(self):
        p = replace(self.p, integration=replace(self.p.integration, acquisition_timeout=2.0))
        with ExperimentRun(self.path, p, phase=Phase.CALIBRATION) as run:
            for mode in SearchStrategy:
                row = run_trial(run, Scenario("timeout", 45.0, 45.0, visible=False), mode)
                self.assertTrue(row["timeout"])
                self.assertEqual(row["outcome"], "timeout")
                self.assertIsNone(row["acquisition_time"])
                self.assertEqual(row["censored_acquisition_time"], 2.0)
        self.assertEqual(len(run.trials), 2)

    def test_caller_exception_records_error_and_stops_motor(self):
        motor = SimulatedPanTilt(self.p.control, speed_deg_s=60.0, watchdog_seconds=0.5)
        with ExperimentRun(self.path, self.p, phase=Phase.DEVELOPMENT) as run:
            with self.assertRaisesRegex(RuntimeError, "producer failed"):
                with Trial(run, "err_trial", SearchStrategy.AUDIO_GUIDED, adapter=motor,
                           reset_vision=Mock(), reset_audio=Mock(), condition_id="c1") as trial:
                    trial.tick(0.0)
                    raise RuntimeError("producer failed")
            self.assertEqual(run.trials[0]["outcome"], "error")
            self.assertTrue(run.trials[0]["exit_stop_confirmed"])

    def test_session_recorder_writes_v143_artifacts_without_blocking(self):
        out_dir = next_run_directory(Path(self.temp.name) / "sessions")
        snap = SystemSnapshot(
            t=1.0, state=State.LISTEN, reason="ready", search_strategy=SearchStrategy.AUDIO_GUIDED,
            acoustic_cue=None, accepted_cue=None, target=None,
            joints=JointState.from_angles(1.0, 5.0, 0.0), command=None,
            capture_fps=30.0, inference_fps=25.0, record_state=True,
            locked_target_id=None, observation_age=None, stop_confirmed=True,
            events=("IDLE->LISTEN: ready",), search_plan=None, search_goal=None,
            search_step=0, cue_hit=False, in_fallback=False,
        )
        with SessionRecorder(out_dir, {"mode": "AUDIO_GUIDED"}, record_audio=True, audio_channels=6) as rec:
            rec.log_snapshot(snap)
            rec.log_video_frame(frame_id=0, t_frame=1.0, t_result=1.02, dropped_frames=0, capture_fps=30.0, inference_fps=25.0)
            rec.log_audio_block(np.zeros((512, 6), dtype=np.float32))
        meta = json.loads((out_dir / "metadata.json").read_text())
        self.assertEqual(meta["status"], "complete")
        self.assertTrue((out_dir / "telemetry.csv").is_file())
        self.assertTrue((out_dir / "events.jsonl").is_file())
        self.assertTrue((out_dir / "video_frames.csv").is_file())
        with wave.open(str(out_dir / "audio.wav"), "rb") as wf:
            self.assertEqual((wf.getnchannels(), wf.getframerate(), wf.getnframes()), (6, 16000, 512))


if __name__ == "__main__":
    unittest.main()
