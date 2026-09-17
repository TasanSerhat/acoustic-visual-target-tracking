"""Trial records, independently calculated metrics, fairness and failure visibility."""

import csv
from dataclasses import asdict, replace
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from src.audio.processor import AcousticCue
from src.control.pantilt import JointState, SimulatedPanTilt
from src.experiments.protocol import Phase, load_simulation_protocol
from src.experiments.recording import ExperimentRun
from src.experiments.simulate import SCENARIOS, Scenario, run_trial
from src.experiments.trial import Trial
from src.integration.strategies import SearchStrategy
from src.vision.target import TargetObservation


class MatchedSimulationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.path = Path(cls.temp.name) / "run"
        cls.protocol = load_simulation_protocol()
        cls.results = {}
        with ExperimentRun(cls.path, cls.protocol, phase=Phase.DEVELOPMENT) as run:
            for scene in SCENARIOS:
                for mode in SearchStrategy:
                    cls.results[scene.name, mode] = run_trial(run, scene, mode)
        cls.records = [json.loads(line) for line in (cls.path / "events.jsonl").read_text().splitlines()]

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def records_for(self, trial_id, kind):
        return [r for r in self.records if r["trial_id"] == trial_id and r["type"] == kind]

    def test_independent_raw_tick_reconstruction_of_time_motion_and_cost(self):
        for (scene, mode), row in self.results.items():
            with self.subTest(scene=scene, mode=mode):
                ticks = self.records_for(row["trial_id"], "tick")
                initial = self.records_for(row["trial_id"], "initial_feedback")[0]["joints"]["pan_deg"]
                pans = [initial] + [r["snapshot"]["joints"]["pan_deg"] for r in ticks]
                travel = sum(abs(b - a) for a, b in zip(pans, pans[1:]))
                first_track = next((r["t"] for r in ticks if r["snapshot"]["state"] == "TRACK"), None)
                self.assertAlmostEqual(travel, row["total_pan_travel_deg"])
                self.assertEqual(first_track, row["acquisition_time_seconds"])
                self.assertEqual(row["budget_penalized_cost_seconds"], first_track if first_track is not None else 15)
                self.assertTrue(row["exit_stop_confirmed"])
                self.assertNotEqual(row["terminal_state"], "FAULT")

    def test_known_errors_and_sector_miss_are_distinct(self):
        b = self.results["large_error_large", SearchStrategy.AUDIO_FIXED]
        c = self.results["large_error_large", SearchStrategy.AUDIO_ADAPTIVE]
        self.assertEqual(b["absolute_doa_error_deg"], 45)
        self.assertEqual(c["absolute_doa_error_deg"], 45)
        self.assertTrue(b["sector_miss"])
        self.assertFalse(c["sector_miss"])
        self.assertTrue(b["acquisition_success"])  # Miss then full-sector fallback succeeds.
        self.assertEqual(b["fallback_count"], 1)
        self.assertEqual(c["fallback_count"], 0)
        # Broadening a sector need not improve acquisition time.
        self.assertGreater(c["acquisition_time_seconds"], b["acquisition_time_seconds"])

    def test_narrow_adaptive_extent_uses_fewer_actual_initial_steps(self):
        b = self.results["narrow_empty", SearchStrategy.AUDIO_FIXED]
        c = self.results["narrow_empty", SearchStrategy.AUDIO_ADAPTIVE]
        self.assertLess(c["initial_search_steps"], b["initial_search_steps"])
        self.assertEqual(c["supplied_uncertainty_deg"], 5)
        self.assertEqual(c["search_half_width_deg"], 5)
        self.assertEqual(b["search_half_width_deg"], 30)

    def test_identical_scene_and_input_schedules_are_preserved_across_modes(self):
        for scene in SCENARIOS:
            rows = [self.results[scene.name, m] for m in SearchStrategy]
            inputs = [self.records_for(row["trial_id"], "input") for row in rows]
            common_length = min(map(len, inputs))
            cues = [[(r["t"], r["cue"], r["truth_azimuth_deg"], r["cue_truth_azimuth_deg"])
                     for r in records[:common_length]] for records in inputs]
            self.assertEqual(cues[0], cues[1])
            self.assertEqual(cues[1], cues[2])
            conditions = [self.records_for(row["trial_id"], "trial_start")[0]["condition"] for row in rows]
            self.assertEqual(conditions[0], conditions[1])
            self.assertEqual(conditions[1], conditions[2])

    def test_vision_only_ignores_cues_and_b_c_share_rejection_fallback(self):
        for scene in SCENARIOS:
            a = self.results[scene.name, SearchStrategy.VISION_ONLY]
            self.assertIsNone(a["acoustic_azimuth_deg"])
            self.assertIsNone(a["absolute_doa_error_deg"])
        for name in ("invalid_cue", "missing_uncertainty", "stale_cue"):
            b = self.results[name, SearchStrategy.AUDIO_FIXED]
            c = self.results[name, SearchStrategy.AUDIO_ADAPTIVE]
            for key in ("acquisition_time_seconds", "total_pan_travel_deg", "fallback_count", "rejected_cue_count"):
                self.assertEqual(b[key], c[key])
            self.assertGreater(b["rejected_cue_count"], 0)
            self.assertEqual(b["fallback_count"], 1)

    def test_all_failures_are_in_csv_and_jsonl_with_null_acquisition_time(self):
        with (self.path / "trials.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), len(SCENARIOS) * 3)
        failures = [r for r in rows if r["acquisition_success"] == "False"]
        self.assertEqual(len(failures), 6)
        self.assertTrue(all(r["acquisition_time_seconds"] == "" for r in failures))
        self.assertTrue(all(r["failure_reason"] == "search_exhausted" for r in failures))
        self.assertEqual(len([r for r in self.records if r["type"] == "trial_end"]), len(rows))
        self.assertEqual(len({r["protocol_sha256"] for r in rows}), 1)


class TrialFailureTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / "run"
        self.p = load_simulation_protocol()

    def motor(self, **kwargs):
        return SimulatedPanTilt(self.p.control, speed_deg_s=60, watchdog_seconds=0.5, **kwargs)

    def trial(self, run, adapter=None):
        return Trial(run, "trial", SearchStrategy.AUDIO_FIXED, adapter=adapter or self.motor(),
                     reset_vision=Mock(), reset_audio=Mock(), condition_id="failure_fixture")

    def test_same_timeout_budget_for_all_modes_and_failures_have_penalized_cost(self):
        p = replace(self.p, integration=replace(self.p.integration, acquisition_timeout=2.0))
        with ExperimentRun(self.path, p, phase=Phase.CALIBRATION) as run:
            for mode in SearchStrategy:
                row = run_trial(run, Scenario("timeout", 45, 45, 5, visible=False), mode)
                self.assertTrue(row["timeout"])
                self.assertFalse(row["acquisition_success"])
                self.assertEqual(row["end_t"], 2)
                self.assertIsNone(row["acquisition_time_seconds"])
                self.assertEqual(row["budget_penalized_cost_seconds"], 2)
        self.assertEqual(len(run.trials), 3)

    def test_caller_exception_preserves_trial_and_stops_motion(self):
        motor = self.motor()
        with ExperimentRun(self.path, self.p, phase=Phase.DEVELOPMENT) as run:
            with self.assertRaisesRegex(RuntimeError, "producer failed"):
                with self.trial(run, motor) as trial:
                    trial.tick(0)
                    raise RuntimeError("producer failed")
            self.assertEqual(run.trials[0]["outcome"], "error")
            self.assertIn("producer failed", run.trials[0]["failure_reason"])
            self.assertTrue(run.trials[0]["exit_stop_confirmed"])
            self.assertEqual(motor.target.mode, "hold")

    def test_recording_failure_at_start_attempts_stop_and_preserves_original_error(self):
        motor = self.motor()
        with self.assertRaisesRegex(OSError, "disk full") as raised:
            with ExperimentRun(self.path, self.p, phase=Phase.DEVELOPMENT) as run:
                with patch.object(run, "emit", side_effect=OSError("disk full")), \
                        patch.object(motor, "stop", wraps=motor.stop) as stop:
                    with self.trial(run, motor):
                        self.fail("Trial must not start without recording")
        stop.assert_called_once()
        self.assertIn("Trial cleanup also failed", raised.exception.__notes__[0])
        meta = json.loads((self.path / "run.json").read_text())
        self.assertEqual(meta["status"], "error")
        self.assertEqual(meta["incomplete_trials"], ["trial"])

    def test_run_closes_both_streams_and_keeps_primary_exception_on_close_failure(self):
        run = ExperimentRun(self.path, self.p, phase=Phase.DEVELOPMENT)
        stream = run._events
        def fail_after_close():
            stream.close()
            raise OSError("flush failed")
        run._events = Mock(close=Mock(side_effect=fail_after_close))
        with self.assertRaisesRegex(RuntimeError, "producer failed") as raised:
            with run:
                raise RuntimeError("producer failed")
        self.assertTrue(run._trials.closed)
        self.assertTrue(run.closed)
        self.assertIn("flush failed", raised.exception.__notes__[0])
        meta = json.loads((self.path / "run.json").read_text())
        self.assertEqual(meta["recording_errors"], ["flush failed"])
        self.assertEqual(meta["error"], "producer failed")

    def test_close_failure_without_other_error_is_not_reported_as_success(self):
        with self.assertRaisesRegex(OSError, "flush failed"):
            with ExperimentRun(self.path, self.p, phase=Phase.DEVELOPMENT) as run:
                run._events.close()
                run._events = Mock(close=Mock(side_effect=OSError("flush failed")))
        self.assertTrue(run._trials.closed)
        self.assertEqual(json.loads((self.path / "run.json").read_text())["status"], "error")

    def test_record_cannot_override_run_provenance(self):
        with ExperimentRun(self.path, self.p, phase=Phase.DEVELOPMENT) as run:
            run.emit({"type": "fixture", "run_id": "wrong", "phase": "evaluation", "data_kind": "physical"})
        row = json.loads((self.path / "events.jsonl").read_text())
        self.assertEqual((row["run_id"], row["phase"], row["data_kind"]),
                         (run.run_id, "development", "simulation"))

    def test_common_prepared_pose_is_checked_and_start_failure_is_recorded(self):
        with ExperimentRun(self.path, self.p, phase=Phase.DEVELOPMENT) as run:
            with self.trial(run, self.motor(pan_deg=20)) as trial:
                result = trial.tick(0)
                self.assertEqual(result.state, "FAULT")
            self.assertFalse(run.trials[0]["acquisition_success"])
            self.assertIn("prepared initial pose", run.trials[0]["failure_reason"])

    def test_rejected_nan_packet_is_logged_as_explicit_nonfinite_not_lost(self):
        with ExperimentRun(self.path, self.p, phase=Phase.DEVELOPMENT) as run:
            with self.trial(run) as trial:
                trial.tick(0)
                trial.tick(0.1, cue=AcousticCue(0.1, float("nan"), 0.9, 5, True),
                           acoustic_diagnostics={"source": "test", "residual": 2},
                           observation=TargetObservation(1, 0.1, 0.1, None, None, None, False))
        rows = [json.loads(line) for line in (self.path / "events.jsonl").read_text().splitlines()]
        packet = next(r for r in rows if r["type"] == "input" and r["cue"])
        self.assertEqual(packet["cue"]["azimuth_deg"], {"nonfinite": "nan"})
        self.assertEqual(packet["acoustic_diagnostics"]["residual"], 2)
        self.assertEqual(run.trials[0]["rejected_cue_count"], 1)

    def test_run_directory_and_trial_ids_never_overwrite(self):
        with ExperimentRun(self.path, self.p, phase=Phase.DEVELOPMENT) as run:
            with self.trial(run) as trial:
                trial.tick(0)
            with self.assertRaises(ValueError):
                with self.trial(run):
                    pass
        with self.assertRaises(FileExistsError):
            ExperimentRun(self.path, self.p, phase=Phase.DEVELOPMENT)

    def test_small_sector_can_miss_truth_while_fov_still_acquires_target(self):
        p = replace(self.p, search=replace(self.p.search, fixed_half_width_deg=5))
        with ExperimentRun(self.path, p, phase=Phase.DEVELOPMENT) as run:
            row = run_trial(run, Scenario("fov_spill", 45, 35, 5), SearchStrategy.AUDIO_FIXED)
        self.assertEqual(row["absolute_doa_error_deg"], 10)
        self.assertTrue(row["sector_miss"])
        self.assertTrue(row["acquisition_success"])
        self.assertEqual(row["fallback_count"], 0)

    def test_real_m2_diagnostics_can_be_logged_with_separately_injected_uncertainty(self):
        from src.audio.config import SYNTHETIC_CONFIG, load_config
        from src.audio.processor import AudioProcessor
        from src.audio.synthetic import simulate_plane_wave

        cfg = load_config(SYNTHETIC_CONFIG)
        samples = simulate_plane_wave(cfg.positions_m, 30, n_samples=cfg.window_size,
                                      sample_rate=cfg.sample_rate, sound_speed=cfg.sound_speed,
                                      band_hz=cfg.band_hz, snr_db=10, seed=42).samples
        processor = AudioProcessor(cfg)
        with ExperimentRun(self.path, self.p, phase=Phase.DEVELOPMENT) as run:
            with self.trial(run) as trial:
                trial.tick(0)
                for i in range(1, 6):
                    result = processor.process_window(samples, t_end=i / 10)
                    cue = replace(result.cue, uncertainty_deg=5) if result.cue else None
                    trial.tick(i / 10, cue=cue, acoustic_diagnostics={"estimate": asdict(result.estimate), "stability": result.stability},
                               observation=TargetObservation(i, i / 10, i / 10, None, None, None, False),
                               truth_azimuth_deg=30, cue_truth_azimuth_deg=30)
        rows = [json.loads(line) for line in (self.path / "events.jsonl").read_text().splitlines()]
        packet = next(r for r in rows if r["type"] == "input" and r["cue"])
        self.assertEqual(len(packet["acoustic_diagnostics"]["estimate"]["pairs"]), 15)
        self.assertIsNone(result.cue.uncertainty_deg)  # M2 remains uncalibrated.
        self.assertLess(run.trials[0]["absolute_doa_error_deg"], 2)

    def test_b_and_c_identical_extents_produce_identical_entire_control_traces(self):
        scene = Scenario("equal_extent", 45, 25, 30)
        with ExperimentRun(self.path, self.p, phase=Phase.DEVELOPMENT) as run:
            for mode in (SearchStrategy.AUDIO_FIXED, SearchStrategy.AUDIO_ADAPTIVE):
                run_trial(run, scene, mode)
        rows = [json.loads(line) for line in (self.path / "events.jsonl").read_text().splitlines()]
        traces = []
        for mode in (SearchStrategy.AUDIO_FIXED, SearchStrategy.AUDIO_ADAPTIVE):
            trace = []
            for row in rows:
                if row["type"] == "tick" and row["strategy"] == mode:
                    snapshot = dict(row["snapshot"])
                    snapshot.pop("search_strategy")
                    trace.append(snapshot)
            traces.append(trace)
        self.assertTrue(traces[0])
        self.assertEqual(traces[0], traces[1])

    def test_invalid_feedback_stays_in_raw_log_but_is_not_measured_pan_travel(self):
        motor = self.motor()
        with ExperimentRun(self.path, self.p, phase=Phase.DEVELOPMENT) as run:
            with self.trial(run, motor) as trial:
                motor.read_state = Mock(return_value=JointState(0.1, 500, 0, True))
                self.assertEqual(trial.tick(0.1).state, "FAULT")
        row = run.trials[0]
        self.assertEqual(row["total_pan_travel_deg"], 0)
        self.assertFalse(row["pan_travel_complete"])
        self.assertEqual(row["missing_feedback_samples"], 1)
        self.assertIn('"pan_deg": 500', (self.path / "events.jsonl").read_text())

    def test_doa_truth_uses_cue_time_and_alignment_but_sector_truth_uses_plan_time(self):
        p = replace(self.p, integration=replace(self.p.integration, audio_sign=-1, audio_offset_deg=10))
        with ExperimentRun(self.path, p, phase=Phase.DEVELOPMENT) as run:
            with self.trial(run) as trial:
                trial.tick(0)
                for i in range(1, 4):
                    now = i / 10
                    trial.tick(now, cue=AcousticCue(now, 30, 0.9, 5, True),
                               observation=TargetObservation(i, now, now, None, None, None, False),
                               cue_truth_azimuth_deg=-20, truth_azimuth_deg=50)
        self.assertEqual(run.trials[0]["absolute_doa_error_deg"], 0)
        self.assertTrue(run.trials[0]["sector_miss"])


if __name__ == "__main__":
    unittest.main()
