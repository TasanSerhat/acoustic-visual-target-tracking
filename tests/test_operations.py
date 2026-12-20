"""Run inspection, UI display freshness, main dry-run, and dispatcher tests (v1.4.3)."""

from dataclasses import replace
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from scripts import project
from src.experiments.inspect import inspect_run
from src.experiments.protocol import Phase, load_simulation_protocol
from src.experiments.recording import ExperimentRun
from src.experiments.simulate import Scenario, run_trial
from src.integration.strategies import SearchStrategy
from src.main import DEFAULT_SYSTEM_CONFIG, load_system_bundle
from src.ui.display import ensure_display
from src.ui.replay import main as replay_main, render_snapshot, replay_ticks


class RecordedOperationsTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / "run"
        p = load_simulation_protocol()
        p = replace(p, integration=replace(p.integration, acquisition_timeout=2.0))
        with ExperimentRun(self.path, p, phase=Phase.DEVELOPMENT) as run:
            for mode in SearchStrategy:
                run_trial(run, Scenario("timeout", 45.0, 45.0, visible=False), mode)

    def test_inspector_retains_timeout_attempts_and_detects_changed_csv(self):
        result = inspect_run(self.path)
        self.assertTrue(result["valid"], result["errors"])
        self.assertEqual(result["outcomes"], {"timeout": 2})
        csv_file = self.path / "trials.csv"
        csv_file.write_text(csv_file.read_text().replace("acquisition_timeout", "changed_reason", 1))
        self.assertFalse(inspect_run(self.path)["valid"])

    def test_inspector_identifies_incomplete_raw_attempt(self):
        records = (self.path / "events.jsonl").read_text().splitlines()
        (self.path / "events.jsonl").write_text("\n".join(records[:-1]) + "\n")
        result = inspect_run(self.path)
        self.assertFalse(result["valid"])
        self.assertTrue(any("Incomplete attempt" in error for error in result["errors"]))

    def test_replay_selects_one_trial_and_reports_final_timeout(self):
        items = list(replay_ticks(self.path, "timeout_audio_guided"))
        self.assertTrue(all(item["trial_id"] == "timeout_audio_guided" for item in items))
        self.assertEqual(items[-1]["outcome"], "timeout")
        self.assertIsNone(items[-1]["acquired"])
        self.assertTrue(items[-1]["exit_stop"])

    def test_render_saves_new_png_headlessly_and_refuses_overwrite(self):
        png = self.path / "replay.png"
        args = ["replay", str(self.path), "--render", str(png)]
        with patch("sys.argv", args), patch("src.ui.replay.ensure_display") as display, patch("builtins.print"):
            self.assertEqual(replay_main(), 0)
        display.assert_not_called()
        content = png.read_bytes()
        self.assertTrue(content.startswith(b"\x89PNG"))
        with patch("sys.argv", args), patch("sys.stderr"), self.assertRaises(SystemExit):
            replay_main()
        self.assertEqual(png.read_bytes(), content)


class ViewFreshnessAndMainConfigTests(unittest.TestCase):
    def snapshot(self, age=0.05):
        return {
            "t": 2.0, "state": "TRACK", "search_strategy": "AUDIO_GUIDED", "observation_age": age,
            "target": {"frame_id": 4, "valid": True, "bbox": (100, 80, 200, 160), "target_id": 1, "confidence": 0.9, "target_bearing_deg": 12.0},
            "events": (),
        }

    def box_pixels(self, **kwargs):
        canvas = render_snapshot(self.snapshot(kwargs.pop("age", 0.05)), trial_id="fixture",
                                 label="SIMULATION", frame_size=(320, 240), **kwargs)
        return np.count_nonzero(np.all(canvas[118:478, 24:624] == (95, 215, 145), axis=2))

    def test_stale_or_mismatched_boxes_are_not_drawn(self):
        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        self.assertGreater(self.box_pixels(frame=frame, frame_id=4), 0)
        self.assertEqual(self.box_pixels(frame=frame, frame_id=5), 0)
        self.assertEqual(self.box_pixels(frame=frame, frame_id=4, age=1.05), 0)
        self.assertEqual(np.count_nonzero(frame), 0)

    def test_failed_native_display_probe_is_catchable(self):
        result = SimpleNamespace(returncode=-6, stderr="xcb could not initialize")
        with patch.dict("os.environ", {"DISPLAY": ":fixture"}), \
                patch("src.ui.display.subprocess.run", return_value=result), \
                self.assertRaisesRegex(RuntimeError, "xcb"):
            ensure_display()

    def test_system_yaml_and_profiles_load_cleanly_without_hardware(self):
        bundle = load_system_bundle(DEFAULT_SYSTEM_CONFIG)
        self.assertFalse(bundle["calibrated"])
        self.assertEqual(bundle["vision"].imgsz, 960)
        self.assertEqual(bundle["audio"].sample_rate, 16000)
        self.assertEqual(bundle["control"].max_step_deg, 1.5)
        drone_bundle = load_system_bundle(DEFAULT_SYSTEM_CONFIG, profile_override=DEFAULT_SYSTEM_CONFIG.parent / "drone.yaml", mode_override="AUDIO_GUIDED")
        self.assertEqual(drone_bundle["vision"].target_class, "drone")
        self.assertEqual(drone_bundle["strategy"], SearchStrategy.AUDIO_GUIDED)

    def test_main_sim_servos_dry_run_exits_zero(self):
        from src.main import main as app_main

        with patch("sys.argv", ["src.main", "--config", str(DEFAULT_SYSTEM_CONFIG), "--mode", "AUDIO_GUIDED", "--sim-servos", "--dry-run"]), \
                patch("builtins.print"):
            self.assertEqual(app_main(), 0)


class CommandTests(unittest.TestCase):
    def test_forwarded_options_preserve_order(self):
        args = ["project.py", "audio", "--snr", "clean", "0", "--repeats", "1"]
        with patch("sys.argv", args), patch.object(project.sys, "prefix", "/test/venv"), \
                patch.object(project.sys, "base_prefix", "/test/base"), \
                patch.object(project, "python") as call:
            self.assertEqual(project.main(), 0)
        call.assert_called_once_with("-m", "src.audio.validate", "--snr", "clean", "0", "--repeats", "1")

    def test_failed_readiness_leaves_report_and_does_not_overwrite_it(self):
        with tempfile.TemporaryDirectory() as temp:
            args = SimpleNamespace(output=Path(temp) / "ready", vision_source=None, ci_python=None, device="cpu")
            with patch.object(project.subprocess, "run", return_value=SimpleNamespace(returncode=1)), \
                    patch("builtins.print"), self.assertRaises(RuntimeError):
                project.readiness(args)
            report = json.loads((args.output / "readiness.json").read_text())
            self.assertEqual(report["status"], "failed")
            with self.assertRaises(FileExistsError):
                project.readiness(args)


if __name__ == "__main__":
    unittest.main()
