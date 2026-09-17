"""Run inspection, display freshness, and operator failures without GUI/hardware."""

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
from src.ui.display import ensure_display
from src.ui.replay import main as replay_main, render_snapshot, replay_ticks


class RecordedOperationsTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / "run"
        p = load_simulation_protocol()
        p = replace(p, integration=replace(p.integration, acquisition_timeout=2))
        with ExperimentRun(self.path, p, phase=Phase.DEVELOPMENT) as run:
            for mode in SearchStrategy:
                run_trial(run, Scenario("timeout", 45, 45, 5, visible=False), mode)

    def test_inspector_retains_timeout_attempts_and_detects_changed_csv(self):
        result = inspect_run(self.path)
        self.assertTrue(result["valid"], result["errors"])
        self.assertEqual(result["outcomes"], {"timeout": 3})
        csv = self.path / "trials.csv"
        csv.write_text(csv.read_text().replace("acquisition_timeout", "changed_reason", 1))
        self.assertFalse(inspect_run(self.path)["valid"])

    def test_inspector_identifies_incomplete_raw_attempt(self):
        records = (self.path / "events.jsonl").read_text().splitlines()
        (self.path / "events.jsonl").write_text("\n".join(records[:-1]) + "\n")
        result = inspect_run(self.path)
        self.assertFalse(result["valid"])
        self.assertTrue(any("Incomplete attempt" in error for error in result["errors"]))

    def test_replay_selects_one_trial_and_reports_final_timeout(self):
        items = list(replay_ticks(self.path, "timeout_audio_adaptive"))
        self.assertTrue(all(item["trial_id"] == "timeout_audio_adaptive" for item in items))
        self.assertEqual(items[-1]["outcome"], "timeout")
        self.assertIsNone(items[-1]["acquired"])
        self.assertTrue(items[-1]["exit_stop"])
        with self.assertRaisesRegex(ValueError, "No recorded ticks"):
            list(replay_ticks(self.path, "missing"))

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

    def test_play_restart_and_quit_only_replay_records(self):
        times = []
        def view(**kwargs):
            times.append(kwargs["snapshot"]["t"])
            return np.zeros((2, 2, 3), dtype=np.uint8)
        with patch("sys.argv", ["replay", str(self.path)]), \
                patch("src.ui.replay.ensure_display"), patch("src.ui.replay.cv2.namedWindow"), \
                patch("src.ui.replay.cv2.destroyWindow"), patch("src.ui.replay.cv2.imshow"), \
                patch("src.ui.replay.cv2.getWindowProperty", return_value=1), \
                patch("src.ui.replay.cv2.waitKey", side_effect=[ord(" "), ord("r"), ord("q")]), \
                patch("src.ui.replay.render_snapshot", side_effect=view):
            self.assertEqual(replay_main(), 0)
        self.assertEqual(times, [0, 0.05, 0])


class ViewFreshnessTests(unittest.TestCase):
    def snapshot(self, age=0.05):
        return {"t": 2, "state": "TRACK", "observation_age": age,
                "target": {"frame_id": 4, "valid": True, "bbox": (100, 80, 200, 160)},
                "events": ()}

    def box_pixels(self, **kwargs):
        canvas = render_snapshot(self.snapshot(kwargs.pop("age", 0.05)), trial_id="fixture",
                                 label="SIMULATION", frame_size=(320, 240), **kwargs)
        return np.count_nonzero(np.all(canvas[126:476, 24:584] == (100, 215, 150), axis=2))

    def test_stale_or_mismatched_boxes_are_not_drawn_and_input_image_is_unchanged(self):
        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        self.assertGreater(self.box_pixels(frame=frame, frame_id=4), 0)
        self.assertEqual(self.box_pixels(frame=frame, frame_id=5), 0)
        self.assertEqual(self.box_pixels(frame=frame, frame_id=4, age=0.31), 0)
        self.assertEqual(np.count_nonzero(frame), 0)

    def test_malformed_frame_has_clear_validation_error(self):
        with self.assertRaisesRegex(ValueError, "BGR"):
            render_snapshot(self.snapshot(), trial_id="fixture", label="test", frame=np.zeros((3, 3)))

    def test_failed_native_display_probe_is_a_catchable_error(self):
        result = SimpleNamespace(returncode=-6, stderr="xcb could not initialize")
        with patch.dict("os.environ", {"DISPLAY": ":fixture"}), \
                patch("src.ui.display.subprocess.run", return_value=result), \
                self.assertRaisesRegex(RuntimeError, "xcb"):
            ensure_display()


class CommandTests(unittest.TestCase):
    def test_forwarded_options_preserve_order(self):
        args = ["project.py", "audio", "--snr", "clean", "0", "--repeats", "1"]
        # This test exercises argument forwarding, not the fallback used when a
        # user launches the dispatcher outside a virtual environment. CI's Python
        # has sys.prefix == sys.base_prefix and no repository .venv, so make the
        # interpreter-selection precondition explicit here.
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
            self.assertEqual(report["checks"][0]["exit_code"], 1)
            with self.assertRaises(FileExistsError):
                project.readiness(args)


if __name__ == "__main__":
    unittest.main()
