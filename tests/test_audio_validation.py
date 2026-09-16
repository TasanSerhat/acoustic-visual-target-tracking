"""Validate experiment accounting; robustness thresholds are not CI pass criteria."""

from dataclasses import replace
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from src.audio.config import SYNTHETIC_CONFIG, load_config
from src.audio.synthetic import SyntheticRecording
from src.audio.validate import error_metrics, main, run_validation


class ValidationTests(unittest.TestCase):
    def setUp(self):
        self.config = load_config(SYNTHETIC_CONFIG)

    def test_metrics_report_rejections_and_use_all_trials_for_success_fraction(self):
        stats = error_metrics([1.0, 10.0], total=4)
        self.assertEqual((stats["valid"], stats["invalid"]), (2, 2))
        self.assertEqual(stats["valid_fraction"], 0.5)
        self.assertEqual(stats["within_5_deg_fraction_all_trials"], 0.25)
        self.assertEqual(stats["mean_error_deg"], 5.5)
        self.assertEqual(stats["median_error_deg"], 5.5)
        self.assertEqual(stats["max_error_deg"], 10.0)
        empty = error_metrics([], total=4)
        self.assertEqual(empty["invalid"], 4)
        self.assertIsNone(empty["p90_error_deg"])
        json.dumps(empty, allow_nan=False)

    def test_small_real_pipeline_is_reproducible_and_counts_recordings_not_windows(self):
        arguments = dict(azimuths=[-179.0, 37.0], snrs=[None, 10.0], repeats=2, seed=421)
        rows, report = run_validation(self.config, **arguments)
        again, again_report = run_validation(self.config, **arguments)
        self.assertEqual(rows, again)
        self.assertEqual(report, again_report)
        self.assertEqual(len(rows), 8)
        self.assertEqual(report["conditions"]["trials"], 8)
        self.assertEqual(sum(g["raw"]["total"] for g in report["groups"]), 8)
        for row in rows:
            self.assertLess(row["cue_t"], row["raw_t_end"])
            self.assertIsNone(row["uncertainty_deg"])
            if row["snr_db"] == "clean":
                self.assertTrue(row["raw_valid"])
                self.assertTrue(row["cue_valid"])
                self.assertLess(row["raw_error_deg"], 2.0)
                self.assertLess(row["mean_pair_abs_error_samples"], 0.2)
            else:
                self.assertAlmostEqual(row["measured_snr_min_db"], 10.0, places=5)
                self.assertAlmostEqual(row["measured_snr_max_db"], 10.0, places=5)
        json.dumps(report, allow_nan=False)

    def test_explicit_eight_channel_map_preserves_results(self):
        args = dict(azimuths=[42.0], snrs=[None], repeats=1)
        rows, _ = run_validation(self.config, **args)
        mapped, _ = run_validation(replace(self.config, channel_indices=(6, 0, 4, 2, 5, 1)), **args)
        self.assertEqual(rows, mapped)

    def test_one_window_never_claims_ready_cue(self):
        rows, report = run_validation(self.config, azimuths=[30.0], snrs=[None], repeats=1, windows=1)
        self.assertTrue(rows[0]["raw_valid"])
        self.assertFalse(rows[0]["cue_valid"])
        self.assertIsNone(rows[0]["cue_quality"])
        self.assertEqual(report["groups"][0]["cue"]["invalid"], 1)

    def test_no_usable_pairs_produces_null_metrics_instead_of_nan(self):
        samples = np.zeros((9216, 6), dtype=np.float32)
        fixture = SyntheticRecording(samples, (0.0,) * 6, None)
        with patch("src.audio.validate.simulate_plane_wave", return_value=fixture):
            rows, report = run_validation(self.config, azimuths=[0.0], snrs=[None], repeats=1)
        self.assertFalse(rows[0]["raw_valid"])
        self.assertIsNone(report["groups"][0]["mean_pair_abs_error_samples_all_trials"])
        json.dumps(report, allow_nan=False)

    def test_invalid_experiment_conditions_are_rejected(self):
        args = dict(azimuths=[30.0], snrs=[None], repeats=1)
        for changes in ({"snrs": [None, None]}, {"snrs": [10, 10.0]}, {"snrs": []},
                        {"azimuths": []}, {"azimuths": [np.nan]}, {"repeats": 0},
                        {"windows": 0}, {"seed": -1}, {"elevation_deg": 90.0}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                run_validation(self.config, **{**args, **changes})

    def test_cli_refuses_to_overwrite_existing_report(self):
        with tempfile.TemporaryDirectory() as directory:
            marker = Path(directory) / "keep.txt"
            marker.write_text("preserve")
            with patch("sys.argv", ["validate", "--output", directory]), patch("sys.stderr"):
                with self.assertRaises(SystemExit) as exit_status:
                    main()
            self.assertEqual(exit_status.exception.code, 1)
            self.assertEqual(marker.read_text(), "preserve")
            self.assertEqual(list(Path(directory).iterdir()), [marker])


if __name__ == "__main__":
    unittest.main()
