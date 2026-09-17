"""Development settings can be frozen; evaluation cannot silently retune them."""

from dataclasses import replace
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from src.experiments.protocol import (ExperimentProtocol, Phase, freeze_protocol,
                                      load_simulation_protocol, read_frozen)
from src.experiments.recording import ExperimentRun
from src.experiments.simulate import main


class ProtocolTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name)
        self.protocol = load_simulation_protocol()

    def freeze(self):
        return freeze_protocol(self.path / "frozen.json", self.protocol, phase=Phase.DEVELOPMENT,
                               source_run_ids=["development_fixture"],
                               selection_note="Synthetic mechanics fixture; not a physical baseline selection")

    def test_round_trip_and_evaluation_requires_frozen_protocol(self):
        self.assertEqual(ExperimentProtocol.from_dict(self.protocol.to_dict()).sha256, self.protocol.sha256)
        with self.assertRaisesRegex(ValueError, "requires a frozen"):
            ExperimentRun(self.path / "unfrozen", self.protocol, phase=Phase.EVALUATION)
        frozen = self.freeze()
        self.assertEqual(read_frozen(self.path / "frozen.json"), frozen)
        with ExperimentRun(self.path / "evaluation", self.protocol, phase=Phase.EVALUATION, frozen=frozen) as run:
            self.assertEqual(run.metadata["data_kind"], "simulation")
            self.assertIn("SIMULATION ONLY", run.metadata["label"])

    def test_any_shared_setting_or_fixed_width_change_is_rejected(self):
        frozen = self.freeze()
        changes = [replace(self.protocol, search=replace(self.protocol.search, fixed_half_width_deg=24)),
                   replace(self.protocol, integration=replace(self.protocol.integration, dwell_seconds=2)),
                   replace(self.protocol, control=replace(self.protocol.control, slew_speed=25))]
        for changed in changes:
            with self.subTest(changed=changed), self.assertRaisesRegex(ValueError, "differ from"):
                ExperimentRun(self.path / "bad", changed, phase=Phase.EVALUATION, frozen=frozen)

    def test_modified_freeze_file_and_software_change_are_detected(self):
        frozen = self.freeze()
        frozen["selection_note"] = "modified after freezing"
        (self.path / "tampered.json").write_text(json.dumps(frozen))
        with self.assertRaisesRegex(ValueError, "fingerprint"):
            read_frozen(self.path / "tampered.json")
        frozen = read_frozen(self.path / "frozen.json")
        with patch("src.experiments.recording.software_metadata", return_value={}):
            with self.assertRaisesRegex(ValueError, "Software differs"):
                ExperimentRun(self.path / "bad", self.protocol, phase=Phase.EVALUATION, frozen=frozen)

    def test_cannot_select_from_evaluation_or_freeze_injected_physical_calibration(self):
        for p, phase in ((self.protocol, Phase.EVALUATION),
                         (replace(self.protocol, data_kind="physical"), Phase.DEVELOPMENT)):
            with self.assertRaises(ValueError):
                freeze_protocol(self.path / "bad.json", p, phase=phase,
                                source_run_ids=["fixture"], selection_note="test")
        self.freeze()
        with self.assertRaises(FileExistsError):
            self.freeze()

    def test_selection_provenance_and_calibration_hash_types_are_validated(self):
        for ids, note in (("run-id", "note"), ([1], "note"), (["run"], None), ([], "note")):
            with self.subTest(ids=ids, note=note), self.assertRaises(ValueError):
                freeze_protocol(self.path / "bad.json", self.protocol, phase=Phase.DEVELOPMENT,
                                source_run_ids=ids, selection_note=note)
        with self.assertRaises(ValueError):
            replace(self.protocol, calibration_sha256=123)

    def test_cli_development_selection_freeze_and_simulated_evaluation(self):
        freeze = self.path / "selected.json"
        args = ["simulate", "--scenario", "accurate_small", "--fixed-half-width", "24",
                "--freeze", str(freeze), "--selection-note", "Synthetic width setting only",
                "--output", str(self.path / "development")]
        with patch("sys.argv", args), patch("builtins.print"):
            self.assertEqual(main(), 0)
        frozen = read_frozen(freeze)
        self.assertEqual(frozen["protocol"]["search"]["fixed_half_width_deg"], 24)
        args = ["simulate", "--phase", "evaluation", "--frozen", str(freeze),
                "--scenario", "accurate_small", "--output", str(self.path / "evaluation")]
        with patch("sys.argv", args), patch("builtins.print"):
            self.assertEqual(main(), 0)
        meta = json.loads((self.path / "evaluation/run.json").read_text())
        self.assertEqual(meta["phase"], "evaluation")
        self.assertEqual(meta["data_kind"], "simulation")
        self.assertEqual(meta["protocol_sha256"], frozen["protocol_sha256"])
        with patch("sys.argv", args + ["--fixed-half-width", "10"]), patch("sys.stderr"), self.assertRaises(SystemExit):
            main()


if __name__ == "__main__":
    unittest.main()
