"""Append-only raw JSONL and one CSV row per attempted trial, including failures.

The synchronous file sink is for offline experiments. Trial emits dictionaries;
a future live loop can queue that same boundary without changing the controller.
"""

import csv
from dataclasses import asdict, is_dataclass
from datetime import datetime, timezone
import json
from math import isfinite
from pathlib import Path
import re
from uuid import uuid4

from .protocol import ExperimentProtocol, Phase, software_metadata, validate_frozen


def json_record(value):
    """Invalid numeric inputs remain diagnosable without producing nonstandard JSON."""
    if is_dataclass(value):
        return json_record(asdict(value))
    if isinstance(value, dict):
        return {str(k): json_record(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_record(v) for v in value]
    if isinstance(value, float) and not isfinite(value):
        return {"nonfinite": str(value)}
    return value


class ExperimentRun:
    """All strategies in a run share one configuration and one logging path."""

    def __init__(self, output: Path, protocol: ExperimentProtocol, *, phase: Phase,
                 frozen: dict | None = None, run_id: str | None = None):
        self.phase = Phase(phase)
        self.protocol = ExperimentProtocol.from_dict(protocol.to_dict())
        self.protocol_sha256 = self.protocol.sha256
        software = software_metadata()
        if frozen is not None:
            validate_frozen(frozen, self.protocol)
            if frozen["software"] != software:
                raise ValueError("Software differs from frozen protocol; use a new development protocol")
        if self.phase == Phase.EVALUATION and frozen is None:
            raise ValueError("Evaluation requires a frozen development/calibration protocol")
        self.run_id = uuid4().hex if run_id is None else run_id
        if not isinstance(self.run_id, str) or not self.run_id.strip():
            raise ValueError("run_id must be nonempty")
        self.output = Path(output)
        self.output.mkdir(parents=True, exist_ok=False)
        self.metadata = {"schema_version": 1, "run_id": self.run_id, "phase": str(self.phase),
                         "data_kind": protocol.data_kind,
                         "label": ("SIMULATION ONLY; not evidence of C superiority or physical performance"
                                   if protocol.data_kind == "simulation" else "PHYSICAL EXPERIMENT"),
                         "created_utc": datetime.now(timezone.utc).isoformat(),
                         "protocol": self.protocol.to_dict(), "protocol_sha256": self.protocol_sha256,
                         "frozen_protocol": frozen, "software": software,
                         "status": "running"}
        self._writer = None
        self._ids = set()
        self._active = set()
        self.trials = []
        self.closed = False
        self._events = self._trials = None
        try:
            self._write_metadata()
            self._events = (self.output / "events.jsonl").open("x")
            self._trials = (self.output / "trials.csv").open("x", newline="")
        except BaseException as error:
            self.__exit__(type(error), error, error.__traceback__)
            raise

    def _write_metadata(self):
        # A failed update must not truncate the previous provenance record.
        temporary = self.output / "run.json.tmp"
        temporary.write_text(json.dumps(self.metadata, indent=2, allow_nan=False) + "\n")
        temporary.replace(self.output / "run.json")

    def begin(self, trial_id: str):
        if self.closed or self.protocol.sha256 != self.protocol_sha256:
            raise ValueError("Run is closed or its shared protocol has changed")
        if not isinstance(trial_id, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", trial_id):
            raise ValueError("Use a nonempty alphanumeric/underscore/hyphen trial ID")
        if trial_id in self._ids or self._active:
            raise ValueError("Trial IDs must be unique and trials run sequentially")
        self._ids.add(trial_id)
        self._active.add(trial_id)

    def emit(self, record: dict):
        if self.closed:
            raise ValueError("Run is closed")
        row = {**record, "schema_version": 1, "run_id": self.run_id, "phase": str(self.phase),
               "data_kind": self.protocol.data_kind}
        self._events.write(json.dumps(json_record(row), allow_nan=False) + "\n")
        if record.get("type") == "trial_start":
            self._events.flush()
            self.metadata["incomplete_trials"] = sorted(self._active)
            self._write_metadata()

    def complete(self, row: dict):
        if row["trial_id"] not in self._active:
            raise ValueError("Trial has not started or already finished")
        row = {**row, "run_id": self.run_id, "phase": str(self.phase), "data_kind": self.protocol.data_kind,
               "protocol_sha256": self.protocol_sha256}
        self.emit({"type": "trial_end", **row})
        if self._writer is None:
            self._writer = csv.DictWriter(self._trials, fieldnames=list(row))
            self._writer.writeheader()
        self._writer.writerow(row)
        self._events.flush()
        self._trials.flush()
        self._active.remove(row["trial_id"])
        self.trials.append(row)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        if self.closed:
            return
        failures = []
        for stream in (self._events, self._trials):
            if stream is not None:
                try:
                    stream.close()
                except Exception as error:
                    failures.append(error)
        self.closed = True
        self.metadata.update(status="error" if exc_type or self._active or failures else "complete",
                             completed_trials=len(self.trials), incomplete_trials=sorted(self._active),
                             error=str(exc_value) if exc_value is not None else None,
                             recording_errors=[str(error) for error in failures])
        try:
            self._write_metadata()
        except Exception as error:
            failures.append(error)
        if failures:
            if exc_value is not None:
                for error in failures:
                    exc_value.add_note(f"Run cleanup also failed: {error}")
            else:
                raise failures[0]
