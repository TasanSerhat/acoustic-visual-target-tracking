"""Read-only consistency checks for saved M4 trials; never drops failed attempts."""

import argparse
import csv
import json
from math import isclose
from pathlib import Path

from src.control.config import finite

from .protocol import ExperimentProtocol


def event_records(path):
    with Path(path).open() as stream:
        for number, line in enumerate(stream, 1):
            try:
                record = json.loads(line)
                if not isinstance(record, dict):
                    raise ValueError("Expected an event object")
            except ValueError as error:
                raise ValueError(f"events.jsonl line {number}: {error}") from error
            yield number, record


def inspect_run(path: Path) -> dict:
    path = Path(path)
    meta = json.loads((path / "run.json").read_text())
    protocol = ExperimentProtocol.from_dict(meta["protocol"])
    errors = []
    if protocol.sha256 != meta["protocol_sha256"]:
        errors.append("Protocol fingerprint differs from metadata")
    if meta["status"] != "complete" or meta.get("incomplete_trials"):
        errors.append("Run is unfinished or reports an error; keep all its records")
    with (path / "trials.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    trials = {}
    for number, record in event_records(path / "events.jsonl"):
        for key in ("run_id", "phase", "data_kind"):
            if record.get(key) != meta[key]:
                errors.append(f"Line {number}: inconsistent {key}")
        trial_id = record.get("trial_id")
        kind = record.get("type")
        if kind == "trial_start":
            if trial_id in trials:
                errors.append(f"Duplicate trial_start: {trial_id}")
            trials[trial_id] = {"start": record["t"], "pan": None, "feedback_t": None,
                                "travel": 0.0, "acquired": None, "end": None, "stop": None}
        if trial_id not in trials:
            errors.append(f"Line {number}: missing trial_start")
            continue
        trial = trials[trial_id]
        if kind in ("initial_feedback", "tick"):
            snapshot = record.get("snapshot", {})
            joints = record.get("joints") if kind == "initial_feedback" else snapshot.get("joints")
            now = record["t"]
            if (joints and joints["connected"]
                    and all(finite(joints[k]) for k in ("pan_deg", "tilt_deg", "t"))
                    and 0 <= joints["t"] <= now + 1e-9
                    and now - joints["t"] <= protocol.integration.feedback_max_age + 1e-9
                    and protocol.control.pan_limits[0] <= joints["pan_deg"] <= protocol.control.pan_limits[1]
                    and protocol.control.tilt_limits[0] <= joints["tilt_deg"] <= protocol.control.tilt_limits[1]
                    and (trial["feedback_t"] is None or joints["t"] > trial["feedback_t"])):
                if trial["pan"] is not None:
                    trial["travel"] += abs(joints["pan_deg"] - trial["pan"])
                trial["pan"], trial["feedback_t"] = joints["pan_deg"], joints["t"]
            if snapshot.get("state") == "TRACK" and trial["acquired"] is None:
                trial["acquired"] = now - trial["start"]
            if kind == "tick" and not isclose(trial["travel"], record["cumulative_pan_travel_deg"], abs_tol=1e-8):
                errors.append(f"Line {number}: feedback pan travel mismatch")
        elif kind == "trial_stop":
            trial["stop"] = record["stop_confirmed"]
        elif kind == "trial_end":
            if trial["end"] is not None:
                errors.append(f"Duplicate trial_end: {trial_id}")
            trial["end"] = record
    if len(rows) != len(trials) or len({r["trial_id"] for r in rows}) != len(rows):
        errors.append("CSV attempts differ from starts or contain duplicate IDs")
    for row in rows:
        trial = trials.get(row["trial_id"])
        if trial is None or trial["end"] is None:
            errors.append(f"Missing raw end: {row['trial_id']}")
            continue
        end = trial["end"]
        for key, value in row.items():
            if value != ("" if end.get(key) is None else str(end[key])):
                errors.append(f"{row['trial_id']}: CSV/JSONL mismatch for {key}")
        acquired = trial["acquired"]
        cost = acquired if acquired is not None else protocol.integration.acquisition_timeout
        if (end["acquisition_time_seconds"] != acquired
                or end["acquisition_success"] != (acquired is not None)
                or not isclose(end["total_pan_travel_deg"], trial["travel"], abs_tol=1e-8)
                or not isclose(end["budget_penalized_cost_seconds"], cost, abs_tol=1e-8)):
            errors.append(f"{row['trial_id']}: reconstructed metrics differ")
        if trial["stop"] is not True or end["exit_stop_confirmed"] is not True:
            errors.append(f"{row['trial_id']}: stop unconfirmed")
        if end["terminal_state"] == "FAULT" or end["outcome"] in ("error", "aborted"):
            errors.append(f"{row['trial_id']}: {end['outcome']} / {end['terminal_reason']}")
    for trial_id, trial in trials.items():
        if trial["end"] is None:
            errors.append(f"Incomplete attempt retained: {trial_id}")
    if meta.get("completed_trials") != len(rows):
        errors.append("Metadata completed count differs from CSV")
    return {"path": str(path.resolve()), "label": meta["label"], "phase": meta["phase"],
            "data_kind": meta["data_kind"], "trials": len(rows),
            "outcomes": {outcome: sum(row["outcome"] == outcome for row in rows)
                         for outcome in sorted({row["outcome"] for row in rows})},
            "trial_ids": list(trials), "errors": errors, "valid": not errors}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    try:
        result = inspect_run(args.run)
        print(json.dumps(result, indent=2))
        return 0 if result["valid"] else 1
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(1, f"Cannot inspect run: {error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
