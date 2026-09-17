"""One shared protocol per run; explicit phases and verifiable frozen settings."""

from dataclasses import asdict, dataclass
from enum import StrEnum
import hashlib
import json
from pathlib import Path
import platform
from importlib.metadata import PackageNotFoundError, version

from src.control.config import ControlConfig, finite
from src.integration.config import IntegrationConfig, load_config as load_profile
from src.integration.strategies import ExtentRule, SearchPolicy

import yaml


DEFAULT_CONFIG = Path(__file__).resolve().parents[2] / "configs/experiment_simulation.yaml"


class Phase(StrEnum):
    DEVELOPMENT = "development"
    CALIBRATION = "calibration"
    EVALUATION = "evaluation"


def fingerprint(data) -> str:
    return hashlib.sha256(json.dumps(data, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def software_metadata() -> dict:
    root = Path(__file__).resolve().parents[2]
    files = sorted((root / "src").rglob("*.py"))
    digest = hashlib.sha256()
    for path in files:
        digest.update(path.relative_to(root).as_posix().encode() + b"\0" + path.read_bytes() + b"\0")
    versions = {}
    for package in ("numpy", "PyYAML", "torch", "opencv-python", "ultralytics"):
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            versions[package] = None
    return {"python": platform.python_version(), "packages": versions, "source_sha256": digest.hexdigest()}


@dataclass(frozen=True)
class ExperimentProtocol:
    """Strategy is deliberately absent: all modes share these exact settings.

    Source metadata describes the producer, not a new sensor interface. Later
    real processors still supply AcousticCue and TargetObservation to Trial.
    """

    control: ControlConfig
    integration: IntegrationConfig
    search: SearchPolicy
    hfov_deg: float
    data_kind: str
    uncertainty_source: str
    sources: dict
    calibration_sha256: str | None = None

    def __post_init__(self):
        if self.data_kind not in ("simulation", "physical"):
            raise ValueError("data_kind must be simulation or physical")
        if self.uncertainty_source not in ("injected", "calibrated", "unavailable"):
            raise ValueError("Unknown uncertainty provenance")
        if not self.search.require_uncertainty:
            raise ValueError("Experimental B/C must share the same required-uncertainty gate")
        if not finite(self.hfov_deg) or not 0 < self.hfov_deg < 180:
            raise ValueError("Explicit HFOV required")
        if not isinstance(self.sources, dict) or not self.sources:
            raise ValueError("Input/adapter/configuration provenance is required")
        if self.calibration_sha256 is not None and (not isinstance(self.calibration_sha256, str) or len(self.calibration_sha256) != 64
                or any(c not in "0123456789abcdef" for c in self.calibration_sha256)):
            raise ValueError("calibration_sha256 must identify an actual later calibration artifact")
        fingerprint(self.to_dict())  # Refuse nonfinite or unserializable configuration.

    def to_dict(self):
        data = asdict(self)
        # Only the legacy M3 runner uses this setting; experimental B uses search.
        data["integration"].pop("cue_half_width_deg")
        return json.loads(json.dumps(data, allow_nan=False))

    @classmethod
    def from_dict(cls, data):
        data = dict(data)
        data["control"] = ControlConfig(**data["control"])
        data["integration"] = IntegrationConfig(**data["integration"])
        search = dict(data["search"])
        search["adaptive_extent"] = ExtentRule(**search["adaptive_extent"])
        data["search"] = SearchPolicy(**search)
        return cls(**data)

    @property
    def sha256(self):
        return fingerprint(self.to_dict())


def load_simulation_protocol(path: Path = DEFAULT_CONFIG) -> ExperimentProtocol:
    path = Path(path)
    data = yaml.safe_load(path.read_text())
    if not isinstance(data, dict) or set(data) != {"shared_profile", "search"}:
        raise ValueError("Expected shared_profile and search sections only")
    profile = load_profile(path.parent / data["shared_profile"])
    search = dict(data["search"])
    search["adaptive_extent"] = ExtentRule(**search.get("adaptive_extent", {}))
    return ExperimentProtocol(
        profile.control, profile.integration, SearchPolicy(**search), profile.simulation.hfov_deg,
        "simulation", "injected", {
            "simulation": asdict(profile.simulation),
            "vision": "M3 ideal angular camera; M1 TargetSelector(lock_frames=3); confidence=0.9; ID=7; no YOLO inference",
            "audio": "Scripted M2 AcousticCue contracts; no signal model or real calibration; diagnostic components unavailable",
            "alignment": "Configured audio sign/offset are simulation assumptions",
            "motor": "M3 ideal constant-speed adapter; no measured servo dynamics",
            "clock": "Virtual seconds; 0 is prepared common acquisition trigger",
        })


def freeze_protocol(path: Path, protocol: ExperimentProtocol, *, phase: Phase,
                    source_run_ids: list[str], selection_note: str) -> dict:
    """Record a development decision; never select a width using evaluation results."""
    if Phase(phase) == Phase.EVALUATION:
        raise ValueError("Cannot create or retune a frozen protocol from evaluation")
    _validate_selection(source_run_ids, selection_note)
    if protocol.data_kind == "physical" and (protocol.uncertainty_source != "calibrated" or not protocol.calibration_sha256):
        raise ValueError("Physical evaluation needs a real calibration artifact, not injected uncertainty")
    body = {"schema_version": 1, "protocol": protocol.to_dict(),
            "protocol_sha256": protocol.sha256, "selected_in_phase": str(Phase(phase)),
            "source_run_ids": source_run_ids, "selection_note": selection_note,
            "software": software_metadata()}
    payload = {**body, "freeze_sha256": fingerprint(body)}
    with Path(path).open("x") as stream:
        stream.write(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    return payload


def read_frozen(path: Path) -> dict:
    frozen = json.loads(Path(path).read_text())
    validate_frozen(frozen)
    return frozen


def _validate_selection(source_run_ids, selection_note):
    if (not isinstance(source_run_ids, list) or not source_run_ids
            or not all(isinstance(x, str) and x.strip() for x in source_run_ids)
            or not isinstance(selection_note, str) or not selection_note.strip()):
        raise ValueError("Record development/calibration run references and a selection rationale")


def validate_frozen(frozen: dict, protocol: ExperimentProtocol | None = None) -> None:
    if not isinstance(frozen, dict):
        raise ValueError("Expected a frozen protocol object")
    body = {k: v for k, v in frozen.items() if k != "freeze_sha256"}
    if frozen.get("schema_version") != 1 or frozen.get("freeze_sha256") != fingerprint(body):
        raise ValueError("Frozen protocol fingerprint mismatch")
    required = {"protocol", "protocol_sha256", "selected_in_phase", "source_run_ids", "selection_note", "software"}
    if not required <= frozen.keys() or not isinstance(frozen["software"], dict):
        raise ValueError("Incomplete frozen protocol")
    decoded = ExperimentProtocol.from_dict(frozen["protocol"])
    if (decoded.sha256 != frozen["protocol_sha256"]
            or (protocol is not None and decoded.sha256 != protocol.sha256)):
        raise ValueError("Run settings differ from the frozen protocol")
    if frozen["selected_in_phase"] not in (Phase.DEVELOPMENT, Phase.CALIBRATION):
        raise ValueError("Frozen settings must originate from development/calibration")
    _validate_selection(frozen["source_run_ids"], frozen["selection_note"])
    if decoded.data_kind == "physical" and (decoded.uncertainty_source != "calibrated" or not decoded.calibration_sha256):
        raise ValueError("Physical evaluation cannot use uncalibrated/injected uncertainty")
