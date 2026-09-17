"""Run matched deterministic A/B/C mechanics, never evidence of C superiority.

python -m src.experiments.simulate --help
"""

import argparse
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
import json
from math import ceil
from pathlib import Path

import yaml

from src.audio.processor import AcousticCue
from src.control.pantilt import SimulatedPanTilt
from src.integration.config import SimulationConfig
from src.integration.coordinator import State
from src.integration.simulate import SyntheticCamera
from src.integration.strategies import SearchStrategy

from .protocol import (DEFAULT_CONFIG, ExperimentProtocol, Phase, freeze_protocol,
                       load_simulation_protocol, read_frozen)
from .recording import ExperimentRun
from .trial import Trial


@dataclass(frozen=True)
class Scenario:
    name: str
    target_azimuth_deg: float
    cue_azimuth_deg: float
    uncertainty_deg: float | None
    visible: bool = True
    cue_valid: bool = True
    cue_delay_seconds: float = 0.0


SCENARIOS = (
    Scenario("accurate_small", 45, 45, 5),
    Scenario("moderate_medium", 45, 25, 25),
    Scenario("large_error_large", 50, 5, 50),
    Scenario("large_error_small", 50, 5, 5),
    Scenario("both_succeed", -45, -42, 35),
    Scenario("no_target", 45, 5, 50, visible=False),
    Scenario("narrow_empty", 45, 45, 5, visible=False),
    Scenario("invalid_cue", 45, 45, 10, cue_valid=False),
    Scenario("missing_uncertainty", -45, -42, None),
    Scenario("stale_cue", 45, 45, 10, cue_delay_seconds=0.5),
)


def run_trial(run: ExperimentRun, scenario: Scenario, strategy: SearchStrategy):
    """Same scene, schedule and fixtures for each mode; only strategy differs."""
    p = run.protocol
    if p.data_kind != "simulation" or p.uncertainty_source != "injected":
        raise ValueError("This runner only supplies explicitly injected simulation uncertainty")
    cfg = SimulationConfig(**p.sources["simulation"])
    if cfg.hfov_deg != p.hfov_deg:
        raise ValueError("Planner HFOV must match the simulated camera")
    ratio = p.control.control_hz / cfg.camera_fps
    if ratio < 1 or abs(ratio - round(ratio)) > 1e-9:
        raise ValueError("Camera FPS must divide the control tick rate")
    # Common pre-trigger pose; a future physical caller must prepare it first.
    motor = SimulatedPanTilt(p.control, speed_deg_s=cfg.motor_speed_deg_s,
                             watchdog_seconds=cfg.motor_watchdog_seconds,
                             tilt_deg=p.integration.initial_tilt_deg)
    camera = SyntheticCamera(cfg)
    cue_index = 1

    def reset_audio():
        nonlocal cue_index
        cue_index = 1

    trial = Trial(run, f"{scenario.name}_{strategy.value.lower()}", strategy, adapter=motor,
                  reset_vision=camera.reset, reset_audio=reset_audio,
                  condition_id=scenario.name, condition=asdict(scenario))
    with trial:
        for index in range(ceil(p.integration.acquisition_timeout * p.control.control_hz) + 1):
            now = index / p.control.control_hz
            joints = motor.read_state(now)
            observation = camera.latest(now, joints, azimuth=scenario.target_azimuth_deg,
                                        elevation=p.integration.initial_tilt_deg, visible=scenario.visible)
            cue = None
            while cue_index / 10 + scenario.cue_delay_seconds <= now + 1e-9:
                cue = AcousticCue(cue_index / 10, scenario.cue_azimuth_deg, 0.9,
                                   scenario.uncertainty_deg, scenario.cue_valid)
                cue_index += 1
            result = trial.tick(now, cue=cue, observation=observation, frame_size=(cfg.width, cfg.height),
                                truth_azimuth_deg=scenario.target_azimuth_deg,
                                cue_truth_azimuth_deg=scenario.target_azimuth_deg if cue else None)
            if result.state in (State.TRACK, State.LOST, State.FAULT, State.STOPPED):
                break
    return trial.summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--phase", choices=list(Phase), default=Phase.DEVELOPMENT)
    parser.add_argument("--scenario", nargs="+", choices=[s.name for s in SCENARIOS])
    parser.add_argument("--fixed-half-width", type=float, help="One global B width; development/calibration only")
    parser.add_argument("--acquisition-timeout", type=float, help="Shared A/B/C budget; development/calibration only")
    parser.add_argument("--frozen", type=Path, help="Use exact settings from a previously frozen protocol")
    parser.add_argument("--freeze", type=Path, help="Explicitly freeze these settings after this development/calibration run")
    parser.add_argument("--selection-note", help="Why these development settings were selected; required with --freeze")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    try:
        phase = Phase(args.phase)
        if args.frozen and any(x is not None for x in (args.config, args.fixed_half_width, args.acquisition_timeout, args.freeze)):
            raise ValueError("Frozen settings cannot be overridden or re-frozen")
        if phase == Phase.EVALUATION and (not args.frozen or args.freeze):
            raise ValueError("Evaluation requires --frozen and forbids retuning")
        if args.freeze and (args.freeze.exists() or not args.selection_note):
            raise ValueError("--freeze needs a new path and --selection-note")
        frozen = read_frozen(args.frozen) if args.frozen else None
        protocol = (ExperimentProtocol.from_dict(frozen["protocol"]) if frozen
                    else load_simulation_protocol(args.config or DEFAULT_CONFIG))
        if args.fixed_half_width is not None:
            protocol = replace(protocol, search=replace(protocol.search, fixed_half_width_deg=args.fixed_half_width))
        if args.acquisition_timeout is not None:
            protocol = replace(protocol, integration=replace(protocol.integration, acquisition_timeout=args.acquisition_timeout))
        names = args.scenario or [s.name for s in SCENARIOS]
        if len(set(names)) != len(names):
            raise ValueError("Scenario names must be unique")
        output = args.output or Path("runs/experiments") / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
        with ExperimentRun(output, protocol, phase=phase, frozen=frozen) as run:
            for scenario in (s for s in SCENARIOS if s.name in names):
                for strategy in SearchStrategy:
                    row = run_trial(run, scenario, strategy)
                    print(f"{scenario.name} / {strategy}: {row['outcome']}; "
                          f"acquisition={row['acquisition_time_seconds']} s; pan={row['total_pan_travel_deg']:.2f} deg")
        if args.freeze:
            freeze_protocol(args.freeze, protocol, phase=phase, source_run_ids=[run.run_id],
                            selection_note=args.selection_note)
        print(f"SIMULATION ONLY. Reports: {output.resolve()}")
        # A timeout/search miss is a valid experimental outcome, not a test failure.
        return 1 if any(r["terminal_state"] == State.FAULT or not r["exit_stop_confirmed"] for r in run.trials) else 0
    except (ValueError, OSError, TypeError, KeyError, yaml.YAMLError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
