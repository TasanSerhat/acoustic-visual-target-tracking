"""Deterministic matched Mode A vs Mode B simulation mechanics (v1.4.3).

Run `python -m src.experiments.simulate --help`. Exercises the 15-pair (5 azimuths
x 3 repeats) matched comparison protocol and edge cases in simulation. Never
evidence of physical ReSpeaker/PK-925H/ST3215 or real drone performance.
"""

import argparse
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from math import ceil
from pathlib import Path
import random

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
    drone_prob: float = 0.90
    visible: bool = True
    cue_valid: bool = True
    cue_delay_seconds: float = 0.0


# 5 azimuths outside initial 40 deg FOV x 3 repeats = 15 matched A/B pairs (2209-A Section 2.6)
# plus explicit edge-case verification scenarios.
PAIRED_SCENARIOS = tuple(
    Scenario(
        name=f"az{int(az):+d}_rep{rep + 1}".replace("+", "p").replace("-", "m"),
        target_azimuth_deg=float(az),
        cue_azimuth_deg=float(az + offset),
        drone_prob=0.88,
    )
    for az in (-50, -35, 30, 45, 50)
    for rep, offset in enumerate((-4.0, 2.0, 5.0))
)

EDGE_SCENARIOS = (
    Scenario("wrong_cue_fallback", 45.0, -35.0, drone_prob=0.88),
    Scenario("no_target", 45.0, 45.0, drone_prob=0.88, visible=False),
    Scenario("invalid_doa", 45.0, 45.0, drone_prob=0.88, cue_valid=False),
    Scenario("low_drone_prob", 45.0, 45.0, drone_prob=0.35),
    Scenario("stale_cue", 45.0, 45.0, drone_prob=0.88, cue_delay_seconds=0.7),
)

SCENARIOS = PAIRED_SCENARIOS + EDGE_SCENARIOS


def run_trial(run: ExperimentRun, scenario: Scenario, strategy: SearchStrategy) -> dict:
    """Same scene, schedule and fixtures for Mode A and Mode B; only strategy differs."""
    p = run.protocol
    if p.data_kind != "simulation":
        raise ValueError("This simulation runner only operates on simulation protocols")
    cfg = SimulationConfig(**p.sources["simulation"])
    if cfg.hfov_deg != p.hfov_deg or cfg.vfov_deg != p.vfov_deg:
        raise ValueError("Planner FOV must match the simulated camera")
    ratio = p.control.control_hz / cfg.camera_fps
    if ratio < 1 or abs(ratio - round(ratio)) > 1e-9:
        raise ValueError("Camera FPS must divide the control tick rate")

    motor = SimulatedPanTilt(
        p.control, speed_deg_s=cfg.motor_speed_deg_s,
        watchdog_seconds=cfg.motor_watchdog_seconds,
        tilt_deg=p.integration.initial_tilt_deg,
    )
    camera = SyntheticCamera(cfg)
    cue_index = 1

    def reset_audio() -> None:
        nonlocal cue_index
        cue_index = 1

    trial = Trial(
        run,
        f"{scenario.name}_{strategy.value.lower()}",
        strategy,
        adapter=motor,
        reset_vision=camera.reset,
        reset_audio=reset_audio,
        condition_id=scenario.name,
        condition=asdict(scenario),
    )
    with trial:
        for index in range(ceil(p.integration.acquisition_timeout * p.control.control_hz) + 1):
            now = index / p.control.control_hz
            joints = motor.read_state(now)
            observation = camera.latest(
                now, joints,
                azimuth=scenario.target_azimuth_deg,
                elevation=p.integration.initial_tilt_deg,
                visible=scenario.visible,
            )
            cue = None
            while cue_index / 10.0 + scenario.cue_delay_seconds <= now + 1e-9:
                t_end = cue_index / 10.0
                t_start = max(0.0, t_end - 0.064)
                cue = AcousticCue(
                    t_start=t_start,
                    t_end=t_end,
                    drone_prob=scenario.drone_prob,
                    azimuth_deg=scenario.cue_azimuth_deg if scenario.cue_valid else None,
                    valid_pairs=6 if scenario.cue_valid else 2,
                    rank=2 if scenario.cue_valid else 1,
                    condition=1.414 if scenario.cue_valid else None,
                    residual_samples=0.05 if scenario.cue_valid else None,
                    valid=scenario.cue_valid,
                )
                cue_index += 1
            result = trial.tick(
                now,
                cue=cue,
                observation=observation,
                truth_azimuth_deg=scenario.target_azimuth_deg,
                cue_truth_azimuth_deg=scenario.target_azimuth_deg if cue else None,
            )
            if result.state in (State.TRACK, State.LOST, State.FAULT, State.STOPPED):
                break
    return trial.summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--phase", choices=list(Phase), default=Phase.DEVELOPMENT)
    parser.add_argument("--scenario", nargs="+", choices=[s.name for s in SCENARIOS])
    parser.add_argument("--paired-only", action="store_true", help="Run only the 15 matched A/B pairs")
    parser.add_argument("--cue-half-width", type=float, help="Mode B fixed half-width h (dev/cal only)")
    parser.add_argument("--acquisition-timeout", type=float, help="Shared A/B timeout (dev/cal only)")
    parser.add_argument("--randomize-seed", type=int, default=20261105, help="Order randomization seed")
    parser.add_argument("--frozen", type=Path, help="Use exact settings from a previously frozen protocol")
    parser.add_argument("--freeze", type=Path, help="Freeze settings after this development/calibration run")
    parser.add_argument("--selection-note", help="Rationale for freezing; required with --freeze")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    try:
        phase = Phase(args.phase)
        if args.frozen and any(x is not None for x in (args.config, args.cue_half_width, args.acquisition_timeout, args.freeze)):
            raise ValueError("Frozen settings cannot be overridden or re-frozen")
        if phase == Phase.EVALUATION and (not args.frozen or args.freeze):
            raise ValueError("Evaluation requires --frozen and forbids retuning")
        if args.freeze and (args.freeze.exists() or not args.selection_note):
            raise ValueError("--freeze needs a new path and --selection-note")
        frozen = read_frozen(args.frozen) if args.frozen else None
        protocol = (ExperimentProtocol.from_dict(frozen["protocol"]) if frozen
                    else load_simulation_protocol(args.config or DEFAULT_CONFIG))
        if args.cue_half_width is not None:
            protocol = replace(protocol, search=replace(protocol.search, cue_half_width_deg=args.cue_half_width))
        if args.acquisition_timeout is not None:
            protocol = replace(protocol, integration=replace(protocol.integration, acquisition_timeout=args.acquisition_timeout))
        if args.scenario:
            if len(set(args.scenario)) != len(args.scenario):
                raise ValueError("Scenario names must be unique")
            selected = [s for s in SCENARIOS if s.name in args.scenario]
        elif args.paired_only:
            selected = list(PAIRED_SCENARIOS)
        else:
            selected = list(SCENARIOS)
        output = args.output or Path("runs/experiments") / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
        rng = random.Random(args.randomize_seed)
        with ExperimentRun(output, protocol, phase=phase, frozen=frozen) as run:
            for scenario in selected:
                order = list(SearchStrategy)
                rng.shuffle(order)
                for strategy in order:
                    row = run_trial(run, scenario, strategy)
                    print(f"{scenario.name} / {strategy}: {row['outcome']}; "
                          f"acq={row['acquisition_time']} s; pan={row['pan_travel_deg']:.2f} deg; cue_hit={row['cue_hit']}")
        if args.freeze:
            freeze_protocol(args.freeze, protocol, phase=phase, source_run_ids=[run.run_id],
                            selection_note=args.selection_note)
        print(f"SIMULATION ONLY. Reports: {output.resolve()}")
        return 1 if any(r["terminal_state"] == State.FAULT or not r["exit_stop_confirmed"] for r in run.trials) else 0
    except (ValueError, OSError, TypeError, KeyError, yaml.YAMLError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
