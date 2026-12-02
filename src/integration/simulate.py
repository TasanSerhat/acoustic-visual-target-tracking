"""Deterministic 4-mic DOA -> Coordinator -> Angle-space tracker/motor scenarios (v1.4.3).

Run `python -m src.integration.simulate`. Preserved as offline algorithm/state
verification per Technical Design v1.4.3 Section 9. No physical device measurements.
"""

import argparse
from collections import deque
import csv
from dataclasses import asdict
from datetime import datetime, timezone
from importlib.metadata import version
import json
from math import radians, tan
from pathlib import Path
import platform

import yaml

from src.audio.config import SYNTHETIC_CONFIG, load_config as load_audio_config
from src.audio.processor import AudioProcessor
from src.audio.synthetic import simulate_plane_wave
from src.control.centering import MotionController
from src.control.pantilt import SimulatedPanTilt
from src.vision.target import AngleSpaceTracker, Detection

from .config import SIMULATION_CONFIG, SimulationConfig, SimulationProfile, load_config
from .coordinator import Coordinator, State
from .strategies import SearchStrategy


SCENARIOS = {
    "cue_track": 9.0,
    "acquire_during_slew": 6.0,
    "temporary_loss": 9.0,
    "stale_observation": 7.0,
    "target_loss": 7.0,
    "invalid_cue": 16.0,
    "low_drone_prob": 16.0,
    "stale_cue": 16.0,
    "wrong_cue_search": 14.0,
    "out_of_sector_cue": 16.0,
    "disconnect": 6.0,
    "stalled_motor": 6.0,
    "manual_stop": 7.0,
    "camera_stream_loss": 4.0,
}


class SyntheticAudioFeed:
    """Run real 4-mic GCC-PHAT AudioProcessor on synthetic plane-wave audio."""

    def __init__(
        self,
        *,
        angle: float,
        seed: int,
        silent: bool = False,
        drone_prob: float = 0.90,
        delivery_delay: float = 0.0,
    ):
        self.config = load_audio_config(SYNTHETIC_CONFIG)
        cfg = self.config
        self.samples = simulate_plane_wave(
            cfg.positions_m, angle, n_samples=int(1.8 * cfg.sample_rate),
            sample_rate=cfg.sample_rate, sound_speed=cfg.sound_speed,
            band_hz=cfg.band_hz, snr_db=10.0, seed=seed,
        ).samples
        if silent:
            self.samples[:] = 0.0
        self.drone_prob = drone_prob
        self.processor = AudioProcessor(cfg)
        self.delivery_delay = delivery_delay
        self.reset()

    def reset(self) -> None:
        self.processor.reset()
        self._end = self.config.window_size
        self._pending = deque()

    def latest(self, now: float, *, motion_active: bool = False):
        cfg = self.config
        while self._end <= len(self.samples) and self._end / cfg.sample_rate <= now + 1e-9:
            t_end = self._end / cfg.sample_rate
            t_start = max(0.0, (self._end - cfg.window_size) / cfg.sample_rate)
            result = self.processor.process_window(
                self.samples[self._end - cfg.window_size:self._end],
                t_start=t_start, t_end=t_end,
                drone_prob=self.drone_prob,
                motion_active=motion_active,
            )
            if result.cue is not None:
                self._pending.append(result.cue)
            self._end += cfg.hop_size
        latest = None
        while self._pending and self._pending[0].t_end + self.delivery_delay <= now + 1e-9:
            latest = self._pending.popleft()
        return latest


class SyntheticCamera:
    """Ideal angular projection feeding the real v1.4.3 AngleSpaceTracker.

    Boxes are synthetic fixtures; does NOT model YOLO11 accuracy, rolling shutter,
    or A4Tech PK-925H exposure/latency.
    """

    def __init__(self, config: SimulationConfig):
        self.config = config
        self.tracker = AngleSpaceTracker(
            lock_frames=3,
            hfov_deg=config.hfov_deg,
            vfov_deg=config.vfov_deg,
            angle_gate_deg=12.0,
        )
        self._frame_id = 0
        self._next_capture = 0.0
        self._pending = deque()

    def reset(self) -> None:
        self.tracker.reset()
        self._pending.clear()

    def latest(self, now: float, joints, *, azimuth: float, elevation: float, visible: bool):
        cfg = self.config
        if now >= self._next_capture - 1e-9:
            self._next_capture = now + 1.0 / cfg.camera_fps
            pan_error, tilt_error = azimuth - joints.pan_deg, elevation - joints.tilt_deg
            detections = []
            if visible and abs(pan_error) < cfg.hfov_deg / 2.0 and abs(tilt_error) < cfg.vfov_deg / 2.0:
                ex = tan(radians(pan_error)) / tan(radians(cfg.hfov_deg / 2.0))
                ey = tan(radians(tilt_error)) / tan(radians(cfg.vfov_deg / 2.0))
                cx, cy = cfg.width * (1.0 + ex) / 2.0, cfg.height * (1.0 - ey) / 2.0
                half_w, half_h = cfg.width * 0.025, cfg.height * 0.04
                box = (
                    max(0.0, cx - half_w), max(0.0, cy - half_h),
                    min(float(cfg.width), cx + half_w), min(float(cfg.height), cy + half_h),
                )
                detections.append(Detection(box, 0.9, 0))
            observation = self.tracker.update(
                detections,
                frame_id=self._frame_id,
                t_frame=now,
                t_result=now + cfg.vision_latency_seconds,
                frame_size=(cfg.width, cfg.height),
                pan_at_frame_deg=joints.pan_deg,
                tilt_at_frame_deg=joints.tilt_deg,
            )
            self._frame_id += 1
            self._pending.append(observation)
        latest = None
        while self._pending and self._pending[0].t_result <= now + 1e-9:
            latest = self._pending.popleft()
        return latest


def run_scenario(name: str, profile: SimulationProfile, *, seed: int = 20260916):
    """Return JSON-compatible summary and 20 Hz trace, without writing files."""
    if name not in SCENARIOS:
        raise ValueError(f"Unknown scenario: {name}")
    if type(seed) is not int or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    cfg = profile.simulation
    motor = SimulatedPanTilt(
        profile.control, speed_deg_s=cfg.motor_speed_deg_s,
        watchdog_seconds=cfg.motor_watchdog_seconds,
        tilt_deg=profile.integration.initial_tilt_deg,
    )
    camera = SyntheticCamera(cfg)
    audio = SyntheticAudioFeed(
        angle=100.0 if name == "out_of_sector_cue" else 45.0,
        seed=seed,
        silent=(name == "invalid_cue"),
        drone_prob=0.35 if name == "low_drone_prob" else 0.90,
        delivery_delay=0.7 if name == "stale_cue" else 0.0,
    )
    coordinator = Coordinator(
        MotionController(motor, profile.control),
        profile.integration,
        hfov_deg=cfg.hfov_deg,
        vfov_deg=cfg.vfov_deg,
        reset_vision=camera.reset,
        reset_audio=audio.reset,
        strategy=SearchStrategy.AUDIO_GUIDED,
    )
    rows, transitions, events = [], [], []
    last_delivered = None
    stop_requested = False
    now = 0.0
    coordinator.start(now)
    try:
        for index in range(round(SCENARIOS[name] * profile.control.control_hz) + 1):
            now = index / profile.control.control_hz
            if name == "disconnect" and now >= 4.0:
                motor.connected = False
            if name == "stalled_motor" and now >= 0.4:
                motor.stalled = True
            if name == "manual_stop" and now >= 4.0 and not stop_requested:
                coordinator.stop(now)
                stop_requested = True
            joints = motor.read_state(now)
            if name == "wrong_cue_search":
                azimuth = -40.0
            elif name == "acquire_during_slew":
                azimuth = 25.0  # Seen while slewing from 0 toward 45 deg cue!
            else:
                azimuth = 45.0 + min(max(now - 2.5, 0.0), 3.0) * 3.0
            elevation = 4.0
            visible = name not in ("invalid_cue", "low_drone_prob", "stale_cue", "out_of_sector_cue")
            if name == "temporary_loss" and 4.5 <= now < 5.0:
                visible = False
            if name == "target_loss" and now >= 4.5:
                visible = False
            observation = camera.latest(now, joints, azimuth=azimuth, elevation=elevation, visible=visible)
            if name == "stale_observation" and now >= 4.5:
                observation = last_delivered  # Old frame never refreshed -> frame_stale_timeout
            elif name == "camera_stream_loss" and now >= 0.8:
                observation = None
            elif observation is not None:
                last_delivered = observation
            cue = audio.latest(now, motion_active=coordinator.is_moving_or_settling)
            snapshot = coordinator.tick(now, cue=cue, observation=observation)
            events.extend({"t": now, "event": e} for e in snapshot.events)
            if not transitions or transitions[-1]["state"] != snapshot.state:
                transitions.append({"t": now, "state": str(snapshot.state), "reason": snapshot.reason})
            command = snapshot.command
            pan_error, tilt_error = azimuth - joints.pan_deg, elevation - joints.tilt_deg
            norm_err = max(abs(pan_error) / (cfg.hfov_deg / 2.0), abs(tilt_error) / (cfg.vfov_deg / 2.0))
            rows.append({
                "t": now, "state": str(snapshot.state), "reason": snapshot.reason,
                "pan_deg": joints.pan_deg, "tilt_deg": joints.tilt_deg,
                "command_t": command.t if command else None,
                "command_pan_deg": command.pan_deg if command else None,
                "command_tilt_deg": command.tilt_deg if command else None,
                "command_mode": command.mode if command else "stop",
                "stop_confirmed": snapshot.stop_confirmed,
                "frame_id": snapshot.target.frame_id if snapshot.target else None,
                "observation_age": snapshot.observation_age,
                "observation_valid": bool(snapshot.target and snapshot.target.valid),
                "locked_target_id": snapshot.locked_target_id,
                "accepted_cue_t_end": snapshot.accepted_cue.t_end if snapshot.accepted_cue else None,
                "accepted_cue_azimuth_deg": snapshot.accepted_cue.azimuth_deg if snapshot.accepted_cue else None,
                "accepted_cue_drone_prob": snapshot.accepted_cue.drone_prob if snapshot.accepted_cue else None,
                "cue_hit": snapshot.cue_hit,
                "truth_azimuth_deg": azimuth, "truth_elevation_deg": elevation, "truth_visible": visible,
                "pan_error_deg": pan_error, "tilt_error_deg": tilt_error,
                "max_normalized_angle_error": norm_err,
            })
    finally:
        coordinator.stop(now)

    tracks = [r for r in rows if r["state"] == State.TRACK]
    last_second = [r["max_normalized_angle_error"] for r in tracks if r["t"] >= SCENARIOS[name] - 1.0]
    event_names = [e["event"] for e in events]
    checks = {
        "software_limits": all(
            profile.control.pan_limits[0] <= r["pan_deg"] <= profile.control.pan_limits[1]
            and profile.control.tilt_limits[0] <= r["tilt_deg"] <= profile.control.tilt_limits[1]
            for r in rows
        ),
        "step_cap_honored": all(
            r["command_pan_deg"] is None or abs(r["command_pan_deg"] - r["pan_deg"]) <= profile.control.max_step_deg + 1e-6
            for r in rows
        ),
    }
    if name in ("cue_track", "acquire_during_slew", "temporary_loss", "wrong_cue_search"):
        checks["acquired_and_tracking"] = bool(tracks) and rows[-1]["state"] == State.TRACK
        checks["settled_inside_deadband"] = bool(last_second) and max(last_second) < profile.control.deadband + 0.05
    if name == "acquire_during_slew":
        checks["braked_during_slew"] = any(
            t["state"] == State.TRACK and t["reason"] == "target_acquired_during_slew" for t in transitions
        )
    if name == "temporary_loss":
        checks["temporary_hold_and_resume_same_id"] = (
            any(r["stop_confirmed"] for r in tracks if 4.6 <= r["t"] < 5.0)
            and not any(r["state"] == State.LOST for r in rows)
        )
    if name == "wrong_cue_search":
        checks["searched_after_wrong_cue"] = "fallback: remaining_full_sector" in event_names
    if name in ("target_loss", "stale_observation"):
        checks["loss_latches_stop"] = rows[-1]["state"] == State.LOST and rows[-1]["stop_confirmed"] and bool(tracks)
    if name in ("invalid_cue", "low_drone_prob", "stale_cue", "out_of_sector_cue"):
        checks["no_cue_used"] = all(r["accepted_cue_t_end"] is None for r in rows)
        checks["fallback_then_safe_loss"] = (
            "fallback: no_usable_cue" in event_names
            and rows[-1]["state"] == State.LOST
            and rows[-1]["stop_confirmed"]
        )
    if name == "disconnect":
        checks["fault_and_unconfirmed_stop"] = rows[-1]["state"] == State.FAULT and not rows[-1]["stop_confirmed"]
    if name == "stalled_motor":
        checks["motion_timeout"] = (
            rows[-1]["state"] == State.FAULT
            and rows[-1]["reason"] == "motion_timeout"
            and rows[-1]["stop_confirmed"]
        )
    if name == "camera_stream_loss":
        checks["camera_loss_stops_search_motion"] = (
            rows[-1]["state"] == State.FAULT
            and rows[-1]["reason"] == "camera_stream_stale"
            and rows[-1]["stop_confirmed"]
            and not tracks
        )
    if name == "manual_stop":
        stopped = [r for r in rows if r["t"] >= 4.0]
        checks["manual_stop_latches"] = all(r["state"] == State.STOPPED and r["stop_confirmed"] for r in stopped)
        checks["position_holds_after_stop"] = len({(r["pan_deg"], r["tilt_deg"]) for r in stopped}) == 1
    summary = {
        "scenario": name, "seed": seed, "duration_virtual_seconds": SCENARIOS[name],
        "first_track_virtual_seconds": tracks[0]["t"] if tracks else None,
        "final_state": rows[-1]["state"], "final_reason": rows[-1]["reason"],
        "final_stop_confirmed": rows[-1]["stop_confirmed"],
        "exit_stop_confirmed": coordinator.stop_confirmed,
        "last_second_max_normalized_angle_error": max(last_second) if last_second else None,
        "transitions": transitions, "events": events, "checks": checks,
        "passed": all(checks.values()),
    }
    return summary, rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=SIMULATION_CONFIG)
    parser.add_argument("--scenario", nargs="+", choices=["all", *SCENARIOS], default=["all"])
    parser.add_argument("--seed", type=int, default=20260916)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    try:
        if "all" in args.scenario and len(args.scenario) != 1:
            raise ValueError("Use either all or explicit scenario names")
        names = list(SCENARIOS) if args.scenario == ["all"] else args.scenario
        if len(set(names)) != len(names):
            raise ValueError("Scenario names must be unique")
        output = args.output or Path("runs/control") / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
        if output.exists():
            raise FileExistsError(f"Output already exists; choose a new directory: {output}")
        profile = load_config(args.config)
        report = {
            "label": "SIMULATION ONLY — not physical acquisition/tracking performance or A/B evaluation",
            "clock": "virtual seconds; no wall-clock servo or camera measurements",
            "versions": {"python": platform.python_version(), "numpy": version("numpy")},
            "profile": asdict(profile),
            "audio_config": asdict(load_audio_config(SYNTHETIC_CONFIG)),
            "scenarios": [],
        }
        traces = {}
        for name in names:
            summary, traces[name] = run_scenario(name, profile, seed=args.seed)
            report["scenarios"].append(summary)
            print(f"{name}: {'PASS' if summary['passed'] else 'FAIL'}; {summary['final_state']}; "
                  f"first TRACK at {summary['first_track_virtual_seconds']} virtual s")
        output.mkdir(parents=True, exist_ok=False)
        (output / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        for name, rows in traces.items():
            with (output / f"{name}.csv").open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
                writer.writeheader()
                writer.writerows(rows)
        print(f"Simulation reports: {output.resolve()}")
        return 0 if all(s["passed"] for s in report["scenarios"]) else 1
    except (ValueError, OSError, yaml.YAMLError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
