"""Local application entrypoint per Technical Design v1.4.3 Section 6.

Run:
  python -m src.main --config configs/system.yaml
  python -m src.main --config configs/system.yaml --dry-run

Architecture boundaries:
  - Single local Python process on the laptop (no backend, cloud, or MCU firmware).
  - Bounded worker threads:
      1) ReSpeaker audio capture callback -> 0.5 s queue -> audio worker (CNN + GCC-PHAT)
      2) UVC camera reader -> 1-frame latest slot -> vision worker (YOLO11 + AngleSpaceTracker)
      3) Main loop -> 20 Hz Coordinator + MotionController (sole servo bus writer) + OpenCV UI
      4) SessionRecorder -> bounded background disk writer
  - Safe shutdown in `finally`: soft stop over healthy USB + close all devices and logs.
"""

import argparse
from collections import deque
from dataclasses import asdict
from pathlib import Path
import sys
from threading import Event, Lock, Thread
from time import monotonic, sleep

import yaml

from src.audio.capture import AudioWindowBuffer, ReSpeakerCapture
from src.audio.classifier import AudioClassifier, fuse_cue_with_classification
from src.audio.config import AudioConfig
from src.audio.processor import AcousticCue, AudioProcessor
from src.control.centering import MotionController
from src.control.config import ControlConfig
from src.control.pantilt import EncoderHistory, SimulatedPanTilt
from src.control.waveshare_servo import WavesharePanTilt, WaveshareServoConfig
from src.integration.config import IntegrationConfig
from src.integration.coordinator import Coordinator, State
from src.integration.strategies import SearchPolicy, SearchStrategy
from src.logging_io.recorder import SessionRecorder, next_run_directory
from src.ui.live import LiveWindow
from src.vision.camera import UvcCamera
from src.vision.config import VisionConfig, load_config as load_vision_config
from src.vision.processor import VisionProcessor


DEFAULT_SYSTEM_CONFIG = Path(__file__).resolve().parents[1] / "configs/system.yaml"


def load_system_bundle(
    system_path: Path = DEFAULT_SYSTEM_CONFIG,
    *,
    profile_override: Path | None = None,
    mode_override: str | None = None,
) -> dict:
    """Load system.yaml + vision profile + calibration.yaml and validate all dataclasses."""
    system_path = Path(system_path).expanduser().resolve()
    raw = yaml.safe_load(system_path.read_text())
    if not isinstance(raw, dict):
        raise ValueError("system.yaml must be a YAML mapping")

    base_dir = system_path.parent
    cal_path = (base_dir / Path(raw.get("calibration_file", "calibration.yaml"))).resolve()
    calibration = yaml.safe_load(cal_path.read_text()) if cal_path.is_file() else {}
    if not isinstance(calibration, dict):
        raise ValueError("calibration.yaml must be a YAML mapping")

    profile_path = (Path(profile_override).expanduser().resolve() if profile_override
                    else (base_dir / Path(raw["active_profile"])).resolve())
    vision_cfg = load_vision_config(profile_path)
    # Apply measured calibration FOV / camera alignment if present in calibration.yaml.
    cam_cal = calibration.get("camera", {})
    vision_cfg = VisionConfig(
        model=vision_cfg.model,
        target_class=vision_cfg.target_class,
        imgsz=vision_cfg.imgsz,
        confidence=vision_cfg.confidence,
        lock_frames=vision_cfg.lock_frames,
        hfov_deg=float(cam_cal.get("hfov_deg", vision_cfg.hfov_deg)),
        vfov_deg=float(cam_cal.get("vfov_deg", vision_cfg.vfov_deg)),
        camera_sign=int(cam_cal.get("camera_sign", vision_cfg.camera_sign)),
        camera_offset_deg=float(cam_cal.get("camera_offset_deg", vision_cfg.camera_offset_deg)),
        tilt_sign=int(cam_cal.get("tilt_sign", vision_cfg.tilt_sign)),
        tilt_offset_deg=float(cam_cal.get("tilt_offset_deg", vision_cfg.tilt_offset_deg)),
        angle_gate_deg=vision_cfg.angle_gate_deg,
    )

    audio_raw = dict(raw.get("audio", {}))
    audio_cal = calibration.get("audio", {})
    audio_cfg = AudioConfig(
        positions_m=tuple(tuple(p) for p in audio_cal["positions_m"]),
        channel_indices=tuple(audio_cal["channel_indices"]),
        geometry_label=str(audio_cal.get("geometry_label", "Unverified calibration.yaml")),
        sample_rate=int(audio_raw.get("sample_rate", 16000)),
        window_size=int(audio_raw.get("window_size", 1024)),
        hop_size=int(audio_raw.get("hop_size", 512)),
        sound_speed=float(audio_raw.get("sound_speed", 343.0)),
        band_hz=tuple(audio_raw.get("band_hz", [300.0, 2500.0])),
        interpolation=int(audio_raw.get("interpolation", 16)),
        min_valid_pairs=int(audio_raw.get("min_valid_pairs", 4)),
        residual_threshold_samples=float(audio_raw.get("residual_threshold_samples", 0.5)),
        max_geometry_condition=float(audio_raw.get("max_geometry_condition", 100.0)),
        classifier_channel=audio_cal.get("classifier_channel"),
        classifier_window_seconds=float(audio_raw.get("classifier_window_seconds", 0.5)),
        drone_prob_threshold=float(audio_raw.get("drone_prob_threshold", 0.70)),
        prob_smoothing_windows=int(audio_raw.get("prob_smoothing_windows", 3)),
    )

    control_cfg = ControlConfig(**raw.get("control", {}))
    servo_raw = dict(raw.get("servo", {}))
    servo_cal = calibration.get("servo", {})
    servo_cfg = WaveshareServoConfig(
        port=str(servo_raw.get("port", "/dev/serial/by-id/usb-1a86_USB_Single_Serial-if00")),
        baudrate=int(servo_raw.get("baudrate", 1000000)),
        pan_id=int(servo_raw.get("pan_id", 1)),
        tilt_id=int(servo_raw.get("tilt_id", 2)),
        pan_zero_tick=int(servo_cal.get("pan_zero_tick", 2048)),
        tilt_zero_tick=int(servo_cal.get("tilt_zero_tick", 2048)),
        pan_sign=int(servo_cal.get("pan_sign", 1)),
        tilt_sign=int(servo_cal.get("tilt_sign", 1)),
        acceleration=int(servo_raw.get("acceleration", 20)),
        telemetry_hz=float(servo_raw.get("telemetry_hz", 2.0)),
    )

    integ_raw = dict(raw.get("integration", {}))
    integ_raw["audio_sign"] = int(audio_cal.get("audio_sign", integ_raw.get("audio_sign", 1)))
    integ_raw["audio_offset_deg"] = float(audio_cal.get("audio_offset_deg", integ_raw.get("audio_offset_deg", 0.0)))
    integration_cfg = IntegrationConfig(**integ_raw)
    strategy = SearchStrategy(mode_override or raw.get("search_strategy", "VISION_ONLY"))

    classifier_weights = audio_raw.get("classifier_model")
    if classifier_weights:
        classifier_weights = (base_dir / Path(classifier_weights)).resolve()

    return {
        "system_path": system_path,
        "profile_path": profile_path,
        "calibration_path": cal_path,
        "calibrated": bool(calibration.get("calibrated", False)),
        "raw": raw,
        "calibration": calibration,
        "strategy": strategy,
        "vision": vision_cfg,
        "audio": audio_cfg,
        "audio_device_id": audio_raw.get("audio_device_id"),
        "audio_total_channels": int(audio_raw.get("total_channels", 6)),
        "classifier_weights": classifier_weights,
        "camera": dict(raw.get("camera", {})),
        "control": control_cfg,
        "servo": servo_cfg,
        "integration": integration_cfg,
        "recording": dict(raw.get("recording", {})),
    }


def run_live(bundle: dict, *, device: str = "auto", headless: bool = False, sim_servos: bool = False) -> int:
    """Execute the live single-machine application (requires physical hardware, or --sim-servos)."""
    if not bundle["calibrated"]:
        print("WARNING: configs/calibration.yaml has calibrated: false. Measure FOV, mic positions and servo zeros before experiments.", file=sys.stderr)

    strategy: SearchStrategy = bundle["strategy"]
    vision_cfg: VisionConfig = bundle["vision"]
    audio_cfg: AudioConfig = bundle["audio"]
    control_cfg: ControlConfig = bundle["control"]
    servo_cfg: WaveshareServoConfig = bundle["servo"]
    integration_cfg: IntegrationConfig = bundle["integration"]

    if strategy == SearchStrategy.AUDIO_GUIDED and bundle["audio_device_id"] is None:
        raise ValueError("Mode B (AUDIO_GUIDED) requires an explicit audio_device_id for ReSpeaker in configs/system.yaml")

    if sim_servos:
        print("INFO: Running with --sim-servos (SimulatedPanTilt) — real camera + ReSpeaker active, no physical servos opened.", file=sys.stderr)
        servo = SimulatedPanTilt(
            control_cfg,
            speed_deg_s=control_cfg.slew_speed,
            watchdog_seconds=max(1.0, control_cfg.max_tick_gap * 3.0),
        )
    else:
        servo = WavesharePanTilt(servo_cfg, control_cfg)
    camera_raw = bundle["camera"]
    camera = UvcCamera(
        device=camera_raw.get("device", 0),
        width=int(camera_raw.get("width", 1920)),
        height=int(camera_raw.get("height", 1080)),
        fps=float(camera_raw.get("fps", 30.0)),
        fourcc=str(camera_raw.get("fourcc", "MJPG")),
        auto_exposure=camera_raw.get("auto_exposure"),
        exposure=camera_raw.get("exposure"),
        gain=camera_raw.get("gain"),
    )
    vision_proc = VisionProcessor(vision_cfg, device=device, tracking=True)
    audio_proc = AudioProcessor(audio_cfg)
    audio_cls = (AudioClassifier(
        bundle["classifier_weights"],
        sample_rate=audio_cfg.sample_rate,
        window_seconds=audio_cfg.classifier_window_seconds,
        threshold=audio_cfg.drone_prob_threshold,
        smoothing_windows=audio_cfg.prob_smoothing_windows,
        device="cpu",
    ) if bundle["classifier_weights"] is not None and Path(bundle["classifier_weights"]).is_file() else None)
    if strategy == SearchStrategy.AUDIO_GUIDED and audio_cls is None:
        raise FileNotFoundError(
            f"Mode B requires trained audio classifier weights at {bundle['classifier_weights']}. "
            "Train with scripts/train_audio.py first."
        )

    encoder_history = EncoderHistory()
    shared_lock = Lock()
    latest_obs = {"obs": None, "frame": None, "frame_id": None, "frame_size": None, "inf_times": deque(maxlen=30)}
    latest_cue: dict[str, AcousticCue | None] = {"cue": None}
    motion_flag = {"moving": False}
    stop_workers = Event()
    audio_reset_event = Event()
    vision_reset_event = Event()
    recorder_holder: dict[str, SessionRecorder | None] = {"rec": None}

    def reset_vision() -> None:
        vision_reset_event.set()
        with shared_lock:
            latest_obs["obs"] = None

    def reset_audio() -> None:
        audio_reset_event.set()
        with shared_lock:
            latest_cue["cue"] = None

    motion = MotionController(servo, control_cfg)
    coordinator = Coordinator(
        motion,
        integration_cfg,
        hfov_deg=vision_cfg.hfov_deg,
        vfov_deg=vision_cfg.vfov_deg,
        reset_vision=reset_vision,
        reset_audio=reset_audio,
        strategy=strategy,
        search_policy=SearchPolicy(cue_half_width_deg=integration_cfg.cue_half_width_deg),
    )

    def vision_worker() -> None:
        while not stop_workers.is_set():
            if vision_reset_event.is_set():
                vision_reset_event.clear()
                vision_proc.reset()
            captured = camera.read_latest()
            if captured is None:
                sleep(0.005)
                continue
            pose = encoder_history.interpolate(captured.t_frame)
            pan_deg, tilt_deg = pose if pose is not None else (0.0, 0.0)
            result = vision_proc.process(
                captured.frame,
                frame_id=captured.frame_id,
                t_frame=captured.t_frame,
                pan_at_frame_deg=pan_deg,
                tilt_at_frame_deg=tilt_deg,
            )
            with shared_lock:
                latest_obs["obs"] = result.target
                latest_obs["frame"] = captured.frame
                latest_obs["frame_id"] = captured.frame_id
                latest_obs["frame_size"] = (captured.frame.shape[1], captured.frame.shape[0])
                latest_obs["inf_times"].append(result.target.t_result)
                rec = recorder_holder["rec"]
            if rec is not None:
                rec.log_video_frame(
                    frame_id=captured.frame_id,
                    t_frame=captured.t_frame,
                    t_result=result.target.t_result,
                    dropped_frames=camera.dropped_frames,
                    capture_fps=camera.capture_fps,
                    inference_fps=_rolling_fps(latest_obs["inf_times"]),
                    frame_bgr=captured.frame,
                )

    def _rolling_fps(times: deque[float]) -> float:
        if len(times) < 2:
            return 0.0
        span = times[-1] - times[0]
        return (len(times) - 1) / span if span > 0 else 0.0

    audio_cap = None
    audio_thread = None
    if bundle["audio_device_id"] is not None:
        audio_cap = ReSpeakerCapture(
            device_id=bundle["audio_device_id"],
            sample_rate=audio_cfg.sample_rate,
            channels=bundle["audio_total_channels"],
            block_size=audio_cfg.hop_size,
            on_raw_block=lambda blk: recorder_holder["rec"].log_audio_block(blk.samples)
            if recorder_holder["rec"] is not None else None,
        )

        def audio_worker() -> None:
            doa_buf = AudioWindowBuffer(
                window_size=audio_cfg.window_size,
                hop_size=audio_cfg.hop_size,
                channels=bundle["audio_total_channels"],
                sample_rate=audio_cfg.sample_rate,
            )
            cls_samples = int(round(audio_cfg.classifier_window_seconds * audio_cfg.sample_rate))
            # Match classifier hop to DOA window size (64 ms) so every DOA window always
            # overlaps the latest classifier window cleanly in fuse_cue_with_classification().
            cls_buf = AudioWindowBuffer(
                window_size=cls_samples,
                hop_size=min(audio_cfg.window_size, cls_samples),
                channels=1,
                sample_rate=audio_cfg.sample_rate,
            )
            last_cls = None
            while not stop_workers.is_set():
                if audio_reset_event.is_set():
                    audio_reset_event.clear()
                    audio_proc.reset()
                    if audio_cls is not None:
                        audio_cls.reset()
                    doa_buf.reset()
                    cls_buf.reset()
                    last_cls = None
                block = audio_cap.read_block(timeout=0.05)
                if block is None:
                    continue
                if audio_cls is not None:
                    cls_col = block.samples[:, [audio_cfg.classifier_channel]]
                    from src.audio.capture import AudioBlock
                    for win, t0, t1 in cls_buf.push(AudioBlock(cls_col, block.t_start, block.t_end)):
                        last_cls = audio_cls.predict_window(win[:, 0], t_start=t0, t_end=t1)
                for win, t0, t1 in doa_buf.push(block):
                    res = audio_proc.process_window(
                        win, t_start=t0, t_end=t1, motion_active=motion_flag["moving"],
                    )
                    if res.cue is not None:
                        fused = fuse_cue_with_classification(res.cue, last_cls) if audio_cls is not None else res.cue
                        with shared_lock:
                            latest_cue["cue"] = fused

        audio_thread = Thread(target=audio_worker, name="audio-worker", daemon=True)

    window = LiveWindow() if not headless else None
    vision_thread = Thread(target=vision_worker, name="vision-worker", daemon=True)
    period = 1.0 / control_cfg.control_hz
    trial_counter = 0

    try:
        if hasattr(servo, "open"):
            servo.open()
        ping_res = servo.ping()
        if not all(ping_res.values()):
            raise OSError(f"Servo ping failed: {ping_res}. Check 12V supply, switch, and ST3215 IDs.")
        camera.start()
        vision_thread.start()
        if audio_cap is not None and audio_thread is not None:
            audio_cap.start()
            audio_thread.start()
        if window is not None:
            window.open()

        while True:
            tick_start = monotonic()
            joints_now = servo.read_state(tick_start)
            encoder_history.record(joints_now)
            with shared_lock:
                obs = latest_obs["obs"]
                frame = latest_obs["frame"]
                frame_id = latest_obs["frame_id"]
                frame_size = latest_obs["frame_size"]
                inf_fps = _rolling_fps(latest_obs["inf_times"])
                cue = latest_cue["cue"]
                rec = recorder_holder["rec"]

            snapshot = coordinator.tick(
                tick_start,
                cue=cue,
                observation=obs,
                capture_fps=camera.capture_fps,
                inference_fps=inf_fps,
                record_state=(rec is not None),
            )
            motion_flag["moving"] = coordinator.is_moving_or_settling
            if rec is not None:
                rec.log_snapshot(snapshot)

            if window is not None:
                mode_tag = "LIVE [SIM-SERVOS]" if sim_servos else "LIVE"
                action = window.update(
                    snapshot,
                    run_label=f"{mode_tag} | {strategy} | {vision_cfg.target_class}",
                    trial_id=f"live-{trial_counter:03d}",
                    frame=frame,
                    frame_id=frame_id,
                    frame_size=frame_size,
                    frame_stale_timeout_s=integration_cfg.frame_stale_timeout_s,
                    record_error=rec.record_error if rec is not None else None,
                )
                if action == "quit":
                    break
                if action == "toggle":
                    if coordinator.state in (State.IDLE, State.STOPPED, State.LOST, State.FAULT):
                        trial_counter += 1
                        coordinator.start(monotonic())
                    else:
                        coordinator.stop(monotonic())
                elif action == "new" and coordinator.state in (State.IDLE, State.STOPPED, State.LOST, State.FAULT):
                    trial_counter += 1
                    coordinator.start(monotonic())
                elif action == "record":
                    if rec is None:
                        rec_cfg = bundle["recording"]
                        out_dir = next_run_directory(Path(rec_cfg.get("runs_dir", "runs")))
                        new_rec = SessionRecorder(
                            out_dir,
                            metadata={
                                "search_strategy": str(strategy),
                                "profile": str(bundle["profile_path"]),
                                "calibrated": bundle["calibrated"],
                                "sim_servos": sim_servos,
                                "vision": {**asdict(vision_cfg), "model": str(vision_cfg.model)},
                                "audio": asdict(audio_cfg),
                                "control": asdict(control_cfg),
                            },
                            record_audio=bool(rec_cfg.get("record_audio", True)) and audio_cap is not None,
                            audio_sample_rate=audio_cfg.sample_rate,
                            audio_channels=bundle["audio_total_channels"],
                            record_video=bool(rec_cfg.get("record_video", False)),
                            video_fps=float(camera_raw.get("fps", 30.0)),
                            video_size=(int(camera_raw.get("width", 1920)), int(camera_raw.get("height", 1080))),
                        )
                        new_rec.start()
                        with shared_lock:
                            recorder_holder["rec"] = new_rec
                    else:
                        with shared_lock:
                            recorder_holder["rec"] = None
                        rec.close()

            target_next = tick_start + period
            while True:
                remaining = target_next - monotonic()
                if remaining <= 0.0:
                    break
                sleep(min(remaining, 0.005))
    except KeyboardInterrupt:
        pass
    finally:
        stop_workers.set()
        try:
            coordinator.stop(monotonic())
        except Exception as error:
            print(f"WARNING: soft servo stop failed ({error}); use physical 12V switch!", file=sys.stderr)
        if recorder_holder["rec"] is not None:
            recorder_holder["rec"].close()
            recorder_holder["rec"] = None
        if window is not None:
            window.close()
        camera.stop()
        if audio_cap is not None:
            audio_cap.stop()
        if hasattr(servo, "close"):
            servo.close()
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Acoustic-Visual Drone Detection & Tracking System (v1.4.3)")
    parser.add_argument("--config", type=Path, default=DEFAULT_SYSTEM_CONFIG, help="Path to configs/system.yaml")
    parser.add_argument("--profile", type=Path, help="Override vision profile (e.g. configs/person.yaml or configs/drone.yaml)")
    parser.add_argument("--mode", choices=[m.value for m in SearchStrategy], help="Override Mode A/B strategy")
    parser.add_argument("--device", default="auto", help="YOLO inference device: auto, cpu, cuda, cuda:0")
    parser.add_argument("--headless", action="store_true", help="Disable OpenCV GUI window")
    parser.add_argument("--sim-servos", action="store_true", help="Use SimulatedPanTilt for live camera + ReSpeaker integration tests without physical servos")
    parser.add_argument("--dry-run", action="store_true", help="Validate configs and paths without opening hardware")
    args = parser.parse_args()
    try:
        bundle = load_system_bundle(args.config, profile_override=args.profile, mode_override=args.mode)
        if args.dry_run:
            print(f"Configuration OK (v1.4.3) — no physical devices opened.")
            print(f"  Mode:           {bundle['strategy']}")
            print(f"  Servos:         {'SIMULATED (--sim-servos)' if args.sim_servos else bundle['servo'].port}")
            print(f"  Vision profile: {bundle['profile_path']} (class={bundle['vision'].target_class}, imgsz={bundle['vision'].imgsz})")
            print(f"  Vision weights: {bundle['vision'].model} (exists={bundle['vision'].model.is_file()})")
            print(f"  Audio model:    {bundle['classifier_weights']} (exists={bool(bundle['classifier_weights'] and Path(bundle['classifier_weights']).is_file())})")
            print(f"  Audio aliasing: band={bundle['audio'].band_hz} Hz, aliasing_limit={bundle['audio'].aliasing_frequency_hz:.1f} Hz")
            print(f"  Calibrated:     {bundle['calibrated']}")
            return 0
        return run_live(bundle, device=args.device, headless=args.headless, sim_servos=args.sim_servos)
    except (OSError, ValueError, RuntimeError, yaml.YAMLError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
