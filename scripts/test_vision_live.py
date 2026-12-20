#!/usr/bin/env python3
"""Interactive live webcam test tool for A4Tech PK-925H + YOLO11n (v1.4.3).

Allows verifying the physical UVC camera, live drone detection/locking, latency,
frame age, target pixel size, clean 1080p snapshots (for FOV calibration), and
raw MJPEG video recording (for Phase 2 own-hardware dataset collection) without
requiring pan-tilt servos to be connected yet.

Examples:
  # 1) List available webcam indices (check whether A4Tech is 0 or 1):
  python scripts/test_vision_live.py --list-cameras

  # 2) Live detection & angle-space tracking with v1 drone model:
  python scripts/test_vision_live.py --device 0 --config configs/drone.yaml

  # 3) Raw webcam preview without loading YOLO (quick camera check / framing):
  python scripts/test_vision_live.py --device 0 --camera-only
"""

import argparse
from collections import deque
from dataclasses import replace
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from time import monotonic, sleep

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.ui.display import ensure_display, safe_destroy_window, window_visible
from src.vision.camera import UvcCamera, select_camera_backend
from src.vision.config import DEFAULT_CONFIG, load_config
from src.vision.processor import FrameResult, VisionProcessor

WINDOW = "Live Drone Vision Test (A4Tech PK-925H)"


def probe_cameras(max_index: int = 5, *, width: int = 1920, height: int = 1080, fps: float = 30.0) -> list[dict]:
    """Probe webcam indices 0..max_index and report backend, resolution, and FPS."""
    backend = select_camera_backend()
    found: list[dict] = []
    for idx in range(max_index + 1):
        cap = cv2.VideoCapture(idx, backend)
        if not cap.isOpened() and backend != cv2.CAP_ANY:
            cap.release()
            cap = cv2.VideoCapture(idx, cv2.CAP_ANY)
        if not cap.isOpened():
            cap.release()
            continue
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        cap.set(cv2.CAP_PROP_FPS, fps)
        ok, frame = cap.read()
        entry = {
            "index": idx,
            "backend": cap.getBackendName(),
            "grabbed": bool(ok and frame is not None),
            "frame_size": [int(frame.shape[1]), int(frame.shape[0])] if (ok and frame is not None) else None,
            "reported_size": [int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))],
            "reported_fps": round(float(cap.get(cv2.CAP_PROP_FPS)), 2),
        }
        cap.release()
        found.append(entry)
    return found


def draw_live_overlay(
    frame: np.ndarray,
    result: FrameResult | None,
    *,
    device_label: str,
    compute_label: str,
    capture_fps: float,
    inference_fps: float,
    frame_age_ms: float | None,
    conf_threshold: float | None,
    label: str = "drone",
    recording: bool = False,
    status_flash: str | None = None,
) -> np.ndarray:
    """Render live detections, pixel dimensions, crosshair, and pilot telemetry HUD."""
    canvas = frame.copy()
    h, w = canvas.shape[:2]
    scale = max(0.55, w / 1600.0)
    thick = max(1, int(round(scale * 1.5)))

    # Subtle optical-center crosshair (useful for centering FOV calibration targets).
    cx, cy = w // 2, h // 2
    cv2.line(canvas, (cx - 18, cy), (cx + 18, cy), (160, 160, 160), 1, cv2.LINE_AA)
    cv2.line(canvas, (cx, cy - 18), (cx, cy + 18), (160, 160, 160), 1, cv2.LINE_AA)

    locked = False
    det_count = 0
    if result is not None:
        det_count = len(result.detections)
        for det in result.detections:
            is_target = (
                result.target.valid
                and det.track_id == result.target.target_id
                and det.bbox == result.target.bbox
            )
            if is_target:
                locked = True
            color = (0, 220, 255) if is_target else (70, 220, 70)
            x1, y1, x2, y2 = (int(round(v)) for v in det.bbox)
            bw, bh = max(0, x2 - x1), max(0, y2 - y1)
            cv2.rectangle(canvas, (x1, y1), (x2, y2), color, max(2, thick + 1))
            id_txt = f" ID {det.track_id}" if det.track_id is not None else ""
            ang_txt = (
                f" {result.target.target_bearing_deg:+.1f}deg"
                if is_target and result.target.target_bearing_deg is not None
                else ""
            )
            tag = " TARGET" if is_target else ""
            text = f"{label}{id_txt} {det.confidence:.2f} {bw}x{bh}px{ang_txt}{tag}"
            cv2.putText(
                canvas,
                text,
                (max(4, x1), max(int(36 * scale), y1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6 * scale,
                color,
                thick,
                cv2.LINE_AA,
            )

    bar_h = int(44 * scale)
    cv2.rectangle(canvas, (0, 0), (w, bar_h), (24, 24, 24), -1)
    if result is not None and conf_threshold is not None:
        state_txt = "LOCKED" if locked else f"DET={det_count}"
        age_txt = f"{frame_age_ms:.1f}ms" if frame_age_ms is not None else "--"
        hud = (
            f"cam={device_label} {w}x{h} | {compute_label} | "
            f"cap={capture_fps:4.1f}fps inf={inference_fps:4.1f}fps ({result.inference_ms:4.1f}ms) age={age_txt} | "
            f"conf={conf_threshold:.2f} | {state_txt}"
        )
    else:
        hud = f"cam={device_label} {w}x{h} | CAMERA ONLY | cap={capture_fps:4.1f}fps"
    if recording:
        hud += " | [REC]"
    cv2.putText(
        canvas,
        hud,
        (10, int(bar_h * 0.70)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55 * scale,
        (0, 235, 255) if locked else (245, 245, 245),
        thick,
        cv2.LINE_AA,
    )

    if status_flash:
        cv2.putText(
            canvas,
            status_flash,
            (10, bar_h + int(28 * scale)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6 * scale,
            (80, 255, 160),
            thick,
            cv2.LINE_AA,
        )

    foot_h = int(32 * scale)
    cv2.rectangle(canvas, (0, h - foot_h), (w, h), (24, 24, 24), -1)
    hints = "Q/Esc: Quit | +/-: Conf | S: Save 1080p Snapshot | R: Record Raw AVI | Space: Reset Lock"
    cv2.putText(
        canvas,
        hints,
        (10, h - int(foot_h * 0.28)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48 * scale,
        (210, 210, 210),
        1,
        cv2.LINE_AA,
    )
    return canvas


def summarize_live_run(
    *,
    frames: int,
    elapsed_s: float,
    capture_fps: float,
    dropped_frames: int,
    inference_ms_values: list[float],
    frame_age_ms_values: list[float],
    detected_frames: int,
    locked_frames: int,
    snapshots: list[str],
    recordings: list[str],
    device_label: str,
    frame_size: tuple[int, int] | None,
) -> dict:
    """Build a clean pilot telemetry summary dictionary."""
    inf_arr = np.asarray(inference_ms_values, dtype=np.float64) if inference_ms_values else None
    age_arr = np.asarray(frame_age_ms_values, dtype=np.float64) if frame_age_ms_values else None
    return {
        "camera_device": device_label,
        "frame_size": list(frame_size) if frame_size else None,
        "frames_processed": frames,
        "elapsed_s": round(elapsed_s, 3),
        "capture_fps_last": round(capture_fps, 2),
        "effective_loop_fps": round(frames / elapsed_s, 2) if elapsed_s > 0 else 0.0,
        "dropped_frames": dropped_frames,
        "mean_inference_ms": round(float(inf_arr.mean()), 2) if inf_arr is not None else None,
        "p95_inference_ms": round(float(np.percentile(inf_arr, 95)), 2) if inf_arr is not None else None,
        "mean_frame_age_ms": round(float(age_arr.mean()), 2) if age_arr is not None else None,
        "p95_frame_age_ms": round(float(np.percentile(age_arr, 95)), 2) if age_arr is not None else None,
        "frames_with_detections": detected_frames,
        "frames_with_lock": locked_frames,
        "detection_rate_pct": round(100.0 * detected_frames / frames, 1) if frames else 0.0,
        "lock_rate_pct": round(100.0 * locked_frames / frames, 1) if frames else 0.0,
        "snapshots_saved": snapshots,
        "recordings_saved": recordings,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--list-cameras", action="store_true", help="Probe available camera indices and exit")
    parser.add_argument("--device", default="0", help="Camera index (e.g. 0, 1) or Linux /dev/v4l path")
    parser.add_argument("--width", type=int, default=1920)
    parser.add_argument("--height", type=int, default=1080)
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--fourcc", default="MJPG")
    parser.add_argument("--auto-exposure", type=float, default=None, help="Optional UVC auto-exposure value")
    parser.add_argument("--exposure", type=float, default=None, help="Optional UVC manual exposure value")
    parser.add_argument("--gain", type=float, default=None, help="Optional UVC gain value")
    parser.add_argument("--config", type=Path, default=ROOT / "configs/drone.yaml", help="Vision YAML profile")
    parser.add_argument("--model", type=Path, help="Optional override for local .pt weights")
    parser.add_argument("--target-class", help="Optional override for target class name")
    parser.add_argument("--conf", type=float, help="Optional override for initial confidence threshold")
    parser.add_argument("--imgsz", type=int, help="Optional override for YOLO inference size (default 960)")
    parser.add_argument("--compute-device", default="auto", help="auto (CUDA if available), cpu, cuda:0")
    parser.add_argument("--camera-only", action="store_true", help="Show raw webcam preview without loading YOLO")
    parser.add_argument("--no-show", action="store_true", help="Run headless latency benchmark (combine with --max-seconds)")
    parser.add_argument("--max-seconds", type=float, default=None, help="Auto-stop after N seconds")
    parser.add_argument("--snapshot-dir", type=Path, default=ROOT / "runs/live_snapshots")
    parser.add_argument("--record-dir", type=Path, default=ROOT / "runs/live_recordings")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.list_cameras:
        cams = probe_cameras(width=args.width, height=args.height, fps=args.fps)
        if not cams:
            print("No accessible cameras found on indices 0..5.")
            return 1
        print("Detected cameras:")
        for c in cams:
            print(
                f"  [{c['index']}] backend={c['backend']} | grabbed={c['grabbed']} | "
                f"frame={c['frame_size']} | reported={c['reported_size']} @ {c['reported_fps']} FPS"
            )
        return 0

    show = not args.no_show
    if show:
        ensure_display()

    cam_dev: int | str = int(args.device) if str(args.device).isdigit() else args.device
    processor: VisionProcessor | None = None
    cfg = None
    if not args.camera_only:
        cfg_path = args.config if args.config.exists() else DEFAULT_CONFIG
        cfg = load_config(cfg_path)
        overrides = {}
        if args.model is not None:
            overrides["model"] = args.model.expanduser().resolve()
        if args.target_class is not None:
            overrides["target_class"] = args.target_class
        if args.conf is not None:
            overrides["confidence"] = args.conf
        if args.imgsz is not None:
            overrides["imgsz"] = args.imgsz
        if overrides:
            cfg = replace(cfg, **overrides)
        processor = VisionProcessor(cfg, device=args.compute_device, tracking=True)
        print(f"Loaded {cfg.model.name} on {processor.device} ({processor.device_name}) | imgsz={cfg.imgsz} | conf={cfg.confidence:.2f}")

    cam = UvcCamera(
        device=cam_dev,
        width=args.width,
        height=args.height,
        fps=args.fps,
        fourcc=args.fourcc,
        auto_exposure=args.auto_exposure,
        exposure=args.exposure,
        gain=args.gain,
    )

    window_open = False
    writer: cv2.VideoWriter | None = None
    rec_path: Path | None = None
    snapshots: list[str] = []
    recordings: list[str] = []
    inf_ms_vals: list[float] = []
    age_ms_vals: list[float] = []
    inf_times: deque[float] = deque(maxlen=30)
    frames = 0
    detected_frames = 0
    locked_frames = 0
    frame_size: tuple[int, int] | None = None
    flash_text: str | None = None
    flash_until = 0.0

    started = monotonic()
    try:
        cam.start()
        # Wait briefly for the first frame so we can warm up CUDA cleanly.
        first = None
        wait_deadline = monotonic() + 5.0
        while first is None and monotonic() < wait_deadline:
            first = cam.read_latest()
            if first is None:
                sleep(0.01)
        if first is None:
            raise RuntimeError(f"Camera {cam_dev!r} opened but delivered no frames within 5 seconds.")
        frame_size = (int(first.frame.shape[1]), int(first.frame.shape[0]))
        if processor is not None:
            warm_s = processor.warmup(first.frame)
            print(f"Camera ready: {frame_size[0]}x{frame_size[1]} | CUDA/YOLO warmup: {warm_s:.2f}s")
        else:
            print(f"Camera ready (camera-only): {frame_size[0]}x{frame_size[1]}")

        if show:
            cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(WINDOW, min(1280, frame_size[0]), min(720, frame_size[1]))
            window_open = True

        started = monotonic()
        while True:
            if args.max_seconds is not None and (monotonic() - started) >= args.max_seconds:
                break
            captured = cam.read_latest()
            if captured is None:
                if show:
                    key = cv2.waitKey(1) & 0xFF
                    if key in (ord("q"), ord("Q"), 27) or not window_visible(WINDOW):
                        break
                else:
                    sleep(0.002)
                continue

            frame = captured.frame
            frame_size = (int(frame.shape[1]), int(frame.shape[0]))
            result: FrameResult | None = None
            age_ms: float | None = None
            if processor is not None:
                result = processor.process(frame, frame_id=frames, t_frame=captured.t_frame)
                now = monotonic()
                age_ms = (now - captured.t_frame) * 1000.0
                inf_ms_vals.append(result.inference_ms)
                age_ms_vals.append(age_ms)
                inf_times.append(now)
                detected_frames += int(bool(result.detections))
                locked_frames += int(result.target.valid)
            frames += 1

            if writer is not None:
                writer.write(frame)

            inf_fps = 0.0
            if len(inf_times) >= 2 and (inf_times[-1] - inf_times[0]) > 0:
                inf_fps = (len(inf_times) - 1) / (inf_times[-1] - inf_times[0])

            if show:
                active_flash = flash_text if monotonic() < flash_until else None
                canvas = draw_live_overlay(
                    frame,
                    result,
                    device_label=str(cam_dev),
                    compute_label=processor.device if processor is not None else "raw",
                    capture_fps=cam.capture_fps,
                    inference_fps=inf_fps,
                    frame_age_ms=age_ms,
                    conf_threshold=processor.config.confidence if processor is not None else None,
                    label=processor.config.target_class if processor is not None else "drone",
                    recording=(writer is not None),
                    status_flash=active_flash,
                )
                cv2.imshow(WINDOW, canvas)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), ord("Q"), 27) or not window_visible(WINDOW):
                    break
                if key == ord(" ") and processor is not None:
                    processor.reset()
                    flash_text, flash_until = "Tracker lock reset", monotonic() + 1.5
                elif key in (ord("+"), ord("=")) and processor is not None:
                    new_conf = min(0.95, round(processor.config.confidence + 0.05, 2))
                    processor.config = replace(processor.config, confidence=new_conf)
                    flash_text, flash_until = f"Confidence -> {new_conf:.2f}", monotonic() + 1.5
                elif key in (ord("-"), ord("_")) and processor is not None:
                    new_conf = max(0.05, round(processor.config.confidence - 0.05, 2))
                    processor.config = replace(processor.config, confidence=new_conf)
                    flash_text, flash_until = f"Confidence -> {new_conf:.2f}", monotonic() + 1.5
                elif key in (ord("s"), ord("S")):
                    args.snapshot_dir.mkdir(parents=True, exist_ok=True)
                    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
                    raw_path = args.snapshot_dir / f"raw_{stamp}.jpg"
                    ann_path = args.snapshot_dir / f"ann_{stamp}.jpg"
                    cv2.imwrite(str(raw_path), frame)
                    cv2.imwrite(str(ann_path), canvas)
                    snapshots.append(str(raw_path))
                    print(f"Saved snapshot: {raw_path}")
                    flash_text, flash_until = f"Saved {raw_path.name}", monotonic() + 2.0
                elif key in (ord("r"), ord("R")):
                    if writer is None:
                        args.record_dir.mkdir(parents=True, exist_ok=True)
                        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
                        rec_path = args.record_dir / f"raw_cam{cam_dev}_{stamp}.avi"
                        rec_fps = max(10.0, cam.capture_fps or args.fps)
                        writer = cv2.VideoWriter(
                            str(rec_path),
                            cv2.VideoWriter_fourcc(*"MJPG"),
                            rec_fps,
                            frame_size,
                        )
                        if not writer.isOpened():
                            writer.release()
                            writer = None
                            flash_text, flash_until = "Recording failed to start", monotonic() + 2.0
                        else:
                            print(f"Recording raw video -> {rec_path}")
                            flash_text, flash_until = f"REC started: {rec_path.name}", monotonic() + 2.0
                    else:
                        writer.release()
                        writer = None
                        if rec_path is not None:
                            recordings.append(str(rec_path))
                            print(f"Recording saved: {rec_path}")
                            flash_text, flash_until = f"REC saved: {rec_path.name}", monotonic() + 2.0
                        rec_path = None
    except KeyboardInterrupt:
        pass
    finally:
        if writer is not None:
            writer.release()
            if rec_path is not None:
                recordings.append(str(rec_path))
        if window_open:
            safe_destroy_window(WINDOW)
        cam.stop()

    summary = summarize_live_run(
        frames=frames,
        elapsed_s=monotonic() - started,
        capture_fps=cam.capture_fps,
        dropped_frames=cam.dropped_frames,
        inference_ms_values=inf_ms_vals,
        frame_age_ms_values=age_ms_vals,
        detected_frames=detected_frames,
        locked_frames=locked_frames,
        snapshots=snapshots,
        recordings=recordings,
        device_label=str(cam_dev),
        frame_size=frame_size,
    )
    print("\n=== Live Vision Summary ===")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
