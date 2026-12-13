#!/usr/bin/env python3
"""A4Tech PK-925H HFOV/VFOV measurement and live FPS/exposure pilot helper (v1.4.3).

Subcommands:
  fov     : compute true HFOV/VFOV in degrees from a known target width/height placed
            perpendicular to the optical axis at a measured distance.
  measure : open a saved full-resolution snapshot, click the two opposite edges of a
            known-size object (e.g. A4 sheet 0.297 m x 0.210 m), and compute HFOV/VFOV.
  pilot   : measure actual capture FPS (and optional exposure controls) on the camera.
"""

import argparse
from math import atan, degrees, hypot
from pathlib import Path
import sys
from time import monotonic, sleep

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def compute_pixel_span(p1: tuple[float, float], p2: tuple[float, float]) -> float:
    """Return Euclidean pixel distance between two clicked image endpoints."""
    span = float(hypot(p2[0] - p1[0], p2[1] - p1[1]))
    if span <= 0:
        raise ValueError("Clicked endpoints must be distinct pixels")
    return span


def compute_fov_deg(
    *,
    object_size_m: float,
    distance_m: float,
    pixel_span: float,
    frame_span: int,
) -> float:
    """Compute true FOV (deg) from a centered object of known physical size and distance.

    Uses pinhole projection: tan(FOV / 2) = (frame_span / pixel_span) * (object_size_m / (2 * distance_m)).
    """
    if any(v <= 0 for v in (object_size_m, distance_m, pixel_span, frame_span)):
        raise ValueError("All geometric measurements must be strictly positive")
    if pixel_span > frame_span:
        raise ValueError("pixel_span cannot exceed frame_span")
    full_scene_m = object_size_m * (frame_span / pixel_span)
    return float(2.0 * degrees(atan(full_scene_m / (2.0 * distance_m))))


def run_interactive_measure(image_path: Path, object_size_m: float, distance_m: float, axis: str) -> int:
    import cv2
    from src.ui.display import ensure_display, safe_destroy_window, window_visible

    img = cv2.imread(str(image_path))
    if img is None:
        print(f"Error: could not read image: {image_path}", file=sys.stderr)
        return 1
    h, w = img.shape[:2]
    frame_span = w if axis == "horizontal" else h
    ensure_display()

    win = f"Click two {axis} edges of object ({w}x{h}) - R: reset, Enter/Q: finish"
    points: list[tuple[int, int]] = []

    def on_mouse(event, x, y, _flags, _param) -> None:
        if event == cv2.EVENT_LBUTTONDOWN:
            if len(points) >= 2:
                points.clear()
            points.append((int(x), int(y)))
        elif event == cv2.EVENT_RBUTTONDOWN:
            points.clear()

    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win, min(1280, w), min(720, h))
    cv2.setMouseCallback(win, on_mouse)

    try:
        while True:
            canvas = img.copy()
            for pt in points:
                cv2.circle(canvas, pt, 7, (0, 220, 255), -1, cv2.LINE_AA)
            if len(points) == 2:
                cv2.line(canvas, points[0], points[1], (0, 255, 120), 2, cv2.LINE_AA)
                span = compute_pixel_span(points[0], points[1])
                fov = compute_fov_deg(
                    object_size_m=object_size_m,
                    distance_m=distance_m,
                    pixel_span=span,
                    frame_span=frame_span,
                )
                label = f"{axis.upper()} span={span:.1f}px / {frame_span}px -> FOV={fov:.2f} deg (Enter/Q to accept, R to redo)"
                cv2.rectangle(canvas, (0, 0), (w, 46), (24, 24, 24), -1)
                cv2.putText(canvas, label, (12, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 180), 2, cv2.LINE_AA)
            else:
                msg = f"Click edge {len(points) + 1}/2 along {axis} axis ({object_size_m} m at {distance_m} m) | Right-click/R: reset"
                cv2.rectangle(canvas, (0, 0), (w, 46), (24, 24, 24), -1)
                cv2.putText(canvas, msg, (12, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (240, 240, 240), 2, cv2.LINE_AA)

            cv2.imshow(win, canvas)
            key = cv2.waitKey(20) & 0xFF
            if not window_visible(win):
                break
            if key in (ord("r"), ord("R")):
                points.clear()
            elif key in (13, 10, ord(" "), ord("q"), ord("Q"), 27):
                if len(points) == 2 or key in (ord("q"), ord("Q"), 27):
                    break
    finally:
        safe_destroy_window(win)

    if len(points) != 2:
        print("Measurement cancelled (two points not selected).")
        return 1
    span = compute_pixel_span(points[0], points[1])
    fov = compute_fov_deg(
        object_size_m=object_size_m,
        distance_m=distance_m,
        pixel_span=span,
        frame_span=frame_span,
    )
    fov_key = "hfov_deg" if axis == "horizontal" else "vfov_deg"
    print(f"Image: {image_path} ({w}x{h})")
    print(f"Points: {points[0]} -> {points[1]} | pixel_span={span:.2f} px (frame_span={frame_span} px)")
    print(f"Measured {fov_key}: {fov:.2f} deg (record in configs/calibration.yaml)")
    return 0


def run_capture_pilot(device, width: int, height: int, fps: float, seconds: float) -> dict:
    from src.vision.camera import UvcCamera

    frames = 0
    with UvcCamera(device=device, width=width, height=height, fps=fps) as cam:
        start = monotonic()
        while monotonic() - start < seconds:
            item = cam.read_latest()
            if item is not None:
                frames += 1
            else:
                sleep(0.002)
        elapsed = monotonic() - start
        return {
            "device": device,
            "requested": f"{width}x{height}@{fps}",
            "elapsed_s": elapsed,
            "read_frames": frames,
            "effective_fps": frames / elapsed if elapsed > 0 else 0.0,
            "capture_fps": cam.capture_fps,
            "dropped_frames": cam.dropped_frames,
        }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_fov = sub.add_parser("fov", help="Calculate measured HFOV or VFOV from known target geometry")
    p_fov.add_argument("--object-size-m", type=float, required=True, help="Known target span in metres")
    p_fov.add_argument("--distance-m", type=float, required=True, help="Measured perpendicular distance in metres")
    p_fov.add_argument("--pixel-span", type=float, required=True, help="Measured target span in pixels")
    p_fov.add_argument("--frame-span", type=int, required=True, help="Full image width (for HFOV) or height (for VFOV)")

    p_meas = sub.add_parser("measure", help="Click two object edges on a saved image to measure HFOV/VFOV")
    p_meas.add_argument("--image", type=Path, required=True, help="Path to saved full-res camera snapshot")
    p_meas.add_argument("--object-size-m", type=float, required=True, help="Known target span in metres (e.g. 0.297 for A4 width)")
    p_meas.add_argument("--distance-m", type=float, required=True, help="Measured perpendicular distance in metres (e.g. 1.0)")
    p_meas.add_argument("--axis", choices=["horizontal", "vertical"], default="horizontal")

    p_pilot = sub.add_parser("pilot", help="Measure live UVC capture FPS over N seconds")
    p_pilot.add_argument("--device", default="0")
    p_pilot.add_argument("--width", type=int, default=1920)
    p_pilot.add_argument("--height", type=int, default=1080)
    p_pilot.add_argument("--fps", type=float, default=30.0)
    p_pilot.add_argument("--seconds", type=float, default=5.0)
    args = parser.parse_args()

    if args.cmd == "fov":
        fov = compute_fov_deg(
            object_size_m=args.object_size_m,
            distance_m=args.distance_m,
            pixel_span=args.pixel_span,
            frame_span=args.frame_span,
        )
        print(f"Measured FOV: {fov:.2f} deg (record in configs/calibration.yaml)")
        return 0
    if args.cmd == "measure":
        return run_interactive_measure(args.image, args.object_size_m, args.distance_m, args.axis)
    dev = int(args.device) if args.device.isdigit() else args.device
    stats = run_capture_pilot(dev, args.width, args.height, args.fps, args.seconds)
    for k, v in stats.items():
        print(f"{k}: {v}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
