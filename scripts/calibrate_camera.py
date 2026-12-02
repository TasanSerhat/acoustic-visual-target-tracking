#!/usr/bin/env python3
"""A4Tech PK-925H HFOV/VFOV measurement and live FPS/exposure pilot helper (v1.4.3).

Subcommands:
  fov   : compute true HFOV/VFOV in degrees from a known target width/height placed
          perpendicular to the optical axis at a measured distance.
  pilot : measure actual capture FPS (and optional exposure controls) on the camera.
"""

import argparse
from math import atan, degrees
from pathlib import Path
import sys
from time import monotonic

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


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


def run_capture_pilot(device, width: int, height: int, fps: float, seconds: float) -> dict:
    from src.vision.camera import UvcCamera

    frames = 0
    with UvcCamera(device=device, width=width, height=height, fps=fps) as cam:
        start = monotonic()
        while monotonic() - start < seconds:
            item = cam.read_latest()
            if item is not None:
                frames += 1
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
    dev = int(args.device) if args.device.isdigit() else args.device
    stats = run_capture_pilot(dev, args.width, args.height, args.fps, args.seconds)
    for k, v in stats.items():
        print(f"{k}: {v}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
