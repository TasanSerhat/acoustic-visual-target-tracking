"""Run with: python -m src.vision --source data/example.mp4"""

import argparse
from dataclasses import replace
import sys
from pathlib import Path

import cv2
import yaml

from .config import DEFAULT_CONFIG, load_config


def positive_int(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return value


def main() -> int:
    parser = argparse.ArgumentParser(description="Full-frame YOLO11 detection and angle-space single-target tracking.")
    parser.add_argument("--source", type=Path, required=True, help="Local image or prerecorded video")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="Vision YAML profile")
    parser.add_argument("--model", type=Path, help="Optional override for local .pt weights path")
    parser.add_argument("--target-class", help="Optional override for model class name (case-insensitive)")
    parser.add_argument("--conf", type=float, help="Optional override for detection confidence threshold")
    parser.add_argument("--device", default="auto", help="auto (CUDA if available), cpu, cuda, or cuda:N")
    parser.add_argument("--output", type=Path, help="New output directory; default: runs/vision/<timestamp>")
    parser.add_argument("--show", action="store_true", help="Open an OpenCV preview (Q/Escape exits)")
    parser.add_argument("--no-save-media", action="store_true", help="Save measurements only, without annotated media")
    parser.add_argument("--max-frames", type=positive_int, help="Stop after this many input frames")
    args = parser.parse_args()
    try:
        from .runner import run

        cfg = load_config(args.config)
        overrides = {}
        if args.model is not None:
            overrides["model"] = args.model.expanduser().resolve()
        if args.target_class is not None:
            overrides["target_class"] = args.target_class
        if args.conf is not None:
            overrides["confidence"] = args.conf
        if overrides:
            cfg = replace(cfg, **overrides)

        run(source=args.source, config=cfg, device=args.device,
            output=args.output, show=args.show, save_media=not args.no_save_media,
            max_frames=args.max_frames)
    except (OSError, ValueError, RuntimeError, ImportError, yaml.YAMLError, cv2.error) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
