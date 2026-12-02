#!/usr/bin/env python3
"""Evaluate drone detection accuracy (mAP/P/R) and deployment speed/size separately (v1.4.3 / 2209-A).

Separates:
  1) Detection quality on held-out test split: mAP50-95 (primary), mAP50, precision, recall
  2) Deployment comparison on target laptop: model size (MB), mean latency (ms), inference FPS

Run:
  python scripts/eval_vision.py --weights models/drone_student.pt --data configs/drone_dataset.yaml --imgsz 960
"""

import argparse
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.vision.processor import select_device


def benchmark_deployment(weights: Path, *, imgsz: int, device: str, warmup: int = 5, iters: int = 30) -> dict:
    """Measure model file size and forward-pass inference latency/FPS on synthetic 1080p BGR frames."""
    from ultralytics import YOLO

    dev = select_device(device)
    model = YOLO(str(weights), task="detect")
    dummy = np.zeros((1080, 1920, 3), dtype=np.uint8)
    for _ in range(warmup):
        model.predict(source=dummy, imgsz=imgsz, device=dev, verbose=False, save=False)
    if dev.startswith("cuda"):
        torch.cuda.synchronize(dev)
    times_ms = []
    for _ in range(iters):
        t0 = perf_counter()
        model.predict(source=dummy, imgsz=imgsz, device=dev, verbose=False, save=False)
        if dev.startswith("cuda"):
            torch.cuda.synchronize(dev)
        times_ms.append((perf_counter() - t0) * 1000.0)
    mean_ms = float(np.mean(times_ms))
    return {
        "weights": str(weights),
        "model_size_mb": weights.stat().st_size / (1024.0 * 1024.0),
        "device": dev,
        "imgsz": imgsz,
        "benchmark_iters": iters,
        "mean_latency_ms": mean_ms,
        "median_latency_ms": float(np.median(times_ms)),
        "p95_latency_ms": float(np.percentile(times_ms, 95)),
        "inference_fps": 1000.0 / mean_ms if mean_ms > 0 else 0.0,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--data", type=Path, help="Dataset YAML for held-out test mAP evaluation")
    parser.add_argument("--split", default="test", choices=["val", "test"])
    parser.add_argument("--imgsz", type=int, default=960)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--benchmark-iters", type=int, default=30)
    parser.add_argument("--output", type=Path, help="Optional JSON output file")
    args = parser.parse_args()

    try:
        weights = args.weights.expanduser().resolve()
        if not weights.is_file():
            raise FileNotFoundError(f"Weights not found: {weights}")
        report: dict = {"deployment": benchmark_deployment(weights, imgsz=args.imgsz, device=args.device, iters=args.benchmark_iters)}
        if args.data is not None:
            from ultralytics import YOLO
            data_path = args.data.expanduser().resolve()
            if not data_path.is_file():
                raise FileNotFoundError(f"Dataset YAML not found: {data_path}")
            model = YOLO(str(weights), task="detect")
            val_res = model.val(data=str(data_path), split=args.split, imgsz=args.imgsz, device=select_device(args.device), verbose=False)
            rd = getattr(val_res, "results_dict", {}) or {}
            report["detection"] = {
                "split": args.split,
                "data": str(data_path),
                "mAP50_95": rd.get("metrics/mAP50-95(B)"),
                "mAP50": rd.get("metrics/mAP50(B)"),
                "precision": rd.get("metrics/precision(B)"),
                "recall": rd.get("metrics/recall(B)"),
            }
        text = json.dumps(report, indent=2) + "\n"
        if args.output is not None:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(text)
        print(text)
        return 0
    except (ValueError, OSError, RuntimeError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
