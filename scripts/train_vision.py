#!/usr/bin/env python3
"""Offline drone YOLO11 training & feature-level knowledge distillation script (v1.4.3 / 2209-A).

Intended for offline training on the university lab RTX 5070 machine. Live demo
runs locally on the laptop using exported student/baseline weights.

Modes:
  baseline : standard fine-tuning of YOLO11n across configured seeds (mandatory visual baseline)
  teacher  : train YOLO11m teacher model on the exact same session-split dataset
  student  : feature-level distillation YOLO11m -> YOLO11n via Ultralytics `distill_model` + `dis`

Run:
  python scripts/train_vision.py --config configs/drone_train.yaml --mode baseline --check-only
  python scripts/train_vision.py --config configs/drone_train.yaml --mode teacher --seeds 0
  python scripts/train_vision.py --config configs/drone_train.yaml --mode student --seeds 0 1 2
"""

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import numpy as np
import yaml

os.environ.setdefault("YOLO_AUTOINSTALL", "false")
os.environ.setdefault("YOLO_OFFLINE", "true")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def check_ultralytics_distill_support() -> dict:
    """Inspect whether installed Ultralytics supports native `distill_model` and `dis`."""
    try:
        import ultralytics
        from ultralytics.cfg import DEFAULT_CFG_DICT
        return {
            "ultralytics_version": ultralytics.__version__,
            "supports_distill_model": "distill_model" in DEFAULT_CFG_DICT,
            "supports_dis_weight": "dis" in DEFAULT_CFG_DICT,
            "default_dis": DEFAULT_CFG_DICT.get("dis"),
        }
    except ImportError as error:
        return {
            "ultralytics_version": None,
            "supports_distill_model": False,
            "supports_dis_weight": False,
            "error": str(error),
        }


def detect_gpu_info() -> dict:
    """Report local CUDA GPU availability and VRAM for training planning."""
    try:
        import torch
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            return {
                "cuda_available": True,
                "device_name": torch.cuda.get_device_name(0),
                "vram_gb": round(props.total_memory / (1024.0 ** 3), 2),
            }
        return {"cuda_available": False, "device_name": "CPU", "vram_gb": 0.0}
    except ImportError:
        return {"cuda_available": False, "device_name": "unknown", "vram_gb": 0.0}


def build_train_kwargs(cfg: dict, *, mode: str, seed: int, base_dir: Path = ROOT) -> tuple[Path, dict]:
    """Build exact Ultralytics `model.train(...)` arguments for baseline/teacher/student."""
    dataset_path = Path(cfg["dataset"])
    if not dataset_path.is_absolute():
        dataset_path = (base_dir / dataset_path).resolve()
    project_path = Path(cfg.get("output_project", "runs/vision_train"))
    if not project_path.is_absolute():
        project_path = (base_dir / project_path).resolve()

    if mode == "baseline":
        weights = Path(cfg["baseline_weights"])
    elif mode == "teacher":
        weights = Path(cfg["teacher_weights"])
    elif mode == "student":
        weights = Path(cfg["student_base_weights"])
    else:
        raise ValueError(f"Unknown training mode: {mode}")
    if not weights.is_absolute():
        weights = (base_dir / weights).resolve()

    prefix = str(cfg.get("run_name_prefix", "")).strip()
    run_name = f"{prefix}_{mode}_seed{seed}" if prefix else f"{mode}_seed{seed}"

    kwargs = {
        "data": str(dataset_path),
        "imgsz": int(cfg.get("imgsz", 960)),
        "epochs": int(cfg.get("epochs", 80)),
        "batch": int(cfg.get("batch", 8)),
        "amp": bool(cfg.get("amp", True)),
        "cache": cfg.get("cache", False),
        "patience": int(cfg.get("patience", 20)),
        "workers": int(cfg.get("workers", 4)),
        "seed": int(seed),
        "deterministic": True,
        "project": str(project_path),
        "name": run_name,
        "exist_ok": False,
    }
    dev = cfg.get("device", "auto")
    if dev != "auto":
        kwargs["device"] = dev

    if mode == "student":
        dist_cfg = cfg.get("distillation", {})
        teacher_ckpt = Path(dist_cfg["teacher_checkpoint"])
        if not teacher_ckpt.is_absolute():
            teacher_ckpt = (base_dir / teacher_ckpt).resolve()
        kwargs["distill_model"] = str(teacher_ckpt)
        kwargs["dis"] = float(dist_cfg.get("dis", 6.0))

    return weights, kwargs


def apply_cli_overrides(cfg: dict, args: argparse.Namespace, *, mode: str) -> dict:
    """Return a copy of training config with explicit CLI overrides applied."""
    out = dict(cfg)
    out["distillation"] = dict(cfg.get("distillation", {}))
    if getattr(args, "data", None) is not None:
        out["dataset"] = str(args.data)
    if getattr(args, "weights", None) is not None:
        key = {"baseline": "baseline_weights", "teacher": "teacher_weights", "student": "student_base_weights"}[mode]
        out[key] = str(args.weights)
    if getattr(args, "epochs", None) is not None:
        out["epochs"] = int(args.epochs)
    if getattr(args, "batch", None) is not None:
        out["batch"] = int(args.batch)
    if getattr(args, "imgsz", None) is not None:
        out["imgsz"] = int(args.imgsz)
    if getattr(args, "workers", None) is not None:
        out["workers"] = int(args.workers)
    if getattr(args, "device", None) is not None:
        out["device"] = args.device
    if getattr(args, "name", None):
        out["run_name_prefix"] = str(args.name)
    if getattr(args, "teacher", None) is not None:
        out["distillation"]["teacher_checkpoint"] = str(args.teacher)
    return out


def aggregate_seed_metrics(runs: list[dict]) -> dict:
    """Compute mean +/- std across seeds for mAP50-95, mAP50, precision and recall (2209-A Section 2.4)."""
    keys = ("mAP50_95", "mAP50", "precision", "recall")
    summary = {}
    for key in keys:
        vals = [float(r[key]) for r in runs if r.get(key) is not None]
        if vals:
            summary[key] = {
                "mean": float(np.mean(vals)),
                "std": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
                "values": vals,
            }
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/drone_train.yaml")
    parser.add_argument("--mode", choices=["baseline", "teacher", "student"], required=True)
    parser.add_argument("--seeds", type=int, nargs="+", help="Override seed list from config (default 0 1 2)")
    parser.add_argument("--data", type=Path, help="Override dataset YAML path")
    parser.add_argument("--weights", type=Path, help="Override base weights path for the selected mode")
    parser.add_argument("--epochs", type=int, help="Override training epochs")
    parser.add_argument("--batch", type=int, help="Override batch size (e.g. 8 for RTX 4060, 4 for KD, 16 for RTX 5070)")
    parser.add_argument("--imgsz", type=int, help="Override full-frame input resolution (default 960)")
    parser.add_argument("--workers", type=int, help="Override dataloader worker count")
    parser.add_argument("--device", help="Override training device (auto, cpu, 0)")
    parser.add_argument("--name", help="Optional run name prefix (e.g. v1_open)")
    parser.add_argument("--teacher", type=Path, help="Override teacher checkpoint path for student mode")
    parser.add_argument("--check-only", action="store_true", help="Validate config, paths and KD support without training")
    args = parser.parse_args()

    try:
        cfg = apply_cli_overrides(yaml.safe_load(args.config.read_text()), args, mode=args.mode)
        seeds = args.seeds or list(cfg.get("seeds", [0, 1, 2]))
        kd_info = check_ultralytics_distill_support()
        plans = [build_train_kwargs(cfg, mode=args.mode, seed=s) for s in seeds]

        if args.check_only:
            report = {
                "mode": args.mode,
                "seeds": seeds,
                "gpu": detect_gpu_info(),
                "ultralytics_distill_support": kd_info,
                "plans": [
                    {
                        "seed": s,
                        "weights": str(w),
                        "weights_exists": w.is_file(),
                        "dataset_exists": Path(kw["data"]).is_file(),
                        "teacher_exists": Path(kw["distill_model"]).is_file() if "distill_model" in kw else None,
                        "kwargs": kw,
                    }
                    for s, (w, kw) in zip(seeds, plans)
                ],
            }
            print(json.dumps(report, indent=2))
            return 0

        if args.mode == "student" and not kd_info.get("supports_distill_model"):
            raise RuntimeError(
                "Installed Ultralytics version does not expose `distill_model`. "
                "Upgrade Ultralytics (verified on 8.4.153) or evaluate a custom trainer."
            )

        from ultralytics import YOLO

        seed_runs = []
        for seed, (weights, kwargs) in zip(seeds, plans):
            if not weights.is_file():
                raise FileNotFoundError(f"Base weights missing: {weights}. Place weights locally before training.")
            if not Path(kwargs["data"]).is_file():
                raise FileNotFoundError(f"Dataset YAML missing: {kwargs['data']}. Run scripts/prepare_dataset.py vision first.")
            if "distill_model" in kwargs and not Path(kwargs["distill_model"]).is_file():
                raise FileNotFoundError(f"Teacher checkpoint missing: {kwargs['distill_model']}. Train teacher first.")
            print(f"=== Training {args.mode} (seed={seed}) ===")
            model = YOLO(str(weights))
            results = model.train(**kwargs)
            metrics = getattr(results, "results_dict", {}) or {}
            seed_runs.append({
                "seed": seed,
                "save_dir": str(getattr(results, "save_dir", "")),
                "mAP50_95": metrics.get("metrics/mAP50-95(B)"),
                "mAP50": metrics.get("metrics/mAP50(B)"),
                "precision": metrics.get("metrics/precision(B)"),
                "recall": metrics.get("metrics/recall(B)"),
            })

        out_summary = {
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "mode": args.mode,
            "config": str(args.config.resolve()),
            "ultralytics_distill_support": kd_info,
            "runs": seed_runs,
            "aggregate": aggregate_seed_metrics(seed_runs),
        }
        summary_dir = (ROOT / Path(cfg.get("output_project", "runs/vision_train"))).resolve()
        summary_dir.mkdir(parents=True, exist_ok=True)
        out_path = summary_dir / f"{args.mode}_summary_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')}.json"
        out_path.write_text(json.dumps(out_summary, indent=2) + "\n")
        print(json.dumps(out_summary["aggregate"], indent=2))
        print(f"Saved multi-seed summary: {out_path}")
        return 0
    except (ValueError, OSError, RuntimeError, yaml.YAMLError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
