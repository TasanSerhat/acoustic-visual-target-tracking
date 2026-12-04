#!/usr/bin/env python3
"""Train and evaluate the single-channel 0.5 s Log-Mel DroneAudioCNN (v1.4.3 / 2209-A).

Run:
  python scripts/train_audio.py --config configs/audio_train.yaml

Features:
  - Enforces session-disjoint splits (refuses manifests with session leakage).
  - Applies noise/gain/time-shift augmentation to TRAIN windows ONLY.
  - Reports precision, recall, F1 (2209-A target >= 0.80), and confusion matrix
    separately on validation and held-out evaluation splits.
  - Saves checkpoint compatible with `src.audio.classifier.AudioClassifier`.
"""

import argparse
import csv
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import sys
import wave

import numpy as np
from scipy.signal import resample_poly
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.prepare_dataset import verify_no_session_leakage
from src.audio.classifier import DroneAudioCNN, LogMelExtractor


def load_mono_wav(path: Path, expected_sr: int, channel: int = 0) -> np.ndarray:
    """Read an audio file as float32 mono, auto-resampling to `expected_sr` if needed."""
    try:
        import soundfile as sf
        data, sr = sf.read(str(path), dtype="float32", always_2d=True)
    except ImportError:
        with wave.open(str(path), "rb") as wf:
            sr = wf.getframerate()
            n_ch = wf.getnchannels()
            width = wf.getsampwidth()
            raw = wf.readframes(wf.getnframes())
        if width != 2:
            raise ValueError(f"Built-in wave fallback supports 16-bit PCM; install soundfile for {path}")
        data = (np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0).reshape(-1, n_ch)
    if data.shape[0] == 0:
        raise ValueError(f"{path}: audio file contains zero samples")
    if channel >= data.shape[1]:
        raise ValueError(f"{path}: requested channel {channel}, file has {data.shape[1]} channels")
    mono = data[:, channel].astype(np.float32)
    if sr != expected_sr:
        g = math.gcd(int(sr), int(expected_sr))
        mono = resample_poly(mono, int(expected_sr) // g, int(sr) // g).astype(np.float32)
    return mono


def slice_windows(signal: np.ndarray, window_samples: int, hop_samples: int) -> list[np.ndarray]:
    if len(signal) < window_samples:
        padded = np.zeros(window_samples, dtype=np.float32)
        padded[:len(signal)] = signal
        return [padded]
    return [
        signal[start:start + window_samples].copy()
        for start in range(0, len(signal) - window_samples + 1, hop_samples)
    ]


class AudioWindowDataset(Dataset):
    """Windowed 16 kHz mono audio dataset with optional train-only augmentation."""

    def __init__(
        self,
        windows: list[tuple[np.ndarray, float]],
        *,
        augment: bool = False,
        aug_cfg: dict | None = None,
        seed: int = 42,
    ) -> None:
        self.windows = windows
        self.augment = augment
        self.aug_cfg = aug_cfg or {}
        self.rng = np.random.default_rng(seed)
        self._bg_pool = [w for w, y in windows if y < 0.5] if augment else []

    def __len__(self) -> int:
        return len(self.windows)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        wav, label = self.windows[idx]
        x = wav.copy()
        if self.augment:
            max_shift = int(len(x) * float(self.aug_cfg.get("time_shift_max_frac", 0.15)))
            if max_shift > 0:
                x = np.roll(x, int(self.rng.integers(-max_shift, max_shift + 1)))
            if label >= 0.5 and self._bg_pool and self.rng.random() < float(self.aug_cfg.get("bg_mix_prob", 0.0)):
                bg = self._bg_pool[int(self.rng.integers(0, len(self._bg_pool)))]
                bg_pow = float(np.mean(bg ** 2))
                sig_pow = float(np.mean(x ** 2))
                if bg_pow > 1e-10 and sig_pow > 1e-10:
                    snr_low, snr_high = self.aug_cfg.get("bg_mix_snr_db", [0.0, 20.0])
                    snr_db = float(self.rng.uniform(snr_low, snr_high))
                    scale = np.sqrt(sig_pow / bg_pow) * (10.0 ** (-snr_db / 20.0))
                    x = (x + bg * scale).astype(np.float32)
            gain_low, gain_high = self.aug_cfg.get("gain_db_range", [-6.0, 6.0])
            gain_db = float(self.rng.uniform(gain_low, gain_high))
            x = x * float(10.0 ** (gain_db / 20.0))
            if self.rng.random() < float(self.aug_cfg.get("noise_prob", 0.5)):
                snr_low, snr_high = self.aug_cfg.get("gaussian_noise_snr_db", [5.0, 25.0])
                snr_db = float(self.rng.uniform(snr_low, snr_high))
                sig_pow = float(np.mean(x ** 2)) + 1e-12
                noise = self.rng.standard_normal(len(x)).astype(np.float32)
                noise_pow = float(np.mean(noise ** 2)) + 1e-12
                scale = np.sqrt(sig_pow / noise_pow) * (10.0 ** (-snr_db / 20.0))
                x = (x + noise * scale).astype(np.float32)
        return torch.from_numpy(x.astype(np.float32)), torch.tensor(label, dtype=torch.float32)


def binary_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float) -> dict:
    pred = (y_prob >= threshold).astype(int)
    truth = (y_true >= 0.5).astype(int)
    tp = int(np.sum((pred == 1) & (truth == 1)))
    fp = int(np.sum((pred == 1) & (truth == 0)))
    fn = int(np.sum((pred == 0) & (truth == 1)))
    tn = int(np.sum((pred == 0) & (truth == 0)))
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    acc = (tp + tn) / len(truth) if len(truth) > 0 else 0.0
    return {
        "samples": int(len(truth)),
        "threshold": float(threshold),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "accuracy": float(acc),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
    }


def apply_cli_overrides(cfg: dict, args: argparse.Namespace) -> dict:
    """Return a copy of audio training config with explicit CLI overrides applied."""
    out = dict(cfg)
    out["training"] = dict(cfg.get("training", {}))
    if getattr(args, "manifest", None) is not None:
        out["manifest"] = str(args.manifest)
    if getattr(args, "model_output", None) is not None:
        out["model_output"] = str(args.model_output)
    if getattr(args, "epochs", None) is not None:
        out["training"]["epochs"] = int(args.epochs)
    if getattr(args, "batch_size", None) is not None:
        out["training"]["batch_size"] = int(args.batch_size)
    if getattr(args, "device", None) is not None:
        out["training"]["device"] = str(args.device)
    if getattr(args, "threshold", None) is not None:
        out["training"]["threshold"] = float(args.threshold)
    return out


def group_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    groups: list[str],
    threshold: float,
) -> dict[str, dict]:
    """Break down binary metrics by dataset source or fine-grained label category."""
    result: dict[str, dict] = {}
    for name in sorted(set(groups)):
        idx = np.array([i for i, g in enumerate(groups) if g == name], dtype=int)
        result[name] = binary_metrics(y_true[idx], y_prob[idx], threshold)
    return result


def train_from_config(cfg: dict, *, base_dir: Path = ROOT, verbose: bool = False) -> dict:
    manifest_path = Path(cfg["manifest"])
    if not manifest_path.is_absolute():
        manifest_path = (base_dir / manifest_path).resolve()
    with manifest_path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    leak_info = verify_no_session_leakage(rows)

    audio_cfg = cfg.get("audio", {})
    sr = int(audio_cfg.get("sample_rate", 16000))
    win_samples = int(round(float(audio_cfg.get("window_seconds", 0.5)) * sr))
    hop_samples = int(round(float(audio_cfg.get("hop_seconds", 0.25)) * sr))
    train_cfg = cfg.get("training", {})
    seed = int(train_cfg.get("seed", 42))
    torch.manual_seed(seed)
    np.random.seed(seed)

    req_dev = str(train_cfg.get("device", "auto"))
    if req_dev == "auto":
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(req_dev)

    if verbose:
        print(f"Loading {len(rows)} audio files from {manifest_path} (target sr={sr} Hz)...")
    splits: dict[str, list[tuple[np.ndarray, float]]] = {"train": [], "val": [], "eval": []}
    split_meta: dict[str, list[tuple[str, str]]] = {"train": [], "val": [], "eval": []}
    for row in rows:
        split = row["split"]
        if split not in splits:
            continue
        wav_path = Path(row["file_path"])
        if not wav_path.is_absolute():
            wav_path = (manifest_path.parent / wav_path).resolve()
        ch = int(row.get("channel", 0) or 0)
        sig = load_mono_wav(wav_path, sr, channel=ch)
        y = 1.0 if row["label"] == "drone" else 0.0
        source = str(row.get("source", "unknown")).strip() or "unknown"
        label_name = str(row["label"]).strip()
        for w in slice_windows(sig, win_samples, hop_samples):
            splits[split].append((w, y))
            split_meta[split].append((source, label_name))

    if not splits["train"] or not splits["val"]:
        raise ValueError("Both train and val splits must contain at least one audio window")

    aug_cfg = cfg.get("augmentation", {})
    train_ds = AudioWindowDataset(
        splits["train"], augment=bool(aug_cfg.get("enable_train_only", True)), aug_cfg=aug_cfg, seed=seed,
    )
    val_ds = AudioWindowDataset(splits["val"], augment=False)
    eval_ds = AudioWindowDataset(splits["eval"], augment=False) if splits["eval"] else None

    batch_size = int(train_cfg.get("batch_size", 32))
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    eval_loader = DataLoader(eval_ds, batch_size=batch_size, shuffle=False) if eval_ds else None

    feature_config = {
        "sample_rate": sr,
        "n_fft": int(audio_cfg.get("n_fft", 512)),
        "hop_length": int(audio_cfg.get("hop_length", 160)),
        "n_mels": int(audio_cfg.get("n_mels", 64)),
        "f_min": float(audio_cfg.get("f_min", 50.0)),
        "f_max": float(audio_cfg.get("f_max", 7500.0)),
        "normalize": bool(audio_cfg.get("normalize", False)),
    }
    extractor = LogMelExtractor(**feature_config).to(device)
    model_config = {"freq_bins": int(train_cfg.get("freq_bins", 4))}
    model = DroneAudioCNN(freq_bins=model_config["freq_bins"]).to(device)

    pos = sum(y for _, y in splits["train"])
    neg = len(splits["train"]) - pos
    pos_weight = torch.tensor([neg / max(pos, 1.0)], dtype=torch.float32, device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(train_cfg.get("learning_rate", 1e-3)),
        weight_decay=float(train_cfg.get("weight_decay", 1e-4)),
    )
    epochs = int(train_cfg.get("epochs", 25))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))

    threshold = float(train_cfg.get("threshold", 0.70))
    best_val_f1 = -1.0
    best_state = None
    best_val_metrics = None
    history = []

    if verbose:
        print(
            f"Audio training on {device} | windows train={len(splits['train'])} "
            f"(drone={int(pos)}, non_drone={int(neg)}), val={len(splits['val'])}, eval={len(splits['eval'])}"
        )

    def evaluate(loader) -> tuple[float, dict, np.ndarray, np.ndarray]:
        model.eval()
        losses, ys, ps = [], [], []
        with torch.no_grad():
            for xb, yb in loader:
                xb, yb = xb.to(device), yb.to(device)
                logits = model(extractor(xb))
                losses.append(float(criterion(logits, yb).item()))
                ys.append(yb.cpu().numpy())
                ps.append(torch.sigmoid(logits).cpu().numpy())
        y_all = np.concatenate(ys)
        p_all = np.concatenate(ps)
        return float(np.mean(losses)), binary_metrics(y_all, p_all, threshold), y_all, p_all

    for epoch in range(1, epochs + 1):
        model.train()
        train_losses = []
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            logits = model(extractor(xb))
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            train_losses.append(float(loss.item()))
        scheduler.step()
        train_loss = float(np.mean(train_losses))
        val_loss, val_m, _, _ = evaluate(val_loader)
        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss, "val_f1": val_m["f1"]})
        if verbose:
            print(
                f"Epoch {epoch:02d}/{epochs:02d} | train_loss={train_loss:.4f} | "
                f"val_loss={val_loss:.4f} | val_f1={val_m['f1']:.4f} "
                f"(P={val_m['precision']:.3f}, R={val_m['recall']:.3f})"
            )
        if val_m["f1"] >= best_val_f1:
            best_val_f1 = val_m["f1"]
            best_val_metrics = val_m
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    assert best_state is not None
    model.load_state_dict(best_state)
    _, _, val_y, val_p = evaluate(val_loader)
    val_threshold_sweep = [binary_metrics(val_y, val_p, thr) for thr in (0.50, 0.60, 0.70, 0.80, 0.85)]
    val_by_source = group_metrics(val_y, val_p, [m[0] for m in split_meta["val"]], threshold)
    val_by_label = group_metrics(val_y, val_p, [m[1] for m in split_meta["val"]], threshold)

    eval_metrics = None
    eval_by_source = None
    eval_by_label = None
    if eval_loader is not None:
        _, eval_metrics, eval_y, eval_p = evaluate(eval_loader)
        eval_by_source = group_metrics(eval_y, eval_p, [m[0] for m in split_meta["eval"]], threshold)
        eval_by_label = group_metrics(eval_y, eval_p, [m[1] for m in split_meta["eval"]], threshold)

    out_dir = Path(cfg.get("output_dir", "runs/audio_train"))
    if not out_dir.is_absolute():
        out_dir = (base_dir / out_dir).resolve()
    run_dir = out_dir / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    run_dir.mkdir(parents=True, exist_ok=False)

    model_out = Path(cfg.get("model_output", "models/audio_cnn.pt"))
    if not model_out.is_absolute():
        model_out = (base_dir / model_out).resolve()
    model_out.parent.mkdir(parents=True, exist_ok=True)

    report = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "manifest": str(manifest_path),
        "leakage_check": leak_info,
        "device": str(device),
        "feature_config": feature_config,
        "window_counts": {k: len(v) for k, v in splits.items()},
        "best_val": best_val_metrics,
        "val_by_source": val_by_source,
        "val_by_label": val_by_label,
        "val_threshold_sweep": val_threshold_sweep,
        "held_out_eval": eval_metrics,
        "eval_by_source": eval_by_source,
        "eval_by_label": eval_by_label,
        "model_output": str(model_out),
        "history": history,
    }
    torch.save({
        "model_state_dict": best_state,
        "feature_config": feature_config,
        "model_config": model_config,
        "metadata": {
            "manifest": str(manifest_path),
            "val_metrics": best_val_metrics,
            "eval_metrics": eval_metrics,
            "seed": seed,
        },
    }, model_out)
    (run_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/audio_train.yaml")
    parser.add_argument("--manifest", type=Path, help="Override split manifest CSV path")
    parser.add_argument("--model-output", type=Path, help="Override output .pt checkpoint path")
    parser.add_argument("--epochs", type=int, help="Override training epochs")
    parser.add_argument("--batch-size", type=int, help="Override batch size")
    parser.add_argument("--device", help="Override device (auto, cpu, cuda:0)")
    parser.add_argument("--threshold", type=float, help="Override decision threshold (default 0.70)")
    parser.add_argument("--quiet", action="store_true", help="Suppress per-epoch progress lines")
    args = parser.parse_args()
    try:
        cfg = apply_cli_overrides(yaml.safe_load(args.config.read_text()), args)
        report = train_from_config(cfg, verbose=not args.quiet)
        print(json.dumps({
            "best_val": report["best_val"],
            "val_by_source": report["val_by_source"],
            "val_by_label": report["val_by_label"],
            "held_out_eval": report["held_out_eval"],
            "eval_by_source": report["eval_by_source"],
            "eval_by_label": report["eval_by_label"],
            "val_threshold_sweep": [
                {"thr": m["threshold"], "f1": round(m["f1"], 4), "P": round(m["precision"], 4), "R": round(m["recall"], 4)}
                for m in report["val_threshold_sweep"]
            ],
            "model_output": report["model_output"],
        }, indent=2))
        return 0
    except (ValueError, OSError, yaml.YAMLError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
