"""Reproducible synthetic robustness experiments, separate from correctness tests.

Run ``python -m src.audio.validate --help``. Writes only small CSV/JSON reports;
never captures audio or generates a purported UMA-8 recording/calibration.
"""

import argparse
import csv
import json
import platform
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import yaml

from .config import AudioConfig, SYNTHETIC_CONFIG, load_config
from .processor import AudioProcessor, angular_error_deg
from .synthetic import simulate_plane_wave


def error_metrics(errors: list[float], total: int) -> dict:
    """Accepted-only error metrics plus an all-trial success fraction; never hide rejections."""
    return {
        "total": total, "valid": len(errors), "invalid": total - len(errors),
        "valid_fraction": len(errors) / total if total else None,
        "within_5_deg_fraction_all_trials": sum(error <= 5 for error in errors) / total if total else None,
        "mean_error_deg": float(np.mean(errors)) if errors else None,
        "median_error_deg": float(np.median(errors)) if errors else None,
        "p90_error_deg": float(np.percentile(errors, 90)) if errors else None,
        "p95_error_deg": float(np.percentile(errors, 95)) if errors else None,
        "max_error_deg": float(np.max(errors)) if errors else None,
    }


def run_validation(config: AudioConfig, *, azimuths: list[float], snrs: list[float | None],
                   repeats: int = 10, windows: int = 8, seed: int = 20260916,
                   elevation_deg: float = 0.0) -> tuple[list[dict], dict]:
    """One independent source/noise realization per angle/repeat, paired across SNRs.

    Overlapping windows are not counted as independent experiments. Each trial
    scores its FINAL raw window and LAST published cue, with their own times.
    A missing/rejected last cue counts as invalid, even if an earlier one was valid.
    """
    for name, value in (("repeats", repeats), ("windows", windows)):
        if type(value) is not int or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    if not azimuths or not snrs or not np.isfinite(azimuths).all():
        raise ValueError("At least one finite azimuth and one SNR condition are required")
    if len(set(snrs)) != len(snrs):
        raise ValueError("SNR conditions must be unique")
    if not np.isfinite(elevation_deg) or not -90 < elevation_deg < 90:
        raise ValueError("Validation elevation must be strictly between -90 and 90; azimuth is undefined at the poles")
    if type(seed) is not int or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    n_samples = config.window_size + (windows - 1) * config.hop_size
    rows = []
    for snr in snrs:
        for angle_index, truth in enumerate(azimuths):
            for repeat in range(repeats):
                trial_seed = seed + angle_index * repeats + repeat
                recording = simulate_plane_wave(config.positions_m, truth, n_samples=n_samples,
                                                sample_rate=config.sample_rate, sound_speed=config.sound_speed,
                                                band_hz=config.band_hz, snr_db=snr, seed=trial_seed,
                                                elevation_deg=elevation_deg)
                # Fill nonselected input columns with zero; they never participate in DOA.
                samples = np.zeros((n_samples, max(config.channel_indices) + 1), dtype=np.float32)
                samples[:, config.channel_indices] = recording.samples
                processor = AudioProcessor(config)
                last_cue = None
                for start in range(0, n_samples - config.window_size + 1, config.hop_size):
                    t_end = (start + config.window_size) / config.sample_rate
                    result = processor.process_window(samples[start:start + config.window_size], t_end=t_end)
                    if result.cue is not None:
                        last_cue = result.cue
                estimate = result.estimate
                arrival = dict(zip(config.channel_indices, recording.arrival_times_seconds))
                delay_errors = [abs(p.delay_seconds - (arrival[p.first_channel] - arrival[p.second_channel]))
                                * config.sample_rate for p in estimate.pairs if p.delay_seconds is not None]
                rows.append({
                    "snr_db": "clean" if snr is None else float(snr), "azimuth_truth_deg": truth,
                    "elevation_truth_deg": elevation_deg, "repeat": repeat, "seed": trial_seed,
                    "measured_snr_min_db": min(recording.measured_snr_db) if recording.measured_snr_db else None,
                    "measured_snr_max_db": max(recording.measured_snr_db) if recording.measured_snr_db else None,
                    "raw_t_end": t_end, "raw_valid": estimate.valid, "raw_reason": estimate.reason,
                    "raw_azimuth_deg": estimate.azimuth_deg,
                    "raw_error_deg": angular_error_deg(estimate.azimuth_deg, truth) if estimate.valid else None,
                    "accepted_pairs": estimate.accepted_pairs, "residual_rms_samples": estimate.residual_rms_samples,
                    "horizontal_norm": estimate.horizontal_norm, "P": estimate.peak_separation,
                    "C": estimate.consistency, "E": estimate.residual_score, "S": result.stability,
                    "mean_pair_abs_error_samples": float(np.mean(delay_errors)) if delay_errors else None,
                    "cue_t": last_cue.t if last_cue else None, "cue_valid": bool(last_cue and last_cue.valid),
                    "cue_azimuth_deg": last_cue.azimuth_deg if last_cue else None,
                    "cue_error_deg": angular_error_deg(last_cue.azimuth_deg, truth) if last_cue and last_cue.valid else None,
                    "cue_quality": last_cue.quality if last_cue else None,
                    "uncertainty_deg": None,
                })
    groups = []
    for snr in snrs:
        label = "clean" if snr is None else float(snr)
        group = [row for row in rows if row["snr_db"] == label]
        reasons = {}
        for row in group:
            reasons[row["raw_reason"]] = reasons.get(row["raw_reason"], 0) + 1
        pair_errors = [r["mean_pair_abs_error_samples"] for r in group if r["mean_pair_abs_error_samples"] is not None]
        groups.append({
            "snr_db": label,
            "raw": error_metrics([r["raw_error_deg"] for r in group if r["raw_valid"]], len(group)),
            "cue": error_metrics([r["cue_error_deg"] for r in group if r["cue_valid"]], len(group)),
            "raw_reasons": reasons,
            "mean_pair_abs_error_samples_all_trials": float(np.mean(pair_errors)) if pair_errors else None,
        })
    summary = {
        "label": "SYNTHETIC VALIDATION ONLY — not UMA-8 accuracy or physical-system performance",
        "config": asdict(config), "python": platform.python_version(), "numpy": np.__version__,
        "conditions": {"azimuths_deg": azimuths, "snrs_db": ["clean" if s is None else s for s in snrs],
                       "elevation_deg": elevation_deg, "repeats": repeats, "windows_per_trial": windows,
                       "samples_per_trial": n_samples, "base_seed": seed, "trials": len(rows),
                       "source": "single far-field stationary Gaussian plane wave in configured band",
                       "noise": "independent Gaussian noise per mic in same band; SNR scaled over entire trial",
                       "time_basis": "offline sample time in seconds, not host/capture timestamps",
                       "assumptions": "exact configured geometry/speed, synchronized channels, no reverberation/response mismatch",
                       "sampling": "new realization per angle/repeat; same seeds across SNRs; overlapping windows not independent"},
        "metric_scope": "Circular absolute error; raw = final window, cue = last published cue. Errors are conditional on validity. Rejections and all-trial <=5-degree fractions are reported separately. Five degrees is a reporting threshold, not an acceptance requirement.",
        "groups": groups,
    }
    return rows, summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=SYNTHETIC_CONFIG)
    parser.add_argument("--output", type=Path, help="New report directory; default runs/audio/<UTC timestamp>")
    parser.add_argument("--azimuth-step", type=int, default=15, help="Degrees from -180 inclusive to 180 exclusive")
    parser.add_argument("--snr", nargs="+", default=["clean", "20", "10", "0", "-10"])
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--windows", type=int, default=8)
    parser.add_argument("--seed", type=int, default=20260916)
    parser.add_argument("--elevation", type=float, default=0.0)
    args = parser.parse_args()
    try:
        if not 1 <= args.azimuth_step <= 180:
            raise ValueError("azimuth-step must be in [1, 180]")
        output = args.output or Path("runs/audio") / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
        if output.exists():
            raise FileExistsError(f"Output already exists; choose a new directory: {output}")
        snrs = [None if s == "clean" else float(s) for s in args.snr]
        rows, summary = run_validation(load_config(args.config), azimuths=list(range(-180, 180, args.azimuth_step)),
                                       snrs=snrs, repeats=args.repeats, windows=args.windows, seed=args.seed,
                                       elevation_deg=args.elevation)
        output.mkdir(parents=True, exist_ok=False)
        (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
        with (output / "trials.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        print(summary["label"])
        for group in summary["groups"]:
            print(f"SNR {str(group['snr_db']):>5}: raw {group['raw']['valid']}/{group['raw']['total']} valid; "
                  f"median/p90/max deg = {group['raw']['median_error_deg']}/{group['raw']['p90_error_deg']}/{group['raw']['max_error_deg']}; "
                  f"cue {group['cue']['valid']}/{group['cue']['total']} valid")
        print(f"Reports: {output.resolve()}")
    except (ValueError, OSError, yaml.YAMLError) as error:
        parser.exit(1, f"Error: {error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
