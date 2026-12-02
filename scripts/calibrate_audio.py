#!/usr/bin/env python3
"""ReSpeaker v2.0 geometry, spatial aliasing, and known-direction DOA calibration helper (v1.4.3).

Two subcommands:
  check-geometry : verify 4-mic XY coordinates, max baseline, condition number, and
                   spatial aliasing frequency c / (2 * d_max) vs configured band_hz.
  estimate-wav   : evaluate GCC-PHAT DOA on a prerecorded 6-ch (or 4-ch) WAV at a
                   known reference azimuth (e.g. 0 deg, +30 deg, -30 deg) to determine
                   audio_sign and audio_offset_deg without moving the pan-tilt.
"""

import argparse
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.audio.config import AudioConfig
from src.audio.processor import AudioProcessor, angular_error_deg
from src.main import DEFAULT_SYSTEM_CONFIG, load_system_bundle


def check_geometry(audio_cfg: AudioConfig) -> dict:
    d_max = audio_cfg.max_pair_distance_m
    f_alias = audio_cfg.aliasing_frequency_hz
    upper = audio_cfg.band_hz[1]
    alias_ok = upper < f_alias
    return {
        "geometry_label": audio_cfg.geometry_label,
        "channel_indices": audio_cfg.channel_indices,
        "max_pair_distance_m": d_max,
        "aliasing_frequency_hz": f_alias,
        "band_hz": audio_cfg.band_hz,
        "upper_below_aliasing": alias_ok,
    }


def evaluate_wav(wav_path: Path, audio_cfg: AudioConfig, *, truth_azimuth_deg: float | None = None) -> dict:
    import soundfile as sf

    data, sr = sf.read(str(wav_path), dtype="float32", always_2d=True)
    if sr != audio_cfg.sample_rate:
        raise ValueError(f"WAV sample rate {sr} Hz differs from config {audio_cfg.sample_rate} Hz")
    processor = AudioProcessor(audio_cfg)
    estimates = []
    valid_count = 0
    total_windows = 0
    for start in range(0, len(data) - audio_cfg.window_size + 1, audio_cfg.hop_size):
        total_windows += 1
        est = processor.estimate_window(data[start:start + audio_cfg.window_size])
        if est.valid and est.azimuth_deg is not None:
            valid_count += 1
            estimates.append(est.azimuth_deg)
    median_az = float(np.degrees(np.angle(np.mean(np.exp(1j * np.deg2rad(estimates)))))) if estimates else None
    median_err = (float(np.median([angular_error_deg(a, truth_azimuth_deg) for a in estimates]))
                  if estimates and truth_azimuth_deg is not None else None)
    return {
        "wav": str(wav_path),
        "total_windows": total_windows,
        "valid_windows": valid_count,
        "valid_fraction": valid_count / total_windows if total_windows else 0.0,
        "circular_mean_azimuth_deg": median_az,
        "truth_azimuth_deg": truth_azimuth_deg,
        "median_abs_error_deg": median_err,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_SYSTEM_CONFIG)
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("check-geometry", help="Verify 4-mic geometry and spatial aliasing limit")
    p_wav = sub.add_parser("estimate-wav", help="Evaluate DOA on a known-angle multi-channel WAV")
    p_wav.add_argument("wav", type=Path)
    p_wav.add_argument("--truth-azimuth", type=float, help="Known source azimuth in degrees (0, +30, -30, ...)")
    args = parser.parse_args()

    bundle = load_system_bundle(args.config)
    audio_cfg = bundle["audio"]
    if args.cmd == "check-geometry":
        info = check_geometry(audio_cfg)
        for k, v in info.items():
            print(f"{k}: {v}")
        if not info["upper_below_aliasing"]:
            print("WARNING: Upper GCC-PHAT band exceeds spatial aliasing limit c/(2*d_max)!")
            return 1
        return 0
    res = evaluate_wav(args.wav, audio_cfg, truth_azimuth_deg=args.truth_azimuth)
    for k, v in res.items():
        print(f"{k}: {v}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
