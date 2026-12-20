#!/usr/bin/env python3
"""ReSpeaker v2.0 geometry, spatial aliasing, channel tap-test, live DOA, and WAV calibration helper (v1.4.3).

Subcommands:
  check-geometry : verify 4-mic XY coordinates, max baseline, condition number, and
                   spatial aliasing frequency c / (2 * d_max) vs configured band_hz.
  tap-test       : show live per-channel RMS meters (ch 1..4) so you can tap/blow on each
                   MEMS hole to verify exact physical USB channel ordering.
  live-doa       : run live GCC-PHAT azimuth + optional AudioCNN drone_prob in the terminal
                   to verify 0 deg / +30 deg / -30 deg signs and offsets in real time.
  record         : record a clean 6-channel 16 kHz raw WAV from ReSpeaker for calibration
                   or Phase 2 own-hardware dataset collection.
  estimate-wav   : evaluate GCC-PHAT DOA on a prerecorded 6-ch (or 4-ch) WAV at a
                   known reference azimuth (e.g. 0 deg, +30 deg, -30 deg).
"""

import argparse
from collections import deque
from pathlib import Path
import sys
from time import monotonic, sleep
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.audio.capture import AudioBlock, AudioWindowBuffer, ReSpeakerCapture, resolve_audio_device_id
from src.audio.classifier import AudioClassifier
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


def _meter(val: float, max_val: float = 0.15, width: int = 16) -> str:
    frac = max(0.0, min(1.0, val / max(max_val, 1e-6)))
    n = int(round(frac * width))
    return "#" * n + "-" * (width - n)


def run_tap_test(bundle: dict, *, seconds: float | None = None) -> int:
    audio_cfg: AudioConfig = bundle["audio"]
    dev_id = resolve_audio_device_id(bundle["audio_device_id"], min_channels=bundle["audio_total_channels"])
    raw_chs = list(audio_cfg.channel_indices)
    print(f"Tap-test on device [{dev_id}] (raw channels {raw_chs} @ {audio_cfg.sample_rate} Hz).")
    print("Lightly tap or blow on each of the 4 MEMS holes one by one to see which channel spikes! Press Ctrl+C to stop.\n")
    with ReSpeakerCapture(
        device_id=dev_id,
        sample_rate=audio_cfg.sample_rate,
        channels=bundle["audio_total_channels"],
        block_size=1024,
    ) as cap:
        started = monotonic()
        try:
            while seconds is None or (monotonic() - started) < seconds:
                blk = cap.read_block(timeout=0.1)
                if blk is None:
                    continue
                rms = {ch: float(np.sqrt(np.mean(blk.samples[:, ch] ** 2))) for ch in raw_chs}
                loudest = max(raw_chs, key=lambda c: rms[c])
                parts = [f"ch{ch}:[{_meter(rms[ch])}] {rms[ch]:.4f}" for ch in raw_chs]
                line = " | ".join(parts) + f"  => LOUDEST=ch{loudest}"
                print(f"\r{line}", end="", flush=True)
        except KeyboardInterrupt:
            pass
    print("\nTap-test finished.")
    return 0


def run_live_doa(bundle: dict, *, with_classifier: bool = True, seconds: float | None = None, min_rms: float = 0.008) -> int:
    audio_cfg: AudioConfig = bundle["audio"]
    integ_cfg = bundle["integration"]
    dev_id = resolve_audio_device_id(bundle["audio_device_id"], min_channels=bundle["audio_total_channels"])
    proc = AudioProcessor(audio_cfg)
    clf = None
    if with_classifier and bundle["classifier_weights"] and Path(bundle["classifier_weights"]).is_file():
        clf = AudioClassifier(
            bundle["classifier_weights"],
            sample_rate=audio_cfg.sample_rate,
            window_seconds=audio_cfg.classifier_window_seconds,
            threshold=audio_cfg.drone_prob_threshold,
            smoothing_windows=audio_cfg.prob_smoothing_windows,
            device="cpu",
        )

    doa_buf = AudioWindowBuffer(
        window_size=audio_cfg.window_size,
        hop_size=audio_cfg.hop_size,
        channels=bundle["audio_total_channels"],
        sample_rate=audio_cfg.sample_rate,
    )
    cls_samples = int(round(audio_cfg.classifier_window_seconds * audio_cfg.sample_rate))
    cls_buf = AudioWindowBuffer(
        window_size=cls_samples,
        hop_size=max(audio_cfg.hop_size, cls_samples // 4),
        channels=1,
        sample_rate=audio_cfg.sample_rate,
    )
    last_prob = 0.0
    last_is_drone = False
    recent_az: deque[tuple[float, float]] = deque(maxlen=10)
    last_loud_az: float | None = None
    last_loud_time = 0.0

    print(
        f"Live DOA + AudioCNN on device [{dev_id}] @ {audio_cfg.sample_rate} Hz | "
        f"band={audio_cfg.band_hz} Hz | audio_sign={integ_cfg.audio_sign}, offset={integ_cfg.audio_offset_deg:+.1f} deg"
    )
    print(f"Orientation: USB=back (180 deg), XMOS=front (0 deg), right=+90 deg, left=-90 deg | min_rms={min_rms}")
    print("Snap/clap/speak or play steady sound from 0, +30, -30, +90, -90 deg. Press Ctrl+C to stop.\n")

    with ReSpeakerCapture(
        device_id=dev_id,
        sample_rate=audio_cfg.sample_rate,
        channels=bundle["audio_total_channels"],
        block_size=audio_cfg.hop_size,
    ) as cap:
        started = monotonic()
        last_print = 0.0
        try:
            while seconds is None or (monotonic() - started) < seconds:
                blk = cap.read_block(timeout=0.05)
                if blk is None:
                    continue
                if clf is not None:
                    cls_col = blk.samples[:, [audio_cfg.classifier_channel]]
                    for win, t0, t1 in cls_buf.push(AudioBlock(cls_col, blk.t_start, blk.t_end)):
                        res_cls = clf.predict_window(win[:, 0], t_start=t0, t_end=t1)
                        last_prob = res_cls.drone_prob
                        last_is_drone = res_cls.is_drone
                for win, t0, t1 in doa_buf.push(blk):
                    rms = float(np.sqrt(np.mean(win[:, list(audio_cfg.channel_indices)] ** 2)))
                    est = proc.estimate_window(win)
                    now = monotonic()
                    cal_az = None
                    if est.valid and est.azimuth_deg is not None:
                        cal_az = ((integ_cfg.audio_sign * est.azimuth_deg + integ_cfg.audio_offset_deg + 180.0) % 360.0) - 180.0
                        if rms >= min_rms:
                            recent_az.append((now, cal_az))
                            last_loud_az = cal_az
                            last_loud_time = now
                    while recent_az and (now - recent_az[0][0]) > 0.6:
                        recent_az.popleft()
                    if now - last_print >= 0.15:
                        last_print = now
                        if recent_az:
                            angles_rad = np.deg2rad([a for _, a in recent_az])
                            smooth_az = float(np.degrees(np.angle(np.mean(np.exp(1j * angles_rad)))))
                            az_txt = f"{smooth_az:+6.1f} deg"
                        elif last_loud_az is not None and (now - last_loud_time) <= 2.0:
                            az_txt = f"{last_loud_az:+6.1f} deg (hold)"
                        else:
                            az_txt = "   (quiet)      "
                        res_txt = f"{est.residual_samples:.2f}" if est.residual_samples is not None else " -- "
                        doa_state = "VALID " if (est.valid and rms >= min_rms) else ("quiet " if rms < min_rms else "reject")
                        tag = ">>> DRONE <<<" if last_is_drone else "ambient      "
                        print(
                            f"\rDOA={az_txt:16s} | rms={rms:.4f} pairs={est.valid_pairs}/6 res={res_txt} [{doa_state}] | "
                            f"drone_prob={last_prob:.3f} {tag}",
                            end="",
                            flush=True,
                        )
        except KeyboardInterrupt:
            pass
    print("\nLive DOA finished.")
    return 0


def run_record(bundle: dict, *, out_path: Path, seconds: float) -> int:
    import soundfile as sf

    audio_cfg: AudioConfig = bundle["audio"]
    dev_id = resolve_audio_device_id(bundle["audio_device_id"], min_channels=bundle["audio_total_channels"])
    target_samples = int(round(seconds * audio_cfg.sample_rate))
    chunks: list[np.ndarray] = []
    collected = 0
    print(f"Recording {seconds:.1f} s ({bundle['audio_total_channels']} ch @ {audio_cfg.sample_rate} Hz) from device [{dev_id}] -> {out_path} ...")
    with ReSpeakerCapture(
        device_id=dev_id,
        sample_rate=audio_cfg.sample_rate,
        channels=bundle["audio_total_channels"],
        block_size=1024,
    ) as cap:
        while collected < target_samples:
            blk = cap.read_block(timeout=0.2)
            if blk is None:
                continue
            chunks.append(blk.samples)
            collected += len(blk.samples)
    audio = np.concatenate(chunks, axis=0)[:target_samples]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_path), audio, audio_cfg.sample_rate, subtype="PCM_16")
    rms = [round(float(np.sqrt(np.mean(audio[:, ch] ** 2))), 5) for ch in range(audio.shape[1])]
    print(f"Saved {out_path} ({len(audio) / audio_cfg.sample_rate:.2f} s, {audio.shape[1]} ch) | per-ch RMS={rms}")
    return 0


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

    p_tap = sub.add_parser("tap-test", help="Live per-channel RMS meters (ch 1..4) to identify physical mic holes")
    p_tap.add_argument("--seconds", type=float, default=None, help="Optional auto-stop duration in seconds")

    p_live = sub.add_parser("live-doa", help="Live GCC-PHAT azimuth + AudioCNN drone_prob monitor")
    p_live.add_argument("--no-classifier", action="store_true", help="Disable AudioCNN and run GCC-PHAT DOA only")
    p_live.add_argument("--seconds", type=float, default=None, help="Optional auto-stop duration in seconds")
    p_live.add_argument("--min-rms", type=float, default=0.008, help="Ignore quiet background noise below this RMS (default 0.008)")

    p_rec = sub.add_parser("record", help="Record a 6-ch 16 kHz raw WAV from ReSpeaker")
    p_rec.add_argument("--out", type=Path, required=True, help="Output WAV path (e.g. runs/audio_cal/angle_0deg.wav)")
    p_rec.add_argument("--seconds", type=float, default=5.0, help="Recording duration in seconds (default 5.0)")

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
    if args.cmd == "tap-test":
        return run_tap_test(bundle, seconds=args.seconds)
    if args.cmd == "live-doa":
        return run_live_doa(bundle, with_classifier=not args.no_classifier, seconds=args.seconds, min_rms=args.min_rms)
    if args.cmd == "record":
        return run_record(bundle, out_path=args.out, seconds=args.seconds)
    res = evaluate_wav(args.wav, audio_cfg, truth_azimuth_deg=args.truth_azimuth)
    for k, v in res.items():
        print(f"{k}: {v}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
