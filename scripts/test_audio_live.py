#!/usr/bin/env python3
"""Manual test tool for DroneAudioCNN: test any audio file or live microphone in the terminal.

Examples:
  # 1) Test a WAV/FLAC/OGG file (auto-resampled to 16 kHz):
  python scripts/test_audio_live.py --file data/raw/audio/svanstrom/Data/Audio/DRONE_027.wav

  # 2) Test live microphone (laptop mic or ReSpeaker):
  python scripts/test_audio_live.py --list-devices
  python scripts/test_audio_live.py --mic
  python scripts/test_audio_live.py --mic --device 2 --channels 6 --channel 1
"""

import argparse
from collections import deque
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.train_audio import load_mono_wav, slice_windows
from src.audio.capture import resolve_audio_device_id
from src.audio.classifier import AudioClassifier


def _bar(prob: float, width: int = 24) -> str:
    filled = int(round(max(0.0, min(1.0, prob)) * width))
    return "[" + "#" * filled + "-" * (width - filled) + "]"


def run_file_test(
    file_path: Path,
    clf: AudioClassifier,
    *,
    channel: int = 0,
    hop_seconds: float = 0.25,
) -> int:
    path = file_path.expanduser().resolve()
    if not path.is_file():
        print(f"Error: file not found: {path}", file=sys.stderr)
        return 1

    sig = load_mono_wav(path, clf.sample_rate, channel=channel)
    hop_samples = max(1, int(round(hop_seconds * clf.sample_rate)))
    windows = slice_windows(sig, clf.window_samples, hop_samples)
    clf.reset()

    print(f"File: {path.name} ({len(sig) / clf.sample_rate:.2f} s @ {clf.sample_rate} Hz, {len(windows)} windows)")
    print(f"Model: {clf.device} | threshold={clf.threshold:.2f} | smoothing={clf.smoothing_windows} windows\n")

    drone_hits = 0
    max_prob = 0.0
    for idx, win in enumerate(windows):
        t0 = idx * hop_seconds
        t1 = t0 + clf.window_samples / clf.sample_rate
        rms = float(np.sqrt(np.mean(win ** 2)))
        res = clf.predict_window(win, t_start=t0, t_end=t1)
        drone_hits += int(res.is_drone)
        max_prob = max(max_prob, res.drone_prob)
        tag = ">>> DRONE <<<" if res.is_drone else "ambient      "
        print(
            f"{t0:5.2f}s-{t1:5.2f}s | {_bar(res.drone_prob)} "
            f"smooth={res.drone_prob:.3f} (raw={res.raw_prob:.3f}) | rms={rms:.4f} | {tag}"
        )

    ratio = 100.0 * drone_hits / max(len(windows), 1)
    verdict = "DRONE DETECTED" if drone_hits > 0 else "NO DRONE"
    print(f"\nSummary: {verdict} | positive windows: {drone_hits}/{len(windows)} ({ratio:.1f}%) | max_prob={max_prob:.3f}")
    return 0


def run_mic_test(
    clf: AudioClassifier,
    *,
    device: int | str | None = None,
    channels: int = 1,
    channel: int = 0,
    hop_seconds: float = 0.25,
) -> int:
    try:
        import sounddevice as sd
    except ImportError:
        print("Error: sounddevice is not installed in this Python environment.", file=sys.stderr)
        return 1

    devices = sd.query_devices()
    input_devs = [d for d in devices if d.get("max_input_channels", 0) > 0]
    if not input_devs:
        print(
            "Error: No microphone input devices visible to sounddevice.\n"
            "Tip (WSL2): Windows laptop mics may not appear in WSL2 unless WSLg PulseAudio is active.\n"
            "You can record a short WAV in Windows (e.g. Sound Recorder / phone) and run:\n"
            "  python scripts/test_audio_live.py --file /mnt/c/Users/<user>/.../kayit.wav",
            file=sys.stderr,
        )
        return 1

    if channel < 0 or channel >= channels:
        print(f"Error: --channel ({channel}) must be in [0, {channels - 1}]", file=sys.stderr)
        return 1

    hop_samples = max(1, int(round(hop_seconds * clf.sample_rate)))
    ring: deque[float] = deque(maxlen=clf.window_samples)
    pending = 0
    started = time.monotonic()
    clf.reset()

    def callback(indata, frames, _time_info, status) -> None:
        nonlocal pending
        if status:
            print(f"[audio status: {status}]", file=sys.stderr)
        mono = indata[:, channel].astype(np.float32)
        ring.extend(mono.tolist())
        pending += frames

    print(
        f"Listening on microphone (device={device or 'default'}, sr={clf.sample_rate} Hz, "
        f"ch={channel}/{channels}, threshold={clf.threshold:.2f}). Press Ctrl+C to stop.\n"
    )
    try:
        with sd.InputStream(
            samplerate=clf.sample_rate,
            channels=channels,
            dtype="float32",
            blocksize=hop_samples,
            device=device,
            callback=callback,
        ):
            while True:
                if len(ring) >= clf.window_samples and pending >= hop_samples:
                    pending = 0
                    win = np.asarray(ring, dtype=np.float32)
                    t_now = time.monotonic() - started
                    t_start = max(0.0, t_now - clf.window_samples / clf.sample_rate)
                    rms = float(np.sqrt(np.mean(win ** 2)))
                    res = clf.predict_window(win, t_start=t_start, t_end=t_now + 1e-3)
                    tag = ">>> DRONE <<<" if res.is_drone else "ambient      "
                    print(
                        f"\r{t_now:6.1f}s | {_bar(res.drone_prob)} "
                        f"smooth={res.drone_prob:.3f} (raw={res.raw_prob:.3f}) | rms={rms:.4f} | {tag}",
                        end="",
                        flush=True,
                    )
                time.sleep(0.02)
    except KeyboardInterrupt:
        print("\nStopped.")
        return 0
    except Exception as error:
        print(f"\nError opening microphone: {error}", file=sys.stderr)
        return 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=ROOT / "models/audio_cnn.pt")
    parser.add_argument("--threshold", type=float, default=0.70)
    parser.add_argument("--smoothing", type=int, default=3, help="Moving-average window count (default 3)")
    parser.add_argument("--hop", type=float, default=0.25, help="Evaluation hop in seconds (default 0.25)")
    parser.add_argument("--compute-device", default="cpu", help="cpu (0.8 ms, recommended) or cuda:0")
    parser.add_argument("--list-devices", action="store_true", help="List available sounddevice audio devices")
    parser.add_argument("--file", type=Path, help="Run inference on a local WAV/FLAC/OGG file")
    parser.add_argument("--mic", action="store_true", help="Run live inference on a microphone stream")
    parser.add_argument("--device", help="Input audio device index or name for --mic")
    parser.add_argument("--channels", type=int, default=1, help="Input channel count for --mic (6 for ReSpeaker raw)")
    parser.add_argument("--channel", type=int, default=0, help="Mono channel index to inspect (1 for ReSpeaker mic 1)")
    args = parser.parse_args()

    if args.list_devices:
        import sounddevice as sd
        print(sd.query_devices())
        return 0

    if not args.file and not args.mic:
        parser.error("Specify either --file <audio.wav>, --mic, or --list-devices")

    clf = AudioClassifier(
        args.weights,
        threshold=args.threshold,
        smoothing_windows=args.smoothing,
        device=args.compute_device,
    )
    if args.file:
        return run_file_test(args.file, clf, channel=args.channel, hop_seconds=args.hop)

    mic_dev: int | str | None = args.device
    if isinstance(mic_dev, str):
        mic_dev = resolve_audio_device_id(mic_dev, min_channels=args.channels)
    return run_mic_test(clf, device=mic_dev, channels=args.channels, channel=args.channel, hop_seconds=args.hop)


if __name__ == "__main__":
    raise SystemExit(main())
