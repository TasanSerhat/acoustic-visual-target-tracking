#!/usr/bin/env python3
"""Physical device verification script (Technical Design v1.4.3 Section 6).

Checks:
  1) ReSpeaker Mic Array v2.0: verifies explicit audio_device_id in configs/system.yaml,
     warns if default/camera mic is selected, confirms 6-ch 16 kHz input & raw ch 1-4.
  2) A4Tech PK-925H UVC webcam: checks /dev/v4l/by-id, MJPEG 1080p/30 open, and
     v4l2-ctl --list-formats-ext / --list-ctrls if installed.
  3) Waveshare Bus Servo Adapter (A) + 2x ST3215: opens USB-serial port and pings
     pan_id and tilt_id individually on the bus (never pings Adapter as an MCU).

Run on native Windows 11 or Ubuntu 24.04 with hardware attached:
  python scripts/check_devices.py --config configs/system.yaml
"""

import argparse
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.audio.capture import resolve_audio_device_id
from src.control.waveshare_servo import WavesharePanTilt
from src.main import DEFAULT_SYSTEM_CONFIG, load_system_bundle
from src.vision.camera import select_camera_backend


def check_audio(bundle: dict) -> bool:
    print("\n=== 1. Audio (Seeed ReSpeaker Mic Array v2.0) ===")
    try:
        import numpy as np
        import sounddevice as sd
    except ImportError as error:
        print(f"FAIL: sounddevice unavailable: {error}")
        return False
    hostapis = sd.query_hostapis()
    devices = sd.query_devices()
    print("Available input devices:")
    for idx, dev in enumerate(devices):
        if dev["max_input_channels"] > 0:
            api_name = hostapis[dev["hostapi"]]["name"] if dev["hostapi"] < len(hostapis) else "unknown"
            print(
                f"  [{idx}] {dev['name']} | api={api_name} | "
                f"in={dev['max_input_channels']}, default_sr={dev['default_samplerate']}"
            )
    dev_id = bundle["audio_device_id"]
    if dev_id is None:
        print("FAIL: configs/system.yaml has audio.audio_device_id: null.")
        print("      Select the ReSpeaker index explicitly (on Windows prefer WASAPI/WDM-KS with in=6); never use default/webcam mic.")
        return False
    try:
        resolved_id = resolve_audio_device_id(dev_id, min_channels=bundle["audio_total_channels"])
        info = sd.query_devices(resolved_id, kind="input")
    except Exception as error:
        print(f"FAIL: audio_device_id={dev_id!r} cannot be resolved as 6-ch input: {error}")
        return False
    name = str(info["name"])
    api_name = hostapis[info["hostapi"]]["name"] if info["hostapi"] < len(hostapis) else "unknown"
    print(f"Selected device: [{resolved_id}] {name} | api={api_name} (max_in={info['max_input_channels']})")
    if "a4tech" in name.lower() or "webcam" in name.lower() or "pk-925" in name.lower():
        print("FAIL: Selected audio device appears to be the webcam microphone, not ReSpeaker!")
        return False
    if info["max_input_channels"] < 6:
        print(f"FAIL: Expected 6-channel raw ReSpeaker firmware; device reports {info['max_input_channels']} channels.")
        return False
    sr = bundle["audio"].sample_rate
    try:
        with sd.InputStream(device=resolved_id, channels=6, samplerate=sr, dtype="float32", blocksize=1024) as stream:
            block, overflow = stream.read(1024)
        rms = [float((block[:, ch] ** 2).mean() ** 0.5) for ch in range(6)]
        raw_chs = list(bundle["audio"].channel_indices)
        # Verify raw channels 1-4 are not identical cloned mono copies (common OS driver pitfall).
        identical_pairs = []
        for i in range(len(raw_chs)):
            for j in range(i + 1, len(raw_chs)):
                if np.allclose(block[:, raw_chs[i]], block[:, raw_chs[j]], atol=1e-6):
                    identical_pairs.append((raw_chs[i], raw_chs[j]))
        print(f"PASS: 6ch @ {sr} Hz stream opened (overflow={overflow}); per-channel RMS={[round(v, 5) for v in rms]}")
        print(f"      Configured raw mic channels: {raw_chs} (verify channel map physically)")
        if identical_pairs:
            print(
                f"FAIL: Raw microphone channels {identical_pairs} are bit-identical (OS driver may be cloning mono/stereo!). "
                "Disable Windows Audio Enhancements / verify 6_channels_firmware.bin."
            )
            return False
        return True
    except Exception as error:
        print(f"FAIL: Could not read 6ch @ {sr} Hz from ReSpeaker: {error}")
        return False


def check_camera(bundle: dict) -> bool:
    print("\n=== 2. Camera (A4Tech PK-925H UVC / MJPEG) ===")
    v4l_by_id = Path("/dev/v4l/by-id")
    if v4l_by_id.is_dir():
        links = sorted(p.name for p in v4l_by_id.iterdir())
        print(f"/dev/v4l/by-id entries: {links or 'none'}")
    cam_cfg = bundle["camera"]
    dev = cam_cfg.get("device", 0)
    if isinstance(dev, str) and dev.isdigit():
        dev = int(dev)
    if shutil.which("v4l2-ctl") and isinstance(dev, str) and Path(dev).exists():
        for flag in ("--list-formats-ext", "--list-ctrls"):
            res = subprocess.run(["v4l2-ctl", "-d", dev, flag], capture_output=True, text=True)
            print(f"v4l2-ctl {flag} (exit {res.returncode}):")
            print("\n".join(res.stdout.splitlines()[:25]))
    try:
        import cv2
        backend = select_camera_backend()
        cap = cv2.VideoCapture(dev, backend)
        if not cap.isOpened() and backend != cv2.CAP_ANY:
            cap.release()
            cap = cv2.VideoCapture(dev, cv2.CAP_ANY)
        if not cap.isOpened():
            print(f"FAIL: Could not open camera {dev!r} (backend={backend})")
            return False
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*str(cam_cfg.get("fourcc", "MJPG"))))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, int(cam_cfg.get("width", 1920)))
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(cam_cfg.get("height", 1080)))
        cap.set(cv2.CAP_PROP_FPS, float(cam_cfg.get("fps", 30.0)))
        ok, frame = cap.read()
        actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        actual_fps = float(cap.get(cv2.CAP_PROP_FPS))
        cap.release()
        if not ok or frame is None:
            print(f"FAIL: Camera {dev!r} opened but failed to grab a frame.")
            return False
        print(f"PASS: Grabbed frame {frame.shape[1]}x{frame.shape[0]} (driver reported {actual_w}x{actual_h} @ {actual_fps:.1f} FPS)")
        return True
    except Exception as error:
        print(f"FAIL: Camera check error: {error}")
        return False


def check_servos(bundle: dict) -> bool:
    print("\n=== 3. Servos (Bus Servo Adapter (A) + 2x Waveshare ST3215) ===")
    serial_by_id = Path("/dev/serial/by-id")
    if serial_by_id.is_dir():
        links = sorted(p.name for p in serial_by_id.iterdir())
        print(f"/dev/serial/by-id entries: {links or 'none'}")
    try:
        from serial.tools import list_ports
        ports = [f"{p.device} ({p.description})" for p in list_ports.comports()]
        print(f"Detected serial ports: {ports or 'none'}")
    except ImportError:
        pass
    servo_cfg = bundle["servo"]
    print(f"Port: {servo_cfg.port} @ {servo_cfg.baudrate} baud | pan_id={servo_cfg.pan_id}, tilt_id={servo_cfg.tilt_id}")
    print("Note: Adapter (A) is a CH343 USB-serial bridge; checking individual ST3215 servo IDs on the bus.")
    adapter = WavesharePanTilt(servo_cfg, bundle["control"])
    try:
        adapter.open()
        pings = adapter.ping()
        print(f"Servo ping results: {pings}")
        if not all(pings.values()):
            print("FAIL: One or both ST3215 IDs did not respond. Verify 12V supply, cutoff switch, wiring, and unique IDs.")
            return False
        state = adapter.read_state()
        print(f"PASS: Pan={state.pan.angle_deg:.2f} deg (V={state.pan.voltage_V}V, T={state.pan.temp_C}C, I={state.pan.current_mA}mA, st={state.pan.status})")
        print(f"      Tilt={state.tilt.angle_deg:.2f} deg (V={state.tilt.voltage_V}V, T={state.tilt.temp_C}C, I={state.tilt.current_mA}mA, st={state.tilt.status})")
        return True
    except Exception as error:
        print(f"FAIL: Serial bus check error: {error}")
        return False
    finally:
        adapter.close()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_SYSTEM_CONFIG)
    parser.add_argument("--only", choices=["all", "audio", "camera", "servos"], default="all")
    args = parser.parse_args()
    bundle = load_system_bundle(args.config)
    results = {}
    if args.only in ("all", "audio"):
        results["audio"] = check_audio(bundle)
    if args.only in ("all", "camera"):
        results["camera"] = check_camera(bundle)
    if args.only in ("all", "servos"):
        results["servos"] = check_servos(bundle)
    print("\n=== Summary ===")
    for k, ok in results.items():
        print(f"  {k}: {'PASS' if ok else 'FAIL'}")
    return 0 if all(results.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
