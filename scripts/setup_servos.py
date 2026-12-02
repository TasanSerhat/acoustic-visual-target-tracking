#!/usr/bin/env python3
"""Waveshare ST3215 bring-up, single-servo ID check, zero-tick read, and power-acceptance logger (v1.4.3).

SAFETY NOTICE (Technical Design v1.4.3 Section 4):
  - Keep one hand on the physical 12 V servo power cutoff switch during all tests.
  - Waveshare Bus Servo Adapter (A) is NOT an active 5 A current limiter and has NO
    independent USB-disconnect stop watchdog.
  - Monitor total supply current on an external current-metered 12 V bench supply in
    addition to per-servo telemetry logged by this script.
"""

import argparse
import csv
from pathlib import Path
import sys
from time import monotonic, sleep

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.control.centering import check_servo_safety
from src.control.pantilt import PanTiltTarget
from src.control.waveshare_servo import (
    ADDR_ID,
    INST_WRITE,
    WavesharePanTilt,
    build_packet,
)
from src.main import DEFAULT_SYSTEM_CONFIG, load_system_bundle


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_SYSTEM_CONFIG)
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("scan", help="Scan servo IDs 1..10 individually on the bus")
    p_id = sub.add_parser("set-id", help="Change a SINGLE connected servo's ID (connect ONLY ONE servo!)")
    p_id.add_argument("--current-id", type=int, required=True)
    p_id.add_argument("--new-id", type=int, required=True)
    sub.add_parser("read-zeros", help="Read current pan & tilt raw positions/angles for calibration.yaml")
    p_acc = sub.add_parser("acceptance-test", help="Low-speed pan/tilt sweep logging current/voltage/temp CSV")
    p_acc.add_argument("--pan-deg", type=float, default=15.0, help="Small safe test excursion (deg)")
    p_acc.add_argument("--tilt-deg", type=float, default=10.0, help="Small safe test excursion (deg)")
    p_acc.add_argument("--speed", type=float, default=10.0, help="Low initial test speed (deg/s)")
    p_acc.add_argument("--output", type=Path, required=True, help="New CSV path for telemetry log")
    args = parser.parse_args()

    bundle = load_system_bundle(args.config)
    adapter = WavesharePanTilt(bundle["servo"], bundle["control"])
    try:
        adapter.open()
        if args.cmd == "scan":
            found = [sid for sid in range(1, 11) if adapter.ping_servo(sid)]
            print(f"Responding ST3215 IDs (1..10): {found}")
            return 0
        if args.cmd == "set-id":
            print(f"Changing single connected servo ID {args.current_id} -> {args.new_id}...")
            pkt = build_packet(args.current_id, INST_WRITE, bytes([ADDR_ID, args.new_id & 0xFF]))
            adapter._transact(pkt, args.current_id, 0)
            ok = adapter.ping_servo(args.new_id)
            print(f"Ping new ID {args.new_id}: {'OK' if ok else 'FAIL'}")
            return 0 if ok else 1
        if args.cmd == "read-zeros":
            state = adapter.read_state()
            print(f"Connected={state.connected}")
            print(f"Pan  (ID {bundle['servo'].pan_id}): {state.pan}")
            print(f"Tilt (ID {bundle['servo'].tilt_id}): {state.tilt}")
            return 0
        if args.cmd == "acceptance-test":
            if args.output.exists():
                raise FileExistsError(f"Output already exists: {args.output}")
            waypoints = [
                (0.0, 0.0), (args.pan_deg, 0.0), (-args.pan_deg, 0.0), (0.0, 0.0),
                (0.0, args.tilt_deg), (0.0, -args.tilt_deg), (0.0, 0.0),
                (args.pan_deg, args.tilt_deg), (0.0, 0.0),
            ]
            args.output.parent.mkdir(parents=True, exist_ok=True)
            with args.output.open("x", newline="") as stream:
                fields = (
                    "t", "cmd_pan", "cmd_tilt",
                    "pan_deg", "pan_current_mA", "pan_voltage_V", "pan_temp_C", "pan_load_pct", "pan_status",
                    "tilt_deg", "tilt_current_mA", "tilt_voltage_V", "tilt_temp_C", "tilt_load_pct", "tilt_status",
                    "warnings",
                )
                writer = csv.DictWriter(stream, fieldnames=fields)
                writer.writeheader()
                for pan_goal, tilt_goal in waypoints:
                    print(f"Moving slowly to pan={pan_goal:+.1f}, tilt={tilt_goal:+.1f} deg @ {args.speed} deg/s")
                    t0 = monotonic()
                    adapter.set_angles(PanTiltTarget(t0, pan_goal, tilt_goal, "slew", args.speed, args.speed))
                    for _ in range(20):
                        sleep(0.1)
                        st = adapter.read_state()
                        warns = check_servo_safety(st, bundle["control"])
                        writer.writerow({
                            "t": st.t, "cmd_pan": pan_goal, "cmd_tilt": tilt_goal,
                            "pan_deg": st.pan.angle_deg, "pan_current_mA": st.pan.current_mA,
                            "pan_voltage_V": st.pan.voltage_V, "pan_temp_C": st.pan.temp_C,
                            "pan_load_pct": st.pan.load_pct, "pan_status": st.pan.status,
                            "tilt_deg": st.tilt.angle_deg, "tilt_current_mA": st.tilt.current_mA,
                            "tilt_voltage_V": st.tilt.voltage_V, "tilt_temp_C": st.tilt.temp_C,
                            "tilt_load_pct": st.tilt.load_pct, "tilt_status": st.tilt.status,
                            "warnings": ";".join(warns),
                        })
                        if warns:
                            print(f"SAFETY WARNING ({warns}) — stopping immediately!")
                            adapter.stop(monotonic())
                            return 1
            print(f"Acceptance telemetry saved to {args.output.resolve()}")
            return 0
    finally:
        try:
            adapter.stop(monotonic())
        except Exception:
            pass
        adapter.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
