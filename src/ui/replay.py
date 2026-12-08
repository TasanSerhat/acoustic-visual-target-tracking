"""Read-only Mode A/B replay and reusable OpenCV snapshot renderer (v1.4.3).

SPACE play/pause, R restart the selected trial, Q/Escape quit. Playback starts
paused. --render writes its last view without needing a graphical display.
"""

import argparse
from dataclasses import asdict, is_dataclass
import json
from pathlib import Path

import cv2
import numpy as np

from src.control.config import finite
from .display import ensure_display, safe_destroy_window, window_visible


def replay_ticks(directory: Path, trial_id: str | None = None):
    """Stream one recorded trial; bounded memory, no inference or control calls."""
    selected = trial_id
    start = acquired = None
    last = None
    frame_size = None
    found = False
    meta = json.loads((Path(directory) / "run.json").read_text())
    sim = meta.get("protocol", {}).get("sources", {}).get("simulation")
    if isinstance(sim, dict) and "width" in sim and "height" in sim:
        frame_size = (sim["width"], sim["height"])
    with (Path(directory) / "events.jsonl").open() as stream:
        for number, line in enumerate(stream, 1):
            try:
                row = json.loads(line)
            except ValueError as error:
                raise ValueError(f"events.jsonl line {number}: {error}") from error
            if selected is None and row.get("type") == "trial_start":
                selected = row["trial_id"]
            if row.get("trial_id") != selected:
                continue
            found = True
            kind = row["type"]
            if kind == "trial_start":
                start = row["t"]
            elif kind == "tick":
                if start is None:
                    raise ValueError("Replay tick has no trial_start")
                if row["snapshot"]["state"] == "TRACK" and acquired is None:
                    acquired = row["t"] - start
                last = {
                    "snapshot": row["snapshot"],
                    "trial_id": selected,
                    "frame_size": frame_size,
                    "elapsed": row["t"] - start,
                    "acquired": acquired,
                    "travel": row["cumulative_pan_travel_deg"],
                    "outcome": "in progress",
                }
                yield last
            elif kind == "trial_end" and last is not None:
                yield {**last, "outcome": row["outcome"], "exit_stop": row["exit_stop_confirmed"]}
                return
    if not found or last is None:
        raise ValueError(f"No recorded ticks for trial {selected!r}")
    yield {**last, "outcome": "INCOMPLETE RECORDING"}


def number(value, suffix: str = "") -> str:
    return f"{value:.2f}{suffix}" if finite(value) else "n/a"


def _axis_dict(joints: dict, axis: str) -> dict:
    value = joints.get(axis)
    if isinstance(value, dict):
        return value
    return {"angle_deg": joints.get(f"{axis}_deg")}


def render_snapshot(
    snapshot,
    *,
    trial_id: str,
    label: str,
    frame_size=None,
    elapsed=None,
    acquired=None,
    travel=None,
    outcome: str = "in progress",
    exit_stop=None,
    frame_stale_timeout_s: float = 1.0,
    frame=None,
    frame_id=None,
    recent_events: tuple[str, ...] | None = None,
    record_error: str | None = None,
):
    """Pure OpenCV view for a SystemSnapshot and optional matching BGR frame (v1.4.3).

    Never mutates input frames, never fabricates stale target boxes, and never
    writes servo commands.
    """
    s = asdict(snapshot) if is_dataclass(snapshot) else snapshot
    if frame is not None and (not isinstance(frame, np.ndarray) or frame.dtype != np.uint8
                              or frame.ndim != 3 or frame.shape[2] != 3 or not frame.size):
        raise ValueError("Display frame must be nonempty BGR uint8")
    canvas = np.full((760, 1200, 3), (24, 27, 32), dtype=np.uint8)
    white, muted, accent, warn = (232, 235, 238), (158, 170, 184), (95, 215, 145), (80, 165, 255)

    def text(message, x, y, color=white, scale=0.50):
        message = str(message).encode("ascii", "replace").decode()
        cv2.putText(canvas, message[:110], (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)

    rec_tag = "  [REC]" if s.get("record_state") else ""
    text(f"DRONE ACOUSTIC-VISUAL TRACKING (v1.4.3){rec_tag}", 24, 30, accent, 0.68)
    text(label, 24, 56, warn, 0.50)
    text(f"Run/Trial: {trial_id}", 24, 80, white, 0.50)

    left, top, width, height = 24, 118, 600, 360
    cv2.rectangle(canvas, (left, top), (left + width, top + height), (50, 56, 65), -1)
    target = s.get("target") or {}
    age = s.get("observation_age")
    fresh = finite(age) and 0.0 <= age <= frame_stale_timeout_s + 1e-9
    same_frame = (frame is None or (frame_id == target.get("frame_id")
                                    and frame_size is not None
                                    and tuple(frame_size) == (frame.shape[1], frame.shape[0])))
    if frame is not None:
        ratio = min(width / frame.shape[1], height / frame.shape[0])
        width, height = round(frame.shape[1] * ratio), round(frame.shape[0] * ratio)
        canvas[top:top + height, left:left + width] = cv2.resize(frame, (width, height))
    text("LIVE / MATCHED FRAME" if frame is not None and same_frame else
         "FRAME / NO MATCHED OVERLAY" if frame is not None else "OBSERVATION SCHEMATIC (NO CAMERA VIDEO)",
         left, 106, muted, 0.46)
    cv2.drawMarker(canvas, (left + width // 2, top + height // 2), muted, cv2.MARKER_CROSS, 16, 1)
    box = target.get("bbox")
    good_size = (isinstance(frame_size, (list, tuple)) and len(frame_size) == 2
                 and all(finite(v) and v > 0 for v in frame_size))
    if (target.get("valid") and fresh and same_frame and good_size
            and isinstance(box, (list, tuple)) and len(box) == 4 and all(finite(v) for v in box)
            and 0 <= box[0] < box[2] <= frame_size[0] and 0 <= box[1] < box[3] <= frame_size[1]):
        x1, y1, x2, y2 = [round(v * sc) for v, sc in zip(box, (width / frame_size[0], height / frame_size[1]) * 2)]
        cv2.rectangle(canvas, (left + x1, top + y1), (left + x2, top + y2), accent, 2)
        tag = f"ID {target.get('target_id')} {number(target.get('confidence'))} brg={number(target.get('target_bearing_deg'), 'd')}"
        text(tag, left + x1, max(top + 16, top + y1 - 6), accent, 0.45)

    age_ms = age * 1000.0 if finite(age) else None
    text(f"Frame {target.get('frame_id')} | age {number(age_ms, ' ms')} | "
         f"cap {number(s.get('capture_fps'), ' FPS')} | inf {number(s.get('inference_fps'), ' FPS')} | "
         f"{'FRESH' if fresh else 'STALE/NONE'}", left, 504, muted, 0.46)

    cue = s.get("accepted_cue") or s.get("acoustic_cue") or {}
    joints = s.get("joints") or {}
    pan_ax = _axis_dict(joints, "pan")
    tilt_ax = _axis_dict(joints, "tilt")
    command = s.get("command") or {}
    plan = s.get("search_plan") or {}
    sector = plan.get("sector")
    sector_text = " to ".join(number(v) for v in sector) if sector else "n/a"

    lines = [
        f"Mode: {s.get('search_strategy')}   State: {s.get('state')}",
        f"Reason: {s.get('reason')}",
        f"Target ID: {s.get('locked_target_id')}  valid: {target.get('valid', False)}  brg: {number(target.get('target_bearing_deg'), ' deg')}",
        f"Elapsed: {number(elapsed, ' s')}  acquired: {number(acquired, ' s')}  cue_hit: {s.get('cue_hit')}",
        f"--- Audio (ReSpeaker 4 raw ch) ---",
        f"drone_prob: {number(cue.get('drone_prob'))}  azimuth: {number(cue.get('azimuth_deg'), ' deg')}  valid: {cue.get('valid')}",
        f"pairs: {cue.get('valid_pairs')}  rank: {cue.get('rank')}  cond: {number(cue.get('condition'))}  res: {number(cue.get('residual_samples'), ' smp')}",
        f"window: [{number(cue.get('t_start'))}, {number(cue.get('t_end'))}] s",
        f"--- Search ---",
        f"Sector: {sector_text} deg ({plan.get('kind', 'none')})  h={number(plan.get('half_width_deg'), ' deg')}  step={s.get('search_step')}",
        f"--- ST3215 Pan-Tilt (Adapter A) ---",
        f"Cmd pan/tilt: {number(command.get('pan_deg'))} / {number(command.get('tilt_deg'))} deg  bus: {joints.get('connected', 'n/a')}",
        f"Pan  enc={number(pan_ax.get('angle_deg'), 'd')}  I={number(pan_ax.get('current_mA'), 'mA')}  V={number(pan_ax.get('voltage_V'), 'V')}  T={number(pan_ax.get('temp_C'), 'C')} st={pan_ax.get('status')}",
        f"Tilt enc={number(tilt_ax.get('angle_deg'), 'd')}  I={number(tilt_ax.get('current_mA'), 'mA')}  V={number(tilt_ax.get('voltage_V'), 'V')}  T={number(tilt_ax.get('temp_C'), 'C')} st={tilt_ax.get('status')}",
        f"Pan travel: {number(travel, ' deg')}  stop_ok: {s.get('stop_confirmed')}  exit: {exit_stop}",
        f"Outcome: {outcome}",
    ]
    if record_error:
        lines.append(f"RECORD ERROR: {record_error}")
    for index, line in enumerate(lines):
        col = accent if index == 0 else warn if line.startswith("RECORD ERROR") else white
        text(line, 646, 118 + index * 24, col, 0.46)

    events = list(recent_events if recent_events is not None else s.get("events", ()))[-5:]
    text("Recent events (last 5):", 24, 545, muted, 0.48)
    for index, event in enumerate(events):
        text(event, 24, 570 + index * 23, warn if "warning" in str(event) or "fault" in str(event) else white, 0.46)
    text("SPACE start/stop(play/pause)   R record(restart)   N new trial   Q safe stop/quit  |  Emergency stop: physical 12V switch",
         24, 738, muted, 0.46)
    return canvas


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--trial", help="Recorded trial ID; default is the first trial")
    parser.add_argument("--render", type=Path, help="Save last view as a NEW PNG instead of opening a window")
    parser.add_argument("--play", action="store_true", help="Start playback immediately")
    parser.add_argument("--max-frames", type=int, help="Exit interactive playback after N displayed updates")
    args = parser.parse_args()
    ticks = None
    opened = False
    window = "Drone acoustic-visual tracking replay"
    try:
        meta = json.loads((args.run / "run.json").read_text())
        label = f"{meta['data_kind'].upper()} | {meta['phase']} | run {meta['status']}"
        if args.max_frames is not None and args.max_frames < 1:
            raise ValueError("max-frames must be positive")
        if args.render and (args.render.suffix.lower() != ".png" or args.render.exists()):
            raise ValueError("--render requires a new .png file")
        ticks = replay_ticks(args.run, args.trial)
        item = next(ticks)
        stale_s = meta["protocol"]["integration"].get("frame_stale_timeout_s", 1.0)

        def render():
            return render_snapshot(**item, label=label, frame_stale_timeout_s=stale_s)

        if args.render:
            for item in ticks:
                pass
            ok, encoded = cv2.imencode(".png", render())
            if not ok:
                raise OSError("OpenCV PNG encoding failed")
            with args.render.open("xb") as stream:
                stream.write(encoded.tobytes())
            print(args.render.resolve())
            return 0
        ensure_display()
        cv2.namedWindow(window, cv2.WINDOW_NORMAL)
        opened = True
        playing, end, shown = args.play, False, 0
        delay = max(1, round(1000 / meta["protocol"]["control"]["control_hz"]))
        while True:
            cv2.imshow(window, render())
            shown += 1
            key = cv2.waitKey(delay if playing else 50) & 0xFF
            if (key in (ord("q"), 27) or not window_visible(window)
                    or (args.max_frames and shown >= args.max_frames)):
                break
            if key == ord(" "):
                playing = not playing
            if key == ord("r"):
                ticks.close()
                ticks = replay_ticks(args.run, args.trial)
                item, end, playing = next(ticks), False, False
            elif playing and not end:
                try:
                    item = next(ticks)
                except StopIteration:
                    end, playing = True, False
        return 0
    except (OSError, ValueError, RuntimeError, KeyError, TypeError, StopIteration, cv2.error) as error:
        parser.exit(1, f"Replay error: {error}\n")
    finally:
        if ticks is not None:
            ticks.close()
        if opened:
            safe_destroy_window(window)


if __name__ == "__main__":
    raise SystemExit(main())
