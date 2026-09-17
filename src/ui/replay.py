"""Read-only M4 replay with OpenCV; schematic observations are never camera video.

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
from .display import ensure_display


def replay_ticks(directory: Path, trial_id: str | None = None):
    """Stream one recorded trial; bounded memory, no inference or control calls."""
    selected = trial_id
    start = acquired = None
    last = None
    size = input_size = None
    input_id = displayed_id = None
    found = False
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
            elif kind == "input":
                input_size = row["frame_size"]
                input_id = (row.get("observation") or {}).get("frame_id")
            elif kind == "tick":
                if start is None:
                    raise ValueError("Replay tick has no trial_start")
                if row["snapshot"]["state"] == "TRACK" and acquired is None:
                    acquired = row["t"] - start
                target_id = (row["snapshot"].get("target") or {}).get("frame_id")
                if target_id is not None and target_id == input_id:
                    size = input_size
                elif target_id != displayed_id:
                    size = None
                displayed_id = target_id
                last = {"snapshot": row["snapshot"], "trial_id": selected, "frame_size": size,
                        "elapsed": row["t"] - start, "acquired": acquired,
                        "travel": row["cumulative_pan_travel_deg"], "outcome": "in progress"}
                yield last
            elif kind == "trial_end" and last is not None:
                yield {**last, "outcome": row["outcome"], "exit_stop": row["exit_stop_confirmed"]}
                return
    if not found or last is None:
        raise ValueError(f"No recorded ticks for trial {selected!r}")
    yield {**last, "outcome": "INCOMPLETE RECORDING"}


def number(value, suffix=""):
    return f"{value:.2f}{suffix}" if finite(value) else "unavailable"


def render_snapshot(snapshot, *, trial_id, label, frame_size=None, elapsed=None,
                    acquired=None, travel=None, outcome="in progress", exit_stop=None,
                    observation_max_age=0.3, frame=None, frame_id=None):
    """Pure view boundary for a SystemSnapshot and optional matching BGR frame.

    Future live callers can supply the same snapshot and actual processed frame.
    An overlay requires matching ID, dimensions, freshness and valid observation.
    The view never fabricates measurements or sends commands to an adapter.
    """
    s = asdict(snapshot) if is_dataclass(snapshot) else snapshot
    if frame is not None and (not isinstance(frame, np.ndarray) or frame.dtype != np.uint8
                              or frame.ndim != 3 or frame.shape[2] != 3 or not frame.size):
        raise ValueError("Display frame must be nonempty BGR uint8")
    canvas = np.full((720, 1120, 3), (25, 28, 33), dtype=np.uint8)
    white, muted, accent = (230, 232, 235), (160, 172, 185), (100, 215, 150)

    def text(message, x, y, color=white, scale=0.53):
        # HighGUI's built-in font is ASCII; truncate labels within this fixed view.
        message = str(message).encode("ascii", "replace").decode()
        cv2.putText(canvas, message[:105], (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)

    text("ACOUSTIC / VISUAL TRACKING  |  RECORDED REPLAY", 24, 32, accent, 0.7)
    text(label, 24, 59, (90, 190, 255))
    text(f"Trial: {trial_id}", 24, 84)
    left, top, width, height = 24, 126, 560, 350
    cv2.rectangle(canvas, (left, top), (left + width, top + height), (53, 59, 68), -1)
    target = s.get("target") or {}
    age = s.get("observation_age")
    fresh = finite(age) and 0 <= age <= observation_max_age + 1e-9
    same_frame = (frame is None or (frame_id == target.get("frame_id")
                                   and frame_size is not None
                                   and tuple(frame_size) == (frame.shape[1], frame.shape[0])))
    if frame is not None:
        # Preserve aspect ratio for real frames and their observation coordinates.
        ratio = min(width / frame.shape[1], height / frame.shape[0])
        width, height = round(frame.shape[1] * ratio), round(frame.shape[0] * ratio)
        canvas[top:top + height, left:left + width] = cv2.resize(frame, (width, height))
    text("MATCHED FRAME" if frame is not None and same_frame else
         "FRAME / NO MATCHED OVERLAY" if frame is not None else "OBSERVATION SCHEMATIC / NO CAMERA VIDEO", left, 111, muted)
    cv2.drawMarker(canvas, (left + width // 2, top + height // 2), muted, cv2.MARKER_CROSS, 16, 1)
    box = target.get("bbox")
    good_size = (isinstance(frame_size, (list, tuple)) and len(frame_size) == 2
                 and all(finite(v) and v > 0 for v in frame_size))
    if (target.get("valid") and fresh and same_frame and good_size
            and isinstance(box, (list, tuple)) and len(box) == 4 and all(finite(v) for v in box)
            and 0 <= box[0] < box[2] <= frame_size[0] and 0 <= box[1] < box[3] <= frame_size[1]):
        x1, y1, x2, y2 = [round(v * scale) for v, scale in zip(box, (width / frame_size[0], height / frame_size[1]) * 2)]
        cv2.rectangle(canvas, (left + x1, top + y1), (left + x2, top + y2), accent, 2)
    text(f"Frame {target.get('frame_id')} | age {number(age, ' s')} | "
         f"{'fresh' if fresh else 'STALE / unavailable'}", left, 500, muted)

    cue, joints, command, plan = (s.get(k) or {} for k in ("accepted_cue", "joints", "command", "search_plan"))
    sector = plan.get("sector")
    sector_text = " to ".join(number(v) for v in sector) if sector else "unavailable"
    cue_age = s["t"] - cue["t"] if finite(cue.get("t")) else None
    lines = [f"Strategy: {s.get('search_strategy')}", f"State: {s.get('state')}",
             f"Reason: {s.get('reason')}",
             f"Locked ID: {s.get('locked_target_id')}  input valid: {target.get('valid', False)}",
             f"Elapsed: {number(elapsed, ' s')}  acquired: {number(acquired, ' s')}",
             f"Accepted DOA: {number(cue.get('azimuth_deg'), ' deg')}",
             f"Cue quality: {number(cue.get('quality'))} (diagnostic)",
             f"Supplied uncertainty: {number(cue.get('uncertainty_deg'), ' deg')}",
             f"Accepted cue age: {number(cue_age, ' s')} / latched plan",
             f"Sector: {sector_text} deg ({plan.get('kind', 'none')})",
             f"Half width: {number(plan.get('half_width_deg'), ' deg')}  step: {s.get('search_step')}",
             f"Feedback pan/tilt: {number(joints.get('pan_deg'))} / {number(joints.get('tilt_deg'))}",
             f"Command pan/tilt: {number(command.get('pan_deg'))} / {number(command.get('tilt_deg'))}",
             f"Feedback connected: {joints.get('connected', 'unavailable')}",
             f"Pan travel: {number(travel, ' deg')}",
             f"Stop confirmed: {s.get('stop_confirmed')}  exit: {exit_stop}",
             f"Recorded outcome: {outcome}"]
    for index, line in enumerate(lines):
        text(line, 608, 122 + index * 24, accent if index == 1 else white, 0.49)
    text("Events in this recorded tick:", 24, 545, muted)
    for index, event in enumerate(s.get("events", ())[-5:]):
        text(event, 24, 568 + index * 21, scale=0.48)
    text("SPACE play/pause   R restart replay   Q quit  |  Monitoring only; no motor commands", 24, 702, muted)
    return canvas


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--trial", help="Recorded trial ID; default is the first trial")
    parser.add_argument("--render", type=Path, help="Save last view as a NEW PNG instead of opening a window")
    parser.add_argument("--play", action="store_true", help="Start playback immediately")
    parser.add_argument("--max-frames", type=int, help="Exit interactive playback after N displayed updates")
    args = parser.parse_args()
    ticks = None
    opened = False
    try:
        meta = json.loads((args.run / "run.json").read_text())
        label = f"{meta['data_kind'].upper()} | {meta['phase']} | run {meta['status']} | uncertainty: {meta['protocol']['uncertainty_source']}"
        if args.max_frames is not None and args.max_frames < 1:
            raise ValueError("max-frames must be positive")
        if args.render and (args.render.suffix.lower() != ".png" or args.render.exists()):
            raise ValueError("--render requires a new .png file")
        ticks = replay_ticks(args.run, args.trial)
        item = next(ticks)
        def render():
            return render_snapshot(**item, label=label,
                                   observation_max_age=meta["protocol"]["integration"]["observation_max_age"])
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
        window = "Capstone recorded replay"
        cv2.namedWindow(window, cv2.WINDOW_NORMAL)
        opened = True
        playing, end, shown = args.play, False, 0
        delay = max(1, round(1000 / meta["protocol"]["control"]["control_hz"]))
        while True:
            cv2.imshow(window, render())
            shown += 1
            key = cv2.waitKey(delay if playing else 50) & 0xFF
            if (key in (ord("q"), 27) or cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1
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
            cv2.destroyWindow(window)


if __name__ == "__main__":
    raise SystemExit(main())
