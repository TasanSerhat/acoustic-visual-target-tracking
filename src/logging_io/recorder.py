"""Bounded-queue local session recorder matching Technical Design v1.4.3 Section 6.

Output layout under ignored runs/:
  runs/YYYY-MM-DD_run-NNN/
    metadata.json      # mode, model/data, config, firmware, camera, calibration
    telemetry.csv      # pan/tilt command & encoder + servo health, cue, target
    events.jsonl       # classifier, cue accept/reject, state, fallback, timeout
    video_frames.csv   # frame_id, time_source, t_frame, t_result, dropped_frames
    audio.wav          # optional 6-channel raw ReSpeaker 16 kHz stream
    video.avi          # optional local MJPEG video recording

Disk writes execute on a bounded background thread so storage I/O does not block
the 20 Hz control loop. Queue overflows or I/O errors are surfaced immediately
via `record_error` and `dropped_records` so they appear in the local UI.
"""

import csv
from dataclasses import asdict, is_dataclass
from datetime import date, datetime, timezone
import json
from math import isfinite
from pathlib import Path
from queue import Empty, Full, Queue
from threading import Event, Thread
import wave

import cv2
import numpy as np


TELEMETRY_FIELDS = (
    "t", "state", "reason", "search_strategy",
    "cmd_pan_deg", "cmd_tilt_deg", "cmd_mode",
    "pan_deg", "pan_current_mA", "pan_voltage_V", "pan_temp_C", "pan_load_pct", "pan_status", "pan_moving",
    "tilt_deg", "tilt_current_mA", "tilt_voltage_V", "tilt_temp_C", "tilt_load_pct", "tilt_status", "tilt_moving",
    "joints_connected",
    "cue_t_start", "cue_t_end", "drone_prob", "cue_azimuth_deg", "cue_valid_pairs",
    "cue_rank", "cue_condition", "cue_residual_samples", "cue_valid",
    "target_frame_id", "target_t_frame", "target_bearing_deg", "target_elevation_deg",
    "target_id", "target_confidence", "target_valid",
    "capture_fps", "inference_fps", "cue_hit", "in_fallback",
)

VIDEO_FRAME_FIELDS = (
    "frame_id", "time_source", "t_frame", "t_result",
    "dropped_frames", "capture_fps", "inference_fps",
)


def _clean(value):
    if is_dataclass(value):
        return _clean(asdict(value))
    if isinstance(value, dict):
        return {str(k): _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]
    if isinstance(value, float) and not isfinite(value):
        return None
    return value


def next_run_directory(base_dir: Path = Path("runs"), *, run_date: date | None = None) -> Path:
    """Allocate a fresh `YYYY-MM-DD_run-NNN` directory without overwriting existing runs."""
    base_dir = Path(base_dir)
    base_dir.mkdir(parents=True, exist_ok=True)
    day = (run_date or datetime.now().date()).isoformat()
    for index in range(1, 1000):
        candidate = base_dir / f"{day}_run-{index:03d}"
        if not candidate.exists():
            return candidate
    raise RuntimeError(f"Exceeded 999 runs for {day} under {base_dir}")


class SessionRecorder:
    """Async bounded-queue recorder for live sessions and hardware pilots."""

    def __init__(
        self,
        output_dir: Path,
        metadata: dict,
        *,
        record_audio: bool = False,
        audio_sample_rate: int = 16000,
        audio_channels: int = 6,
        record_video: bool = False,
        video_fps: float = 30.0,
        video_size: tuple[int, int] = (1920, 1080),
        queue_size: int = 512,
    ) -> None:
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=False)
        self.metadata = {
            **metadata,
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "output_dir": str(self.output_dir.resolve()),
            "status": "recording",
        }
        self._record_audio = bool(record_audio)
        self._audio_sr = int(audio_sample_rate)
        self._audio_ch = int(audio_channels)
        self._record_video = bool(record_video)
        self._video_fps = float(video_fps)
        self._video_size = (int(video_size[0]), int(video_size[1]))

        self._queue: Queue[tuple[str, object]] = Queue(maxsize=max(16, int(queue_size)))
        self._stop_event = Event()
        self._thread: Thread | None = None
        self.dropped_records = 0
        self.record_error: str | None = None
        self._closed = False

        self._telemetry_file = None
        self._telemetry_writer = None
        self._events_file = None
        self._frames_file = None
        self._frames_writer = None
        self._wav_file = None
        self._video_writer = None

    def _write_metadata(self) -> None:
        tmp = self.output_dir / "metadata.json.tmp"
        tmp.write_text(json.dumps(_clean(self.metadata), indent=2, allow_nan=False) + "\n")
        tmp.replace(self.output_dir / "metadata.json")

    def start(self) -> None:
        if self._thread is not None:
            return
        self._write_metadata()
        self._telemetry_file = (self.output_dir / "telemetry.csv").open("x", newline="")
        self._telemetry_writer = csv.DictWriter(self._telemetry_file, fieldnames=TELEMETRY_FIELDS)
        self._telemetry_writer.writeheader()
        self._events_file = (self.output_dir / "events.jsonl").open("x")
        self._frames_file = (self.output_dir / "video_frames.csv").open("x", newline="")
        self._frames_writer = csv.DictWriter(self._frames_file, fieldnames=VIDEO_FRAME_FIELDS)
        self._frames_writer.writeheader()
        if self._record_audio:
            self._wav_file = wave.open(str(self.output_dir / "audio.wav"), "wb")
            self._wav_file.setnchannels(self._audio_ch)
            self._wav_file.setsampwidth(2)  # int16 PCM for portable standard WAV
            self._wav_file.setframerate(self._audio_sr)
        if self._record_video:
            self._video_writer = cv2.VideoWriter(
                str(self.output_dir / "video.avi"),
                cv2.VideoWriter_fourcc(*"MJPG"),
                self._video_fps,
                self._video_size,
            )
            if not self._video_writer.isOpened():
                raise OSError("Could not open MJPG video.avi writer")
        self._stop_event.clear()
        self._thread = Thread(target=self._worker, name="session-recorder", daemon=True)
        self._thread.start()

    def _enqueue(self, kind: str, payload: object) -> bool:
        if self._closed:
            return False
        try:
            self._queue.put_nowait((kind, payload))
            return True
        except Full:
            self.dropped_records += 1
            self.record_error = f"Recorder queue overflow ({self.dropped_records} dropped)"
            return False

    def log_snapshot(self, snapshot) -> bool:
        joints = snapshot.joints
        cmd = snapshot.command
        cue = snapshot.acoustic_cue
        target = snapshot.target
        row = {
            "t": snapshot.t,
            "state": str(snapshot.state),
            "reason": snapshot.reason,
            "search_strategy": str(snapshot.search_strategy),
            "cmd_pan_deg": cmd.pan_deg if cmd else None,
            "cmd_tilt_deg": cmd.tilt_deg if cmd else None,
            "cmd_mode": cmd.mode if cmd else "stop",
            "pan_deg": joints.pan.angle_deg if joints else None,
            "pan_current_mA": joints.pan.current_mA if joints else None,
            "pan_voltage_V": joints.pan.voltage_V if joints else None,
            "pan_temp_C": joints.pan.temp_C if joints else None,
            "pan_load_pct": joints.pan.load_pct if joints else None,
            "pan_status": joints.pan.status if joints else None,
            "pan_moving": joints.pan.moving if joints else None,
            "tilt_deg": joints.tilt.angle_deg if joints else None,
            "tilt_current_mA": joints.tilt.current_mA if joints else None,
            "tilt_voltage_V": joints.tilt.voltage_V if joints else None,
            "tilt_temp_C": joints.tilt.temp_C if joints else None,
            "tilt_load_pct": joints.tilt.load_pct if joints else None,
            "tilt_status": joints.tilt.status if joints else None,
            "tilt_moving": joints.tilt.moving if joints else None,
            "joints_connected": joints.connected if joints else None,
            "cue_t_start": cue.t_start if cue else None,
            "cue_t_end": cue.t_end if cue else None,
            "drone_prob": cue.drone_prob if cue else None,
            "cue_azimuth_deg": cue.azimuth_deg if cue else None,
            "cue_valid_pairs": cue.valid_pairs if cue else None,
            "cue_rank": cue.rank if cue else None,
            "cue_condition": cue.condition if cue else None,
            "cue_residual_samples": cue.residual_samples if cue else None,
            "cue_valid": cue.valid if cue else None,
            "target_frame_id": target.frame_id if target else None,
            "target_t_frame": target.t_frame if target else None,
            "target_bearing_deg": target.target_bearing_deg if target else None,
            "target_elevation_deg": target.target_elevation_deg if target else None,
            "target_id": target.target_id if target else None,
            "target_confidence": target.confidence if target else None,
            "target_valid": target.valid if target else None,
            "capture_fps": snapshot.capture_fps,
            "inference_fps": snapshot.inference_fps,
            "cue_hit": snapshot.cue_hit,
            "in_fallback": snapshot.in_fallback,
        }
        ok = self._enqueue("telemetry", row)
        for event_text in snapshot.events:
            self.log_event({"t": snapshot.t, "state": str(snapshot.state), "event": event_text})
        return ok

    def log_event(self, event: dict) -> bool:
        return self._enqueue("event", _clean(event))

    def log_video_frame(
        self,
        *,
        frame_id: int,
        t_frame: float,
        t_result: float | None,
        dropped_frames: int,
        capture_fps: float,
        inference_fps: float,
        time_source: str = "host_monotonic",
        frame_bgr: np.ndarray | None = None,
    ) -> bool:
        meta_row = {
            "frame_id": frame_id,
            "time_source": time_source,
            "t_frame": t_frame,
            "t_result": t_result,
            "dropped_frames": dropped_frames,
            "capture_fps": capture_fps,
            "inference_fps": inference_fps,
        }
        ok = self._enqueue("frame_meta", meta_row)
        if self._record_video and frame_bgr is not None:
            ok = self._enqueue("video", frame_bgr.copy()) and ok
        return ok

    def log_audio_block(self, samples: np.ndarray) -> bool:
        if not self._record_audio:
            return True
        return self._enqueue("audio", np.array(samples, dtype=np.float32, copy=True))

    def _handle_item(self, kind: str, payload: object) -> None:
        if kind == "telemetry" and self._telemetry_writer is not None:
            self._telemetry_writer.writerow(payload)  # type: ignore[arg-type]
        elif kind == "event" and self._events_file is not None:
            self._events_file.write(json.dumps(payload, allow_nan=False) + "\n")
        elif kind == "frame_meta" and self._frames_writer is not None:
            self._frames_writer.writerow(payload)  # type: ignore[arg-type]
        elif kind == "audio" and self._wav_file is not None:
            pcm = np.clip(payload, -1.0, 1.0)  # type: ignore[arg-type]
            self._wav_file.writeframes((pcm * 32767.0).astype(np.int16).tobytes())
        elif kind == "video" and self._video_writer is not None:
            frame = payload  # type: ignore[assignment]
            if (frame.shape[1], frame.shape[0]) != self._video_size:
                frame = cv2.resize(frame, self._video_size)
            self._video_writer.write(frame)

    def _worker(self) -> None:
        while not self._stop_event.is_set() or not self._queue.empty():
            try:
                kind, payload = self._queue.get(timeout=0.05)
            except Empty:
                continue
            try:
                self._handle_item(kind, payload)
            except Exception as error:
                self.record_error = f"Recorder write error ({kind}): {error}"

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
            self._thread = None
        for resource in (self._telemetry_file, self._events_file, self._frames_file):
            if resource is not None:
                try:
                    resource.flush()
                    resource.close()
                except Exception as error:
                    self.record_error = self.record_error or str(error)
        if self._wav_file is not None:
            try:
                self._wav_file.close()
            except Exception as error:
                self.record_error = self.record_error or str(error)
        if self._video_writer is not None:
            try:
                self._video_writer.release()
            except Exception as error:
                self.record_error = self.record_error or str(error)
        self.metadata["status"] = "completed_with_errors" if self.record_error else "complete"
        self.metadata["dropped_records"] = self.dropped_records
        self.metadata["record_error"] = self.record_error
        self._write_metadata()

    def __enter__(self) -> "SessionRecorder":
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()
