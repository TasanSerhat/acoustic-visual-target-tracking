"""Single-window OpenCV HighGUI controller for live operation (Technical Design v1.4.3).

Keys:
  SPACE: start / stop
  R:     toggle local recording
  N:     start new trial after LOST/STOPPED
  Q/ESC: soft stop over healthy USB and exit cleanly

UI never sends commands directly to the servo bus; it returns operator actions
to `src/main.py`. Emergency stop is always the physical 12 V servo power switch.
"""

from collections import deque

import cv2

from .display import ensure_display, safe_destroy_window, window_visible
from .replay import render_snapshot


class LiveWindow:
    """Thin HighGUI window displaying live SystemSnapshot and matched BGR frame."""

    def __init__(self, title: str = "Acoustic-Visual Drone Tracking (v1.4.3)") -> None:
        self.title = title
        self._opened = False
        self._recent_events: deque[str] = deque(maxlen=5)

    def open(self) -> None:
        if self._opened:
            return
        ensure_display()
        cv2.namedWindow(self.title, cv2.WINDOW_NORMAL)
        self._opened = True

    def update(
        self,
        snapshot,
        *,
        run_label: str,
        trial_id: str,
        frame=None,
        frame_id=None,
        frame_size=None,
        elapsed: float | None = None,
        acquired: float | None = None,
        travel: float | None = None,
        frame_stale_timeout_s: float = 1.0,
        record_error: str | None = None,
    ) -> str | None:
        """Render frame and return one operator command ('toggle', 'record', 'new', 'quit') or None."""
        for event in snapshot.events:
            self._recent_events.append(event)
        canvas = render_snapshot(
            snapshot,
            trial_id=trial_id,
            label=run_label,
            frame_size=frame_size,
            elapsed=elapsed,
            acquired=acquired,
            travel=travel,
            frame_stale_timeout_s=frame_stale_timeout_s,
            frame=frame,
            frame_id=frame_id,
            recent_events=tuple(self._recent_events),
            record_error=record_error,
        )
        cv2.imshow(self.title, canvas)
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), ord("Q"), 27) or not window_visible(self.title):
            return "quit"
        if key == ord(" "):
            return "toggle"
        if key in (ord("r"), ord("R")):
            return "record"
        if key in (ord("n"), ord("N")):
            return "new"
        return None

    def close(self) -> None:
        if self._opened:
            try:
                safe_destroy_window(self.title)
            finally:
                self._opened = False
