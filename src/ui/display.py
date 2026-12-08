"""Probe HighGUI in a child: a broken native plugin can abort Python outright."""

import os
import subprocess
import sys


def ensure_display():
    if sys.platform.startswith("linux") and not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
        raise ValueError("No graphical display. Save media or use UI --render instead.")
    probe = """
import sys
if sys.platform.startswith('linux'):
    import resource
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
import cv2
cv2.namedWindow('Display check', cv2.WINDOW_NORMAL)
cv2.destroyAllWindows()
"""
    try:
        result = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True, timeout=10)
    except subprocess.TimeoutExpired as error:
        raise RuntimeError("OpenCV display check timed out; use saved media/UI --render") from error
    if result.returncode:
        raise RuntimeError("OpenCV cannot open a desktop window. Use saved media/UI --render; "
                           "see docs/handbook.md troubleshooting. Display diagnostic:\n" + result.stderr[-1500:])


def window_visible(title: str) -> bool:
    """Return True while the OpenCV HighGUI window is still open (handles Qt5 close-button errors)."""
    import cv2

    try:
        return cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) >= 1
    except cv2.error:
        return False


def safe_destroy_window(title: str) -> None:
    """Close an OpenCV HighGUI window without raising if the user already closed it via X."""
    import cv2

    try:
        cv2.destroyWindow(title)
    except cv2.error:
        pass
