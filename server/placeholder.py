"""Generates the frames shown when the camera is not delivering video.

Without this the MJPEG response stays completely empty and the dashboard sits on
"connecting" forever with no explanation. Instead the stream always carries a
frame, and that frame says exactly what the operator has to fix.
"""

import time

import cv2
import numpy as np

from . import config

BACKGROUND = (16, 27, 40)
PANEL = (10, 20, 33)
MUTED = (150, 165, 180)


def _draw_centered_text(frame, text, y, scale, color, thickness=1):
    font = cv2.FONT_HERSHEY_SIMPLEX
    (width, _), _ = cv2.getTextSize(text, font, scale, thickness)
    x = max(12, (frame.shape[1] - width) // 2)
    cv2.putText(frame, text, (x, y), font, scale, color, thickness, cv2.LINE_AA)


def build_status_frame(title, lines, accent=None, tick=None):
    """Render a status card and return it as JPEG bytes."""
    accent = accent or config.AMBER
    width = config.FRAME_WIDTH
    height = config.FRAME_HEIGHT

    frame = np.zeros((height, width, 3), dtype=np.uint8)
    frame[:] = BACKGROUND

    cv2.rectangle(frame, (40, 40), (width - 40, height - 40), PANEL, -1)
    cv2.rectangle(frame, (40, 40), (width - 40, height - 40), accent, 2)

    _draw_centered_text(frame, "AUTONOMOUS // AI MONITORING", 96, 0.8, config.GREEN, 2)
    _draw_centered_text(frame, title, 168, 1.0, accent, 3)

    y = 232
    for line in lines:
        _draw_centered_text(frame, line, y, 0.6, config.WHITE)
        y += 38

    # A pulsing dot proves the stream is alive rather than frozen.
    phase = (tick if tick is not None else time.time() * 2.0) % 2.0
    radius = 6 if phase < 1.0 else 10
    cv2.circle(frame, (width // 2, height - 92), radius, accent, -1)
    _draw_centered_text(frame, "STREAM ACTIVE - WAITING FOR VIDEO", height - 56, 0.5, MUTED)

    ok, encoded = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
    if not ok:
        return None
    return encoded.tobytes()


def status_jpeg(detail, attempts_note=""):
    """Status card for the 'no camera yet' state, refreshed twice a second."""
    lines = [
        detail or "No camera is delivering frames.",
        attempts_note,
        "Start DroidCam on the phone and join the same Wi-Fi,",
        "or plug in a USB webcam. Retrying automatically...",
    ]
    lines = [line for line in lines if line]
    tick = int(time.time() * 2)
    return build_status_frame("CAMERA OFFLINE", lines, config.AMBER, tick)
