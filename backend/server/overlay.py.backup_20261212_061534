"""Draws the live monitoring HUD onto camera frames.

Kept separate from the detection logic so the vision code stays readable and the
drawing can be restyled without touching thresholds.
"""

import cv2

from . import config


def put_text(frame, text, position, color=None, scale=0.5, thickness=1):
    cv2.putText(
        frame,
        text,
        position,
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        color or config.WHITE,
        thickness,
        cv2.LINE_AA,
    )


def draw_status_panel(frame, rows):
    """rows: list of (label, value, colour) tuples."""
    overlay = frame.copy()
    panel_height = 40 + (len(rows) * 20) + 12
    cv2.rectangle(overlay, (10, 10), (430, panel_height), config.DARK, -1)
    cv2.addWeighted(overlay, 0.84, frame, 0.16, 0, frame)

    put_text(frame, "AUTONOMOUS // AI MONITORING", (22, 36), config.GREEN, 0.55, 2)
    y_pos = 64
    for label, value, color in rows:
        put_text(frame, f"{label}: {value}", (22, y_pos), color, 0.43)
        y_pos += 20


def draw_alert_banner(frame, alerts):
    if not alerts:
        return
    height, width = frame.shape[:2]
    cv2.rectangle(frame, (10, height - 45), (width - 10, height - 10), config.RED, 2)
    put_text(frame, " | ".join(alerts), (20, height - 20), config.RED, 0.48, 2)


def draw_phone_box(frame, box):
    x1, y1, x2, y2 = box
    cv2.rectangle(frame, (x1, y1), (x2, y2), config.RED, 2)
    put_text(frame, "PHONE", (x1, max(20, y1 - 7)), config.RED, 0.5, 2)


def draw_fps(frame, fps):
    height, width = frame.shape[:2]
    put_text(frame, f"{fps:.0f} FPS", (width - 92, height - 16), config.MUTED, 0.42)
