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


def draw_face_box(frame, box):
    """Draw the face rectangle. Face backend returns x, y, width, height."""
    if box is None or len(box) < 4:
        return
    x, y, width, height = [int(round(float(v))) for v in box[:4]]
    cv2.rectangle(frame, (x, y), (x + width, y + height), (0, 255, 0), 2)
    put_text(frame, "FACE", (x, max(18, y - 8)), (0, 255, 0), 0.5, 2)


def draw_face_landmarks(frame, points):
    """Draw the detected facial landmarks."""
    if points is None:
        return
    for point in points:
        try:
            x = int(round(float(point[0])))
            y = int(round(float(point[1])))
            cv2.circle(frame, (x, y), 2, (0, 255, 255), -1)
        except (TypeError, ValueError, IndexError):
            continue


def draw_phone_box(frame, box):
    """Draw phone detection box in x1, y1, x2, y2 format."""
    if box is None or len(box) < 4:
        return
    x1, y1, x2, y2 = [int(round(float(v))) for v in box[:4]]
    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
    put_text(frame, "PHONE", (x1, max(18, y1 - 8)), (0, 0, 255), 0.5, 2)


def draw_ai_preview(frame, result, fps=0.0):
    """Render the complete AI monitoring preview on a private frame copy."""
    draw_face_box(frame, result.face_box)
    draw_face_landmarks(frame, result.landmarks)
    if result.phone_detected and result.phone_box is not None:
        draw_phone_box(frame, result.phone_box)

    if result.drowsiness_detected and result.distraction_detected:
        status, color = "DROWSY + DISTRACTED", (0, 0, 255)
    elif result.drowsiness_detected:
        status, color = "DROWSY", (0, 0, 255)
    elif result.distraction_detected:
        status, color = "DISTRACTED", (0, 0, 255)
    elif not result.found_face:
        status, color = "FACE NOT DETECTED", (0, 165, 255)
    elif not result.eye_landmarks_available:
        status, color = "EYES NOT TRACKED", (0, 165, 255)
    else:
        status, color = "SAFE / MONITORING", (0, 200, 0)

    rows = [
        ("STATUS", status, color),
        ("FACE", "DETECTED" if result.found_face else "NOT FOUND",
         (0, 200, 0) if result.found_face else (0, 165, 255)),
        ("EYES", result.eye_status, (0, 255, 255)),
        ("EAR", "N/A" if result.ear is None else f"{result.ear:.3f}",
         (255, 255, 255)),
        ("HEAD", result.head_status, (255, 255, 255)),
        ("PHONE", "DETECTED" if result.phone_detected else "NOT DETECTED",
         (0, 0, 255) if result.phone_detected else (0, 200, 0)),
    ]
    draw_status_panel(frame, rows)
    draw_fps(frame, fps)
    if result.alerts:
        draw_alert_banner(frame, result.alerts)
    return frame
