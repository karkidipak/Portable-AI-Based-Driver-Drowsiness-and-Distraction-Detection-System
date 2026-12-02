"""Driver state analysis: face landmarks, eye/mouth geometry and phone detection.

The detector owns all temporal state (how long the eyes have been closed, when
calibration started, whether the head is turned) and returns a plain result
object. It never touches the network, so the capture loop stays simple.
"""

import time
from dataclasses import dataclass, field

import cv2
import mediapipe as mp
import numpy as np

from . import config, geometry


@dataclass
class DetectionResult:
    found_face: bool = False
    eye_status: str = "NOT TRACKED"
    mouth_status: str = "NOT TRACKED"
    head_status: str = "NOT TRACKED"
    phone_detected: bool = False
    phone_box: tuple = None
    alerts: list = field(default_factory=list)
    events: list = field(default_factory=list)


class DriverDetector:
    def __init__(self, use_phone_model=True):
        self._face_model = None
        self._phone_model = None
        self._use_phone_model = use_phone_model
        self._frame_count = 0
        self._last_timestamp_ms = -1
        self._start = time.perf_counter()

        # Temporal state
        self._eyes_closed_since = None
        self._mouth_open_since = None
        self._look_away_since = None
        self._calibration_start = None
        self._calibration_samples = []
        self._neutral_yaw = None
        self._neutral_pitch = None
        self._calibrated = False
        self._last_drowsy_emit = 0.0
        self._last_yawn_emit = 0.0
        self._last_distraction_emit = 0.0
        self._drowsy_alert_sent = False
        self._drowsy_confirmed_sent = False

    # -- lifecycle ------------------------------------------------------
    def load(self):
        """Create the models. Returns True when the face model is usable."""
        if not config.FACE_MODEL_PATH.is_file():
            return False

        vision = mp.tasks.vision
        options = vision.FaceLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(config.FACE_MODEL_PATH)),
            running_mode=vision.RunningMode.VIDEO,
            num_faces=1,
            min_face_detection_confidence=0.5,
            min_face_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self._face_model = vision.FaceLandmarker.create_from_options(options)

        if self._use_phone_model:
            self._load_phone_model()
        return True

    def _load_phone_model(self):
        if not config.YOLO_MODEL_PATH.is_file():
            return
        try:
            from ultralytics import YOLO

            self._phone_model = YOLO(str(config.YOLO_MODEL_PATH))
        except Exception:
            self._phone_model = None

    def close(self):
        if self._face_model is not None:
            self._face_model.close()
            self._face_model = None

    # -- main entry point ----------------------------------------------
    def process(self, frame):
        result = DetectionResult()
        self._frame_count += 1

        height, width = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        timestamp_ms = int((time.perf_counter() - self._start) * 1000)
        timestamp_ms = max(timestamp_ms, self._last_timestamp_ms + 1)
        self._last_timestamp_ms = timestamp_ms

        found = self._face_model.detect_for_video(mp_image, timestamp_ms)
        result.found_face = bool(found.face_landmarks)

        if result.found_face:
            points = [
                (int(p.x * width), int(p.y * height)) for p in found.face_landmarks[0]
            ]
            self._analyse_face(points, width, height, result)
        else:
            self._reset_drowsy_episode()
            self._eyes_closed_since = None
            self._mouth_open_since = None
            self._look_away_since = None

        self._detect_phone(frame, result)
        return result

    # -- face analysis --------------------------------------------------
    def _analyse_face(self, points, width, height, result):
        now = time.perf_counter()
        self._analyse_eyes(points, now, result)
        self._analyse_mouth(points, now, result)
        self._analyse_head(points, width, height, now, result)

    def _analyse_eyes(self, points, now, result):
        ratio = geometry.eye_ratio(points)
        if ratio >= config.EYE_THRESHOLD:
            self._eyes_closed_since = None
            self._reset_drowsy_episode()
            result.eye_status = f"OPEN {ratio:.2f}"
            return

        if self._eyes_closed_since is None:
            self._eyes_closed_since = now
        closed_for = now - self._eyes_closed_since
        result.eye_status = f"CLOSED {closed_for:.1f}s"

        if closed_for >= config.EYE_CLOSED_SECONDS:
            result.alerts.append("POSSIBLE DROWSINESS")

            if not self._drowsy_alert_sent:
                self._drowsy_alert_sent = True
                result.events.append(
                    {
                        "type": "detection_alert",
                        "event": "Drowsiness",
                        "status": "active",
                        "confirmed": False,
                        "duration": round(closed_for, 1),
                        "details": "Possible drowsiness detected",
                    }
                )

        if closed_for >= config.DROWSY_EVENT_DURATION:
            if not self._drowsy_confirmed_sent:
                self._drowsy_confirmed_sent = True
                self._last_drowsy_emit = now
                result.events.append(
                    {
                        "type": "detection_confirmed",
                        "event": "Drowsiness",
                        "status": "confirmed",
                        "confirmed": True,
                        "duration": round(closed_for, 1),
                        "details": "Sustained eye closure",
                    }
                )

    def _analyse_mouth(self, points, now, result):
        ratio = geometry.mouth_ratio(points)
        if ratio <= config.MOUTH_THRESHOLD:
            self._mouth_open_since = None
            result.mouth_status = f"NORMAL {ratio:.2f}"
            return

        if self._mouth_open_since is None:
            self._mouth_open_since = now
        open_for = now - self._mouth_open_since
        result.mouth_status = f"OPEN {open_for:.1f}s"

        if open_for < config.YAWN_SECONDS:
            return

        result.alerts.append("POSSIBLE YAWN")
        if open_for >= config.DROWSY_EVENT_DURATION and self._cooldown_passed(
            self._last_yawn_emit, now
        ):
            self._last_yawn_emit = now
            result.events.append(
                {
                    "event": "Yawning",
                    "duration": round(open_for, 1),
                    "details": f"Sustained yawning for {open_for:.1f}s",
                }
            )

    def _analyse_head(self, points, width, height, now, result):
        yaw, pitch = geometry.head_pose(points, width, height)
        if yaw is None:
            result.head_status = "NOT TRACKED"
            return

        if self._calibration_start is None:
            self._calibration_start = now

        if not self._calibrated:
            if now - self._calibration_start < 2.0:
                self._calibration_samples.append((yaw, pitch))
                result.head_status = "CALIBRATING"
                return
            if not self._calibration_samples:
                result.head_status = "CALIBRATING"
                return
            self._neutral_yaw = float(np.mean([s[0] for s in self._calibration_samples]))
            self._neutral_pitch = float(np.mean([s[1] for s in self._calibration_samples]))
            self._calibrated = True

        delta_yaw = yaw - self._neutral_yaw
        delta_pitch = pitch - self._neutral_pitch
        looking_away = (
            abs(delta_yaw) > config.YAW_THRESHOLD
            or abs(delta_pitch) > config.PITCH_THRESHOLD
        )

        if not looking_away:
            self._look_away_since = None
            result.head_status = "FORWARD"
            return

        if self._look_away_since is None:
            self._look_away_since = now
        away_for = now - self._look_away_since
        result.head_status = f"AWAY {away_for:.1f}s"

        if away_for < config.DISTRACTION_SECONDS:
            return

        result.alerts.append("HEAD TURN DISTRACTION")
        if away_for >= config.DROWSY_EVENT_DURATION and self._cooldown_passed(
            self._last_distraction_emit, now
        ):
            self._last_distraction_emit = now
            result.events.append(
                {
                    "event": "Head turn distraction",
                    "duration": round(away_for, 1),
                    "details": f"Looking away for {away_for:.1f}s",
                }
            )

    # -- phone detection ------------------------------------------------
    def _detect_phone(self, frame, result):
        if self._phone_model is None:
            return
        if self._frame_count % config.PHONE_EVERY_N_FRAMES != 0:
            return

        try:
            predictions = self._phone_model.predict(
                frame, verbose=False, conf=config.PHONE_CONFIDENCE, imgsz=640
            )
        except Exception:
            return

        if not predictions or predictions[0].boxes is None:
            return

        for box in predictions[0].boxes:
            if int(box.cls[0].item()) != config.PHONE_CLASS_ID:
                continue
            if float(box.conf[0].item()) < config.PHONE_CONFIDENCE:
                continue
            result.phone_detected = True
            result.phone_box = tuple(int(v) for v in box.xyxy[0].tolist())
            break

        if result.phone_detected:
            result.alerts.append("PHONE DETECTED")

    @staticmethod
    def _cooldown_passed(last_emit, now):
        return (now - last_emit) > config.EVENT_COOLDOWN_SECONDS

    def _reset_drowsy_episode(self):
        """Reset the drowsiness detection state."""
        self._drowsy_alert_sent = False
        self._drowsy_confirmed_sent = False
