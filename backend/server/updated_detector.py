"""Driver state analysis: face landmarks, eye/mouth geometry and phone detection.

The detector owns all temporal state (how long the eyes have been closed, when
calibration started, whether the head is turned) and returns a plain result
object. It never touches the network, so the capture loop stays simple.
"""

import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone

import cv2
import numpy as np

from . import config, face_backends, geometry


@dataclass
class DetectionResult:
    found_face: bool = False
    faces_detected: int = 0
    face_box: tuple = None
    face_confidence: float = None
    left_ear: float = None
    right_ear: float = None
    ear: float = None
    eye_landmarks_available: bool = False
    eye_closure_duration: float = 0.0
    eye_closure_episode_id: str = None
    drowsiness_detected: bool = False
    distraction_detected: bool = False
    head_pose: dict = None
    eye_status: str = "NOT TRACKED"
    mouth_status: str = "NOT TRACKED"
    head_status: str = "NOT TRACKED"
    phone_detected: bool = False
    phone_confidence: float = None
    phone_box: tuple = None
    alerts: list = field(default_factory=list)
    events: list = field(default_factory=list)


class DriverDetector:
    def __init__(self, use_phone_model=True):
        self._face_model = None
        self._phone_model = None
        self._phone_model_kind = None
        self._landmark_topology = None
        self._use_phone_model = use_phone_model
        self._frame_count = 0
        self._last_timestamp_ms = -1
        self._start = time.perf_counter()

        # Temporal state
        self._eyes_closed_since = None
        self._eye_closure_episode_id = None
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
        self._distraction_alert_sent = False
        self._last_eye_signal_emit = 0.0
        self._last_drowsy_monitoring_state = False
        self._phone_detected = False
        self._phone_confidence = None
        self._phone_box = None

    # -- lifecycle ------------------------------------------------------
    def load(self):
        """Create the models. Returns True when the face model is usable."""
        face_model = face_backends.create_backend()
        try:
            face_model.load()
        except Exception:
            face_model.close()
            raise
        self._face_model = face_model
        self._landmark_topology = self._face_model.topology
        print(
            "[INFO] Face detector active: " + self._face_model.name,
            flush=True,
        )

        if self._use_phone_model:
            try:
                self._load_phone_model()
            except Exception:
                self._face_model.close()
                self._face_model = None
                raise
        else:
            print("[WARN] Phone detector explicitly disabled.", flush=True)
        return True

    def _load_phone_model(self):
        model_path = config.phone_model_path()
        if not model_path.is_file():
            raise FileNotFoundError(
                f"Phone detector model not found: {model_path}. "
                "Provide the YOLO11n ONNX model on Raspberry Pi."
            )
        if model_path.suffix.lower() == ".onnx":
            cv2.setNumThreads(config.OPENCV_THREADS)
            self._phone_model = cv2.dnn.readNetFromONNX(str(model_path))
            self._phone_model.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
            self._phone_model.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
            self._phone_model_kind = "opencv_dnn_onnx"
        else:
            from ultralytics import YOLO

            self._phone_model = YOLO(str(model_path))
            self._phone_model_kind = "ultralytics"
        print(
            "[INFO] Phone detector active: YOLO11n "
            + self._phone_model_kind
            + " (COCO class "
            + str(config.PHONE_CLASS_ID)
            + ")",
            flush=True,
        )

    def close(self):
        if self._face_model is not None:
            self._face_model.close()
            self._face_model = None
        self._phone_model = None
        self._phone_model_kind = None

    @staticmethod
    def _enhance_low_light(frame):
        """Improve dim frames while leaving normal-light frames unchanged."""
        brightness = float(np.mean(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)))
        if brightness >= 80.0:
            return frame

        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
        lightness, a_channel, b_channel = cv2.split(lab)
        clip_limit = 2.0 if brightness >= 45.0 else 3.0
        clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(8, 8))
        lightness = clahe.apply(lightness)
        enhanced = cv2.merge((lightness, a_channel, b_channel))
        enhanced = cv2.cvtColor(enhanced, cv2.COLOR_LAB2BGR)

        gamma = 0.70 if brightness < 45.0 else 0.82
        lookup = np.array(
            [((index / 255.0) ** gamma) * 255.0 for index in range(256)],
            dtype=np.uint8,
        )
        return cv2.LUT(enhanced, lookup)

    # -- main entry point ----------------------------------------------
    def process(self, frame):
        result = DetectionResult()
        self._frame_count += 1

        frame = self._enhance_low_light(frame)
        height, width = frame.shape[:2]

        timestamp_ms = int((time.perf_counter() - self._start) * 1000)
        timestamp_ms = max(timestamp_ms, self._last_timestamp_ms + 1)
        self._last_timestamp_ms = timestamp_ms

        observation = self._face_model.detect(frame, timestamp_ms)
        points = observation.points
        result.found_face = observation.face_box is not None
        result.faces_detected = int(result.found_face)
        result.face_box = observation.face_box
        result.face_confidence = observation.confidence

        if result.found_face and points:
            eye_indices = geometry.eye_landmark_indices(self._landmark_topology)
            result.eye_landmarks_available = len(points) > max(eye_indices) and all(
                np.isfinite(points[index]).all() for index in eye_indices
            )
            self._analyse_face(points, width, height, result)
        else:
            self._reset_tracking_state()

        print(
            "[FRAME] camera_frame_received=true frame_width=%d frame_height=%d "
            "faces_detected=%d face_confidence=%s face_box=%s "
            "eye_landmarks_detected=%s left_ear=%s right_ear=%s "
            "average_ear=%s drowsiness_detected=%s distraction_detected=%s"
            % (
                width,
                height,
                result.faces_detected,
                "unavailable" if result.face_confidence is None else result.face_confidence,
                result.face_box,
                result.eye_landmarks_available,
                result.left_ear if result.left_ear is not None else "unavailable",
                result.right_ear if result.right_ear is not None else "unavailable",
                result.ear if result.ear is not None else "unavailable",
                result.drowsiness_detected,
                result.distraction_detected,
            ),
            flush=True,
        )

        self._detect_phone(frame, result)

        # Send eye telemetry at approximately 2 Hz, independently of the
        # detector's processing FPS. The worker forwards result.events to
        # the WebSocket broadcaster.
        now = time.perf_counter()
        if (
            now - self._last_eye_signal_emit >= 0.5
            or (
                result.drowsiness_detected
                and not self._last_drowsy_monitoring_state
            )
        ):
            timestamp = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
            detection_status = self._detection_status(result)
            payload = {
                "type": "eye_signal" if result.ear is not None else "monitoring_update",
                "face_detected": result.found_face,
                "face_box": result.face_box,
                "face_confidence": result.face_confidence,
                "eye_landmarks_available": result.eye_landmarks_available,
                "left_ear": result.left_ear,
                "right_ear": result.right_ear,
                "eye_signal": result.ear,
                "ear": result.ear,
                "eye_threshold": config.EYE_THRESHOLD,
                "eye_closure_duration": round(result.eye_closure_duration, 3),
                "eye_closure_episode_id": result.eye_closure_episode_id,
                "drowsiness_detected": result.drowsiness_detected,
                "distraction_detected": result.distraction_detected,
                "head_pose": result.head_pose,
                "head_status": result.head_status,
                "phone_detected": result.phone_detected,
                "phone_confidence": result.phone_confidence,
                "phone_box": result.phone_box,
                "camera_active": True,
                "timestamp": timestamp,
                "detection_status": detection_status,
            }
            result.events.insert(0, payload)
            self._last_eye_signal_emit = now
        self._last_drowsy_monitoring_state = result.drowsiness_detected

        return result

    @staticmethod
    def _detection_status(result):
        if result.drowsiness_detected and result.distraction_detected:
            return "drowsiness_and_distraction"
        if result.drowsiness_detected:
            return "drowsiness"
        if result.distraction_detected:
            return "distraction"
        if not result.found_face:
            return "face_missing"
        if not result.eye_landmarks_available:
            return "eyes_unavailable"
        return "monitoring"

    def _reset_tracking_state(self):
        self._reset_drowsy_episode()
        self._eyes_closed_since = None
        self._eye_closure_episode_id = None
        self._mouth_open_since = None
        self._look_away_since = None
        self._distraction_alert_sent = False

    # -- face analysis --------------------------------------------------
    def _analyse_face(self, points, width, height, result):
        now = time.perf_counter()
        if result.eye_landmarks_available:
            self._analyse_eyes(points, now, result)
        else:
            result.ear = None
            result.eye_status = "NOT TRACKED"
            self._eyes_closed_since = None
            self._eye_closure_episode_id = None
            self._reset_drowsy_episode()
        mouth_indices = geometry.mouth_landmark_indices(self._landmark_topology)
        if len(points) > max(mouth_indices):
            self._analyse_mouth(points, now, result)
        pose_indices = geometry.head_pose_landmark_indices(self._landmark_topology)
        if len(points) > max(pose_indices):
            self._analyse_head(points, width, height, now, result)

    def _analyse_eyes(self, points, now, result):
        left_ratio, right_ratio = geometry.eye_ratios(
            points, self._landmark_topology
        )
        result.left_ear = round(float(left_ratio), 4) if np.isfinite(left_ratio) else None
        result.right_ear = round(float(right_ratio), 4) if np.isfinite(right_ratio) else None
        ratio = (left_ratio + right_ratio) / 2.0
        if not np.isfinite(ratio):
            ratio = None
        if ratio is None:
            result.ear = None
            result.eye_landmarks_available = False
            result.eye_status = "NOT TRACKED"
            result.eye_closure_duration = 0.0
            result.drowsiness_detected = False
            self._eyes_closed_since = None
            self._reset_drowsy_episode()
            return
        result.ear = round(float(ratio), 4)
        if ratio >= config.EYE_THRESHOLD:
            self._eyes_closed_since = None
            self._eye_closure_episode_id = None
            self._reset_drowsy_episode()
            result.eye_status = f"OPEN {ratio:.2f}"
            result.eye_closure_duration = 0.0
            result.drowsiness_detected = False
            return

        if self._eyes_closed_since is None:
            self._eyes_closed_since = now
            self._eye_closure_episode_id = str(uuid.uuid4())
        closed_for = now - self._eyes_closed_since
        result.eye_closure_duration = closed_for
        result.eye_closure_episode_id = self._eye_closure_episode_id
        result.drowsiness_detected = closed_for > config.EYE_CLOSED_SECONDS
        result.eye_status = f"CLOSED {closed_for:.1f}s"

        if closed_for > config.EYE_CLOSED_SECONDS:
            result.alerts.append("POSSIBLE DROWSINESS")

    def _analyse_mouth(self, points, now, result):
        ratio = geometry.mouth_ratio(points, self._landmark_topology)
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
        yaw, pitch = geometry.head_pose(
            points, width, height, self._landmark_topology
        )
        if yaw is None:
            result.head_status = "NOT TRACKED"
            result.head_pose = None
            result.distraction_detected = False
            return
        result.head_pose = {"yaw": round(yaw, 2), "pitch": round(pitch, 2)}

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
        result.head_pose.update(
            {"yaw_delta": round(delta_yaw, 2), "pitch_delta": round(delta_pitch, 2)}
        )
        looking_away = (
            abs(delta_yaw) > config.YAW_THRESHOLD
            or abs(delta_pitch) > config.PITCH_THRESHOLD
        )

        if not looking_away:
            self._look_away_since = None
            self._distraction_alert_sent = False
            result.distraction_detected = False
            result.head_status = "FORWARD"
            return

        if self._look_away_since is None:
            self._look_away_since = now
        away_for = now - self._look_away_since
        result.distraction_detected = away_for >= config.DISTRACTION_SECONDS
        result.head_status = f"AWAY {away_for:.1f}s"

        if away_for < config.DISTRACTION_SECONDS:
            return

        result.alerts.append("HEAD TURN DISTRACTION")
        if not self._distraction_alert_sent:
            self._distraction_alert_sent = True
            result.events.append(
                {
                    "type": "detection_alert",
                    "event": "Distraction",
                    "status": "active",
                    "confirmed": False,
                    "duration": round(away_for, 1),
                    "details": "Sustained head turn",
                }
            )
        if away_for >= config.DROWSY_EVENT_DURATION and self._cooldown_passed(
            self._last_distraction_emit, now
        ):
            self._last_distraction_emit = now
            result.events.append(
                {
                    "type": "detection_confirmed",
                    "event": "Head turn distraction",
                    "status": "confirmed",
                    "confirmed": True,
                    "duration": round(away_for, 1),
                    "details": f"Looking away for {away_for:.1f}s",
                }
            )

    # -- phone detection ------------------------------------------------
    def _detect_phone(self, frame, result):
        """Run YOLO ONNX inference and detect COCO class 67: cell phone."""
        if self._phone_model is None:
            if self._use_phone_model:
                raise RuntimeError("Phone detector was enabled but not loaded.")
            self._phone_detected = False
            self._phone_confidence = None
            self._phone_box = None
            return

        if self._frame_count % config.PHONE_EVERY_N_FRAMES != 0:
            result.phone_detected = self._phone_detected
            result.phone_confidence = self._phone_confidence
            result.phone_box = self._phone_box
            return

        try:
            if self._phone_model_kind == "opencv_dnn_onnx":
                detection = self._detect_phone_onnx(frame)
            else:
                detection = self._detect_phone_ultralytics(frame)
        except Exception as exc:
            print("[WARN] ONNX phone detector error:", repr(exc), flush=True)
            result.phone_detected = self._phone_detected
            result.phone_confidence = self._phone_confidence
            result.phone_box = self._phone_box
            return

        self._phone_detected = detection is not None
        self._phone_confidence = detection[0] if detection else None
        self._phone_box = detection[1] if detection else None

        result.phone_detected = self._phone_detected
        result.phone_confidence = self._phone_confidence
        result.phone_box = self._phone_box

        if result.phone_detected:
            result.alerts.append("PHONE DETECTED")

    def _detect_phone_ultralytics(self, frame):
        predictions = self._phone_model.predict(
            frame,
            verbose=False,
            conf=config.PHONE_CONFIDENCE,
            imgsz=config.PHONE_IMAGE_SIZE,
            device="cpu",
            max_det=20,
        )
        if not predictions or predictions[0].boxes is None:
            return None

        detections = []
        for box in predictions[0].boxes:
            if int(box.cls[0].item()) != config.PHONE_CLASS_ID:
                continue
            detections.append(
                (
                    float(box.conf[0].item()),
                    tuple(int(v) for v in box.xyxy[0].tolist()),
                )
            )
        return max(detections, default=None, key=lambda detection: detection[0])

    def _detect_phone_onnx(self, frame):
        height, width = frame.shape[:2]
        size = config.PHONE_ONNX_INPUT_SIZE
        scale = min(size / width, size / height)
        resized_width = int(round(width * scale))
        resized_height = int(round(height * scale))
        resized = cv2.resize(frame, (resized_width, resized_height))
        pad_x = (size - resized_width) // 2
        pad_y = (size - resized_height) // 2
        canvas = np.full((size, size, 3), 114, dtype=np.uint8)
        canvas[pad_y:pad_y + resized_height, pad_x:pad_x + resized_width] = resized
        blob = cv2.dnn.blobFromImage(
            canvas, 1.0 / 255.0, (size, size), swapRB=True, crop=False
        )
        self._phone_model.setInput(blob)
        output = np.asarray(self._phone_model.forward())
        while output.ndim > 2:
            output = output[0]
        if output.ndim != 2:
            raise ValueError(f"Unexpected YOLO ONNX output shape: {output.shape}")
        if output.shape[0] < output.shape[1]:
            output = output.T
        if output.shape[1] <= config.PHONE_CLASS_ID + 4:
            raise ValueError(f"YOLO ONNX output has no phone class: {output.shape}")

        candidates = []
        for row in output:
            if row.shape[0] == 85:
                confidence = float(row[4]) * float(row[5 + config.PHONE_CLASS_ID])
            else:
                confidence = float(row[4 + config.PHONE_CLASS_ID])
            if confidence < config.PHONE_CONFIDENCE:
                continue

            center_x, center_y, box_width, box_height = row[:4]
            x1 = int((center_x - box_width / 2 - pad_x) / scale)
            y1 = int((center_y - box_height / 2 - pad_y) / scale)
            x2 = int((center_x + box_width / 2 - pad_x) / scale)
            y2 = int((center_y + box_height / 2 - pad_y) / scale)
            x1 = max(0, min(width - 1, x1))
            y1 = max(0, min(height - 1, y1))
            x2 = max(0, min(width - 1, x2))
            y2 = max(0, min(height - 1, y2))
            candidates.append((confidence, (x1, y1, x2, y2)))

        if not candidates:
            return None
        return max(candidates, key=lambda detection: detection[0])

    @staticmethod
    def _cooldown_passed(last_emit, now):
        return (now - last_emit) > config.EVENT_COOLDOWN_SECONDS

    def _reset_drowsy_episode(self):
        """Reset the drowsiness detection state."""
        self._drowsy_alert_sent = False
        self._drowsy_confirmed_sent = False
        self._eye_closure_episode_id = None
