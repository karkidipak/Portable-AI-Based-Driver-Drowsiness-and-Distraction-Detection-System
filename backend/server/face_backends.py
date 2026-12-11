"""Platform-selected face detection and landmark inference backends."""

import platform
from dataclasses import dataclass

import cv2
import numpy as np

from . import config


@dataclass
class FaceObservation:
    points: list
    face_box: tuple = None
    confidence: float = None


def select_backend_name(backend="auto", system=None, machine=None):
    """Choose a backend without importing MediaPipe's native module."""
    system = system or platform.system()
    machine = (machine or platform.machine()).lower()
    is_arm64_linux = system == "Linux" and machine in {"aarch64", "arm64"}
    requested = (backend or "auto").strip().lower()

    if requested == "auto":
        if is_arm64_linux:
            return "opencv_kazemi"
        return "mediapipe"
    if requested not in {"mediapipe", "opencv_kazemi"}:
        raise ValueError(f"Unsupported face backend: {requested}")
    if is_arm64_linux and requested == "mediapipe":
        raise RuntimeError(
            "MediaPipe is disabled on Linux ARM64 because its native binary "
            "may require unsupported CPU instructions."
        )
    return requested


class MediaPipeFaceBackend:
    topology = "mediapipe"
    name = "MediaPipe FaceLandmarker"

    def __init__(self):
        self._landmarker = None
        self._mp = None

    def load(self):
        if config.IS_RASPBERRY_PI_ARM64:
            raise RuntimeError(
                "MediaPipe is not supported on Raspberry Pi ARM64; select "
                "the OpenCV Kazemi backend instead."
            )
        if not config.FACE_MODEL_PATH.is_file():
            raise FileNotFoundError(
                f"MediaPipe face model not found: {config.FACE_MODEL_PATH}"
            )

        import mediapipe as mp

        self._mp = mp
        vision = mp.tasks.vision
        options = vision.FaceLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(
                model_asset_path=str(config.FACE_MODEL_PATH)
            ),
            running_mode=vision.RunningMode.VIDEO,
            num_faces=1,
            min_face_detection_confidence=0.35,
            min_face_presence_confidence=0.35,
            min_tracking_confidence=0.35,
        )
        self._landmarker = vision.FaceLandmarker.create_from_options(options)

    def detect(self, frame, timestamp_ms):
        height, width = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
        found = self._landmarker.detect_for_video(image, timestamp_ms)
        if not found.face_landmarks:
            return FaceObservation(points=[])

        points = [(point.x * width, point.y * height) for point in found.face_landmarks[0]]
        face_box = _clip_box(
            (
                min(point[0] for point in points),
                min(point[1] for point in points),
                max(point[0] for point in points),
                max(point[1] for point in points),
            ),
            width,
            height,
        )
        return FaceObservation(points=points, face_box=face_box)

    def close(self):
        if self._landmarker is not None:
            self._landmarker.close()
            self._landmarker = None


class OpenCVKazemiBackend:
    """YuNet face boxes plus OpenCV's 68-point Kazemi landmark model."""

    topology = "face68"
    name = "OpenCV YuNet + FacemarkKazemi (68 landmarks)"

    def __init__(self):
        self._detector = None
        self._facemark = None

    def load(self):
        for path in (config.FACE_DETECTOR_MODEL_PATH, config.FACE_LANDMARK_MODEL_PATH):
            if not path.is_file():
                raise FileNotFoundError(f"Face model not found: {path}")
        if not hasattr(cv2, "face") or not hasattr(cv2.face, "createFacemarkKazemi"):
            raise RuntimeError(
                "The installed OpenCV build has no cv2.face FacemarkKazemi module. "
                "Install opencv-contrib-python-headless."
            )
        if not hasattr(cv2, "FaceDetectorYN"):
            raise RuntimeError(
                "The installed OpenCV build has no YuNet FaceDetectorYN support."
            )

        cv2.setNumThreads(config.OPENCV_THREADS)
        self._detector = cv2.FaceDetectorYN.create(
            str(config.FACE_DETECTOR_MODEL_PATH),
            "",
            (320, 320),
            config.FACE_DETECTION_CONFIDENCE,
            0.3,
            5000,
        )
        self._facemark = cv2.face.createFacemarkKazemi()
        self._facemark.loadModel(str(config.FACE_LANDMARK_MODEL_PATH))

    def detect(self, frame, timestamp_ms=None):
        height, width = frame.shape[:2]
        self._detector.setInputSize((width, height))
        _, faces = self._detector.detect(frame)
        if faces is None or len(faces) == 0:
            return FaceObservation(points=[])

        face = max(faces, key=lambda row: float(row[2] * row[3] * row[-1]))
        x, y, box_width, box_height = (int(round(value)) for value in face[:4])
        face_box = _clip_box(
            (x, y, x + box_width, y + box_height), width, height
        )
        x1, y1, x2, y2 = face_box
        rectangles = np.asarray(
            [[x1, y1, max(1, x2 - x1), max(1, y2 - y1)]],
            dtype=np.int32,
        )
        fitted, landmarks = self._facemark.fit(frame, rectangles)
        points = []
        if fitted and landmarks:
            points = np.asarray(landmarks[0], dtype=np.float64).reshape(-1, 2).tolist()
        return FaceObservation(
            points=points,
            face_box=face_box,
            confidence=float(face[-1]),
        )

    def close(self):
        self._detector = None
        self._facemark = None


def create_backend():
    name = select_backend_name(config.FACE_BACKEND)
    if name == "opencv_kazemi":
        return OpenCVKazemiBackend()
    return MediaPipeFaceBackend()


def _clip_box(box, width, height):
    x1, y1, x2, y2 = box
    return (
        max(0, min(width - 1, int(x1))),
        max(0, min(height - 1, int(y1))),
        max(0, min(width - 1, int(x2))),
        max(0, min(height - 1, int(y2))),
    )
