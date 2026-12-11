import importlib.util
import os
import platform
import subprocess
import sys
import unittest
from dataclasses import fields
from unittest.mock import patch

import cv2
import numpy as np

from server import config, geometry
from server.face_backends import (
    MediaPipeFaceBackend,
    OpenCVKazemiBackend,
    select_backend_name,
)
from server.updated_detector import DetectionResult, DriverDetector


class RaspberryPiCompatibilityTests(unittest.TestCase):
    def _read_test_image(self):
        image_path = os.environ.get("AUTONOMOUS_FACE_TEST_IMAGE")
        if not image_path:
            self.skipTest(
                "Set AUTONOMOUS_FACE_TEST_IMAGE to a licensed face photo "
                "to run image-based landmark assertions."
            )
        image = cv2.imread(image_path)
        if image is None:
            self.fail(f"Face test image could not be read: {image_path}")
        return cv2.resize(image, (640, 426))

    def _load_kazemi_backend(self):
        if not hasattr(cv2, "face") or not hasattr(
            cv2.face, "createFacemarkKazemi"
        ):
            self.skipTest("OpenCV contrib FacemarkKazemi is only required on Pi.")
        backend = OpenCVKazemiBackend()
        backend.load()
        return backend

    def test_landmark_model_loads(self):
        backend = self._load_kazemi_backend()
        try:
            self.assertIsNotNone(backend._facemark)
        finally:
            backend.close()

    def test_arm64_selects_opencv_without_importing_mediapipe(self):
        self.assertEqual(
            select_backend_name("auto", "Linux", "aarch64"),
            "opencv_kazemi",
        )
        with self.assertRaises(RuntimeError):
            select_backend_name("mediapipe", "Linux", "aarch64")
        import_guard = (
            "import builtins\n"
            "original = builtins.__import__\n"
            "def guarded(name, *args, **kwargs):\n"
            "    if name == 'mediapipe' or name.startswith('mediapipe.'):\n"
            "        raise AssertionError('MediaPipe imported on the Pi path')\n"
            "    return original(name, *args, **kwargs)\n"
            "builtins.__import__ = guarded\n"
            "import api_server\n"
            "from server.face_backends import select_backend_name\n"
            "assert select_backend_name('auto', 'Linux', 'aarch64') == 'opencv_kazemi'\n"
        )
        subprocess.run(
            [sys.executable, "-c", import_guard],
            cwd=str(config.PROJECT_ROOT),
            check=True,
            capture_output=True,
            text=True,
        )
        with patch.object(config, "IS_RASPBERRY_PI_ARM64", True):
            with self.assertRaisesRegex(RuntimeError, "not supported on Raspberry Pi"):
                MediaPipeFaceBackend().load()

    def test_face_model_returns_68_landmarks_from_real_image(self):
        image = self._read_test_image()
        backend = self._load_kazemi_backend()
        try:
            observation = backend.detect(image)
            self.assertIsNotNone(observation.face_box)
            self.assertGreaterEqual(
                observation.confidence, config.FACE_DETECTION_CONFIDENCE
            )
            self.assertEqual(len(observation.points), 68)
        finally:
            backend.close()

    def test_face68_eye_and_mouth_geometry(self):
        image = self._read_test_image()
        backend = self._load_kazemi_backend()
        try:
            observation = backend.detect(image)
            left_ear, right_ear = geometry.eye_ratios(
                observation.points, "face68"
            )
            mouth = geometry.mouth_ratio(observation.points, "face68")
            yaw, pitch = geometry.head_pose(
                observation.points, image.shape[1], image.shape[0], "face68"
            )
        finally:
            backend.close()
        self.assertTrue(np.isfinite(left_ear))
        self.assertTrue(np.isfinite(right_ear))
        self.assertGreater(left_ear, 0)
        self.assertGreater(right_ear, 0)
        self.assertTrue(np.isfinite(mouth))
        self.assertGreaterEqual(mouth, 0)
        self.assertTrue(np.isfinite(yaw))
        self.assertTrue(np.isfinite(pitch))

    def test_phone_onnx_model_loads_and_runs_with_opencv_dnn(self):
        self.assertTrue(config.YOLO_ONNX_MODEL_PATH.is_file())
        detector = DriverDetector()
        with patch.object(config, "IS_RASPBERRY_PI_ARM64", True):
            detector._load_phone_model()
            self.assertEqual(detector._phone_model_kind, "opencv_dnn_onnx")
            image_path = os.environ.get("AUTONOMOUS_FACE_TEST_IMAGE")
            image = cv2.imread(image_path) if image_path else None
            if image is None:
                image = np.zeros((426, 640, 3), dtype=np.uint8)
            else:
                image = cv2.resize(image, (640, 426))
            detection = detector._detect_phone_onnx(image)
        self.assertTrue(detection is None or len(detection) == 2)
        detector.close()

    def test_detection_result_and_api_routes_keep_existing_contract(self):
        expected_fields = {
            "found_face", "faces_detected", "face_box", "face_confidence",
            "left_ear", "right_ear", "ear", "eye_landmarks_available",
            "eye_closure_duration", "eye_closure_episode_id",
            "drowsiness_detected", "distraction_detected", "head_pose",
            "eye_status", "mouth_status", "head_status", "phone_detected",
            "phone_confidence", "phone_box", "alerts", "events",
        }
        self.assertEqual({item.name for item in fields(DetectionResult)}, expected_fields)

        import api_server

        paths = {route.path for route in api_server.app.routes}
        self.assertTrue(
            {"/", "/health", "/status", "/history", "/emergency-contact", "/ws/events"}
            .issubset(paths)
        )
        self.assertIn("/internal/monitoring", paths)

    def test_detection_event_fields_are_unchanged(self):
        image = self._read_test_image()
        detector = DriverDetector(use_phone_model=False)
        with patch.object(config, "FACE_BACKEND", "opencv_kazemi"):
            detector.load()
            try:
                result = detector.process(image.copy())
            finally:
                detector.close()

        self.assertTrue(result.found_face)
        self.assertIsNotNone(result.left_ear)
        self.assertIsNotNone(result.right_ear)
        self.assertTrue(result.events)
        sample = result.events[0]
        self.assertEqual(sample["type"], "eye_signal")
        self.assertTrue(
            {
                "face_detected", "face_box", "face_confidence",
                "eye_landmarks_available", "left_ear", "right_ear",
                "eye_signal", "ear", "drowsiness_detected",
                "distraction_detected", "head_pose", "phone_detected",
                "timestamp", "detection_status",
            }.issubset(sample)
        )

    @unittest.skipUnless(
        platform.system() == "Windows"
        and importlib.util.find_spec("mediapipe") is not None,
        "Windows MediaPipe runtime is not installed on this host.",
    )
    def test_windows_mediapipe_backend_remains_usable(self):
        self.assertEqual(select_backend_name("auto", "Windows", "AMD64"), "mediapipe")
        image = self._read_test_image()
        backend = MediaPipeFaceBackend()
        backend.load()
        try:
            observation = backend.detect(image, 1)
        finally:
            backend.close()
        self.assertIsNotNone(observation.face_box)
        self.assertGreaterEqual(len(observation.points), 468)


if __name__ == "__main__":
    unittest.main()
