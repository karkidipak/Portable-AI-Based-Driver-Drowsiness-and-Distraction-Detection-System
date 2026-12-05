import unittest

import cv2
import numpy as np

from server.camera import has_visual_signal


class CameraFrameQualityTests(unittest.TestCase):
    def test_rejects_all_black_frames(self):
        frame = np.zeros((80, 120, 3), dtype=np.uint8)

        self.assertFalse(has_visual_signal(frame))

    def test_rejects_near_black_sensor_noise(self):
        gray = np.tile(np.array([0, 1, 2, 3, 5], dtype=np.uint8), (80, 24))
        frame = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

        self.assertFalse(has_visual_signal(frame))

    def test_accepts_dim_but_visible_scene(self):
        gray = np.full((100, 100), 2, dtype=np.uint8)
        cv2.rectangle(gray, (30, 30), (70, 70), 20, thickness=-1)
        frame = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

        self.assertTrue(has_visual_signal(frame))

    def test_accepts_uniformly_lit_scene(self):
        frame = np.full((80, 120, 3), 24, dtype=np.uint8)

        self.assertTrue(has_visual_signal(frame))


if __name__ == "__main__":
    unittest.main()
