"""Thread-safe hand-off point between the capture thread and HTTP clients.

The capture thread publishes exactly one JPEG at a time; every connected MJPEG
client reads the newest published frame. Keeping the buffer to a single frame is
what stops the browser from lagging seconds behind the camera.
"""

import threading
import time


class FrameHub:
    def __init__(self):
        self._lock = threading.Lock()
        self._jpeg = None
        self._version = 0
        self._published_at = 0.0
        self._camera_online = False
        self._source_label = "not connected"
        self._source_detail = "Waiting for the capture thread to start."
        self._fps = 0.0

    # -- producer -------------------------------------------------------
    def publish(self, jpeg_bytes, fps=None):
        now = time.perf_counter()
        with self._lock:
            self._jpeg = jpeg_bytes
            self._version += 1
            self._published_at = now
            if fps is not None:
                self._fps = fps

    def set_camera_online(self, online, label=None, detail=None):
        with self._lock:
            self._camera_online = online
            if label is not None:
                self._source_label = label
            if detail is not None:
                self._source_detail = detail

    def set_fps(self, fps):
        with self._lock:
            self._fps = fps

    # -- consumer -------------------------------------------------------
    def snapshot(self):
        """Return (jpeg_bytes, version, published_at) without blocking readers."""
        with self._lock:
            return self._jpeg, self._version, self._published_at

    def wait_for_next(self, last_version, timeout):
        """Block until a new frame is published or the timeout expires."""
        deadline = time.perf_counter() + timeout
        while True:
            with self._lock:
                if self._version != last_version:
                    return self._jpeg, self._version
            remaining = deadline - time.perf_counter()
            if remaining <= 0:
                return None, last_version
            time.sleep(min(0.008, remaining))

    def describe(self):
        with self._lock:
            age = None if self._published_at == 0.0 else time.perf_counter() - self._published_at
            return {
                "camera_online": self._camera_online,
                "source": self._source_label,
                "detail": self._source_detail,
                "fps": round(self._fps, 1),
                "frame_age_seconds": None if age is None else round(age, 2),
                "has_frame": self._jpeg is not None,
            }


hub = FrameHub()
