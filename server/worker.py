"""The capture and analysis pipeline.

Two threads, deliberately:

* the grabber reads the camera as fast as the device delivers and keeps only the
  newest frame. Draining the device continuously stops Media Foundation from
  overrunning its buffer, which is what makes a webcam go silent after a while
  when the consumer is slow.
* the analyser takes the newest frame, runs the (comparatively slow) landmark and
  YOLO models, draws the HUD and publishes a JPEG for the HTTP clients.

Coupling both into one loop, as the original server did, is the reason frames
stopped flowing whenever the models were busy.
"""

import threading
import time

import cv2

from . import camera, config, overlay
from .detector import DriverDetector
from .frame_hub import hub


class CaptureWorker(threading.Thread):
    """Keeps the newest camera frame available and reconnects on failure."""

    def __init__(self):
        super().__init__(daemon=True, name="capture")
        self._stop_event = threading.Event()
        self._frame_lock = threading.Lock()
        self._latest_frame = None

    def stop(self):
        self._stop_event.set()

    def latest(self):
        with self._frame_lock:
            return self._latest_frame

    def run(self):
        while not self._stop_event.is_set():
            source = camera.open_first_available(self._log_attempt)
            if source is None:
                hub.set_camera_online(
                    False,
                    label="no source",
                    detail="No camera answered (DroidCam offline, no USB webcam).",
                )
                self._stop_event.wait(config.RECONNECT_DELAY_SECONDS)
                continue

            hub.set_camera_online(True, label=source.label, detail=source.detail)
            print("[INFO] Camera source active: " + source.label, flush=True)
            self._stream_from(source)
            source.release()
            hub.set_camera_online(
                False, detail="Camera stopped sending frames. Reconnecting..."
            )
            print("[WARN] Camera lost, reconnecting.", flush=True)
            self._stop_event.wait(config.RECONNECT_DELAY_SECONDS)

    def _stream_from(self, source):
        last_frame_at = time.perf_counter()
        while not self._stop_event.is_set():
            ok, frame = source.read()
            now = time.perf_counter()

            if not ok or frame is None:
                if now - last_frame_at > config.CAMERA_STALL_SECONDS:
                    return
                time.sleep(0.05)
                continue

            last_frame_at = now
            with self._frame_lock:
                self._latest_frame = frame

    @staticmethod
    def _log_attempt(label):
        print("[INFO] Trying camera source: " + label, flush=True)


class AnalysisWorker(threading.Thread):
    """Runs the models over the newest frame and publishes annotated JPEGs."""

    def __init__(self, capture, on_event=None, enable_phone=True):
        super().__init__(daemon=True, name="analysis")
        self._capture = capture
        self._stop_event = threading.Event()
        self._on_event = on_event
        self._enable_phone = enable_phone
        self._detector = None
        self._fps = 0.0
        self._ready = threading.Event()

    @property
    def ready(self):
        return self._ready.is_set()

    def stop(self):
        self._stop_event.set()

    def run(self):
        self._detector = DriverDetector(use_phone_model=self._enable_phone)
        try:
            loaded = self._detector.load()
        except Exception as error:
            print("[ERROR] Could not load models: " + repr(error), flush=True)
            return

        if not loaded:
            hub.set_camera_online(
                False,
                detail="Face model missing at Function_Tests/face_landmarker.task",
            )
            print("[ERROR] Face landmarker model not found.", flush=True)
            return

        self._ready.set()
        print("[INFO] AI models ready.", flush=True)

        last_time = time.perf_counter()
        while not self._stop_event.is_set():
            frame = self._capture.latest()
            if frame is None:
                time.sleep(0.05)
                continue

            processed, events = self._analyse(frame)
            jpeg = self._encode(processed)

            now = time.perf_counter()
            delta = now - last_time
            last_time = now
            if delta > 0:
                instant = 1.0 / delta
                self._fps = instant if self._fps == 0.0 else (self._fps * 0.85 + instant * 0.15)

            if jpeg is not None:
                hub.publish(jpeg, fps=self._fps)

            if self._on_event is not None:
                for event in events:
                    self._on_event(event)

            time.sleep(0.005)

        self._detector.close()

    def _analyse(self, frame):
        try:
            frame = cv2.resize(frame, (config.FRAME_WIDTH, config.FRAME_HEIGHT))
        except cv2.error:
            return frame, []

        frame = cv2.flip(frame, 1)

        try:
            result = self._detector.process(frame)
        except Exception as error:
            print("[WARN] Detection error: " + repr(error), flush=True)
            return frame, []

        self._draw(frame, result)
        return frame, result.events

    def _draw(self, frame, result):
        overlay.draw_status_panel(
            frame,
            [
                (
                    "FACE",
                    "TRACKED" if result.found_face else "NOT FOUND",
                    config.GREEN if result.found_face else config.RED,
                ),
                ("EYES", result.eye_status, config.GREEN),
                ("MOUTH", result.mouth_status, config.GREEN),
                ("HEAD", result.head_status, config.GREEN),
                (
                    "PHONE",
                    "DETECTED" if result.phone_detected else "CLEAR",
                    config.RED if result.phone_detected else config.GREEN,
                ),
            ],
        )
        if result.phone_box is not None:
            overlay.draw_phone_box(frame, result.phone_box)
        overlay.draw_alert_banner(frame, result.alerts)
        overlay.draw_fps(frame, self._fps)

    @staticmethod
    def _encode(frame):
        ok, encoded = cv2.imencode(
            ".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), config.JPEG_QUALITY]
        )
        if not ok:
            return None
        return encoded.tobytes()
